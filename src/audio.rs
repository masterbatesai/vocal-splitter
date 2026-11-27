//! Audio decoding (symphonia), resampling (rubato) and encoding (WAV / MP3).

use std::fs::File;
use std::io::Write;
use std::mem::MaybeUninit;
use std::path::Path;

use anyhow::{anyhow, bail, Context, Result};
use rubato::{FftFixedIn, Resampler};
use symphonia::core::audio::SampleBuffer;
use symphonia::core::codecs::{DecoderOptions, CODEC_TYPE_NULL};
use symphonia::core::errors::Error as SymError;
use symphonia::core::formats::FormatOptions;
use symphonia::core::io::MediaSourceStream;
use symphonia::core::meta::MetadataOptions;
use symphonia::core::probe::Hint;

use crate::apply::Planar;

pub const AUDIO_EXTENSIONS: &[&str] = &[
    "mp3", "wav", "flac", "ogg", "oga", "m4a", "mp4", "aac", "alac", "aif", "aiff", "caf", "mka", "mkv", "webm", "opus",
];

pub struct Decoded {
    pub samplerate: u32,
    pub channels: Planar,
}

/// Decode any file symphonia understands into planar f32.
pub fn decode(path: &Path) -> Result<Decoded> {
    let file = File::open(path).with_context(|| format!("opening {}", path.display()))?;
    let mss = MediaSourceStream::new(Box::new(file), Default::default());
    let mut hint = Hint::new();
    if let Some(ext) = path.extension().and_then(|e| e.to_str()) {
        hint.with_extension(ext);
    }
    let probed = symphonia::default::get_probe()
        .format(&hint, mss, &FormatOptions::default(), &MetadataOptions::default())
        .map_err(|e| anyhow!("unsupported or damaged audio file ({e})"))?;
    let mut format = probed.format;
    let track = format
        .tracks()
        .iter()
        .find(|t| t.codec_params.codec != CODEC_TYPE_NULL)
        .ok_or_else(|| anyhow!("no audio track found"))?;
    let track_id = track.id;
    let mut samplerate = track.codec_params.sample_rate.unwrap_or(0);
    let mut decoder = symphonia::default::get_codecs()
        .make(&track.codec_params, &DecoderOptions::default())
        .map_err(|e| anyhow!("unsupported audio codec ({e})"))?;

    let mut channels: Planar = Vec::new();
    let mut sbuf: Option<SampleBuffer<f32>> = None;
    loop {
        let packet = match format.next_packet() {
            Ok(p) => p,
            Err(SymError::IoError(e)) if e.kind() == std::io::ErrorKind::UnexpectedEof => break,
            Err(SymError::ResetRequired) => break,
            Err(e) => return Err(anyhow!("error reading audio: {e}")),
        };
        if packet.track_id() != track_id {
            continue;
        }
        match decoder.decode(&packet) {
            Ok(buf) => {
                let spec = *buf.spec();
                samplerate = spec.rate;
                let n = spec.channels.count();
                let frames = buf.frames();
                if frames == 0 {
                    continue;
                }
                let sb = match &mut sbuf {
                    Some(sb) if sb.capacity() >= buf.capacity() => sb,
                    _ => {
                        sbuf = Some(SampleBuffer::<f32>::new(buf.capacity() as u64, spec));
                        sbuf.as_mut().unwrap()
                    }
                };
                sb.copy_planar_ref(buf);
                let s = sb.samples();
                if channels.is_empty() {
                    channels = vec![Vec::new(); n];
                }
                if channels.len() != n {
                    bail!("the number of channels changes inside the file");
                }
                for (c, ch) in channels.iter_mut().enumerate() {
                    ch.extend_from_slice(&s[c * frames..(c + 1) * frames]);
                }
            }
            Err(SymError::DecodeError(_)) => continue, // skip damaged packet
            Err(SymError::IoError(_)) => break,
            Err(e) => return Err(anyhow!("error decoding audio: {e}")),
        }
    }
    if channels.is_empty() || channels[0].is_empty() || samplerate == 0 {
        bail!("the file contains no audio");
    }
    Ok(Decoded { samplerate, channels })
}

/// Channel conversion like `demucs.audio.convert_audio_channels`.
pub fn convert_channels(mut chans: Planar, target: usize) -> Planar {
    let src = chans.len();
    if src == target {
        chans
    } else if target == 1 {
        let n = chans[0].len();
        vec![(0..n).map(|i| chans.iter().map(|c| c[i]).sum::<f32>() / src as f32).collect()]
    } else if src == 1 {
        vec![chans[0].clone(); target]
    } else {
        chans.truncate(target);
        chans
    }
}

/// High quality FFT resampling of planar audio.
pub fn resample(chans: &Planar, from: usize, to: usize) -> Result<Planar> {
    if from == to {
        return Ok(chans.clone());
    }
    let nch = chans.len();
    let len = chans[0].len();
    let out_len = (len as f64 * to as f64 / from as f64).round() as usize;
    let mut rs = FftFixedIn::<f32>::new(from, to, 1024, 2, nch).map_err(|e| anyhow!("resampler: {e}"))?;
    let delay = rs.output_delay();
    let mut out: Planar = vec![Vec::with_capacity(out_len + delay + 4096); nch];
    let push = |res: Vec<Vec<f32>>, out: &mut Planar| {
        for (o, r) in out.iter_mut().zip(res) {
            o.extend_from_slice(&r);
        }
    };
    let mut pos = 0;
    while pos + rs.input_frames_next() <= len {
        let n = rs.input_frames_next();
        let chunk: Vec<&[f32]> = chans.iter().map(|c| &c[pos..pos + n]).collect();
        let res = rs.process(&chunk, None).map_err(|e| anyhow!("resampler: {e}"))?;
        push(res, &mut out);
        pos += n;
    }
    if pos < len {
        let chunk: Vec<&[f32]> = chans.iter().map(|c| &c[pos..]).collect();
        let res = rs.process_partial(Some(&chunk), None).map_err(|e| anyhow!("resampler: {e}"))?;
        push(res, &mut out);
    }
    let mut guard = 0;
    while out[0].len() < out_len + delay && guard < 64 {
        let res = rs.process_partial(None::<&[&[f32]]>, None).map_err(|e| anyhow!("resampler: {e}"))?;
        push(res, &mut out);
        guard += 1;
    }
    Ok(out
        .into_iter()
        .map(|mut c| {
            c.resize(out_len + delay, 0.0);
            c.drain(..delay);
            c
        })
        .collect())
}

/// Load a file as `channels` x samples at `samplerate`.
pub fn load(path: &Path, samplerate: usize, channels: usize) -> Result<Planar> {
    let d = decode(path)?;
    let chans = convert_channels(d.channels, channels);
    resample(&chans, d.samplerate as usize, samplerate)
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Format {
    Wav,
    Mp3,
}

impl Format {
    pub fn extension(self) -> &'static str {
        match self {
            Format::Wav => "wav",
            Format::Mp3 => "mp3",
        }
    }
}

/// Scale down if needed so nothing clips (demucs' "rescale" strategy).
fn clip_scale(chans: &Planar) -> f32 {
    let peak = chans.iter().flatten().fold(0f32, |m, &v| m.max(v.abs()));
    1.0 / (1.01 * peak).max(1.0)
}

pub fn save(path: &Path, chans: &Planar, samplerate: usize, format: Format) -> Result<()> {
    let scale = clip_scale(chans);
    let tmp = path.with_extension(format!("{}.part", format.extension()));
    match format {
        Format::Wav => save_wav(&tmp, chans, samplerate, scale)?,
        Format::Mp3 => save_mp3(&tmp, chans, samplerate, scale)?,
    }
    std::fs::rename(&tmp, path).with_context(|| format!("writing {}", path.display()))?;
    Ok(())
}

fn save_wav(path: &Path, chans: &Planar, samplerate: usize, scale: f32) -> Result<()> {
    let spec = hound::WavSpec {
        channels: chans.len() as u16,
        sample_rate: samplerate as u32,
        bits_per_sample: 24,
        sample_format: hound::SampleFormat::Int,
    };
    let mut w = hound::WavWriter::create(path, spec).with_context(|| format!("creating {}", path.display()))?;
    let n = chans[0].len();
    for i in 0..n {
        for c in chans {
            let v = (c[i] * scale * 8_388_607.0).round().clamp(-8_388_608.0, 8_388_607.0) as i32;
            w.write_sample(v)?;
        }
    }
    w.finalize()?;
    Ok(())
}

fn save_mp3(path: &Path, chans: &Planar, samplerate: usize, scale: f32) -> Result<()> {
    use mp3lame_encoder::{Bitrate, Builder, DualPcm, FlushNoGap, MonoPcm, Quality};
    let err = |e: mp3lame_encoder::BuildError| anyhow!("mp3 encoder: {e:?}");
    let mut b = Builder::new().ok_or_else(|| anyhow!("could not start the mp3 encoder"))?;
    b.set_num_channels(chans.len().min(2) as u8).map_err(err)?;
    b.set_sample_rate(samplerate as u32).map_err(err)?;
    b.set_brate(Bitrate::Kbps320).map_err(err)?;
    b.set_quality(Quality::NearBest).map_err(err)?;
    let mut enc = b.build().map_err(err)?;
    let mut out: Vec<u8> = Vec::new();
    let block = 1152 * 32;
    let n = chans[0].len();
    let scaled: Vec<Vec<f32>> = chans.iter().take(2).map(|c| c.iter().map(|v| v * scale).collect()).collect();
    let mut i = 0;
    while i < n {
        let j = (i + block).min(n);
        out.reserve(mp3lame_encoder::max_required_buffer_size(j - i));
        let written = if scaled.len() >= 2 {
            enc.encode(DualPcm { left: &scaled[0][i..j], right: &scaled[1][i..j] }, spare(&mut out))
        } else {
            enc.encode(MonoPcm(&scaled[0][i..j]), spare(&mut out))
        }
        .map_err(|e| anyhow!("mp3 encoder: {e:?}"))?;
        unsafe { out.set_len(out.len() + written) };
        i = j;
    }
    out.reserve(7200);
    let written = enc.flush::<FlushNoGap>(spare(&mut out)).map_err(|e| anyhow!("mp3 encoder: {e:?}"))?;
    unsafe { out.set_len(out.len() + written) };
    let mut f = File::create(path).with_context(|| format!("creating {}", path.display()))?;
    f.write_all(&out)?;
    Ok(())
}

fn spare(v: &mut Vec<u8>) -> &mut [MaybeUninit<u8>] {
    v.spare_capacity_mut()
}
