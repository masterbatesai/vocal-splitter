//! In-app playback of separated stems with live per-stem volume (cpal).

use std::sync::atomic::{AtomicBool, AtomicU32, AtomicU64, Ordering};
use std::sync::{Arc, Mutex};

use anyhow::{anyhow, Result};
use cpal::traits::{DeviceTrait, HostTrait, StreamTrait};

use crate::apply::Planar;

pub const MAX_STEMS: usize = 8;

/// A separated song kept in memory for listening: stems as interleaved
/// stereo 16-bit audio.
pub struct Track {
    pub name: String,
    pub song: std::path::PathBuf,
    pub labels: Vec<String>,
    pub stems: Vec<Vec<i16>>,
    pub frames: usize,
    pub samplerate: usize,
    /// Stems were multiplied by this before conversion to 16-bit (to avoid clipping).
    pub scale: f32,
}

impl Track {
    pub fn new(name: String, song: std::path::PathBuf, outputs: &[(String, Planar)], samplerate: usize) -> Self {
        let peak = outputs.iter().flat_map(|(_, p)| p.iter().flatten()).fold(0f32, |m, &v| m.max(v.abs()));
        let scale = 1.0 / peak.max(1.0);
        let frames = outputs.first().map(|(_, p)| p[0].len()).unwrap_or(0);
        let stems = outputs
            .iter()
            .map(|(_, p)| {
                let (l, r) = (&p[0], p.get(1).unwrap_or(&p[0]));
                let mut v = Vec::with_capacity(frames * 2);
                for i in 0..frames {
                    v.push((l[i] * scale * 32767.0).round().clamp(-32768.0, 32767.0) as i16);
                    v.push((r[i] * scale * 32767.0).round().clamp(-32768.0, 32767.0) as i16);
                }
                v
            })
            .collect();
        Self {
            name,
            song,
            labels: outputs.iter().map(|(l, _)| l.clone()).collect(),
            stems,
            frames,
            samplerate,
            scale,
        }
    }

    pub fn duration(&self) -> f64 {
        self.frames as f64 / self.samplerate as f64
    }

    /// Bytes of audio held in memory.
    pub fn memory(&self) -> usize {
        self.stems.iter().map(|s| s.len() * 2).sum()
    }

    /// Planar f32 audio of one stem (original level).
    pub fn stem_planar(&self, i: usize) -> Planar {
        let k = 1.0 / (32767.0 * self.scale);
        let s = &self.stems[i];
        vec![
            s.iter().step_by(2).map(|&v| v as f32 * k).collect(),
            s.iter().skip(1).step_by(2).map(|&v| v as f32 * k).collect(),
        ]
    }

    /// Mix of all stems with the given gains (1.0 = 100%), original level.
    pub fn mix(&self, gains: &[f32]) -> Planar {
        let k = 1.0 / (32767.0 * self.scale);
        let mut out = vec![vec![0f32; self.frames]; 2];
        for (s, &g) in self.stems.iter().zip(gains) {
            if g == 0.0 {
                continue;
            }
            let g = g * k;
            for i in 0..self.frames {
                out[0][i] += s[2 * i] as f32 * g;
                out[1][i] += s[2 * i + 1] as f32 * g;
            }
        }
        out
    }
}

struct Shared {
    track: Mutex<Option<Arc<Track>>>,
    gains: [AtomicU32; MAX_STEMS],
    /// Playback position in track frames (f64 bits).
    pos: AtomicU64,
    /// Pending seek in track frames (f64 bits), or u64::MAX.
    seek: AtomicU64,
    playing: AtomicBool,
}

/// State kept by the audio callback between calls.
pub struct RenderState {
    pos: f64,
    cur_gains: [f32; MAX_STEMS],
}

impl RenderState {
    pub fn new() -> Self {
        Self { pos: 0.0, cur_gains: [1.0; MAX_STEMS] }
    }
}

impl Default for RenderState {
    fn default() -> Self {
        Self::new()
    }
}

/// Render interleaved audio for `channels` output channels at `out_rate`.
/// Returns false when the end of the track was reached.
pub fn render(
    track: &Track,
    st: &mut RenderState,
    target_gains: &[f32],
    out: &mut [f32],
    channels: usize,
    out_rate: u32,
) -> bool {
    let step = track.samplerate as f64 / out_rate as f64;
    // ~10 ms gain smoothing, so moving a slider never clicks
    let smooth = 1.0 - (-1.0 / (0.01 * out_rate as f64)).exp() as f32;
    let n_stems = track.stems.len().min(MAX_STEMS);
    let inv = 1.0 / 32767.0; // play at the stored (clip-safe) level
    let mut alive = true;
    for frame in out.chunks_mut(channels) {
        let i = st.pos as usize;
        if i + 1 >= track.frames {
            frame.iter_mut().for_each(|v| *v = 0.0);
            alive = false;
            continue;
        }
        let t = (st.pos - i as f64) as f32;
        let (mut l, mut r) = (0f32, 0f32);
        for k in 0..n_stems {
            let g = &mut st.cur_gains[k];
            *g += (target_gains[k] - *g) * smooth;
            if g.abs() < 1e-6 {
                continue;
            }
            let s = &track.stems[k];
            let a0 = s[2 * i] as f32;
            let a1 = s[2 * i + 2] as f32;
            let b0 = s[2 * i + 1] as f32;
            let b1 = s[2 * i + 3] as f32;
            l += (a0 + (a1 - a0) * t) * *g;
            r += (b0 + (b1 - b0) * t) * *g;
        }
        let (l, r) = ((l * inv).clamp(-1.0, 1.0), (r * inv).clamp(-1.0, 1.0));
        match channels {
            1 => frame[0] = 0.5 * (l + r),
            _ => {
                frame[0] = l;
                frame[1] = r;
                for v in frame.iter_mut().skip(2) {
                    *v = 0.0;
                }
            }
        }
        st.pos += step;
    }
    alive
}

pub struct Player {
    shared: Arc<Shared>,
    stream: Option<cpal::Stream>,
    pub error: Option<String>,
}

impl Default for Player {
    fn default() -> Self {
        Self::new()
    }
}

impl Player {
    pub fn new() -> Self {
        Self {
            shared: Arc::new(Shared {
                track: Mutex::new(None),
                gains: std::array::from_fn(|_| AtomicU32::new(1f32.to_bits())),
                pos: AtomicU64::new(0f64.to_bits()),
                seek: AtomicU64::new(u64::MAX),
                playing: AtomicBool::new(false),
            }),
            stream: None,
            error: None,
        }
    }

    fn ensure_stream(&mut self) -> Result<()> {
        if self.stream.is_some() {
            return Ok(());
        }
        let host = cpal::default_host();
        let device = host.default_output_device().ok_or_else(|| anyhow!("no audio output device found"))?;
        let sup = device.default_output_config().map_err(|e| anyhow!("audio output: {e}"))?;
        let config = cpal::StreamConfig {
            channels: sup.channels(),
            sample_rate: sup.sample_rate(),
            buffer_size: cpal::BufferSize::Default,
        };
        use cpal::SampleFormat as F;
        let stream = match sup.sample_format() {
            F::F32 => self.build::<f32>(&device, config),
            F::F64 => self.build::<f64>(&device, config),
            F::I16 => self.build::<i16>(&device, config),
            F::I32 => self.build::<i32>(&device, config),
            F::U16 => self.build::<u16>(&device, config),
            F::U8 => self.build::<u8>(&device, config),
            other => Err(anyhow!("unsupported audio output format {other:?}")),
        }?;
        stream.play().map_err(|e| anyhow!("audio output: {e}"))?;
        self.stream = Some(stream);
        Ok(())
    }

    fn build<T>(&self, device: &cpal::Device, config: cpal::StreamConfig) -> Result<cpal::Stream>
    where
        T: cpal::SizedSample + cpal::FromSample<f32>,
    {
        let shared = self.shared.clone();
        let channels = config.channels as usize;
        let rate = config.sample_rate;
        let mut st = RenderState::new();
        let mut buf: Vec<f32> = Vec::new();
        let mut current: Option<Arc<Track>> = None;
        let stream = device
            .build_output_stream::<T, _, _>(
                config,
                move |data: &mut [T], _| {
                    // pick up track changes without ever blocking the audio thread
                    if let Ok(guard) = shared.track.try_lock() {
                        let same = match (&*guard, &current) {
                            (Some(a), Some(b)) => Arc::ptr_eq(a, b),
                            (None, None) => true,
                            _ => false,
                        };
                        if !same {
                            current = guard.clone();
                            st = RenderState::new();
                            for (k, g) in st.cur_gains.iter_mut().enumerate() {
                                *g = f32::from_bits(shared.gains[k].load(Ordering::Relaxed));
                            }
                        }
                    }
                    let seek = shared.seek.swap(u64::MAX, Ordering::AcqRel);
                    if seek != u64::MAX {
                        st.pos = f64::from_bits(seek);
                    }
                    let playing = shared.playing.load(Ordering::Acquire);
                    match (&current, playing) {
                        (Some(track), true) => {
                            buf.resize(data.len(), 0.0);
                            let gains: [f32; MAX_STEMS] =
                                std::array::from_fn(|k| f32::from_bits(shared.gains[k].load(Ordering::Relaxed)));
                            if !render(track, &mut st, &gains, &mut buf, channels, rate) {
                                shared.playing.store(false, Ordering::Release);
                                st.pos = 0.0;
                            }
                            for (d, s) in data.iter_mut().zip(&buf) {
                                *d = T::from_sample(*s);
                            }
                        }
                        _ => data.iter_mut().for_each(|d| *d = T::from_sample(0.0)),
                    }
                    shared.pos.store(st.pos.to_bits(), Ordering::Relaxed);
                },
                |e| eprintln!("audio output error: {e}"),
                None,
            )
            .map_err(|e| anyhow!("could not open the audio output: {e}"))?;
        Ok(stream)
    }

    /// Load a track (stops playback, keeps the current volume settings).
    pub fn load(&mut self, track: Arc<Track>) {
        self.shared.playing.store(false, Ordering::Release);
        *self.shared.track.lock().unwrap() = Some(track);
        self.shared.pos.store(0f64.to_bits(), Ordering::Relaxed);
        self.shared.seek.store(0f64.to_bits(), Ordering::Release);
    }

    pub fn track(&self) -> Option<Arc<Track>> {
        self.shared.track.lock().unwrap().clone()
    }

    pub fn unload(&mut self) {
        self.shared.playing.store(false, Ordering::Release);
        *self.shared.track.lock().unwrap() = None;
    }

    pub fn play(&mut self) {
        match self.ensure_stream() {
            Ok(()) => {
                self.error = None;
                self.shared.playing.store(true, Ordering::Release);
            }
            Err(e) => self.error = Some(format!("{e:#}")),
        }
    }

    pub fn pause(&mut self) {
        self.shared.playing.store(false, Ordering::Release);
    }

    pub fn is_playing(&self) -> bool {
        self.shared.playing.load(Ordering::Acquire)
    }

    /// Current position in seconds.
    pub fn position(&self) -> f64 {
        let Some(t) = self.track() else { return 0.0 };
        let pending = self.shared.seek.load(Ordering::Acquire);
        let frames = if pending != u64::MAX { f64::from_bits(pending) } else { f64::from_bits(self.shared.pos.load(Ordering::Relaxed)) };
        frames / t.samplerate as f64
    }

    pub fn seek(&mut self, seconds: f64) {
        if let Some(t) = self.track() {
            let f = (seconds * t.samplerate as f64).clamp(0.0, t.frames.saturating_sub(2) as f64);
            self.shared.seek.store(f.to_bits(), Ordering::Release);
        }
    }

    pub fn set_gain(&self, stem: usize, gain: f32) {
        if stem < MAX_STEMS {
            self.shared.gains[stem].store(gain.to_bits(), Ordering::Relaxed);
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn track() -> Track {
        let n = 44100;
        let a: Planar = vec![vec![0.5; n], vec![0.5; n]];
        let b: Planar = vec![vec![-0.25; n], vec![-0.25; n]];
        Track::new("t".into(), "t.wav".into(), &[("Vocals".into(), a), ("Instrumental".into(), b)], 44100)
    }

    #[test]
    fn render_applies_gains_and_resamples() {
        let t = track();
        let mut st = RenderState::new();
        st.cur_gains = [0.2, 0.8, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0];
        let mut out = vec![0f32; 2 * 4800];
        assert!(render(&t, &mut st, &[0.2, 0.8], &mut out, 2, 48000));
        let expect = 0.2 * 0.5 + 0.8 * -0.25;
        assert!((out[100] - expect).abs() < 1e-3, "{} vs {expect}", out[100]);
        // 4800 frames at 48 kHz = 0.1 s = 4410 source frames
        assert!((st.pos - 4410.0).abs() < 1e-6);
    }

    #[test]
    fn mix_export_matches_gains() {
        let t = track();
        let m = t.mix(&[0.2, 0.8]);
        assert!((m[0][10] - (0.1 - 0.2)).abs() < 1e-3);
    }

    #[test]
    fn end_of_track_stops() {
        let t = track();
        let mut st = RenderState::new();
        st.pos = 44090.0;
        let mut out = vec![0f32; 2 * 64];
        assert!(!render(&t, &mut st, &[1.0, 1.0], &mut out, 2, 44100));
    }
}
