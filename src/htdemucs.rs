//! Hybrid Transformer Demucs (`demucs.htdemucs.HTDemucs`), inference only.

use anyhow::{bail, Result};
use candle_core::{Device, Tensor};
use realfft::num_complex::Complex32;

use crate::config::HtConfig;
use crate::nn::{HDecLayer, HEncLayer, LayerOpts, Weights};
use crate::spec::Spectro;
use crate::transformer::CrossTransformer;

fn dump(name: &str, t: &Tensor) {
    if std::env::var("VS_TIMING").is_ok() {
        thread_local!(static LAST: std::cell::Cell<Option<std::time::Instant>> = const { std::cell::Cell::new(None) });
        let now = std::time::Instant::now();
        LAST.with(|l| {
            if let Some(p) = l.get() { eprintln!("  {name:10} +{:?}", now - p); }
            l.set(Some(now));
        });
    }
    if let Ok(dir) = std::env::var("VS_DEBUG_DIR") {
        let v: Vec<f32> = t.flatten_all().and_then(|f| f.to_vec1()).unwrap_or_default();
        let bytes: Vec<u8> = v.iter().flat_map(|x| x.to_le_bytes()).collect();
        let _ = std::fs::write(format!("{dir}/{name}.f32"), bytes);
    }
}

pub struct HTDemucs {
    pub cfg: HtConfig,
    /// The built-in (Rust) network; None when ONNX Runtime runs it.
    net: Option<Net>,
    onnx: Option<crate::onnx::Core>,
    spectro: Spectro,
    device: Device,
}

struct Net {
    encoder: Vec<HEncLayer>,
    decoder: Vec<HDecLayer>,
    tencoder: Vec<HEncLayer>,
    tdecoder: Vec<HDecLayer>,
    freq_emb: Option<(Tensor, f64)>, // (embedding * emb_scale, freq_emb weight)
    bottom: Option<[(Tensor, Tensor); 4]>, // up, down, up_t, down_t as (W(O,I), b)
    transformer: Option<CrossTransformer>,
}

fn load_1x1(ws: &Weights, p: &str) -> Result<(Tensor, Tensor)> {
    let w = ws.get(&format!("{p}.weight"))?;
    let (o, i, _) = w.dims3()?;
    Ok((w.reshape((o, i))?, ws.get(&format!("{p}.bias"))?))
}

/// (B, I, N) -> (B, O, N)
fn apply_1x1(x: &Tensor, wb: &(Tensor, Tensor)) -> Result<Tensor> {
    let (w, b) = wb;
    let y = w.broadcast_matmul(&x.contiguous()?)?;
    Ok(y.broadcast_add(&b.reshape((1, (), 1))?)?)
}

impl HTDemucs {
    pub fn load(cfg: HtConfig, ws: &Weights, device: &Device) -> Result<Self> {
        let mut encoder = Vec::new();
        let mut decoder = Vec::new();
        let mut tencoder = Vec::new();
        let mut tdecoder = Vec::new();

        let mut chout = cfg.channels_time.unwrap_or(cfg.channels);
        let mut chout_z = cfg.channels;
        let mut freqs = cfg.nfft / 2;
        let mut freq_emb = None;

        for index in 0..cfg.depth {
            let norm = index >= cfg.norm_starts;
            let freq = freqs > 1;
            let mut stri = cfg.stride;
            let mut ker = cfg.kernel_size;
            if !freq {
                ker = cfg.time_stride * 2;
                stri = cfg.time_stride;
            }
            let mut pad = true;
            let mut last_freq = false;
            if freq && freqs <= cfg.kernel_size {
                ker = freqs;
                pad = false;
                last_freq = true;
            }
            if last_freq || !freq {
                bail!("this model merges the time and frequency branches before the transformer, which is not supported");
            }
            let opts = |kernel_size, stride, freq, pad, empty, last, dconv, context| LayerOpts {
                kernel_size,
                stride,
                freq,
                pad,
                norm,
                norm_groups: cfg.norm_groups,
                rewrite: cfg.rewrite,
                dconv,
                dconv_depth: cfg.dconv_depth,
                context,
                empty,
                last,
            };
            let enc_dconv = cfg.dconv_mode & 1 != 0;
            let dec_dconv = cfg.dconv_mode & 2 != 0;

            encoder.push(HEncLayer::load(
                ws,
                &format!("encoder.{index}"),
                &opts(ker, stri, freq, pad, false, false, enc_dconv, cfg.context_enc),
            )?);
            tencoder.push(HEncLayer::load(
                ws,
                &format!("tencoder.{index}"),
                &opts(cfg.kernel_size, cfg.stride, false, true, last_freq, false, enc_dconv, cfg.context_enc),
            )?);
            // decoder.{depth-1-index} corresponds to this encoder level
            let di = cfg.depth - 1 - index;
            decoder.insert(
                0,
                HDecLayer::load(
                    ws,
                    &format!("decoder.{di}"),
                    &opts(ker, stri, freq, pad, false, index == 0, dec_dconv, cfg.context),
                )?,
            );
            tdecoder.insert(
                0,
                HDecLayer::load(
                    ws,
                    &format!("tdecoder.{di}"),
                    &opts(cfg.kernel_size, cfg.stride, false, true, last_freq, index == 0, dec_dconv, cfg.context),
                )?,
            );
            chout = (cfg.growth * chout as f64) as usize;
            chout_z = (cfg.growth * chout_z as f64) as usize;
            if freqs <= cfg.kernel_size {
                freqs = 1;
            } else {
                freqs /= cfg.stride;
            }
            if index == 0 && cfg.freq_emb > 0.0 {
                let w = ws.get("freq_emb.embedding.weight")?;
                freq_emb = Some(((w * cfg.emb_scale)?, cfg.freq_emb));
            }
        }

        let bottom = if cfg.bottom_channels > 0 {
            Some([
                load_1x1(ws, "channel_upsampler")?,
                load_1x1(ws, "channel_downsampler")?,
                load_1x1(ws, "channel_upsampler_t")?,
                load_1x1(ws, "channel_downsampler_t")?,
            ])
        } else {
            None
        };
        let transformer = if cfg.t_layers > 0 { Some(CrossTransformer::load(ws, "crosstransformer", &cfg)?) } else { None };

        Ok(Self {
            spectro: Spectro::new(cfg.nfft),
            cfg,
            net: Some(Net { encoder, decoder, tencoder, tdecoder, freq_emb, bottom, transformer }),
            onnx: None,
            device: device.clone(),
        })
    }

    /// Run the network with ONNX Runtime (`gpu`: DirectML) instead of the
    /// built-in engine. `tensors` are the model weights by state-dict name.
    pub fn load_onnx(cfg: HtConfig, tensors: std::collections::HashMap<String, Tensor>, gpu: bool, device: &Device) -> Result<Self> {
        let spectro = Spectro::new(cfg.nfft);
        let train = cfg.training_length();
        let (_, nbins, frames) = spectro.spec(&vec![0f32; train]);
        let ch = cfg.audio_channels;
        let core = crate::onnx::build(cfg.sources.len(), tensors, [1, ch * 2, nbins, frames], [1, ch, train], gpu)?;
        Ok(Self { spectro, cfg, net: None, onnx: Some(core), device: device.clone() })
    }

    /// The raw (not normalised) inputs of the network for one piece of
    /// `training_length()` samples: (mag, its shape, mix, its shape).
    pub fn network_inputs(&self, mix: &[Vec<f32>]) -> (Vec<f32>, [usize; 4], Vec<f32>, [usize; 3]) {
        let ch = self.cfg.audio_channels;
        let train = self.training_length();
        let mut mag = Vec::new();
        let (mut nbins, mut frames) = (0, 0);
        let mut tv = Vec::with_capacity(ch * train);
        for c in mix.iter() {
            let mut c = c.clone();
            c.resize(train, 0.0);
            let (z, nb, le) = self.spectro.spec(&c);
            nbins = nb;
            frames = le;
            mag.extend(z.iter().map(|v| v.re));
            mag.extend(z.iter().map(|v| v.im));
            tv.extend_from_slice(&c);
        }
        (mag, [1, ch * 2, nbins, frames], tv, [1, ch, train])
    }

    /// True if ONNX Runtime runs this model.
    pub fn uses_onnx(&self) -> bool {
        self.onnx.is_some()
    }

    pub fn sources(&self) -> &[String] {
        &self.cfg.sources
    }

    pub fn samplerate(&self) -> usize {
        self.cfg.samplerate
    }

    pub fn training_length(&self) -> usize {
        self.cfg.training_length()
    }

    /// mix: planar audio `[channel][sample]`, all channels the same length.
    /// Returns `[source][channel][sample]` with the same length.
    pub fn forward(&self, mix: &[Vec<f32>]) -> Result<Vec<Vec<Vec<f32>>>> {
        let length = mix[0].len();
        let ch = self.cfg.audio_channels;
        let s_count = self.cfg.sources.len();
        let train_len = self.training_length();
        let mut padded: Vec<Vec<f32>>;
        let (mix, work_len) = if self.cfg.use_train_segment && length < train_len {
            padded = mix.to_vec();
            for c in padded.iter_mut() {
                c.resize(train_len, 0.0);
            }
            (padded.as_slice(), train_len)
        } else {
            (mix, length)
        };

        // ---- spectrogram, complex-as-channels ----
        let mut specs = Vec::with_capacity(ch);
        let mut frames = 0;
        let mut nbins = 0;
        for c in mix.iter() {
            let (z, nb, le) = self.spectro.spec(c);
            nbins = nb;
            frames = le;
            specs.push(z);
        }
        let mut mag = Vec::with_capacity(ch * 2 * nbins * frames);
        for z in &specs {
            mag.extend(z.iter().map(|v| v.re));
            mag.extend(z.iter().map(|v| v.im));
        }
        drop(specs);
        let mut tv = Vec::with_capacity(ch * work_len);
        for c in mix.iter() {
            tv.extend_from_slice(c);
        }

        let onnx_fits = self.onnx.as_ref().is_some_and(|o| o.mag_shape == [1, ch * 2, nbins, frames] && o.mix_shape == [1, ch, work_len]);
        let (xv, xtv) = if onnx_fits {
            // The ONNX graph takes and gives normalised values; the mean/std maths
            // stays here (it went wrong on an NVIDIA card with DirectML).
            let (mean, std) = normalize(&mut mag);
            let (meant, stdt) = normalize(&mut tv);
            let (mut xv, mut xtv) = self.onnx.as_ref().unwrap().run(mag, tv)?;
            for v in xv.iter_mut() {
                *v = (*v as f64 * std + mean) as f32;
            }
            for v in xtv.iter_mut() {
                *v = (*v as f64 * stdt + meant) as f32;
            }
            (xv, xtv)
        } else if let Some(net) = &self.net {
            self.net_forward(net, mag, tv, nbins, frames, work_len)?
        } else {
            bail!("input of {work_len} samples does not fit the ONNX model");
        };

        // ---- back to audio ----
        let plane = nbins * frames;

        let mut out = vec![vec![Vec::new(); ch]; s_count];
        let mut z = vec![Complex32::new(0.0, 0.0); plane];
        for (s, out_s) in out.iter_mut().enumerate() {
            for (c, out_sc) in out_s.iter_mut().enumerate() {
                let base = ((s * ch + c) * 2) * plane;
                for i in 0..plane {
                    z[i] = Complex32::new(xv[base + i], xv[base + plane + i]);
                }
                let mut wav = self.spectro.ispec(&z, frames, work_len);
                let tb = (s * ch + c) * work_len;
                for (j, v) in wav.iter_mut().enumerate() {
                    *v += xtv[tb + j];
                }
                wav.truncate(length);
                *out_sc = wav;
            }
        }
        Ok(out)
    }

    /// The built-in network: raw spectrogram + mix in, de-normalised outputs out.
    fn net_forward(&self, net: &Net, mut mag: Vec<f32>, mut tv: Vec<f32>, nbins: usize, frames: usize, work_len: usize) -> Result<(Vec<f32>, Vec<f32>)> {
        let ch = self.cfg.audio_channels;
        let (mean, std) = normalize(&mut mag);
        let x = Tensor::from_vec(mag, (1, ch * 2, nbins, frames), &self.device)?;

        let (meant, stdt) = normalize(&mut tv);
        let mut xt = Tensor::from_vec(tv, (1, ch, work_len), &self.device)?;
        let mut x = x;
        dump("in_x", &x);
        dump("in_xt", &xt);

        // ---- encoders ----
        let mut saved = Vec::new();
        let mut saved_t = Vec::new();
        let mut lengths_t = Vec::new();
        for (idx, enc) in net.encoder.iter().enumerate() {
            let tenc = &net.tencoder[idx];
            lengths_t.push(xt.dim(2)?);
            xt = tenc.forward(&xt)?;
            saved_t.push(xt.clone());
            x = enc.forward(&x)?;
            if idx == 0 {
                if let Some((emb, w)) = &net.freq_emb {
                    let fr = x.dim(2)?;
                    let e = emb.narrow(0, 0, fr)?.t()?.unsqueeze(0)?.unsqueeze(3)?; // (1, C, F, 1)
                    x = x.broadcast_add(&(e * *w)?)?;
                }
            }
            dump(&format!("enc{idx}"), &x);
            dump(&format!("tenc{idx}"), &xt);
            saved.push(x.clone());
        }

        // ---- transformer ----
        if let Some(tr) = &net.transformer {
            let (b, c, f, t) = x.dims4()?;
            if let Some(bt) = &net.bottom {
                let y = apply_1x1(&x.reshape((b, c, f * t))?, &bt[0])?;
                x = y.reshape((b, (), f, t))?;
                xt = apply_1x1(&xt, &bt[2])?;
            }
            dump("pre_tr", &x);
            dump("pre_tr_t", &xt);
            let (nx, nxt) = tr.forward(&x, &xt)?;
            dump("post_tr", &nx);
            dump("post_tr_t", &nxt);
            x = nx;
            xt = nxt;
            if let Some(bt) = &net.bottom {
                let c2 = x.dim(1)?;
                let y = apply_1x1(&x.reshape((b, c2, f * t))?, &bt[1])?;
                x = y.reshape((b, (), f, t))?;
                xt = apply_1x1(&xt, &bt[3])?;
            }
        }

        // ---- decoders ----
        for (idx, dec) in net.decoder.iter().enumerate() {
            let skip = saved.pop().unwrap();
            x = dec.forward(&x, &skip, 0)?;
            let tdec = &net.tdecoder[idx];
            let length_t = lengths_t.pop().unwrap();
            let skip_t = saved_t.pop().unwrap();
            xt = tdec.forward(&xt, &skip_t, length_t)?;
            dump(&format!("dec{idx}"), &x);
            dump(&format!("tdec{idx}"), &xt);
        }

        let x = x.affine(std, mean)?; // (1, S*C*2, F, T)
        let xv: Vec<f32> = x.flatten_all()?.to_vec1()?;
        let xt = xt.affine(stdt, meant)?;
        let xtv: Vec<f32> = xt.flatten_all()?.to_vec1()?;
        Ok((xv, xtv))
    }
}

/// In place `(x - mean) / (1e-5 + std)` with the unbiased std, like torch.
/// Returns (mean, std).
fn normalize(x: &mut [f32]) -> (f64, f64) {
    let n = x.len() as f64;
    let mean = x.iter().map(|&v| v as f64).sum::<f64>() / n;
    let var = x.iter().map(|&v| (v as f64 - mean).powi(2)).sum::<f64>() / (n - 1.0);
    let std = var.sqrt();
    let inv = 1.0 / (1e-5 + std);
    for v in x.iter_mut() {
        *v = ((*v as f64 - mean) * inv) as f32;
    }
    (mean, std)
}
