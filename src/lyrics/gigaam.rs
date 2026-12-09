//! GigaAM Multilingual v2 (Sber / SaluteDevices, MIT licence): a speech
//! recognition model for 21 languages, rewritten for offline, full-context use
//! from `modeling_gigaam.py` in the `ai-sage/GigaAM-Multilingual-v2`
//! HuggingFace repo. Weights load from that repo's `model.safetensors`.
//!
//! The model: log-mel features -> "Zapformer" encoder (a convolution front
//! end, then three stacks of RoPE-attention layers at 40/80/40 ms per frame)
//! with language conditioning -> RNN-T head with greedy decoding. Only the
//! formatted ("e2e") head is used.

use std::path::Path;

use anyhow::{anyhow, bail, Context, Result};
use candle_core::{DType, Device, Module, Tensor, D};
use candle_nn::{Conv2d, Conv2dConfig, Linear, VarBuilder};
use rayon::prelude::*;
use realfft::RealFftPlanner;

pub const SAMPLE_RATE: usize = 16000;
const N_FFT: usize = 320;
const HOP: usize = 160;
const N_MELS: usize = 64;
/// Max audio per pass; the model was trained on up to 30 s.
pub const MAX_SAMPLES: usize = 30 * SAMPLE_RATE;
/// Symbols the decoder may emit on one frame.
const MAX_SYMBOLS: usize = 3;

/// The model's languages, in its language-slot order (slot 0 is "auto").
pub const LANGUAGES: &[&str] = &[
    "ru", "en", "kk", "ky", "uz", "be", "fr", "es", "ba", "ka", "hy", "ro", "tk", "az", "tg", "de", "it", "nl", "pl", "pt", "tt",
];

fn err(e: impl std::fmt::Display) -> candle_core::Error {
    candle_core::Error::Msg(e.to_string())
}

fn linear(vb: &VarBuilder, name: &str, i: usize, o: usize, bias: bool) -> candle_core::Result<Linear> {
    let w = vb.get((o, i), &format!("{name}.weight"))?;
    let b = if bias { Some(vb.get(o, &format!("{name}.bias"))?) } else { None };
    Ok(Linear::new(w, b))
}

/// silu(a*x - b) - c*x + d: the "SwishL"/"SwishR" activations
fn swish(x: &Tensor, a: f64, b: f64, c: f64, d: f64) -> candle_core::Result<Tensor> {
    x.affine(a, -b)?.silu()? + x.affine(-c, d)?
}

fn swish_r(x: &Tensor) -> candle_core::Result<Tensor> {
    swish(x, 0.683202862739563, 0.31602001190185547, 0.012898006476461887, 0.133248575988922)
}

fn swish_l(x: &Tensor) -> candle_core::Result<Tensor> {
    swish(x, 0.639521598815918, 2.087040662765503, 0.021007252857089043, 0.2303316444158554)
}

fn sigmoid(x: &Tensor) -> candle_core::Result<Tensor> {
    candle_nn::ops::sigmoid(x)
}

fn conv2d(vb: &VarBuilder, name: &str, cin: usize, cout: usize, k: usize, stride: usize, groups: usize) -> candle_core::Result<Conv2d> {
    let w = vb.get((cout, cin / groups, k, k), &format!("{name}.weight"))?;
    let b = vb.get(cout, &format!("{name}.bias"))?;
    Ok(Conv2d::new(w, Some(b), Conv2dConfig { padding: 0, stride, dilation: 1, groups, cudnn_fwd_algo: None }))
}

struct Frontend {
    conv1: Conv2d,
    conv2: Conv2d,
    conv3: Conv2d,
    dw: Conv2d,
    pw1: Conv2d,
    pw2: Conv2d,
    out: Linear,
}

impl Frontend {
    /// features (T, 64) -> (T/4, dim)
    fn forward(&self, feats: &Tensor) -> candle_core::Result<Tensor> {
        let _p = crate::ops::prof("gigaam frontend");
        // (1, 1, T, F); causal: pad time 2 before, freq 1 each side
        let x = feats.unsqueeze(0)?.unsqueeze(0)?;
        let x = x.pad_with_zeros(2, 2, 0)?.pad_with_zeros(3, 1, 1)?;
        let x = swish_r(&self.conv1.forward(&x)?)?;
        // stride 2, padding (1, 0)
        let x = swish_r(&self.conv2.forward(&x.pad_with_zeros(2, 1, 1)?)?)?;
        let x = swish_r(&self.conv3.forward(&x.pad_with_zeros(2, 1, 1)?)?)?;
        // ConvNeXt block
        let y = self.dw.forward(&x.pad_with_zeros(2, 2, 0)?.pad_with_zeros(3, 1, 1)?)?;
        let y = self.pw2.forward(&swish_l(&self.pw1.forward(&y)?)?)?;
        let x = (x + y)?;
        // (1, C, T, F) -> (T, C*F)
        let (_, c, t, f) = x.dims4()?;
        let x = x.squeeze(0)?.transpose(0, 1)?.contiguous()?.reshape((t, c * f))?;
        self.out.forward(&x)
    }
}

struct Attention {
    in_norm: Tensor,
    qk: Linear,
    vg: Linear,
    out: Linear,
    heads: usize,
}

struct ConvModule {
    in_proj: Linear,
    dw_w: Vec<f32>,
    dw_b: Vec<f32>,
    kernel: usize,
    mean_w: Tensor,
    out: Linear,
}

impl ConvModule {
    fn forward(&self, x: &Tensor) -> candle_core::Result<Tensor> {
        let _p = crate::ops::prof("gigaam conv module");
        let (t, d) = x.dims2()?;
        let h = self.in_proj.forward(x)?;
        let xc = h.narrow(1, 0, d)?;
        let gate = h.narrow(1, d, d)?;
        // weighted mean over all frames (full context)
        let mean = (xc.mean_keepdim(0)? * &self.mean_w.unsqueeze(0)?)?;
        // depthwise conv over time, "same" padding
        let xs = xc.contiguous()?.flatten_all()?.to_vec1::<f32>()?;
        let k = self.kernel;
        let ctx = (k - 1) / 2;
        let mut y = vec![0f32; t * d];
        y.par_chunks_mut(d).enumerate().for_each(|(ti, row)| {
            row.copy_from_slice(&self.dw_b);
            for j in 0..k {
                let src = ti as isize + j as isize - ctx as isize;
                if src < 0 || src >= t as isize {
                    continue;
                }
                let s = &xs[src as usize * d..(src as usize + 1) * d];
                for c in 0..d {
                    row[c] += self.dw_w[c * k + j] * s[c];
                }
            }
        });
        let y = Tensor::from_vec(y, (t, d), x.device())?;
        let z = (y.broadcast_add(&mean)? * sigmoid(&gate)?)?;
        self.out.forward(&swish_r(&z)?)
    }
}

struct Layer {
    ff1: (Linear, Linear),
    ff2: (Linear, Linear),
    attn: Attention,
    conv: ConvModule,
    norm: Tensor,
}

fn feed_forward(ff: &(Linear, Linear), x: &Tensor) -> candle_core::Result<Tensor> {
    let _p = crate::ops::prof("gigaam feed forward");
    ff.1.forward(&swish_r(&ff.0.forward(x)?)?)
}

impl Layer {
    fn forward(&self, x: &Tensor, cos: &[f32], sin: &[f32]) -> candle_core::Result<Tensor> {
        let residual = x;
        let xf = (x + feed_forward(&self.ff1, x)?)?;
        let a = self.attention(x, &xf, cos, sin)?;
        let xf = (xf + a)?;
        let xf = (&xf + self.conv.forward(&xf)?)?;
        let xf = (&xf + feed_forward(&self.ff2, &xf)?)?;
        // norm(residual + 0.25 * (x - residual))
        let mixed = (residual + ((xf - residual)? * 0.25)?)?;
        candle_nn::ops::rms_norm(&mixed, &self.norm, 1e-6)
    }

    /// queries/keys from the layer input, values from after the first feed-forward
    fn attention(&self, x_qk: &Tensor, x_vg: &Tensor, cos: &[f32], sin: &[f32]) -> candle_core::Result<Tensor> {
        let _p = crate::ops::prof("gigaam attention");
        let a = &self.attn;
        let (t, _) = x_qk.dims2()?;
        let qk = a.qk.forward(&candle_nn::ops::rms_norm(x_qk, &a.in_norm, 1e-6)?)?;
        let e = qk.dim(1)? / 2;
        let hd = e / a.heads;
        let mut q = qk.narrow(1, 0, e)?.contiguous()?.flatten_all()?.to_vec1::<f32>()?;
        let mut k = qk.narrow(1, e, e)?.contiguous()?.flatten_all()?.to_vec1::<f32>()?;
        let half = hd / 2;
        let scale = (hd as f32).powf(-0.5);
        let rope = |v: &mut Vec<f32>, s: f32| {
            v.par_chunks_mut(e).enumerate().for_each(|(ti, row)| {
                let (c, sn) = (&cos[ti * half..(ti + 1) * half], &sin[ti * half..(ti + 1) * half]);
                for head in row.chunks_mut(hd) {
                    for i in 0..half {
                        let (x0, x1) = (head[2 * i], head[2 * i + 1]);
                        head[2 * i] = (x0 * c[i] - x1 * sn[i]) * s;
                        head[2 * i + 1] = (x0 * sn[i] + x1 * c[i]) * s;
                    }
                }
            });
        };
        rope(&mut q, scale);
        rope(&mut k, 1.0);
        let dev = x_qk.device();
        let q = Tensor::from_vec(q, (t, e), dev)?;
        let k = Tensor::from_vec(k, (t, e), dev)?;
        let vg = a.vg.forward(x_vg)?;
        let ev = vg.dim(1)? / 3;
        let v = (vg.narrow(1, 0, ev)? * sigmoid(&vg.narrow(1, ev, ev)?)?)?;
        let gate_out = vg.narrow(1, 2 * ev, ev)?;
        let o = crate::ops::attention(&q, &k, &v.contiguous()?, a.heads).map_err(err)?;
        a.out.forward(&(o * sigmoid(&gate_out)?)?)
    }
}

struct Stack {
    proj: Tensor, // (dim, input), scaled
    layers: Vec<Layer>,
    residual_scales: Vec<f32>,
    input_scale: f32,
    ds: usize,
}

struct Rnnt {
    embed: Tensor, // (classes, 320)
    w_ih: Tensor,
    w_hh: Tensor,
    b: Tensor, // b_ih + b_hh
    enc: Linear,
    pred: Linear,
    out: Linear,
    blank: u32,
}

impl Rnnt {
    /// One LSTM step: input (1, 320) -> (output, h, c)
    fn lstm(&self, x: &Tensor, h: &Tensor, c: &Tensor) -> candle_core::Result<(Tensor, Tensor)> {
        let gates = (x.matmul(&self.w_ih.t()?)? + h.matmul(&self.w_hh.t()?)?)?.broadcast_add(&self.b)?;
        let n = h.dim(1)?;
        let i = sigmoid(&gates.narrow(1, 0, n)?)?;
        let f = sigmoid(&gates.narrow(1, n, n)?)?;
        let g = gates.narrow(1, 2 * n, n)?.tanh()?;
        let o = sigmoid(&gates.narrow(1, 3 * n, n)?)?;
        let c2 = ((f * c)? + (i * g)?)?;
        let h2 = (o * c2.tanh()?)?;
        Ok((h2, c2))
    }
}

pub struct GigaAm {
    fb: Vec<f32>,     // (161, 64)
    window: Vec<f32>, // (320)
    frontend: Frontend,
    stacks: Vec<Stack>,
    rope_cos: Vec<f32>, // (10000, 32)
    rope_sin: Vec<f32>,
    out_norm: (Tensor, f64),
    lang_emb: Tensor, // (32, 128)
    film: Vec<Option<Linear>>,
    fusion: (Linear, Linear),
    head: Rnnt,
    pieces: Vec<String>,
}

/// One decoded chunk: tokens with the encoder frame each was emitted on.
pub struct Decoded {
    pub tokens: Vec<u32>,
    pub frames: Vec<usize>,
    /// seconds per encoder frame
    pub frame_shift: f64,
    /// mean log-probability of the greedy path (blanks included)
    pub avg_logprob: f32,
}

#[derive(Clone, Debug)]
pub struct Word {
    pub text: String,
    pub start: f64,
    pub end: f64,
}

impl GigaAm {
    pub fn load(dir: &Path) -> Result<Self> {
        let weights = dir.join("model.safetensors");
        // SAFETY: the file is only read; it is not changed while mapped.
        let vb = unsafe { VarBuilder::from_mmaped_safetensors(&[&weights], DType::F32, &Device::Cpu) }
            .with_context(|| format!("reading {}", weights.display()))?;
        Self::from_vb(vb, &dir.join("e2e_tokenizer.model")).with_context(|| format!("loading GigaAM from {}", dir.display()))
    }

    fn from_vb(vb: VarBuilder, tokenizer: &Path) -> Result<Self> {
        let pre = vb.pp("model.preprocessor.featurizer.0");
        let fb = pre.get((161, N_MELS), "mel_scale.fb")?.flatten_all()?.to_vec1::<f32>()?;
        let window = pre.get(N_FFT, "spectrogram.window")?.to_vec1::<f32>()?;
        let e = vb.pp("model.encoder");
        let fe = e.pp("encoder_embed");
        let frontend = Frontend {
            conv1: conv2d(&fe, "conv1", 1, 16, 3, 1, 1)?,
            conv2: conv2d(&fe, "conv2", 16, 64, 3, 2, 1)?,
            conv3: conv2d(&fe, "conv3", 64, 128, 3, 2, 1)?,
            dw: conv2d(&fe, "convnext.depthwise_conv", 128, 128, 3, 1, 128)?,
            pw1: conv2d(&fe, "convnext.pointwise_conv1", 128, 384, 1, 1, 1)?,
            pw2: conv2d(&fe, "convnext.pointwise_conv2", 384, 128, 1, 1, 1)?,
            out: linear(&fe, "out", 128 * 15, 1024, true)?,
        };
        let enc = e.pp("encoder");
        let rope = enc.pp("rope_bank.tables.ed64_S10000_b10000");
        let rope_cos = rope.get((1, 1, 10000, 32), "cos")?.flatten_all()?.to_vec1::<f32>()?;
        let rope_sin = rope.get((1, 1, 10000, 32), "sin")?.flatten_all()?.to_vec1::<f32>()?;
        // (downsampling, dim, layers, heads, ff multiple, conv kernel)
        let shapes = [(1usize, 1024usize, 7usize, 16usize, 4usize, 5usize), (2, 1280, 12, 20, 3, 3), (1, 1024, 6, 16, 4, 5)];
        let mut stacks = Vec::new();
        let mut layer_index = 0;
        let mut widths = Vec::new();
        for (si, &(ds, dim, n, heads, mult, kernel)) in shapes.iter().enumerate() {
            let s = enc.pp(format!("encoders.{si}"));
            let input = 1024 * ds;
            let proj = (s.get((dim, input), "proj.weight")? * ((input as f64).powf(-0.5) / 0.3))?;
            let mut layers = Vec::new();
            for li in 0..n {
                let l = s.pp(format!("layers.{li}"));
                let ff = |name: &str| -> candle_core::Result<(Linear, Linear)> {
                    Ok((linear(&l, &format!("{name}.in_proj"), dim, dim * mult, true)?, linear(&l, &format!("{name}.out_proj"), dim * mult, dim, true)?))
                };
                let c = l.pp("conv_module");
                layers.push(Layer {
                    ff1: ff("feed_forward1")?,
                    ff2: ff("feed_forward2")?,
                    attn: Attention {
                        in_norm: l.get(dim, "self_attn.in_norm.weight")?,
                        qk: linear(&l, "self_attn.qk_in_proj", dim, 2 * heads * 64, true)?,
                        vg: linear(&l, "self_attn.vg_in_proj", dim, 3 * heads * 64, true)?,
                        out: linear(&l, "self_attn.out_proj", heads * 64, dim, true)?,
                        heads,
                    },
                    conv: ConvModule {
                        in_proj: linear(&c, "in_proj", dim, 2 * dim, true)?,
                        dw_w: c.get((dim, 1, kernel), "depthwise_conv.weight")?.flatten_all()?.to_vec1::<f32>()?,
                        dw_b: c.get(dim, "depthwise_conv.bias")?.to_vec1::<f32>()?,
                        kernel,
                        mean_w: c.get(dim, "weighted_mean.weights")?,
                        out: linear(&c, "out_proj", dim, dim, true)?,
                    },
                    norm: l.get(dim, "norm.weight")?,
                });
                widths.push(dim);
                layer_index += 1;
            }
            stacks.push(Stack {
                proj,
                layers,
                residual_scales: s.get(n + 1, "residual_scales")?.to_vec1::<f32>()?,
                input_scale: s.get(1, "input_scale")?.to_vec1::<f32>()?[0],
                ds,
            });
        }
        let film = (0..layer_index)
            .map(|i| {
                let name = format!("language_film.projections.{i}");
                if e.contains_tensor(&format!("{name}.weight")) {
                    linear(&e, &name, 128, 2 * widths[i], true).map(Some)
                } else {
                    Ok(None)
                }
            })
            .collect::<candle_core::Result<Vec<_>>>()?;
        let scale = enc.get((), "out_norm.scale")?.to_scalar::<f32>()? as f64;
        let eps = enc.get((), "out_norm.eps")?.to_scalar::<f32>()? as f64;
        let m = vb.pp("model");
        let h = m.pp("heads.e2e");
        let classes = 4027;
        let head = Rnnt {
            embed: h.get((classes, 320), "decoder.embed.weight")?,
            w_ih: h.get((1280, 320), "decoder.lstm.weight_ih_l0")?,
            w_hh: h.get((1280, 320), "decoder.lstm.weight_hh_l0")?,
            b: (h.get(1280, "decoder.lstm.bias_ih_l0")? + h.get(1280, "decoder.lstm.bias_hh_l0")?)?,
            enc: linear(&h, "joint.enc", 1024, 320, true)?,
            pred: linear(&h, "joint.pred", 320, 320, true)?,
            out: linear(&h, "joint.joint_net.1", 320, classes, true)?,
            blank: classes as u32 - 1,
        };
        let pieces = read_sentencepiece(tokenizer)?;
        if pieces.len() + 1 != classes {
            bail!("tokenizer has {} pieces, the model expects {}", pieces.len(), classes - 1);
        }
        Ok(Self {
            fb,
            window,
            frontend,
            stacks,
            rope_cos,
            rope_sin,
            out_norm: (Tensor::ones(1024, DType::F32, &Device::Cpu)?.affine(scale, 0.0)?, eps * eps),
            lang_emb: m.get((32, 128), "language_embedding.weight")?,
            film,
            fusion: (linear(&m, "language_fusion.kernel.0", 1152, 2048, true)?, linear(&m, "language_fusion.kernel.3", 2048, 1024, true)?),
            head,
            pieces,
        })
    }

    /// Log-mel features (frames, 64), like torchaudio's MelSpectrogram(center=False) + log.
    pub fn features(&self, audio: &[f32]) -> Tensor {
        let n = if audio.len() >= N_FFT { (audio.len() - N_FFT) / HOP + 1 } else { 0 };
        let fft = RealFftPlanner::<f32>::new().plan_fft_forward(N_FFT);
        let bins = N_FFT / 2 + 1;
        let mut out = vec![0f32; n * N_MELS];
        out.par_chunks_mut(N_MELS).enumerate().for_each_init(
            || (fft.make_input_vec(), fft.make_output_vec(), vec![0f32; bins]),
            |(inp, spec, power), (f, row)| {
                for i in 0..N_FFT {
                    inp[i] = audio[f * HOP + i] * self.window[i];
                }
                fft.process(inp, spec).unwrap();
                for (p, c) in power.iter_mut().zip(spec.iter()) {
                    *p = c.re * c.re + c.im * c.im;
                }
                for (m, o) in row.iter_mut().enumerate() {
                    let mut acc = 0f32;
                    for b in 0..bins {
                        acc += self.fb[b * N_MELS + m] * power[b];
                    }
                    *o = acc.clamp(1e-9, 1e9).ln();
                }
            },
        );
        Tensor::from_vec(out, (n, N_MELS), &Device::Cpu).unwrap()
    }

    fn language_embedding(&self, language: Option<&str>) -> Result<Tensor> {
        let slot = match language {
            None => 0,
            Some(code) => 1 + LANGUAGES.iter().position(|&l| l == code).ok_or_else(|| anyhow!("GigaAM doesn't support the language '{code}'"))?,
        };
        Ok(self.lang_emb.get(slot)?.unsqueeze(0)?)
    }

    /// 16 kHz audio (at most 30 s) -> encoder output (frames, 1024).
    /// The number of 40 ms frames must come out even (see `chunk_len`).
    pub fn encode(&self, audio: &[f32], language: Option<&str>) -> Result<Tensor> {
        let feats = self.features(audio);
        self.encode_features(&feats, language)
    }

    pub fn encode_features(&self, feats: &Tensor, language: Option<&str>) -> Result<Tensor> {
        let emb = self.language_embedding(language)?;
        let mut x = self.frontend.forward(feats)?;
        let t = x.dim(0)?;
        if t % 2 != 0 {
            bail!("internal: odd number of encoder frames ({t})");
        }
        let mut li = 0;
        for s in &self.stacks {
            let _p = crate::ops::prof("gigaam stacks");
            let (tt, d) = x.dims2()?;
            let xs = x.reshape((tt / s.ds, d * s.ds))?;
            let n = tt / s.ds;
            let half = 32;
            let cos = &self.rope_cos[..n * half];
            let sin = &self.rope_sin[..n * half];
            let mut h = xs.matmul(&s.proj.t()?)?;
            let mut bypass = (&h * s.residual_scales[0] as f64)?;
            h = (h * s.input_scale as f64)?;
            for (i, layer) in s.layers.iter().enumerate() {
                h = layer.forward(&h, cos, sin)?;
                if let Some(f) = &self.film[li] {
                    let gb = f.forward(&emb)?;
                    let w = h.dim(1)?;
                    let gamma = (gb.narrow(1, 0, w)? + 1.0)?;
                    let beta = gb.narrow(1, w, w)?;
                    h = h.broadcast_mul(&gamma)?.broadcast_add(&beta)?;
                }
                bypass = (bypass + (&h * s.residual_scales[i + 1] as f64)?)?;
                li += 1;
            }
            let y = (xs + bypass.matmul(&s.proj)?)?;
            x = y.reshape((tt, d))?;
        }
        let x = candle_nn::ops::rms_norm(&x, &self.out_norm.0, self.out_norm.1 as f32)?;
        // late fusion with the language embedding
        let lang = emb.broadcast_as((t, 128))?;
        let k = self.fusion.1.forward(&self.fusion.0.forward(&Tensor::cat(&[&x, &lang], 1)?)?.relu()?)?;
        Ok((x + k)?)
    }

    /// Greedy RNN-T decoding of encoder output (frames, 1024).
    pub fn decode(&self, enc: &Tensor, audio_samples: usize) -> Result<Decoded> {
        let _p = crate::ops::prof("gigaam decode");
        let h = &self.head;
        let t = enc.dim(0)?;
        let enc_p = h.enc.forward(enc)?; // (T, 320)
        let dev = enc.device();
        let zeros = Tensor::zeros((1, 320), DType::F32, dev)?;
        // prediction from "no previous symbol": zero input, zero state
        let mut state = h.lstm(&zeros, &zeros, &zeros)?;
        let mut pred = h.pred.forward(&state.0)?;
        let mut tokens = Vec::new();
        let mut frames = Vec::new();
        let mut sum_lp = 0f64;
        let mut steps = 0usize;
        let mut ti = 0usize;
        let mut symbols = 0usize;
        while ti < t {
            let z = enc_p.get(ti)?.unsqueeze(0)?.add(&pred)?.relu()?;
            let logits = h.out.forward(&z)?.squeeze(0)?;
            let lp = candle_nn::ops::log_softmax(&logits, D::Minus1)?.to_vec1::<f32>()?;
            let (best, &best_lp) = lp.iter().enumerate().fold((0, &f32::NEG_INFINITY), |a, b| if b.1 > a.1 { b } else { a });
            sum_lp += best_lp as f64;
            steps += 1;
            if best as u32 == h.blank {
                ti += 1;
                symbols = 0;
                continue;
            }
            tokens.push(best as u32);
            frames.push(ti);
            // advance the prediction network with the new symbol
            let x = h.embed.get(best)?.unsqueeze(0)?;
            state = h.lstm(&x, &state.0, &state.1)?;
            pred = h.pred.forward(&state.0)?;
            symbols += 1;
            if symbols >= MAX_SYMBOLS {
                ti += 1;
                symbols = 0;
            }
        }
        Ok(Decoded {
            tokens,
            frames,
            frame_shift: audio_samples as f64 / SAMPLE_RATE as f64 / t.max(1) as f64,
            avg_logprob: (sum_lp / steps.max(1) as f64) as f32,
        })
    }

    pub fn text(&self, tokens: &[u32]) -> String {
        let s: String = tokens.iter().map(|&t| self.piece(t)).collect();
        s.replace('\u{2581}', " ").trim().to_string()
    }

    fn piece(&self, t: u32) -> &str {
        match t {
            0 => " \u{2047} ", // <unk>, as SentencePiece decodes it
            _ => self.pieces.get(t as usize).map(|p| p.as_str()).unwrap_or(""),
        }
    }

    /// Words with times (seconds from the chunk start), like `frames_to_words`.
    pub fn words(&self, d: &Decoded) -> Vec<Word> {
        let mut words = Vec::new();
        let mut text = String::new();
        let mut first: Option<usize> = None;
        let mut last = 0usize;
        let commit = |text: &mut String, first: &mut Option<usize>, last: usize, words: &mut Vec<Word>| {
            let t = text.trim().to_string();
            if let (Some(f), false) = (*first, t.is_empty()) {
                words.push(Word { text: t, start: f as f64 * d.frame_shift, end: (last + 1) as f64 * d.frame_shift });
            }
            text.clear();
            *first = None;
        };
        for (&tok, &fr) in d.tokens.iter().zip(&d.frames) {
            let mut p = self.piece(tok);
            if let Some(rest) = p.strip_prefix('\u{2581}') {
                commit(&mut text, &mut first, last, &mut words);
                p = rest;
            } else if p == " " {
                commit(&mut text, &mut first, last, &mut words);
                continue;
            }
            text.push_str(p);
            first.get_or_insert(fr);
            last = fr;
        }
        commit(&mut text, &mut first, last, &mut words);
        words
    }
}

/// Audio samples to use for a chunk of about `len` samples so the encoder
/// gets an even number of frames (the model pads odd counts and masks the pad;
/// using one more real frame instead keeps the code simple).
pub fn chunk_len(len: usize) -> usize {
    let frames = |n: usize| {
        let f = if n >= N_FFT { (n - N_FFT) / HOP + 1 } else { 0 };
        let t2 = f.div_ceil(2);
        t2.div_ceil(2)
    };
    let mut n = len.max(N_FFT + 8 * HOP);
    while frames(n) % 2 != 0 {
        n += HOP;
    }
    n
}

/// The piece strings of a SentencePiece .model file (a protobuf ModelProto;
/// field 1 holds the pieces, each with its string in field 1).
fn read_sentencepiece(path: &Path) -> Result<Vec<String>> {
    let data = std::fs::read(path).with_context(|| format!("reading {}", path.display()))?;
    fn varint(b: &[u8], i: &mut usize) -> Result<u64> {
        let mut v = 0u64;
        for shift in (0..64).step_by(7) {
            let byte = *b.get(*i).ok_or_else(|| anyhow!("truncated tokenizer file"))?;
            *i += 1;
            v |= ((byte & 0x7f) as u64) << shift;
            if byte & 0x80 == 0 {
                return Ok(v);
            }
        }
        bail!("bad varint in tokenizer file")
    }
    fn skip(b: &[u8], i: &mut usize, wire: u64) -> Result<()> {
        match wire {
            0 => {
                varint(b, i)?;
            }
            1 => *i += 8,
            2 => {
                let n = varint(b, i)? as usize;
                *i += n;
            }
            5 => *i += 4,
            _ => bail!("unknown field type in tokenizer file"),
        }
        Ok(())
    }
    let mut pieces = Vec::new();
    let mut i = 0;
    while i < data.len() {
        let key = varint(&data, &mut i)?;
        let (field, wire) = (key >> 3, key & 7);
        if field == 1 && wire == 2 {
            let n = varint(&data, &mut i)? as usize;
            let msg = &data[i..i + n];
            i += n;
            let mut j = 0;
            let mut piece = String::new();
            while j < msg.len() {
                let k = varint(msg, &mut j)?;
                if k >> 3 == 1 && k & 7 == 2 {
                    let m = varint(msg, &mut j)? as usize;
                    piece = String::from_utf8_lossy(&msg[j..j + m]).into_owned();
                    j += m;
                } else {
                    skip(msg, &mut j, k & 7)?;
                }
            }
            pieces.push(piece);
        } else {
            skip(&data, &mut i, wire)?;
        }
    }
    Ok(pieces)
}
