//! The Whisper encoder/decoder, for weights in the HuggingFace layout.
//!
//! Based on candle-transformers' `whisper::model` (MIT / Apache-2.0), changed to
//! use the exact (erf) GELU like PyTorch, and a self-attention key/value cache
//! so each decoding step only runs the newest token.

use candle_core::{DType, Device, Module, Result, Tensor};
use candle_nn::{Conv1d, Conv1dConfig, Embedding, LayerNorm, Linear, VarBuilder};
use serde::Deserialize;

#[derive(Debug, Clone, Deserialize)]
pub struct Config {
    pub num_mel_bins: usize,
    pub max_source_positions: usize,
    pub d_model: usize,
    pub encoder_attention_heads: usize,
    pub encoder_layers: usize,
    pub vocab_size: usize,
    pub max_target_positions: usize,
    pub decoder_attention_heads: usize,
    pub decoder_layers: usize,
}

fn linear(i: usize, o: usize, bias: bool, vb: VarBuilder) -> Result<Linear> {
    let w = vb.get((o, i), "weight")?;
    let b = if bias { Some(vb.get(o, "bias")?) } else { None };
    Ok(Linear::new(w, b))
}

fn layer_norm(size: usize, vb: VarBuilder) -> Result<LayerNorm> {
    Ok(LayerNorm::new(vb.get(size, "weight")?, vb.get(size, "bias")?, 1e-5))
}

fn conv1d(i: usize, o: usize, stride: usize, vb: VarBuilder) -> Result<Conv1d> {
    let cfg = Conv1dConfig { padding: 1, stride, dilation: 1, groups: 1, cudnn_fwd_algo: None };
    Ok(Conv1d::new(vb.get((o, i, 3), "weight")?, Some(vb.get(o, "bias")?), cfg))
}

struct Attention {
    q: Linear,
    k: Linear,
    v: Linear,
    out: Linear,
    n_head: usize,
    /// keys and values split into heads, (1, heads, T, head_dim), keys pre-scaled.
    /// Self-attention: the tokens so far; cross-attention: the audio.
    cache: Option<(Tensor, Tensor)>,
}

impl Attention {
    fn load(n: usize, n_head: usize, vb: VarBuilder) -> Result<Self> {
        Ok(Self {
            q: linear(n, n, true, vb.pp("q_proj"))?,
            k: linear(n, n, false, vb.pp("k_proj"))?,
            v: linear(n, n, true, vb.pp("v_proj"))?,
            out: linear(n, n, true, vb.pp("out_proj"))?,
            n_head,
            cache: None,
        })
    }

    fn scale(&self, x: &Tensor) -> Result<f64> {
        Ok(((x.dim(2)? / self.n_head) as f64).powf(-0.25))
    }

    /// (1, T, C) -> (1, heads, T, C/heads)
    fn heads(&self, x: &Tensor) -> Result<Tensor> {
        let (b, t, c) = x.dims3()?;
        x.reshape((b, t, self.n_head, c / self.n_head))?.transpose(1, 2)?.contiguous()
    }

    fn keys_values(&self, x: &Tensor) -> Result<(Tensor, Tensor)> {
        let k = (self.heads(&self.k.forward(x)?)? * self.scale(x)?)?;
        Ok((k, self.heads(&self.v.forward(x)?)?))
    }

    fn attend(&self, x: &Tensor, k: &Tensor, v: &Tensor, mask: Option<&Tensor>) -> Result<Tensor> {
        let q = (self.heads(&self.q.forward(x)?)? * self.scale(x)?)?;
        let mut w = q.matmul(&k.t()?)?;
        if let Some(m) = mask {
            w = w.broadcast_add(m)?;
        }
        let w = candle_nn::ops::softmax_last_dim(&w)?;
        let y = w.matmul(v)?.transpose(1, 2)?.flatten_from(2)?;
        self.out.forward(&y)
    }

    /// Encoder self-attention, with the fused cache-blocked attention kernel.
    fn forward_full(&self, x: &Tensor) -> Result<Tensor> {
        let hd = x.dim(2)? / self.n_head;
        let q = (self.q.forward(x)? * (hd as f64).powf(-0.5))?.squeeze(0)?;
        let k = self.k.forward(x)?.squeeze(0)?;
        let v = self.v.forward(x)?.squeeze(0)?;
        let a = crate::ops::attention(&q, &k, &v, self.n_head).map_err(candle_core::Error::wrap)?;
        self.out.forward(&a.unsqueeze(0)?)
    }

    /// Decoder self-attention: appends the new tokens' keys/values to the cache.
    fn forward_cached(&mut self, x: &Tensor, mask: Option<&Tensor>) -> Result<Tensor> {
        let (mut k, mut v) = self.keys_values(x)?;
        if let Some((pk, pv)) = &self.cache {
            k = Tensor::cat(&[pk, &k], 2)?;
            v = Tensor::cat(&[pv, &v], 2)?;
        }
        let y = self.attend(x, &k, &v, mask)?;
        self.cache = Some((k, v));
        Ok(y)
    }

    fn set_audio(&mut self, xa: &Tensor) -> Result<()> {
        self.cache = Some(self.keys_values(xa)?);
        Ok(())
    }

    fn forward_cross(&self, x: &Tensor) -> Result<Tensor> {
        let (k, v) = self.cache.as_ref().expect("audio features not set");
        self.attend(x, k, v, None)
    }
}

struct Block {
    attn: Attention,
    attn_ln: LayerNorm,
    cross: Option<(Attention, LayerNorm)>,
    fc1: Linear,
    fc2: Linear,
    mlp_ln: LayerNorm,
}

impl Block {
    fn load(n: usize, n_head: usize, cross: bool, vb: VarBuilder) -> Result<Self> {
        let cross = if cross {
            Some((Attention::load(n, n_head, vb.pp("encoder_attn"))?, layer_norm(n, vb.pp("encoder_attn_layer_norm"))?))
        } else {
            None
        };
        Ok(Self {
            attn: Attention::load(n, n_head, vb.pp("self_attn"))?,
            attn_ln: layer_norm(n, vb.pp("self_attn_layer_norm"))?,
            cross,
            fc1: linear(n, 4 * n, true, vb.pp("fc1"))?,
            fc2: linear(4 * n, n, true, vb.pp("fc2"))?,
            mlp_ln: layer_norm(n, vb.pp("final_layer_norm"))?,
        })
    }

    fn mlp(&self, x: &Tensor) -> Result<Tensor> {
        let _p = crate::ops::prof("whisper mlp");
        let h = self.fc1.forward(&self.mlp_ln.forward(x)?)?;
        let h = self.fc2.forward(&gelu(&h)?)?;
        x + h
    }

    fn forward_encoder(&self, x: &Tensor) -> Result<Tensor> {
        let a = {
            let _p = crate::ops::prof("whisper attention");
            self.attn.forward_full(&self.attn_ln.forward(x)?)?
        };
        let x = (x + a)?;
        self.mlp(&x)
    }

    fn forward_decoder(&mut self, x: &Tensor, mask: Option<&Tensor>) -> Result<Tensor> {
        let mut x = (x + self.attn.forward_cached(&self.attn_ln.forward(x)?, mask)?)?;
        if let Some((attn, ln)) = &self.cross {
            x = (&x + attn.forward_cross(&ln.forward(&x)?)?)?;
        }
        self.mlp(&x)
    }
}

pub struct Whisper {
    pub config: Config,
    conv1: Conv1d,
    conv2: Conv1d,
    enc_pos: Tensor,
    enc_blocks: Vec<Block>,
    enc_ln: LayerNorm,
    tok_emb: Embedding,
    dec_pos: Tensor,
    dec_blocks: Vec<Block>,
    dec_ln: LayerNorm,
    /// number of tokens in the decoder's self-attention cache
    cached: usize,
}

/// exact GELU, with the fast parallel kernel
fn gelu(x: &Tensor) -> Result<Tensor> {
    crate::ops::gelu(x).map_err(candle_core::Error::wrap)
}

fn sinusoids(length: usize, channels: usize, device: &Device) -> Result<Tensor> {
    let inc = (10000f64).ln() / (channels / 2 - 1) as f64;
    let mut data = vec![0f32; length * channels];
    for t in 0..length {
        for i in 0..channels / 2 {
            let a = t as f64 * (-(i as f64) * inc).exp();
            data[t * channels + i] = a.sin() as f32;
            data[t * channels + channels / 2 + i] = a.cos() as f32;
        }
    }
    Tensor::from_vec(data, (length, channels), device)
}

impl Whisper {
    pub fn load(vb: VarBuilder, config: Config) -> Result<Self> {
        let n = config.d_model;
        let e = vb.pp("model.encoder");
        let d = vb.pp("model.decoder");
        let enc_pos = if e.contains_tensor("embed_positions.weight") {
            e.get((config.max_source_positions, n), "embed_positions.weight")?
        } else {
            sinusoids(config.max_source_positions, n, vb.device())?
        };
        let enc_blocks = (0..config.encoder_layers)
            .map(|i| Block::load(n, config.encoder_attention_heads, false, e.pp(format!("layers.{i}"))))
            .collect::<Result<Vec<_>>>()?;
        let dec_blocks = (0..config.decoder_layers)
            .map(|i| Block::load(n, config.decoder_attention_heads, true, d.pp(format!("layers.{i}"))))
            .collect::<Result<Vec<_>>>()?;
        Ok(Self {
            conv1: conv1d(config.num_mel_bins, n, 1, e.pp("conv1"))?,
            conv2: conv1d(n, n, 2, e.pp("conv2"))?,
            enc_pos,
            enc_blocks,
            enc_ln: layer_norm(n, e.pp("layer_norm"))?,
            tok_emb: Embedding::new(d.get((config.vocab_size, n), "embed_tokens.weight")?, n),
            dec_pos: d.get((config.max_target_positions, n), "embed_positions.weight")?,
            dec_blocks,
            dec_ln: layer_norm(n, d.pp("layer_norm"))?,
            cached: 0,
            config,
        })
    }

    /// mel: (1, n_mels, 3000) -> audio features (1, 1500, d_model)
    pub fn encode(&self, mel: &Tensor) -> Result<Tensor> {
        let pc = crate::ops::prof("whisper conv");
        let x = gelu(&self.conv1.forward(mel)?)?;
        let x = gelu(&self.conv2.forward(&x)?)?.transpose(1, 2)?;
        drop(pc);
        let t = x.dim(1)?;
        let mut x = x.broadcast_add(&self.enc_pos.narrow(0, 0, t)?)?;
        for b in &self.enc_blocks {
            x = b.forward_encoder(&x)?;
        }
        self.enc_ln.forward(&x)
    }

    /// Use these audio features for the following decoding; also clears the token cache.
    pub fn set_audio(&mut self, xa: &Tensor) -> Result<()> {
        for b in self.dec_blocks.iter_mut() {
            b.cross.as_mut().unwrap().0.set_audio(xa)?;
        }
        self.reset_tokens();
        Ok(())
    }

    pub fn reset_tokens(&mut self) {
        for b in self.dec_blocks.iter_mut() {
            b.attn.cache = None;
        }
        self.cached = 0;
    }

    pub fn cached_tokens(&self) -> usize {
        self.cached
    }

    /// Feed `tokens` (following the cached ones); returns the logits of every
    /// new position as (len, vocab).
    pub fn decode(&mut self, tokens: &[u32]) -> Result<Tensor> {
        let dev = self.dec_pos.device().clone();
        let n = tokens.len();
        let ids = Tensor::new(tokens, &dev)?.unsqueeze(0)?;
        let pos = self.dec_pos.narrow(0, self.cached, n)?;
        let mut x = self.tok_emb.forward(&ids)?.broadcast_add(&pos)?;
        let mask = if n > 1 {
            let past = self.cached;
            let m: Vec<f32> = (0..n)
                .flat_map(|i| (0..past + n).map(move |j| if j > past + i { f32::NEG_INFINITY } else { 0.0 }))
                .collect();
            Some(Tensor::from_vec(m, (n, past + n), &dev)?)
        } else {
            None
        };
        for b in self.dec_blocks.iter_mut() {
            x = b.forward_decoder(&x, mask.as_ref())?;
        }
        self.cached += n;
        let x = self.dec_ln.forward(&x)?.squeeze(0)?;
        x.matmul(&self.tok_emb.embeddings().t()?)?.to_dtype(DType::F32)
    }

    /// Logits of the last position only, as a Vec.
    pub fn decode_last(&mut self, tokens: &[u32]) -> Result<Vec<f32>> {
        let n = tokens.len();
        let logits = self.decode(tokens)?;
        logits.get(n - 1)?.to_vec1::<f32>()
    }
}
