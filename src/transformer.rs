//! Cross-domain transformer of HTDemucs (`demucs.transformer.CrossTransformerEncoder`).

use anyhow::Result;
use candle_core::{Device, Tensor};
use candle_nn::{Linear, Module};

use crate::config::HtConfig;
use crate::nn::{group_norm, Weights};

const LN_EPS: f32 = 1e-5;

enum Norm {
    Layer { w: Tensor, b: Tensor },
    /// GroupNorm applied on (B, T, C) tensors (`MyGroupNorm`).
    Group { groups: usize, w: Tensor, b: Tensor },
    Identity,
}

impl Norm {
    fn layer(ws: &Weights, p: &str) -> Result<Self> {
        Ok(Norm::Layer { w: ws.get(&format!("{p}.weight"))?, b: ws.get(&format!("{p}.bias"))? })
    }
    fn group(ws: &Weights, p: &str, groups: usize) -> Result<Self> {
        Ok(Norm::Group { groups, w: ws.get(&format!("{p}.weight"))?, b: ws.get(&format!("{p}.bias"))? })
    }
    /// LayerNorm unless `groups > 0`, in which case MyGroupNorm(groups).
    fn layer_or_group(ws: &Weights, p: &str, groups: usize) -> Result<Self> {
        if groups > 0 {
            Self::group(ws, p, groups)
        } else {
            Self::layer(ws, p)
        }
    }

    /// x: (B, T, C)
    fn forward(&self, x: &Tensor) -> Result<Tensor> {
        match self {
            Norm::Layer { w, b } => Ok(candle_nn::ops::layer_norm(&x.contiguous()?, w, b, LN_EPS)?),
            Norm::Group { groups, w, b } => {
                let xt = x.transpose(1, 2)?.contiguous()?;
                Ok(group_norm(&xt, *groups, w, b)?.transpose(1, 2)?.contiguous()?)
            }
            Norm::Identity => Ok(x.clone()),
        }
    }
}

/// torch.nn.MultiheadAttention (batch_first, no masks, eval mode).
struct Mha {
    q: Linear,
    k: Linear,
    v: Linear,
    out: Linear,
    heads: usize,
}

impl Mha {
    fn load(ws: &Weights, p: &str, heads: usize) -> Result<Self> {
        let w = ws.get(&format!("{p}.in_proj_weight"))?;
        let b = ws.get(&format!("{p}.in_proj_bias"))?;
        let e = w.dim(1)?;
        let part = |i: usize| -> Result<Linear> {
            Ok(Linear::new(w.narrow(0, i * e, e)?.contiguous()?, Some(b.narrow(0, i * e, e)?.contiguous()?)))
        };
        Ok(Self {
            q: part(0)?,
            k: part(1)?,
            v: part(2)?,
            out: Linear::new(ws.get(&format!("{p}.out_proj.weight"))?, ws.opt(&format!("{p}.out_proj.bias"))),
            heads,
        })
    }

    /// query: (1, Nq, E), key/value: (1, Nk, E)
    fn forward(&self, query: &Tensor, kv: &Tensor) -> Result<Tensor> {
        let _p = crate::ops::prof("attention");
        let e = query.dim(2)?;
        let hd = e / self.heads;
        let pp = crate::ops::prof("  attn proj");
        let q = (self.q.forward(query)? * (1.0 / (hd as f64).sqrt()))?.squeeze(0)?;
        let k = self.k.forward(kv)?.squeeze(0)?;
        let v = self.v.forward(kv)?.squeeze(0)?;
        drop(pp);
        let o = crate::ops::attention(&q, &k, &v, self.heads)?.unsqueeze(0)?;
        Ok(self.out.forward(&o)?)
    }
}

struct FeedForward {
    l1: Linear,
    l2: Linear,
    gelu: bool,
}

impl FeedForward {
    fn load(ws: &Weights, p: &str, gelu: bool) -> Result<Self> {
        let lin = |n: &str| -> Result<Linear> {
            Ok(Linear::new(ws.get(&format!("{p}.{n}.weight"))?, ws.opt(&format!("{p}.{n}.bias"))))
        };
        Ok(Self { l1: lin("linear1")?, l2: lin("linear2")?, gelu })
    }
    fn forward(&self, x: &Tensor) -> Result<Tensor> {
        let _p = crate::ops::prof("feedforward");
        let y = self.l1.forward(x)?;
        let y = if self.gelu { crate::ops::gelu(&y)? } else { y.relu()? };
        Ok(self.l2.forward(&y)?)
    }
}

fn scale_opt(g: &Option<Tensor>, x: Tensor) -> Result<Tensor> {
    match g {
        Some(g) => Ok(x.broadcast_mul(g)?),
        None => Ok(x),
    }
}

struct Layer {
    cross: bool,
    attn: Mha,
    ff: FeedForward,
    norm1: Norm,
    norm2: Norm,
    norm3: Norm,
    norm_out: Option<Norm>,
    gamma1: Option<Tensor>,
    gamma2: Option<Tensor>,
    norm_first: bool,
}

impl Layer {
    fn load(ws: &Weights, p: &str, cross: bool, cfg: &HtConfig) -> Result<Self> {
        let attn_name = if cross { "cross_attn" } else { "self_attn" };
        let g = cfg.t_group_norm;
        let norm_out = if cfg.t_norm_first && cfg.t_norm_out > 0 {
            Some(Norm::group(ws, &format!("{p}.norm_out"), cfg.t_norm_out)?)
        } else {
            None
        };
        let (gamma1, gamma2) = if cfg.t_layer_scale {
            (Some(ws.get(&format!("{p}.gamma_1.scale"))?), Some(ws.get(&format!("{p}.gamma_2.scale"))?))
        } else {
            (None, None)
        };
        let norm3 = if cross { Norm::layer_or_group(ws, &format!("{p}.norm3"), g)? } else { Norm::Identity };
        Ok(Self {
            cross,
            attn: Mha::load(ws, &format!("{p}.{attn_name}"), cfg.t_heads)?,
            ff: FeedForward::load(ws, p, cfg.t_gelu)?,
            norm1: Norm::layer_or_group(ws, &format!("{p}.norm1"), g)?,
            norm2: Norm::layer_or_group(ws, &format!("{p}.norm2"), g)?,
            norm3,
            norm_out,
            gamma1,
            gamma2,
            norm_first: cfg.t_norm_first,
        })
    }

    fn forward(&self, x: &Tensor, other: Option<&Tensor>) -> Result<Tensor> {
        let mut x = if !self.cross {
            if self.norm_first {
                let n = self.norm1.forward(x)?;
                let x = (x + scale_opt(&self.gamma1, self.attn.forward(&n, &n)?)?)?;
                let n = self.norm2.forward(&x)?;
                (&x + scale_opt(&self.gamma2, self.ff.forward(&n)?)?)?
            } else {
                let x = self.norm1.forward(&(x + scale_opt(&self.gamma1, self.attn.forward(x, x)?)?)?)?;
                self.norm2.forward(&(&x + scale_opt(&self.gamma2, self.ff.forward(&x)?)?)?)?
            }
        } else {
            let k = other.expect("cross layer needs keys");
            if self.norm_first {
                let q = self.norm1.forward(x)?;
                let kn = self.norm2.forward(k)?;
                let x = (x + scale_opt(&self.gamma1, self.attn.forward(&q, &kn)?)?)?;
                let n = self.norm3.forward(&x)?;
                (&x + scale_opt(&self.gamma2, self.ff.forward(&n)?)?)?
            } else {
                let x = self.norm1.forward(&(x + scale_opt(&self.gamma1, self.attn.forward(x, k)?)?)?)?;
                self.norm2.forward(&(&x + scale_opt(&self.gamma2, self.ff.forward(&x)?)?)?)?
            }
        };
        if self.norm_first {
            if let Some(n) = &self.norm_out {
                x = n.forward(&x)?;
            }
        }
        Ok(x)
    }
}

pub struct CrossTransformer {
    norm_in: Norm,
    norm_in_t: Norm,
    layers: Vec<Layer>,
    layers_t: Vec<Layer>,
    classic_parity: usize,
    emb: String,
    max_period: f64,
    weight_pos_embed: f64,
    cape_mean_normalize: bool,
    scaled_emb: Option<Tensor>,
}

impl CrossTransformer {
    pub fn load(ws: &Weights, p: &str, cfg: &HtConfig) -> Result<Self> {
        let (norm_in, norm_in_t) = if cfg.t_norm_in {
            (Norm::layer(ws, &format!("{p}.norm_in"))?, Norm::layer(ws, &format!("{p}.norm_in_t"))?)
        } else if cfg.t_norm_in_group > 0 {
            (
                Norm::group(ws, &format!("{p}.norm_in"), cfg.t_norm_in_group)?,
                Norm::group(ws, &format!("{p}.norm_in_t"), cfg.t_norm_in_group)?,
            )
        } else {
            (Norm::Identity, Norm::Identity)
        };
        let classic_parity = if cfg.t_cross_first { 1 } else { 0 };
        let mut layers = Vec::new();
        let mut layers_t = Vec::new();
        for idx in 0..cfg.t_layers {
            let cross = idx % 2 != classic_parity;
            layers.push(Layer::load(ws, &format!("{p}.layers.{idx}"), cross, cfg)?);
            layers_t.push(Layer::load(ws, &format!("{p}.layers_t.{idx}"), cross, cfg)?);
        }
        let scaled_emb = if cfg.t_emb == "scaled" {
            Some(ws.get(&format!("{p}.position_embeddings.embedding.weight"))?)
        } else {
            None
        };
        Ok(Self {
            norm_in,
            norm_in_t,
            layers,
            layers_t,
            classic_parity,
            emb: cfg.t_emb.clone(),
            max_period: cfg.t_max_period,
            weight_pos_embed: cfg.t_weight_pos_embed,
            cape_mean_normalize: cfg.t_cape_mean_normalize,
            scaled_emb,
        })
    }

    /// x: (B, C, Fr, T1), xt: (B, C, T2)
    pub fn forward(&self, x: &Tensor, xt: &Tensor) -> Result<(Tensor, Tensor)> {
        let (b, c, fr, t1) = x.dims4()?;
        let dev = x.device();
        let pos2d = sin_embedding_2d(c, fr, t1, self.max_period, dev)?; // (1, T1*Fr, C)
        let mut x = x.permute((0, 3, 2, 1))?.contiguous()?.reshape((b, t1 * fr, c))?;
        x = self.norm_in.forward(&x)?;
        x = x.broadcast_add(&(pos2d * self.weight_pos_embed)?)?;

        let (_, _, t2) = xt.dims3()?;
        let mut xt = xt.transpose(1, 2)?.contiguous()?; // (B, T2, C)
        let pos = self.pos_embedding(t2, c, dev)?; // (1, T2, C)
        xt = self.norm_in_t.forward(&xt)?;
        xt = xt.broadcast_add(&(pos * self.weight_pos_embed)?)?;

        for idx in 0..self.layers.len() {
            if idx % 2 == self.classic_parity {
                x = self.layers[idx].forward(&x, None)?;
                xt = self.layers_t[idx].forward(&xt, None)?;
            } else {
                let old_x = x.clone();
                x = self.layers[idx].forward(&x, Some(&xt))?;
                xt = self.layers_t[idx].forward(&xt, Some(&old_x))?;
            }
        }
        let x = x.reshape((b, t1, fr, c))?.permute((0, 3, 2, 1))?.contiguous()?;
        let xt = xt.transpose(1, 2)?.contiguous()?;
        Ok((x, xt))
    }

    fn pos_embedding(&self, t: usize, c: usize, dev: &Device) -> Result<Tensor> {
        match self.emb.as_str() {
            "scaled" => {
                let w = self.scaled_emb.as_ref().expect("scaled embedding weights");
                Ok((w.narrow(0, 0, t)? * 3.0)?.unsqueeze(0)?)
            }
            "cape" => {
                let mean = if self.cape_mean_normalize { (t as f64 - 1.0) / 2.0 } else { 0.0 };
                sin_embedding(t, c, -mean, self.max_period, dev)
            }
            _ => sin_embedding(t, c, 0.0, self.max_period, dev),
        }
    }
}

/// `create_sin_embedding`, returned as (1, T, C).
fn sin_embedding(length: usize, dim: usize, shift: f64, max_period: f64, dev: &Device) -> Result<Tensor> {
    let half = dim / 2;
    let mut v = vec![0f32; length * dim];
    for p in 0..length {
        let pos = p as f64 + shift;
        for a in 0..half {
            // torch computes `adim / (half_dim - 1)` and the power in float32
            let expo = (a as f32 / (half as f32 - 1.0)) as f64;
            let phase = (pos as f32 / (max_period as f32).powf(expo as f32)) as f64;
            v[p * dim + a] = (phase as f32).cos();
            v[p * dim + half + a] = (phase as f32).sin();
        }
    }
    Ok(Tensor::from_vec(v, (1, length, dim), dev)?)
}

/// `create_2d_sin_embedding` rearranged to (1, T1*Fr, C) token order.
fn sin_embedding_2d(d_model: usize, height: usize, width: usize, max_period: f64, dev: &Device) -> Result<Tensor> {
    let d = d_model / 2;
    let nterm = d.div_ceil(2);
    let div_term: Vec<f32> = (0..nterm)
        .map(|i| ((2 * i) as f32 * -((max_period as f32).ln() / d as f32)).exp())
        .collect();
    // pe[c, h, w]
    let mut out = vec![0f32; width * height * d_model];
    for w in 0..width {
        for h in 0..height {
            let tok = w * height + h;
            let base = tok * d_model;
            for (i, dt) in div_term.iter().enumerate() {
                let ew = w as f32 * dt;
                let eh = h as f32 * dt;
                if 2 * i < d {
                    out[base + 2 * i] = ew.sin();
                }
                if 2 * i + 1 < d {
                    out[base + 2 * i + 1] = ew.cos();
                }
                if d + 2 * i < d_model {
                    out[base + d + 2 * i] = eh.sin();
                }
                if d + 2 * i + 1 < d_model {
                    out[base + d + 2 * i + 1] = eh.cos();
                }
            }
        }
    }
    Ok(Tensor::from_vec(out, (1, width * height, d_model), dev)?)
}
