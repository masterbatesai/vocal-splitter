//! Small neural-network building blocks used by HTDemucs, on top of candle.
//! Every block mirrors a PyTorch module so the weights load by name.

use std::collections::HashMap;

use anyhow::{anyhow, Result};
use candle_core::{DType, Device, Tensor};

use crate::ops::{self, Act, ConvTrW, ConvW};

pub const GN_EPS: f64 = 1e-5;

/// Flat map of parameter name -> tensor, with prefix helpers.
pub struct Weights {
    map: HashMap<String, Tensor>,
}

impl Weights {
    pub fn new(map: HashMap<String, Tensor>, device: &Device) -> Result<Self> {
        let mut out = HashMap::with_capacity(map.len());
        for (k, v) in map {
            out.insert(k, v.to_dtype(DType::F32)?.to_device(device)?);
        }
        Ok(Self { map: out })
    }

    pub fn get(&self, name: &str) -> Result<Tensor> {
        self.map
            .get(name)
            .cloned()
            .ok_or_else(|| anyhow!("missing weight '{name}' in model file"))
    }

    pub fn has(&self, name: &str) -> bool {
        self.map.contains_key(name)
    }

    pub fn opt(&self, name: &str) -> Option<Tensor> {
        self.map.get(name).cloned()
    }
}

// ----------------------------------------------------------------------------
// Elementary ops
// ----------------------------------------------------------------------------

/// GroupNorm over (B, C, ...) like torch.nn.GroupNorm.
pub fn group_norm(x: &Tensor, groups: usize, w: &Tensor, b: &Tensor) -> Result<Tensor> {
    let dims = x.dims().to_vec();
    let (bsz, c) = (dims[0], dims[1]);
    let xg = x.contiguous()?.reshape((bsz, groups, ()))?;
    // Statistics in f64: groups can hold hundreds of thousands of values and a
    // plain f32 sum loses precision (torch uses a more careful reduction).
    let xg64 = xg.to_dtype(DType::F64)?;
    let mean = xg64.mean_keepdim(2)?;
    let var = xg64.broadcast_sub(&mean)?.sqr()?.mean_keepdim(2)?;
    let inv = (var + GN_EPS)?.sqrt()?.recip()?.to_dtype(DType::F32)?;
    let xc = xg.broadcast_sub(&mean.to_dtype(DType::F32)?)?;
    let xn = xc.broadcast_mul(&inv)?.reshape(dims.as_slice())?;
    let mut shape = vec![1usize; dims.len()];
    shape[1] = c;
    Ok(xn
        .broadcast_mul(&w.reshape(shape.as_slice())?)?
        .broadcast_add(&b.reshape(shape.as_slice())?)?)
}




// ----------------------------------------------------------------------------
// Layers (CPU kernels in `ops`)
// ----------------------------------------------------------------------------

fn conv_w(ws: &Weights, p: &str) -> Result<ConvW> {
    ConvW::new(ws.get(&format!("{p}.weight"))?, ws.opt(&format!("{p}.bias")))
}

fn conv_tr_w(ws: &Weights, p: &str) -> Result<ConvTrW> {
    ConvTrW::new(ws.get(&format!("{p}.weight"))?, ws.opt(&format!("{p}.bias")))
}

pub struct Norm {
    groups: usize,
    w: Vec<f32>,
    b: Vec<f32>,
}

impl Norm {
    fn load(ws: &Weights, p: &str, groups: usize) -> Result<Self> {
        Ok(Self {
            groups,
            w: ws.get(&format!("{p}.weight"))?.to_vec1()?,
            b: ws.get(&format!("{p}.bias"))?.to_vec1()?,
        })
    }
}

/// bias -> [norm] -> act, fused.
fn finish(x: &Tensor, bias: Option<&[f32]>, norm: &Option<Norm>, per_f: bool, act: Act) -> Result<Tensor> {
    match norm {
        Some(n) => ops::group_norm_act(x, n.groups, &n.w, &n.b, bias, per_f, act),
        None => ops::bias_act(x, bias, act),
    }
}

// ----------------------------------------------------------------------------
// DConv residual branch
// ----------------------------------------------------------------------------

struct DConvLayer {
    c1: ConvW,
    n1: Norm,
    c2: ConvW,
    n2: Norm,
    scale: Vec<f32>,
    dilation: usize,
}

pub struct DConv {
    layers: Vec<DConvLayer>,
}

impl DConv {
    pub fn load(ws: &Weights, p: &str, depth: i64) -> Result<Self> {
        let dilate = depth > 0;
        let mut layers = Vec::new();
        for d in 0..depth.unsigned_abs() as usize {
            let lp = format!("{p}.layers.{d}");
            layers.push(DConvLayer {
                c1: conv_w(ws, &format!("{lp}.0"))?,
                n1: Norm::load(ws, &format!("{lp}.1"), 1)?,
                c2: conv_w(ws, &format!("{lp}.3"))?,
                n2: Norm::load(ws, &format!("{lp}.4"), 1)?,
                scale: ws.get(&format!("{lp}.6.scale"))?.to_vec1()?,
                dilation: if dilate { 1 << d } else { 1 },
            });
        }
        Ok(Self { layers })
    }

    /// x: (1, C, T) or (1, C, F, T); convolutions run along T, every frequency
    /// row is an independent sequence (as in the PyTorch code).
    pub fn forward(&self, x: &Tensor) -> Result<Tensor> {
        let mut x = x.clone();
        for l in &self.layers {
            let y = ops::conv_time(&x, &l.c1, 1, l.dilation, l.dilation)?;
            let y = ops::group_norm_act(&y, 1, &l.n1.w, &l.n1.b, l.c1.bias(), true, Act::Gelu)?;
            let y = ops::conv_time(&y, &l.c2, 1, 0, 1)?;
            let y = ops::group_norm_act(&y, 1, &l.n2.w, &l.n2.b, l.c2.bias(), true, Act::Glu)?;
            x = ops::scale_add(&x, &y, &l.scale)?;
        }
        Ok(x)
    }
}

// ----------------------------------------------------------------------------
// Encoder / decoder layers
// ----------------------------------------------------------------------------

pub struct LayerOpts {
    pub kernel_size: usize,
    pub stride: usize,
    pub freq: bool,
    pub pad: bool,
    pub norm: bool,
    pub norm_groups: usize,
    pub rewrite: bool,
    pub dconv: bool,
    pub dconv_depth: i64,
    pub context: usize,
    pub empty: bool,
    pub last: bool,
}

pub struct HEncLayer {
    freq: bool,
    stride: usize,
    pad: usize,
    pub empty: bool,
    conv: ConvW,
    norm1: Option<Norm>,
    rewrite: Option<(ConvW, usize)>,
    norm2: Option<Norm>,
    dconv: Option<DConv>,
}

impl HEncLayer {
    pub fn load(ws: &Weights, p: &str, o: &LayerOpts) -> Result<Self> {
        let pad = if o.pad { o.kernel_size / 4 } else { 0 };
        let mut layer = Self {
            freq: o.freq,
            stride: o.stride,
            pad,
            empty: o.empty,
            conv: conv_w(ws, &format!("{p}.conv"))?,
            norm1: None,
            rewrite: None,
            norm2: None,
            dconv: None,
        };
        if o.empty {
            return Ok(layer);
        }
        if o.norm {
            layer.norm1 = Some(Norm::load(ws, &format!("{p}.norm1"), o.norm_groups)?);
        }
        if o.rewrite {
            layer.rewrite = Some((conv_w(ws, &format!("{p}.rewrite"))?, 1 + 2 * o.context));
            if o.norm {
                layer.norm2 = Some(Norm::load(ws, &format!("{p}.norm2"), o.norm_groups)?);
            }
        }
        if o.dconv {
            layer.dconv = Some(DConv::load(ws, &format!("{p}.dconv"), o.dconv_depth)?);
        }
        Ok(layer)
    }

    pub fn forward(&self, x: &Tensor) -> Result<Tensor> {
        let y = if self.freq {
            ops::conv_freq(x, &self.conv, self.stride, self.pad)?
        } else {
            let le = x.dim(2)?;
            let x = if le % self.stride != 0 { x.pad_with_zeros(2, 0, self.stride - le % self.stride)? } else { x.clone() };
            ops::conv_time(&x, &self.conv, self.stride, self.pad, 1)?
        };
        if self.empty {
            return ops::bias_act(&y, self.conv.bias(), Act::None);
        }
        let mut y = finish(&y, self.conv.bias(), &self.norm1, false, Act::Gelu)?;
        if let Some(d) = &self.dconv {
            y = d.forward(&y)?;
        }
        match &self.rewrite {
            Some((rw, k)) => {
                let r = if self.freq { ops::conv2d_same(&y, rw, *k)? } else { ops::conv_time(&y, rw, 1, k / 2, 1)? };
                finish(&r, rw.bias(), &self.norm2, false, Act::Glu)
            }
            None => Ok(y),
        }
    }
}

pub struct HDecLayer {
    freq: bool,
    pad: usize,
    stride: usize,
    last: bool,
    pub empty: bool,
    conv_tr: ConvTrW,
    norm2: Option<Norm>,
    rewrite: Option<(ConvW, usize)>,
    norm1: Option<Norm>,
    dconv: Option<DConv>,
}

impl HDecLayer {
    pub fn load(ws: &Weights, p: &str, o: &LayerOpts) -> Result<Self> {
        let pad = if o.pad { o.kernel_size / 4 } else { 0 };
        let norm2 = if o.norm { Some(Norm::load(ws, &format!("{p}.norm2"), o.norm_groups)?) } else { None };
        let mut layer = Self {
            freq: o.freq,
            pad,
            stride: o.stride,
            last: o.last,
            empty: o.empty,
            conv_tr: conv_tr_w(ws, &format!("{p}.conv_tr"))?,
            norm2,
            rewrite: None,
            norm1: None,
            dconv: None,
        };
        if o.empty {
            return Ok(layer);
        }
        if o.rewrite {
            layer.rewrite = Some((conv_w(ws, &format!("{p}.rewrite"))?, 1 + 2 * o.context));
            if o.norm {
                layer.norm1 = Some(Norm::load(ws, &format!("{p}.norm1"), o.norm_groups)?);
            }
        }
        if o.dconv {
            layer.dconv = Some(DConv::load(ws, &format!("{p}.dconv"), o.dconv_depth)?);
        }
        Ok(layer)
    }

    pub fn forward(&self, x: &Tensor, skip: &Tensor, length: usize) -> Result<Tensor> {
        let x = (x + skip)?;
        let mut y = match &self.rewrite {
            Some((rw, k)) => {
                let r = if self.freq { ops::conv2d_same(&x, rw, *k)? } else { ops::conv_time(&x, rw, 1, k / 2, 1)? };
                finish(&r, rw.bias(), &self.norm1, false, Act::Glu)?
            }
            None => x,
        };
        if let Some(d) = &self.dconv {
            y = d.forward(&y)?;
        }
        let z = if self.freq {
            ops::conv_tr_freq(&y, &self.conv_tr, self.stride)?
        } else {
            ops::conv_tr_time(&y, &self.conv_tr, self.stride)?
        };
        let act = if self.last { Act::None } else { Act::Gelu };
        let z = finish(&z, self.conv_tr.bias(), &self.norm2, false, act)?;
        Ok(if self.freq {
            if self.pad > 0 {
                let f = z.dim(2)?;
                z.narrow(2, self.pad, f - 2 * self.pad)?.contiguous()?
            } else {
                z
            }
        } else {
            z.narrow(2, self.pad, length)?.contiguous()?
        })
    }
}
