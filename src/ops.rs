//! Parallel CPU kernels for the convolution parts of HTDemucs.
//!
//! Tensors are batch-1 and channel-first: frequency-branch activations are
//! (1, C, F, T) and time-branch activations (1, C, T), treated as F = 1.
//! Convolutions are done as an explicit im2col (laid out so that no permute is
//! needed) followed by one large matrix multiply.

use anyhow::{bail, Result};
use candle_core::{CpuStorage, Device, Storage, Tensor};
use rayon::prelude::*;

const CHUNK: usize = 1 << 14;

// ---- tiny opt-in profiler (VS_PROF=1) ----
use std::sync::Mutex;
static PROF: Mutex<Vec<(&'static str, f64, usize)>> = Mutex::new(Vec::new());

pub struct ProfGuard(&'static str, std::time::Instant);
impl Drop for ProfGuard {
    fn drop(&mut self) {
        let dt = self.1.elapsed().as_secs_f64();
        let mut p = PROF.lock().unwrap();
        if let Some(e) = p.iter_mut().find(|e| e.0 == self.0) {
            e.1 += dt;
            e.2 += 1;
        } else {
            p.push((self.0, dt, 1));
        }
    }
}
pub fn prof(name: &'static str) -> Option<ProfGuard> {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    if *ON.get_or_init(|| std::env::var("VS_PROF").is_ok()) {
        Some(ProfGuard(name, std::time::Instant::now()))
    } else {
        None
    }
}
pub fn prof_report() {
    let mut p = PROF.lock().unwrap().clone();
    p.sort_by(|a, b| b.1.partial_cmp(&a.1).unwrap());
    for (n, t, c) in p {
        eprintln!("{n:24} {:8.1} ms  ({c} calls)", t * 1e3);
    }
}

#[derive(Clone, Copy, PartialEq, Eq)]
pub enum Act {
    None,
    Gelu,
    Glu,
}

/// erf for f32, rational approximation used by Eigen / PyTorch (a few ulp, branch free).
#[inline(always)]
pub fn erf_fast(x: f32) -> f32 {
    let x = x.clamp(-4.0, 4.0);
    let x2 = x * x;
    let mut p = x2 * -2.726_142_3e-10 + 2.770_681_4e-8;
    p = x2 * p + -2.101_024e-6;
    p = x2 * p + -5.692_506_4e-5;
    p = x2 * p + -7.349_906_3e-4;
    p = x2 * p + -2.954_600_2e-3;
    p = x2 * p + -1.609_603_3e-2;
    p *= x;
    let mut q = x2 * -1.456_607_2e-5 + -2.133_740_6e-4;
    q = x2 * q + -1.682_827e-3;
    q = x2 * q + -7.373_329_3e-3;
    q = x2 * q + -1.426_474e-2;
    p / q
}

#[inline(always)]
pub fn gelu_f(x: f32) -> f32 {
    0.5 * x * (1.0 + erf_fast(x * std::f32::consts::FRAC_1_SQRT_2))
}

/// Exact (erf) GELU on any CPU tensor, in parallel.
pub fn gelu(x: &Tensor) -> Result<Tensor> {
    let _p = prof("gelu");
    let out = with_data(x, |xs| {
        let mut out = vec![0f32; xs.len()];
        out.par_chunks_mut(CHUNK).zip(xs.par_chunks(CHUNK)).for_each(|(o, i)| {
            for (o, &v) in o.iter_mut().zip(i) {
                *o = gelu_f(v);
            }
        });
        Ok(out)
    })?;
    tensor(out, x.dims())
}

/// Sum of a slice in f64, accumulating short f32 blocks (vectorizes, still accurate).
fn sum_f64(xs: &[f32], shift: f32) -> f64 {
    xs.par_chunks(CHUNK)
        .map(|c| {
            c.chunks(256)
                .map(|b| b.iter().map(|&v| v - shift).sum::<f32>() as f64)
                .sum::<f64>()
        })
        .sum()
}

fn sumsq_f64(xs: &[f32], shift: f32) -> f64 {
    xs.par_chunks(CHUNK)
        .map(|c| {
            c.chunks(256)
                .map(|b| b.iter().map(|&v| (v - shift) * (v - shift)).sum::<f32>() as f64)
                .sum::<f64>()
        })
        .sum()
}

/// out = act(x * a + b) on a row, with `act` known at compile time.
#[inline(always)]
fn affine_row(o: &mut [f32], x: &[f32], a: f32, b: f32, act: Act) {
    match act {
        Act::Gelu => o.iter_mut().zip(x).for_each(|(o, &v)| *o = gelu_f(v * a + b)),
        _ => o.iter_mut().zip(x).for_each(|(o, &v)| *o = v * a + b),
    }
}

#[inline(always)]
fn glu_row(o: &mut [f32], x: &[f32], g: &[f32], a1: f32, b1: f32, a2: f32, b2: f32) {
    for ((o, &v), &w) in o.iter_mut().zip(x).zip(g) {
        *o = (v * a1 + b1) * sigmoid_f(w * a2 + b2);
    }
}

/// exp for f32 (Cephes polynomial, ~1 ulp), branch free so loops vectorize.
#[inline(always)]
pub fn exp_fast(x: f32) -> f32 {
    let x = if x < -87.3 { -87.3 } else if x > 88.0 { 88.0 } else { x };
    let t = x * std::f32::consts::LOG2_E + 12_582_912.0; // round to nearest integer
    let n = t - 12_582_912.0;
    let r = x - n * 0.693_359_4 - n * -2.121_944_4e-4;
    let mut p = 1.987_569_1e-4f32;
    p = p * r + 1.398_199_9e-3;
    p = p * r + 8.333_452e-3;
    p = p * r + 4.166_579_6e-2;
    p = p * r + 1.666_666_5e-1;
    p = p * r + 5.000_000_1e-1;
    let y = p * r * r + r + 1.0;
    // the integer n sits in the low mantissa bits of t
    let nb = t.to_bits().wrapping_sub(12_582_912f32.to_bits());
    y * f32::from_bits(nb.wrapping_add(127) << 23)
}

#[inline(always)]
fn sigmoid_f(x: f32) -> f32 {
    1.0 / (1.0 + exp_fast(-x))
}

/// In-place softmax of one row.
#[inline]
fn softmax_row(o: &mut [f32]) {
    let mut lanes = [f32::NEG_INFINITY; 8];
    let mut it = o.chunks_exact(8);
    for c in &mut it {
        for l in 0..8 {
            lanes[l] = if c[l] > lanes[l] { c[l] } else { lanes[l] };
        }
    }
    let mut m = lanes.iter().fold(f32::NEG_INFINITY, |a, &b| a.max(b));
    for &v in it.remainder() {
        m = m.max(v);
    }
    // separate passes so that each loop vectorizes
    for v in o.iter_mut() {
        *v = exp_fast(*v - m);
    }
    let mut sum = [0f32; 8];
    let mut it = o.chunks_exact(8);
    for c in &mut it {
        for l in 0..8 {
            sum[l] += c[l];
        }
    }
    let total: f32 = sum.iter().sum::<f32>() + it.remainder().iter().sum::<f32>();
    let inv = 1.0 / total;
    o.iter_mut().for_each(|v| *v *= inv);
}

/// Softmax over the last dimension, in parallel over rows.
pub fn softmax_last(x: &Tensor) -> Result<Tensor> {
    let _p = prof("softmax");
    let n = *x.dims().last().unwrap();
    let out = with_data(x, |xs| {
        let mut out = xs.to_vec();
        out.par_chunks_mut(n).for_each(softmax_row);
        Ok(out)
    })?;
    tensor(out, x.dims())
}

struct SendPtr(*mut f32);
unsafe impl Send for SendPtr {}
unsafe impl Sync for SendPtr {}

/// Fused multi-head attention: q (Nq, E) already scaled, k and v (Nk, E).
/// Works on blocks of queries so the score matrix stays in cache. Returns (Nq, E).
pub fn attention(q: &Tensor, k: &Tensor, v: &Tensor, heads: usize) -> Result<Tensor> {
    let _p = prof("attention core");
    let (nq, e) = q.dims2()?;
    let nk = k.dim(0)?;
    let hd = e / heads;
    let bm = 64;
    let blocks = nq.div_ceil(bm);
    let mut out = vec![0f32; nq * e];
    let optr = SendPtr(out.as_mut_ptr());
    with_data(q, |qs| {
        with_data(k, |ks| {
            with_data(v, |vs| {
                let optr = &optr;
                (0..heads * blocks).into_par_iter().for_each_init(
                    || vec![0f32; bm * nk],
                    |sbuf, task| {
                        let (h, b) = (task / blocks, task % blocks);
                        let i0 = b * bm;
                        let m = bm.min(nq - i0);
                        // SAFETY: pointers stay inside their buffers; every task writes a
                        // distinct (rows, head columns) block of `out`.
                        unsafe {
                            gemm::gemm(
                                m, nk, hd,
                                sbuf.as_mut_ptr(), 1, nk as isize, false,
                                qs.as_ptr().add(i0 * e + h * hd), 1, e as isize,
                                ks.as_ptr().add(h * hd), e as isize, 1,
                                0.0, 1.0, false, false, false, gemm::Parallelism::None,
                            );
                        }
                        for row in sbuf[..m * nk].chunks_mut(nk) {
                            softmax_row(row);
                        }
                        unsafe {
                            gemm::gemm(
                                m, hd, nk,
                                optr.0.add(i0 * e + h * hd), 1, e as isize, false,
                                sbuf.as_ptr(), 1, nk as isize,
                                vs.as_ptr().add(h * hd), 1, e as isize,
                                0.0, 1.0, false, false, false, gemm::Parallelism::None,
                            );
                        }
                    },
                );
                Ok(())
            })
        })
    })?;
    tensor(out, &[nq, e])
}

/// Run `f` on the contiguous f32 data of a CPU tensor.
pub fn with_data<R>(t: &Tensor, f: impl FnOnce(&[f32]) -> Result<R>) -> Result<R> {
    let t = t.contiguous()?;
    let (st, layout) = t.storage_and_layout();
    match &*st {
        Storage::Cpu(CpuStorage::F32(v)) => {
            let (a, b) = layout.contiguous_offsets().expect("contiguous");
            f(&v[a..b])
        }
        _ => bail!("expected a CPU f32 tensor"),
    }
}

pub fn tensor(v: Vec<f32>, shape: &[usize]) -> Result<Tensor> {
    Ok(Tensor::from_vec(v, shape, &Device::Cpu)?)
}

/// (C, F, T) view of a (1, C, F, T) or (1, C, T) tensor.
pub fn cft(t: &Tensor) -> Result<(usize, usize, usize)> {
    let d = t.dims();
    if d[0] != 1 {
        bail!("batch size must be 1");
    }
    Ok(match d.len() {
        3 => (d[1], 1, d[2]),
        4 => (d[1], d[2], d[3]),
        _ => bail!("unexpected rank {}", d.len()),
    })
}

fn out_shape(like: &Tensor, channels: usize) -> Vec<usize> {
    let mut d = like.dims().to_vec();
    d[1] = channels;
    d
}

/// y = act(x + bias[c]); GLU halves the channel count.
pub fn bias_act(x: &Tensor, bias: Option<&[f32]>, act: Act) -> Result<Tensor> {
    let _p = prof("bias_act");
    let (c, f, t) = cft(x)?;
    let inner = f * t;
    let oc = if act == Act::Glu { c / 2 } else { c };
    let b = |cc: usize| bias.map_or(0.0, |b| b[cc]);
    let out = with_data(x, |xs| {
        let mut out = vec![0f32; oc * inner];
        out.par_chunks_mut(inner).enumerate().for_each(|(ch, orow)| {
            let xr = &xs[ch * inner..(ch + 1) * inner];
            if act == Act::Glu {
                let gr = &xs[(ch + oc) * inner..(ch + oc + 1) * inner];
                orow.par_chunks_mut(CHUNK)
                    .zip(xr.par_chunks(CHUNK).zip(gr.par_chunks(CHUNK)))
                    .for_each(|(o, (x, g))| glu_row(o, x, g, 1.0, b(ch), 1.0, b(ch + oc)));
            } else {
                orow.par_chunks_mut(CHUNK)
                    .zip(xr.par_chunks(CHUNK))
                    .for_each(|(o, x)| affine_row(o, x, 1.0, b(ch), act));
            }
        });
        Ok(out)
    })?;
    tensor(out, &out_shape(x, oc))
}

/// GroupNorm (+ optional bias before it and activation after it).
/// `per_f`: statistics are computed separately for every frequency row
/// (this is GroupNorm applied with the frequency axis folded into the batch).
pub fn group_norm_act(
    x: &Tensor,
    groups: usize,
    w: &[f32],
    b: &[f32],
    prebias: Option<&[f32]>,
    per_f: bool,
    act: Act,
) -> Result<Tensor> {
    let _p = prof("group_norm_act");
    let (c, nf, nt) = cft(x)?;
    let inner = nf * nt;
    let cg = c / groups;
    let fk = if per_f { nf } else { 1 };
    let nkeys = groups * fk;
    let pb = |cc: usize| prebias.map_or(0.0, |p| p[cc]);
    let key = |r: usize| (r / nf / cg) * fk + if per_f { r % nf } else { 0 };
    let oc = if act == Act::Glu { c / 2 } else { c };
    let out = with_data(x, |xs| {
        let row = |r: usize| &xs[r * nt..(r + 1) * nt];
        let count = (cg * inner / fk) as f64;
        // mean (of x + prebias)
        let sums: Vec<f64> = (0..c * nf).into_par_iter().map(|r| sum_f64(row(r), -pb(r / nf))).collect();
        let mut mean = vec![0f64; nkeys];
        for (r, s) in sums.iter().enumerate() {
            mean[key(r)] += s;
        }
        mean.iter_mut().for_each(|m| *m /= count);
        // variance, two-pass
        let sq: Vec<f64> = (0..c * nf)
            .into_par_iter()
            .map(|r| sumsq_f64(row(r), (mean[key(r)] - pb(r / nf) as f64) as f32))
            .collect();
        let mut var = vec![0f64; nkeys];
        for (r, s) in sq.iter().enumerate() {
            var[key(r)] += s;
        }
        let inv: Vec<f64> = var.iter().map(|v| 1.0 / (v / count + 1e-5).sqrt()).collect();
        // per row affine: y = x * a + bb
        let coef = |r: usize| -> (f32, f32) {
            let ch = r / nf;
            let k = key(r);
            let a = inv[k] * w[ch] as f64;
            ((a) as f32, ((pb(ch) as f64 - mean[k]) * a + b[ch] as f64) as f32)
        };
        let mut out = vec![0f32; oc * inner];
        out.par_chunks_mut(nt).enumerate().for_each(|(r, orow)| {
            let (a1, b1) = coef(r);
            if act == Act::Glu {
                let r2 = r + oc * nf;
                let (a2, b2) = coef(r2);
                glu_row(orow, row(r), row(r2), a1, b1, a2, b2);
            } else {
                affine_row(orow, row(r), a1, b1, act);
            }
        });
        Ok(out)
    })?;
    tensor(out, &out_shape(x, oc))
}

/// x + y * scale[c]
pub fn scale_add(x: &Tensor, y: &Tensor, scale: &[f32]) -> Result<Tensor> {
    let _p = prof("scale_add");
    let (c, f, t) = cft(x)?;
    let inner = f * t;
    let out = with_data(x, |xs| {
        with_data(y, |ys| {
            let mut out = vec![0f32; c * inner];
            out.par_chunks_mut(inner).enumerate().for_each(|(ch, orow)| {
                let s = scale[ch];
                orow.par_chunks_mut(CHUNK)
                    .zip(xs[ch * inner..(ch + 1) * inner].par_chunks(CHUNK))
                    .zip(ys[ch * inner..(ch + 1) * inner].par_chunks(CHUNK))
                    .for_each(|((o, x), y)| {
                        for ((o, &a), &b) in o.iter_mut().zip(x).zip(y) {
                            *o = a + b * s;
                        }
                    });
            });
            Ok(out)
        })
    })?;
    tensor(out, x.dims())
}

/// Matrix product of a weight (O, K) with columns (K, N) -> (O, N).
fn matmul(w: &Tensor, cols: Vec<f32>, k: usize, n: usize) -> Result<Tensor> {
    matmul_t(w, &tensor(cols, &[k, n])?)
}

fn matmul_t(w: &Tensor, cols: &Tensor) -> Result<Tensor> {
    let _p = prof("  matmul");
    Ok(w.matmul(cols)?)
}

/// x (1, C, F, T) viewed as a (C, F*T) matrix without copying.
fn as_matrix(x: &Tensor) -> Result<Tensor> {
    let (c, f, t) = cft(x)?;
    Ok(x.contiguous()?.reshape((c, f * t))?)
}

/// A convolution weight flattened to (O, C*K...) plus its bias.
pub struct ConvW {
    pub w: Tensor,
    /// For K > 1: weights stacked as (K*O, C), row k*O + o.
    pub wst: Option<Tensor>,
    pub b: Option<Vec<f32>>,
    pub out_ch: usize,
    pub in_ch: usize,
    pub k: usize,
}

impl ConvW {
    pub fn new(w: Tensor, b: Option<Tensor>) -> Result<Self> {
        let d = w.dims().to_vec();
        let (o, i) = (d[0], d[1]);
        let k: usize = d[2..].iter().product();
        let wst = if d.len() == 3 && k > 1 {
            Some(w.permute((2, 0, 1))?.contiguous()?.reshape((k * o, i))?)
        } else {
            None
        };
        let w = w.reshape((o, i * k))?.contiguous()?;
        let b = match b {
            Some(b) => Some(b.to_vec1::<f32>()?),
            None => None,
        };
        Ok(Self { w, wst, b, out_ch: o, in_ch: i, k })
    }
    pub fn bias(&self) -> Option<&[f32]> {
        self.b.as_deref()
    }
}

/// Transposed-conv weight (I, O, K[,1]) as (O*K, I).
pub struct ConvTrW {
    pub wt: Tensor,
    pub b: Option<Vec<f32>>,
    pub out_ch: usize,
    pub k: usize,
}

impl ConvTrW {
    pub fn new(w: Tensor, b: Option<Tensor>) -> Result<Self> {
        let d = w.dims().to_vec();
        let (i, o) = (d[0], d[1]);
        let k: usize = d[2..].iter().product();
        let wt = w.reshape((i, o * k))?.t()?.contiguous()?;
        let b = match b {
            Some(b) => Some(b.to_vec1::<f32>()?),
            None => None,
        };
        Ok(Self { wt, b, out_ch: o, k })
    }
    pub fn bias(&self) -> Option<&[f32]> {
        self.b.as_deref()
    }
}

/// Convolution along F with kernel (K, 1): (1, C, F, T) -> (1, O, F', T), no bias.
pub fn conv_freq(x: &Tensor, cw: &ConvW, stride: usize, pad: usize) -> Result<Tensor> {
    let _p = prof("conv_freq");
    let (c, nf, nt) = cft(x)?;
    let k = cw.k;
    let nf2 = (nf + 2 * pad - k) / stride + 1;
    let cols = with_data(x, |xs| {
        let mut cols = vec![0f32; c * k * nf2 * nt];
        cols.par_chunks_mut(nf2 * nt).enumerate().for_each(|(r, row)| {
            let (ci, kk) = (r / k, r % k);
            for f2 in 0..nf2 {
                let f = (f2 * stride + kk) as isize - pad as isize;
                if f >= 0 && (f as usize) < nf {
                    let src = (ci * nf + f as usize) * nt;
                    row[f2 * nt..(f2 + 1) * nt].copy_from_slice(&xs[src..src + nt]);
                }
            }
        });
        Ok(cols)
    })?;
    let y = matmul(&cw.w, cols, c * k, nf2 * nt)?;
    Ok(y.reshape((1, cw.out_ch, nf2, nt))?)
}

/// Strided conv along T for (1, C, T) or (1, C, F, T), padding `pad` on both sides,
/// dilation `dil`. No bias. Tiled over F to bound memory.
pub fn conv_time(x: &Tensor, cw: &ConvW, stride: usize, pad: usize, dil: usize) -> Result<Tensor> {
    let _p = prof("conv_time");
    let (c, nf, nt) = cft(x)?;
    let k = cw.k;
    let nt2 = (nt + 2 * pad - dil * (k - 1) - 1) / stride + 1;
    let out_shape: Vec<usize> = if x.rank() == 3 { vec![1, cw.out_ch, nt2] } else { vec![1, cw.out_ch, nf, nt2] };
    if k == 1 && stride == 1 && pad == 0 {
        return Ok(matmul_t(&cw.w, &as_matrix(x)?)?.reshape(out_shape)?);
    }
    if stride == 1 && cw.out_ch < c && nt2 == nt {
        if let Some(wst) = &cw.wst {
            return conv_time_stacked(x, cw, wst, pad, dil, &out_shape);
        }
    }
    let rows_per_tile = (16_000_000 / (c * k * nt2).max(1)).clamp(1, nf);
    let mut out = vec![0f32; cw.out_ch * nf * nt2];
    with_data(x, |xs| {
        let mut f0 = 0;
        while f0 < nf {
            let f1 = (f0 + rows_per_tile).min(nf);
            let tf = f1 - f0;
            let mut cols = vec![0f32; c * k * tf * nt2];
            cols.par_chunks_mut(nt2).enumerate().for_each(|(r, row)| {
                // r = ((ci * k) + kk) * tf + fi
                let fi = r % tf;
                let kk = (r / tf) % k;
                let ci = r / tf / k;
                let src = &xs[(ci * nf + f0 + fi) * nt..(ci * nf + f0 + fi + 1) * nt];
                let off = (kk * dil) as isize - pad as isize;
                if stride == 1 {
                    // contiguous shifted copy
                    let lo = (-off).max(0) as usize;
                    let hi = ((nt as isize - off).min(nt2 as isize)).max(0) as usize;
                    if hi > lo {
                        let s0 = (lo as isize + off) as usize;
                        row[lo..hi].copy_from_slice(&src[s0..s0 + (hi - lo)]);
                    }
                } else {
                    for (t2, v) in row.iter_mut().enumerate() {
                        let t = (t2 * stride) as isize + off;
                        if t >= 0 && (t as usize) < nt {
                            *v = src[t as usize];
                        }
                    }
                }
            });
            let y = matmul(&cw.w, cols, c * k, tf * nt2)?;
            with_data(&y, |ys| {
                for o in 0..cw.out_ch {
                    let dst = &mut out[(o * nf + f0) * nt2..(o * nf + f1) * nt2];
                    dst.copy_from_slice(&ys[o * tf * nt2..(o + 1) * tf * nt2]);
                }
                Ok(())
            })?;
            f0 = f1;
        }
        Ok(())
    })?;
    if x.rank() == 3 {
        tensor(out, &[1, cw.out_ch, nt2])
    } else {
        tensor(out, &[1, cw.out_ch, nf, nt2])
    }
}

/// Stride-1 "same" conv along T when there are fewer outputs than inputs:
/// one matmul with all kernel taps stacked, then a shifted sum.
fn conv_time_stacked(x: &Tensor, cw: &ConvW, wst: &Tensor, pad: usize, dil: usize, shape: &[usize]) -> Result<Tensor> {
    let (_, nf, nt) = cft(x)?;
    let o = cw.out_ch;
    let k = cw.k;
    let z = matmul_t(wst, &as_matrix(x)?)?; // (K*O, F*T)
    let out = with_data(&z, |zs| {
        let mut out = vec![0f32; o * nf * nt];
        out.par_chunks_mut(nt).enumerate().for_each(|(r, orow)| {
            // r = o * nf + f
            let (oi, f) = (r / nf, r % nf);
            for kk in 0..k {
                let src = &zs[((kk * o + oi) * nf + f) * nt..((kk * o + oi) * nf + f + 1) * nt];
                let off = (kk * dil) as isize - pad as isize; // out[t] += src[t + off]
                let lo = (-off).max(0) as usize;
                let hi = (nt as isize - off).min(nt as isize).max(0) as usize;
                if hi > lo {
                    let s0 = (lo as isize + off) as usize;
                    for (d, s) in orow[lo..hi].iter_mut().zip(&src[s0..s0 + (hi - lo)]) {
                        *d += s;
                    }
                }
            }
        });
        Ok(out)
    })?;
    tensor(out, shape)
}

/// Square KxK conv, stride 1, padding K/2, on (1, C, F, T). No bias. Tiled over F.
pub fn conv2d_same(x: &Tensor, cw: &ConvW, ksz: usize) -> Result<Tensor> {
    let _p = prof("conv2d_same");
    let (c, nf, nt) = cft(x)?;
    if ksz == 1 {
        return Ok(matmul_t(&cw.w, &as_matrix(x)?)?.reshape((1, cw.out_ch, nf, nt))?);
    }
    let pad = ksz / 2;
    let kk2 = ksz * ksz;
    let rows_per_tile = (8_000_000 / (c * kk2 * nt).max(1)).clamp(1, nf);
    let mut out = vec![0f32; cw.out_ch * nf * nt];
    with_data(x, |xs| {
        let mut f0 = 0;
        while f0 < nf {
            let f1 = (f0 + rows_per_tile).min(nf);
            let tf = f1 - f0;
            let mut cols = vec![0f32; c * kk2 * tf * nt];
            cols.par_chunks_mut(nt).enumerate().for_each(|(r, row)| {
                // r = (((ci * K) + ky) * K + kx) * tf + fi
                let fi = r % tf;
                let kx = (r / tf) % ksz;
                let ky = (r / tf / ksz) % ksz;
                let ci = r / tf / kk2;
                let f = (f0 + fi + ky) as isize - pad as isize;
                if f < 0 || f as usize >= nf {
                    return;
                }
                let src = &xs[(ci * nf + f as usize) * nt..(ci * nf + f as usize + 1) * nt];
                let off = kx as isize - pad as isize;
                let lo = (-off).max(0) as usize;
                let hi = (nt as isize - off).min(nt as isize) as usize;
                let s0 = (lo as isize + off) as usize;
                row[lo..hi].copy_from_slice(&src[s0..s0 + (hi - lo)]);
            });
            let y = matmul(&cw.w, cols, c * kk2, tf * nt)?;
            with_data(&y, |ys| {
                for o in 0..cw.out_ch {
                    out[(o * nf + f0) * nt..(o * nf + f1) * nt].copy_from_slice(&ys[o * tf * nt..(o + 1) * tf * nt]);
                }
                Ok(())
            })?;
            f0 = f1;
        }
        Ok(())
    })?;
    tensor(out, &[1, cw.out_ch, nf, nt])
}

/// Transposed conv along F, kernel (K, 1), stride s, no padding:
/// (1, C, F, T) -> (1, O, (F-1)*s + K, T). No bias.
pub fn conv_tr_freq(x: &Tensor, cw: &ConvTrW, stride: usize) -> Result<Tensor> {
    let _p = prof("conv_tr_freq");
    let (_c, nf, nt) = cft(x)?;
    let k = cw.k;
    let o = cw.out_ch;
    let nf_out = (nf - 1) * stride + k;
    let cols = matmul_t(&cw.wt, &as_matrix(x)?)?; // (O*K, F*T)
    let out = with_data(&cols, |cs| {
        let mut out = vec![0f32; o * nf_out * nt];
        out.par_chunks_mut(nf_out * nt).enumerate().for_each(|(oi, plane)| {
            for kk in 0..k {
                let src = &cs[(oi * k + kk) * nf * nt..(oi * k + kk + 1) * nf * nt];
                for f in 0..nf {
                    let dst = &mut plane[(f * stride + kk) * nt..(f * stride + kk + 1) * nt];
                    for (d, s) in dst.iter_mut().zip(&src[f * nt..(f + 1) * nt]) {
                        *d += s;
                    }
                }
            }
        });
        Ok(out)
    })?;
    tensor(out, &[1, o, nf_out, nt])
}

/// Transposed conv along T, no padding: (1, C, L) -> (1, O, (L-1)*s + K). No bias.
pub fn conv_tr_time(x: &Tensor, cw: &ConvTrW, stride: usize) -> Result<Tensor> {
    let _p = prof("conv_tr_time");
    let (_c, _, nl) = cft(x)?;
    let k = cw.k;
    let o = cw.out_ch;
    let n_out = (nl - 1) * stride + k;
    let cols = matmul_t(&cw.wt, &as_matrix(x)?)?; // (O*K, L)
    let out = with_data(&cols, |cs| {
        let mut out = vec![0f32; o * n_out];
        // split each output channel into pieces for parallelism
        let piece = 1 << 15; // in output samples, multiple of stride
        let pieces = n_out.div_ceil(piece);
        let mut chunks: Vec<(usize, usize, &mut [f32])> = Vec::new();
        for (oi, plane) in out.chunks_mut(n_out).enumerate() {
            let mut rest = plane;
            for p in 0..pieces {
                let len = piece.min(n_out - p * piece);
                let (a, b) = rest.split_at_mut(len);
                chunks.push((oi, p * piece, a));
                rest = b;
            }
        }
        chunks.into_par_iter().for_each(|(oi, start, dst)| {
            let end = start + dst.len();
            for kk in 0..k {
                let src = &cs[(oi * k + kk) * nl..(oi * k + kk + 1) * nl];
                // out[l*s + kk] += src[l]
                let l0 = if start > kk { (start - kk).div_ceil(stride) } else { 0 };
                let mut l = l0;
                while l < nl {
                    let pos = l * stride + kk;
                    if pos >= end {
                        break;
                    }
                    dst[pos - start] += src[l];
                    l += 1;
                }
            }
        });
        Ok(out)
    })?;
    tensor(out, &[1, o, n_out])
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn exp_fast_is_accurate() {
        let mut worst = 0f32;
        for i in 0..200_000 {
            let x = -87.0 + i as f32 * 0.000_87;
            let rel = ((exp_fast(x) - x.exp()) / x.exp()).abs();
            worst = worst.max(rel);
        }
        assert!(worst < 5e-7, "worst relative error {worst}");
    }

    #[test]
    fn gelu_matches_reference_values() {
        // torch.nn.functional.gelu reference values
        for (x, y) in [(-3.0f32, -0.004_049_7), (-1.0, -0.158_655_25), (0.5, 0.345_731_14), (2.0, 1.954_499_7)] {
            assert!((gelu_f(x) - y).abs() < 1e-6, "gelu({x}) = {} expected {y}", gelu_f(x));
        }
    }

    #[test]
    fn softmax_rows_sum_to_one() {
        let x = Tensor::from_vec((0..300).map(|i| (i as f32 * 0.37).sin() * 5.0).collect::<Vec<_>>(), (3, 100), &Device::Cpu).unwrap();
        let y = softmax_last(&x).unwrap().sum(1).unwrap().to_vec1::<f32>().unwrap();
        for s in y {
            assert!((s - 1.0).abs() < 1e-5);
        }
    }
}
