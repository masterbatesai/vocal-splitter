//! Port of `demucs.apply.apply_model`: bag of models, random shifts and
//! overlapping segments with triangular cross-fades.

use anyhow::Result;
use rand::Rng;

use crate::htdemucs::HTDemucs;

/// Planar audio: `[channel][sample]`.
pub type Planar = Vec<Vec<f32>>;
/// `[source][channel][sample]`.
pub type Stems = Vec<Planar>;

#[derive(Debug)]
pub struct Cancelled;

impl std::fmt::Display for Cancelled {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(f, "cancelled")
    }
}
impl std::error::Error for Cancelled {}

pub struct Bag {
    pub models: Vec<HTDemucs>,
    /// weights[model][source]
    pub weights: Vec<Vec<f32>>,
}

impl Bag {
    pub fn sources(&self) -> &[String] {
        self.models[0].sources()
    }
    pub fn samplerate(&self) -> usize {
        self.models[0].samplerate()
    }
    pub fn audio_channels(&self) -> usize {
        self.models[0].cfg.audio_channels
    }
    pub fn segment_seconds(&self) -> f64 {
        self.models[0].training_length() as f64 / self.samplerate() as f64
    }
}

#[derive(Clone)]
pub struct ApplyOptions {
    pub shifts: usize,
    pub overlap: f64,
    pub transition_power: f32,
    /// If set, only sources marked true are needed: sub-models of the bag that
    /// contribute nothing to them are skipped.
    pub needed: Option<Vec<bool>>,
    /// Fixed shift offsets (for tests); random otherwise.
    pub fixed_shift: Option<usize>,
}

impl Default for ApplyOptions {
    fn default() -> Self {
        Self { shifts: 1, overlap: 0.25, transition_power: 1.0, needed: None, fixed_shift: None }
    }
}

/// A view on a planar buffer, like `TensorChunk`.
#[derive(Clone, Copy)]
struct Chunk<'a> {
    base: &'a Planar,
    offset: usize,
    length: usize,
}

impl<'a> Chunk<'a> {
    fn new(base: &'a Planar) -> Self {
        Self { base, offset: 0, length: base[0].len() }
    }

    /// Sub-chunk relative to this chunk (TensorChunk(chunk, offset, length)).
    fn sub(&self, offset: usize, length: usize) -> Self {
        let length = length.min(self.length - offset);
        Self { base: self.base, offset: self.offset + offset, length }
    }

    /// Zero padded around the chunk using real context from the base when available.
    fn padded(&self, target: usize) -> Planar {
        let delta = target - self.length;
        let total = self.base[0].len() as i64;
        let start = self.offset as i64 - (delta / 2) as i64;
        let end = start + target as i64;
        let cs = start.max(0);
        let ce = end.min(total);
        let pad_left = (cs - start) as usize;
        self.base
            .iter()
            .map(|c| {
                let mut v = vec![0f32; target];
                if ce > cs {
                    v[pad_left..pad_left + (ce - cs) as usize].copy_from_slice(&c[cs as usize..ce as usize]);
                }
                v
            })
            .collect()
    }
}

struct Progress<'a> {
    cb: &'a mut dyn FnMut(f32) -> bool,
    models: usize,
    model_idx: usize,
    shifts: usize,
    shift_idx: usize,
}

impl Progress<'_> {
    fn report(&mut self, chunk_done: usize, chunks: usize) -> Result<()> {
        let within = chunk_done as f32 / chunks.max(1) as f32;
        let frac = (self.model_idx as f32 + (self.shift_idx as f32 + within) / self.shifts.max(1) as f32)
            / self.models.max(1) as f32;
        if (self.cb)(frac.min(1.0)) {
            Ok(())
        } else {
            Err(Cancelled.into())
        }
    }
}

/// Separate `mix` (already normalized). `progress` gets a fraction in [0, 1] and
/// returns false to cancel.
pub fn apply_bag(bag: &Bag, mix: &Planar, opts: &ApplyOptions, progress: &mut dyn FnMut(f32) -> bool) -> Result<Stems> {
    let n_src = bag.sources().len();
    let ch = mix.len();
    let length = mix[0].len();
    let selected: Vec<usize> = (0..bag.models.len())
        .filter(|&m| match &opts.needed {
            None => true,
            Some(need) => bag.weights[m].iter().zip(need).any(|(w, n)| *n && *w != 0.0),
        })
        .collect();

    let mut estimates = vec![vec![vec![0f32; length]; ch]; n_src];
    let mut totals = vec![0f32; n_src];
    let mut prog = Progress { cb: progress, models: selected.len(), model_idx: 0, shifts: opts.shifts, shift_idx: 0 };
    for (pos, &m) in selected.iter().enumerate() {
        prog.model_idx = pos;
        let res = apply_model(&bag.models[m], Chunk::new(mix), opts, opts.shifts, true, &mut prog)?;
        for (k, w) in bag.weights[m].iter().enumerate() {
            totals[k] += w;
            if *w == 0.0 {
                continue;
            }
            for c in 0..ch {
                for (e, r) in estimates[k][c].iter_mut().zip(&res[k][c]) {
                    *e += r * w;
                }
            }
        }
    }
    for k in 0..n_src {
        if totals[k] > 0.0 {
            for c in 0..ch {
                for e in estimates[k][c].iter_mut() {
                    *e /= totals[k];
                }
            }
        }
    }
    let _ = prog.report(1, 1);
    Ok(estimates)
}

fn apply_model(
    model: &HTDemucs,
    mix: Chunk,
    opts: &ApplyOptions,
    shifts: usize,
    split: bool,
    prog: &mut Progress,
) -> Result<Stems> {
    let length = mix.length;
    let n_src = model.sources().len();
    let ch = mix.base.len();

    if shifts > 0 {
        let max_shift = (0.5 * model.samplerate() as f64) as usize;
        let padded_mix = mix.padded(length + 2 * max_shift);
        let mut out = vec![vec![vec![0f32; length]; ch]; n_src];
        let mut rng = rand::rng();
        for shift_idx in 0..shifts {
            prog.shift_idx = shift_idx;
            let offset = opts.fixed_shift.unwrap_or_else(|| rng.random_range(0..=max_shift));
            let base = Chunk::new(&padded_mix);
            let shifted = base.sub(offset, length + max_shift - offset);
            let res = apply_model(model, shifted, opts, 0, split, prog)?;
            let start = max_shift - offset;
            for s in 0..n_src {
                for c in 0..ch {
                    for (o, r) in out[s][c].iter_mut().zip(&res[s][c][start..start + length]) {
                        *o += r;
                    }
                }
            }
        }
        let inv = 1.0 / shifts as f32;
        for o in out.iter_mut().flatten().flatten() {
            *o *= inv;
        }
        return Ok(out);
    }

    if split {
        let segment_length = model.training_length();
        let stride = ((1.0 - opts.overlap) * segment_length as f64) as usize;
        let offsets: Vec<usize> = (0..length).step_by(stride.max(1)).collect();
        let half = segment_length / 2;
        let wmax = half.max(segment_length - half) as f32;
        let weight: Vec<f32> = (1..=half)
            .chain((1..=segment_length - half).rev())
            .map(|v| (v as f32 / wmax).powf(opts.transition_power))
            .collect();

        let mut out = vec![vec![vec![0f32; length]; ch]; n_src];
        let mut sum_weight = vec![0f32; length];
        prog.report(0, offsets.len())?;
        for (i, &offset) in offsets.iter().enumerate() {
            let chunk = mix.sub(offset, segment_length);
            let chunk_out = apply_model(model, chunk, opts, 0, false, prog)?;
            let cl = chunk.length;
            for s in 0..n_src {
                for c in 0..ch {
                    let dst = &mut out[s][c][offset..offset + cl];
                    for ((d, v), w) in dst.iter_mut().zip(&chunk_out[s][c]).zip(&weight) {
                        *d += w * v;
                    }
                }
            }
            for (d, w) in sum_weight[offset..offset + cl].iter_mut().zip(&weight) {
                *d += w;
            }
            prog.report(i + 1, offsets.len())?;
        }
        for o in out.iter_mut().flatten() {
            for (v, w) in o.iter_mut().zip(&sum_weight) {
                *v /= w;
            }
        }
        return Ok(out);
    }

    let valid_length = model.training_length().max(length);
    let padded = mix.padded(valid_length);
    let out = model.forward(&padded)?;
    // center trim
    let delta = valid_length - length;
    let left = delta / 2;
    Ok(out
        .into_iter()
        .map(|s| s.into_iter().map(|c| c[left..left + length].to_vec()).collect())
        .collect())
}
