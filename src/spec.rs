//! STFT / iSTFT matching `HTDemucs._spec` / `HTDemucs._ispec` (torch.stft with
//! center=True, reflect padding, periodic Hann window, normalized=True).

use std::sync::Arc;

use realfft::num_complex::Complex32;
use realfft::{ComplexToReal, RealFftPlanner, RealToComplex};

pub struct Spectro {
    pub nfft: usize,
    pub hop: usize,
    window: Vec<f32>,
    r2c: Arc<dyn RealToComplex<f32>>,
    c2r: Arc<dyn ComplexToReal<f32>>,
}

/// Reflect padding like `demucs.hdemucs.pad1d(mode='reflect')` (adds zeros first if too short).
pub fn pad_reflect(x: &[f32], left: usize, right: usize) -> Vec<f32> {
    let len = x.len();
    let max_pad = left.max(right);
    if len <= max_pad {
        let extra = max_pad - len + 1;
        let extra_right = right.min(extra);
        let extra_left = extra - extra_right;
        let mut z = vec![0f32; extra_left];
        z.extend_from_slice(x);
        z.extend(std::iter::repeat_n(0f32, extra_right));
        return pad_reflect(&z, left - extra_left, right - extra_right);
    }
    let mut out = Vec::with_capacity(len + left + right);
    for i in (1..=left).rev() {
        out.push(x[i]);
    }
    out.extend_from_slice(x);
    for i in 0..right {
        out.push(x[len - 2 - i]);
    }
    out
}

impl Spectro {
    pub fn new(nfft: usize) -> Self {
        let mut planner = RealFftPlanner::<f32>::new();
        let window = (0..nfft)
            .map(|i| {
                let v = 0.5 - 0.5 * (2.0 * std::f64::consts::PI * i as f64 / nfft as f64).cos();
                v as f32
            })
            .collect();
        Self {
            nfft,
            hop: nfft / 4,
            window,
            r2c: planner.plan_fft_forward(nfft),
            c2r: planner.plan_fft_inverse(nfft),
        }
    }

    /// Number of frames returned by `spec` for a signal of this length.
    pub fn frames(&self, length: usize) -> usize {
        length.div_ceil(self.hop)
    }

    /// Spectrogram of one channel. Returns `[freq][frame]` with nfft/2 bins and
    /// ceil(len/hop) frames.
    pub fn spec(&self, x: &[f32]) -> (Vec<Complex32>, usize, usize) {
        let hl = self.hop;
        let n = self.nfft;
        let le = self.frames(x.len());
        let pad = hl / 2 * 3;
        let xp = pad_reflect(x, pad, pad + le * hl - x.len());
        let xc = pad_reflect(&xp, n / 2, n / 2);
        let nbins = n / 2;
        let norm = 1.0 / (n as f32).sqrt();
        let mut out = vec![Complex32::new(0.0, 0.0); nbins * le];
        let mut frame = self.r2c.make_input_vec();
        let mut spec = self.r2c.make_output_vec();
        let mut scratch = self.r2c.make_scratch_vec();
        for t in 0..le {
            let start = (t + 2) * hl;
            for i in 0..n {
                frame[i] = xc[start + i] * self.window[i];
            }
            self.r2c.process_with_scratch(&mut frame, &mut spec, &mut scratch).expect("fft");
            for f in 0..nbins {
                out[f * le + t] = spec[f] * norm;
            }
        }
        (out, nbins, le)
    }

    /// Inverse of `spec`: `z` is `[freq][frame]` with nfft/2 bins and `frames` frames.
    pub fn ispec(&self, z: &[Complex32], frames: usize, length: usize) -> Vec<f32> {
        let hl = self.hop;
        let n = self.nfft;
        let nbins = n / 2;
        let pad = hl / 2 * 3;
        let total_frames = frames + 4;
        let le_out = hl * length.div_ceil(hl) + 2 * pad;
        let buf_len = n + hl * (total_frames - 1);
        let mut y = vec![0f32; buf_len];
        let mut env = vec![0f32; buf_len];
        let wsq: Vec<f32> = self.window.iter().map(|w| w * w).collect();
        for t in 0..total_frames {
            let off = t * hl;
            for i in 0..n {
                env[off + i] += wsq[i];
            }
        }
        let scale = 1.0 / (n as f32).sqrt(); // irfft 1/n, times sqrt(n) for normalized
        let mut spec = self.c2r.make_input_vec();
        let mut frame = self.c2r.make_output_vec();
        let mut scratch = self.c2r.make_scratch_vec();
        for t in 0..frames {
            for f in 0..nbins {
                spec[f] = z[f * frames + t];
            }
            spec[0].im = 0.0;
            spec[nbins] = Complex32::new(0.0, 0.0);
            self.c2r.process_with_scratch(&mut spec, &mut frame, &mut scratch).expect("ifft");
            let off = (t + 2) * hl;
            for i in 0..n {
                y[off + i] += frame[i] * scale * self.window[i];
            }
        }
        let start = n / 2;
        debug_assert!(start + le_out <= buf_len);
        (0..length)
            .map(|j| {
                let idx = start + pad + j;
                let e = env[idx];
                if e > 1e-11 { y[idx] / e } else { y[idx] }
            })
            .collect()
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn stft_round_trip() {
        let s = Spectro::new(4096);
        // band-limited signal: HTDemucs drops the Nyquist bin by design
        let x: Vec<f32> = (0..50_000).map(|i| ((i as f32) * 0.013).sin() * 0.5 + ((i as f32) * 0.71).cos() * 0.2).collect();
        let (z, _, frames) = s.spec(&x);
        let y = s.ispec(&z, frames, x.len());
        // HTDemucs drops the outermost frames, so only the interior reconstructs exactly
        let err = x[4096..x.len() - 4096].iter().zip(&y[4096..]).map(|(a, b)| (a - b).abs()).fold(0f32, f32::max);
        assert!(err < 1e-4, "max error {err}");
    }

    #[test]
    fn reflect_padding() {
        assert_eq!(pad_reflect(&[1.0, 2.0, 3.0, 4.0], 2, 2), vec![3.0, 2.0, 1.0, 2.0, 3.0, 4.0, 3.0, 2.0]);
    }
}
