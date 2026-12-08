//! Whisper's log-mel spectrogram, computed exactly like `whisper.audio.log_mel_spectrogram`.

use rayon::prelude::*;
use realfft::RealFftPlanner;

pub const SAMPLE_RATE: usize = 16000;
pub const N_FFT: usize = 400;
pub const HOP: usize = 160;
pub const N_SAMPLES: usize = 30 * SAMPLE_RATE;
/// mel frames in one 30 s window
pub const N_FRAMES: usize = N_SAMPLES / HOP;

fn hz_to_mel(f: f64) -> f64 {
    // Slaney scale (librosa default): linear below 1 kHz, logarithmic above.
    let (f_sp, min_log_hz) = (200.0 / 3.0, 1000.0);
    let min_log_mel = min_log_hz / f_sp;
    let logstep = (6.4f64).ln() / 27.0;
    if f >= min_log_hz { min_log_mel + (f / min_log_hz).ln() / logstep } else { f / f_sp }
}

fn mel_to_hz(m: f64) -> f64 {
    let (f_sp, min_log_hz) = (200.0 / 3.0, 1000.0);
    let min_log_mel = min_log_hz / f_sp;
    let logstep = (6.4f64).ln() / 27.0;
    if m >= min_log_mel { min_log_hz * (logstep * (m - min_log_mel)).exp() } else { f_sp * m }
}

/// `librosa.filters.mel(sr=16000, n_fft=400, n_mels)`: (n_mels, 201), row-major.
pub fn mel_filters(n_mels: usize) -> Vec<f32> {
    let n_bins = N_FFT / 2 + 1;
    let fft_freqs: Vec<f64> = (0..n_bins).map(|i| i as f64 * SAMPLE_RATE as f64 / N_FFT as f64).collect();
    let (lo, hi) = (hz_to_mel(0.0), hz_to_mel(SAMPLE_RATE as f64 / 2.0));
    let mel_f: Vec<f64> = (0..n_mels + 2).map(|i| mel_to_hz(lo + (hi - lo) * i as f64 / (n_mels + 1) as f64)).collect();
    let mut w = vec![0f32; n_mels * n_bins];
    for m in 0..n_mels {
        let (f0, f1, f2) = (mel_f[m], mel_f[m + 1], mel_f[m + 2]);
        let enorm = 2.0 / (f2 - f0);
        for (b, &f) in fft_freqs.iter().enumerate() {
            let lower = (f - f0) / (f1 - f0);
            let upper = (f2 - f) / (f2 - f1);
            w[m * n_bins + b] = (lower.min(upper).max(0.0) * enorm) as f32;
        }
    }
    w
}

/// Log-mel spectrogram of 16 kHz mono audio, (n_mels, frames) row-major.
/// Like openai-whisper's `transcribe`, 30 s of silence is appended first, so
/// any 30 s window starting inside the audio is complete.
pub fn log_mel(audio: &[f32], n_mels: usize) -> (Vec<f32>, usize) {
    let mut x = audio.to_vec();
    x.extend(std::iter::repeat(0.0).take(N_SAMPLES));
    let len = x.len();
    // torch.stft(center=True): reflect-pad n_fft/2 on both sides
    let pad = N_FFT / 2;
    let mut p = Vec::with_capacity(len + 2 * pad);
    p.extend((1..=pad).rev().map(|i| x[i]));
    p.extend_from_slice(&x);
    p.extend((0..pad).map(|i| x[len - 2 - i]));
    // torch drops the last frame (stft[..., :-1])
    let n_frames = 1 + (p.len() - N_FFT) / HOP - 1;
    let window: Vec<f32> = (0..N_FFT)
        .map(|i| (0.5 - 0.5 * (2.0 * std::f64::consts::PI * i as f64 / N_FFT as f64).cos()) as f32)
        .collect();
    let filters = mel_filters(n_mels);
    let n_bins = N_FFT / 2 + 1;
    let fft = RealFftPlanner::<f32>::new().plan_fft_forward(N_FFT);

    // frames-major power spectrum -> mel, computed in parallel chunks
    let mut mel_t = vec![0f32; n_frames * n_mels];
    mel_t.par_chunks_mut(n_mels * 64).enumerate().for_each(|(ci, chunk)| {
        let mut input = fft.make_input_vec();
        let mut spec = fft.make_output_vec();
        let mut scratch = fft.make_scratch_vec();
        let mut power = vec![0f32; n_bins];
        for (k, out) in chunk.chunks_mut(n_mels).enumerate() {
            let f = ci * 64 + k;
            let s = &p[f * HOP..f * HOP + N_FFT];
            for i in 0..N_FFT {
                input[i] = s[i] * window[i];
            }
            fft.process_with_scratch(&mut input, &mut spec, &mut scratch).unwrap();
            for (pw, c) in power.iter_mut().zip(&spec) {
                *pw = c.re * c.re + c.im * c.im;
            }
            for (m, o) in out.iter_mut().enumerate() {
                let row = &filters[m * n_bins..(m + 1) * n_bins];
                let mut acc = 0f32;
                for (a, b) in row.iter().zip(&power) {
                    acc += a * b;
                }
                *o = acc.max(1e-10).log10();
            }
        }
    });
    let max = mel_t.par_iter().cloned().reduce(|| f32::NEG_INFINITY, f32::max);
    let floor = max - 8.0;
    let mut mel = vec![0f32; n_mels * n_frames];
    for f in 0..n_frames {
        for m in 0..n_mels {
            mel[m * n_frames + f] = (mel_t[f * n_mels + m].max(floor) + 4.0) / 4.0;
        }
    }
    (mel, n_frames)
}

/// The 30 s window starting at `seek`, (n_mels, N_FRAMES): `len` frames of the
/// spectrogram, zero after that (like `pad_or_trim(mel[:, seek:seek+len])`).
pub fn window(mel: &[f32], n_mels: usize, n_frames: usize, seek: usize, len: usize) -> Vec<f32> {
    let mut out = vec![0f32; n_mels * N_FRAMES];
    let take = len.min(N_FRAMES).min(n_frames.saturating_sub(seek));
    for m in 0..n_mels {
        out[m * N_FRAMES..m * N_FRAMES + take].copy_from_slice(&mel[m * n_frames + seek..m * n_frames + seek + take]);
    }
    out
}
