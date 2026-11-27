//! Parity check: parity <model_dir> <name> <in.f32> <out.f32> <channels> [shifts] [fixed_shift]
//! Input is raw little-endian f32 planar [channel][sample]; output is [source][channel][sample].
use std::time::Instant;
use vocal_splitter::apply::{apply_bag, ApplyOptions};
use vocal_splitter::hub::load_bag_from_dir;

fn main() -> anyhow::Result<()> {
    let a: Vec<String> = std::env::args().collect();
    let dev = candle_core::Device::Cpu;
    let t0 = Instant::now();
    let bag = load_bag_from_dir(std::path::Path::new(&a[1]), &a[2], &dev)?;
    eprintln!("loaded in {:?}", t0.elapsed());
    let ch: usize = a[5].parse()?;
    let shifts: usize = a.get(6).map(|s| s.parse().unwrap()).unwrap_or(0);
    let fixed: Option<usize> = a.get(7).map(|s| s.parse().unwrap());
    let raw = std::fs::read(&a[3])?;
    let v: Vec<f32> = raw.chunks_exact(4).map(|b| f32::from_le_bytes(b.try_into().unwrap())).collect();
    let len = v.len() / ch;
    let mix: Vec<Vec<f32>> = (0..ch).map(|c| v[c * len..(c + 1) * len].to_vec()).collect();
    // Separator.separate_tensor normalisation
    let refm: Vec<f64> = (0..len).map(|i| mix.iter().map(|c| c[i] as f64).sum::<f64>() / ch as f64).collect();
    let mean = refm.iter().sum::<f64>() / len as f64;
    let std = (refm.iter().map(|x| (x - mean).powi(2)).sum::<f64>() / (len as f64 - 1.0)).sqrt() + 1e-8;
    let norm: Vec<Vec<f32>> = mix.iter().map(|c| c.iter().map(|&x| ((x as f64 - mean) / std) as f32).collect()).collect();
    let opts = ApplyOptions { shifts, fixed_shift: fixed, ..Default::default() };
    let t1 = Instant::now();
    let out = apply_bag(&bag, &norm, &opts, &mut |_f| true)?;
    eprintln!("separated {:.1}s of audio in {:?}", len as f64 / bag.samplerate() as f64, t1.elapsed());
    let mut bytes = Vec::new();
    for s in &out { for c in s { for &x in c { bytes.extend_from_slice(&((x as f64 * std + mean) as f32).to_le_bytes()); } } }
    std::fs::write(&a[4], bytes)?;
    Ok(())
}
