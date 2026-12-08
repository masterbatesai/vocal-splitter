//! whisper_bench <model dir>: time per 30 s window (encoder) and per decoded token
use std::time::Instant;
use candle_core::{DType, Device, Tensor};
use candle_nn::VarBuilder;
use vocal_splitter::lyrics::model::{Config, Whisper};

fn main() -> anyhow::Result<()> {
    let dir = std::path::PathBuf::from(std::env::args().nth(1).unwrap());
    let config: Config = serde_json::from_str(&std::fs::read_to_string(dir.join("config.json"))?)?;
    let t = Instant::now();
    let vb = unsafe { VarBuilder::from_mmaped_safetensors(&[dir.join("model.safetensors")], DType::F32, &Device::Cpu)? };
    let mut w = Whisper::load(vb, config.clone())?;
    println!("load {:.1}s", t.elapsed().as_secs_f64());
    let mel = Tensor::randn(0f32, 0.5, (1, config.num_mel_bins, 3000), &Device::Cpu)?;
    for i in 0..2 {
        let t = Instant::now();
        let xa = w.encode(&mel)?;
        println!("encode #{i}: {:.2}s", t.elapsed().as_secs_f64());
        let t = Instant::now();
        w.set_audio(&xa)?;
        w.decode(&[50258, 50259, 50360])?;
        let mut tok = 50365u32;
        for _ in 0..100 {
            let l = w.decode_last(&[tok])?;
            tok = (l.iter().enumerate().max_by(|a, b| a.1.total_cmp(b.1)).unwrap().0 as u32).min(50000);
        }
        println!("100 tokens: {:.2}s", t.elapsed().as_secs_f64());
    }
    vocal_splitter::ops::prof_report();
    Ok(())
}
