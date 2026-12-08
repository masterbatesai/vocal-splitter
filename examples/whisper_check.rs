//! Checks the lyrics engine against reference outputs made by tools/whisper_ref.py.
//! usage: whisper_check <ref dir> <model dir>
use candle_core::{DType, Device, Tensor};
use candle_nn::VarBuilder;
use vocal_splitter::lyrics::{mel, model::{Config, Whisper}};

fn read(p: &std::path::Path) -> Vec<f32> {
    std::fs::read(p).unwrap().chunks_exact(4).map(|b| f32::from_le_bytes(b.try_into().unwrap())).collect()
}

fn report(name: &str, a: &[f32], b: &[f32]) {
    assert_eq!(a.len(), b.len(), "{name}: length");
    let max_ref = b.iter().fold(0f32, |m, x| m.max(x.abs()));
    let err = a.iter().zip(b).fold(0f32, |m, (x, y)| m.max((x - y).abs()));
    let sig: f64 = b.iter().map(|x| (*x as f64).powi(2)).sum();
    let noise: f64 = a.iter().zip(b).map(|(x, y)| ((x - y) as f64).powi(2)).sum();
    println!("{name:10} max|ref| {max_ref:8.4}  max err {err:.2e}  SNR {:.1} dB", 10.0 * (sig / noise.max(1e-30)).log10());
}

fn main() -> anyhow::Result<()> {
    let args: Vec<String> = std::env::args().collect();
    let r = std::path::PathBuf::from(&args[1]);
    let mdir = std::path::PathBuf::from(&args[2]);
    for n in [80, 128] {
        report(&format!("filters{n}"), &mel::mel_filters(n), &read(&r.join(format!("filt{n}.f32"))));
    }
    let audio = read(&r.join("audio.f32"));
    let (m, frames) = mel::log_mel(&audio, 128);
    let reference = read(&r.join("mel.f32"));
    println!("mel frames {frames} (ref {})", reference.len() / 128);
    report("log-mel", &m, &reference);

    let config: Config = serde_json::from_str(&std::fs::read_to_string(mdir.join("config.json"))?)?;
    let vb = unsafe { VarBuilder::from_mmaped_safetensors(&[mdir.join("model.safetensors")], DType::F32, &Device::Cpu)? };
    let mut w = Whisper::load(vb, config)?;
    let win = Tensor::from_vec(mel::window(&m, 128, frames, 1234, 3000), (1, 128, 3000), &Device::Cpu)?;
    let enc = w.encode(&win)?;
    report("encoder", &enc.flatten_all()?.to_vec1::<f32>()?, &read(&r.join("enc.f32")));
    w.set_audio(&enc)?;
    let toks: [u32; 8] = [50258, 50262, 50360, 50382, 1200, 300, 50405, 5000];
    // prompt of 3 at once, then one token at a time through the cache
    let mut logits = w.decode(&toks[..3])?.flatten_all()?.to_vec1::<f32>()?;
    for &t in &toks[3..] {
        logits.extend(w.decode_last(&[t])?);
    }
    report("decoder", &logits, &read(&r.join("dec.f32")));
    Ok(())
}
