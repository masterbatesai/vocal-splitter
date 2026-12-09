//! gigaam_check <ref dir> <model dir>: compare with reference outputs from tools/gigaam_ref.py
use vocal_splitter::lyrics::gigaam::GigaAm;

fn read(p: &std::path::Path) -> Vec<f32> {
    std::fs::read(p).unwrap().chunks_exact(4).map(|b| f32::from_le_bytes(b.try_into().unwrap())).collect()
}

fn report(name: &str, a: &[f32], b: &[f32]) {
    assert_eq!(a.len(), b.len(), "{name}: length {} vs {}", a.len(), b.len());
    let sig: f64 = b.iter().map(|x| (*x as f64).powi(2)).sum();
    let noise: f64 = a.iter().zip(b).map(|(x, y)| ((x - y) as f64).powi(2)).sum();
    let err = a.iter().zip(b).fold(0f32, |m, (x, y)| m.max((x - y).abs()));
    println!("{name:12} max err {err:.2e}  SNR {:.1} dB", 10.0 * (sig / noise.max(1e-30)).log10());
}

fn main() -> anyhow::Result<()> {
    let a: Vec<String> = std::env::args().collect();
    let r = std::path::PathBuf::from(&a[1]);
    let t0 = std::time::Instant::now();
    let m = GigaAm::load(std::path::Path::new(&a[2]))?;
    println!("loaded in {:.1}s", t0.elapsed().as_secs_f64());
    let audio = read(&r.join("audio.f32"));
    let feats = m.features(&audio);
    // reference is (64, T); ours (T, 64)
    let ft = feats.t()?.contiguous()?.flatten_all()?.to_vec1::<f32>()?;
    report("features", &ft, &read(&r.join("feats.f32")));
    for lang in ["az", "auto"] {
        let t = std::time::Instant::now();
        let enc = m.encode(&audio, if lang == "auto" { None } else { Some(lang) })?;
        let te = t.elapsed().as_secs_f64();
        let e = enc.t()?.contiguous()?.flatten_all()?.to_vec1::<f32>()?;
        report(&format!("encoder {lang}"), &e, &read(&r.join(format!("enc_{lang}.f32"))));
        let t = std::time::Instant::now();
        let d = m.decode(&enc, audio.len())?;
        let td = t.elapsed().as_secs_f64();
        let text = m.text(&d.tokens);
        let reference: serde_json::Value = serde_json::from_str(&std::fs::read_to_string(r.join(format!("dec_{lang}.json")))?)?;
        let same_tokens = reference["tokens"].as_array().unwrap().iter().map(|v| v.as_u64().unwrap() as u32).collect::<Vec<_>>() == d.tokens;
        let same_frames = reference["frames"].as_array().unwrap().iter().map(|v| v.as_u64().unwrap() as usize).collect::<Vec<_>>() == d.frames;
        println!("  encode {te:.2}s decode {td:.2}s  tokens same: {same_tokens}  frames same: {same_frames}  text same: {}  avg logprob {:.3}", text == reference["text"].as_str().unwrap(), d.avg_logprob);
        println!("  {text}");
    }
    vocal_splitter::ops::prof_report();
    Ok(())
}
