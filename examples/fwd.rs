//! fwd <safetensors> <in.f32 planar 2ch> <out.f32>: one raw forward pass
fn main() -> anyhow::Result<()> {
    let a: Vec<String> = std::env::args().collect();
    let m = vocal_splitter::hub::load_safetensors_model(std::path::Path::new(&a[1]), &candle_core::Device::Cpu)?;
    let raw = std::fs::read(&a[2])?;
    let v: Vec<f32> = raw.chunks_exact(4).map(|b| f32::from_le_bytes(b.try_into().unwrap())).collect();
    let len = v.len() / 2;
    let mix = vec![v[..len].to_vec(), v[len..].to_vec()];
    let t = std::time::Instant::now();
    let out = m.forward(&mix)?;
    eprintln!("forward {:?}", t.elapsed());
    vocal_splitter::ops::prof_report();
    let bytes: Vec<u8> = out.iter().flatten().flatten().flat_map(|x| x.to_le_bytes()).collect();
    std::fs::write(&a[3], bytes)?;
    Ok(())
}
