//! logo <width> <out.ppm>: render the app logo for previewing
fn main() {
    let a: Vec<String> = std::env::args().collect();
    let w: usize = a.get(1).map(|s| s.parse().unwrap()).unwrap_or(1100);
    // optional 3rd arg: height (one line "VOCAL SPLITTER" when given)
    let h: usize = a.get(3).map(|s| s.parse().unwrap()).unwrap_or((w as f32 * 0.36) as usize);
    let lines: &[&str] = if a.get(3).is_some() { &["VOCAL SPLITTER"] } else { &["VOCAL", "SPLITTER"] };
    let t = std::time::Instant::now();
    let rgba = vocal_splitter::logo::render(lines, w, h);
    eprintln!("rendered {w}x{h} in {:?}", t.elapsed());
    let mut ppm = format!("P6 {w} {h} 255\n").into_bytes();
    for px in rgba.chunks(4) { ppm.extend_from_slice(&px[..3]); }
    std::fs::write(a.get(2).map(|s| s.as_str()).unwrap_or("logo.ppm"), ppm).unwrap();
}
