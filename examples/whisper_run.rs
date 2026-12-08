//! Transcribe a file: whisper_run <model dir> <audio> [lang|auto] [--plain]
//! --plain: greedy only, no silence skipping or clean-up (to compare with openai-whisper)
use vocal_splitter::lyrics::{self, Settings, Transcriber};

fn main() -> anyhow::Result<()> {
    let a: Vec<String> = std::env::args().collect();
    let plain = a.iter().any(|x| x == "--plain");
    let lang = a.get(3).filter(|l| *l != "auto" && !l.starts_with("--")).map(|s| s.as_str());
    let t0 = std::time::Instant::now();
    let mut t = Transcriber::load("fast", Some(std::path::Path::new(&a[1])), &mut |_, _| true)?;
    eprintln!("loaded in {:.1}s", t0.elapsed().as_secs_f64());
    let audio = vocal_splitter::audio::load(std::path::Path::new(&a[2]), 16000, 1)?;
    let settings = if plain { Settings { temperatures: vec![0.0], skip_silence: false, clean_up: false } } else { Settings::default() };
    let t1 = std::time::Instant::now();
    let l = t.transcribe_with(&audio, 16000, lang, &settings, &mut |_| true, &mut |m| println!("{m}"))?;
    eprintln!("transcribed in {:.1}s", t1.elapsed().as_secs_f64());
    for s in &l.segments {
        println!("SEG {:.2} {:.2} {}", s.start, s.end, s.text);
    }
    println!("---- lrc\n{}", lyrics::to_lrc(&l, "test"));
    Ok(())
}
