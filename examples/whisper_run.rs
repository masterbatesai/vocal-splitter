//! Transcribe a file: whisper_run <model dir> <audio> [lang|auto] [--plain]
//! (a GigaAM model dir is recognised by its e2e_tokenizer.model)
//! --plain: greedy only, no silence skipping or clean-up (to compare with openai-whisper)
use vocal_splitter::lyrics::{self, Settings, Transcriber};

fn main() -> anyhow::Result<()> {
    let a: Vec<String> = std::env::args().collect();
    let plain = a.iter().any(|x| x == "--plain");
    let lang = a.get(3).filter(|l| *l != "auto" && !l.starts_with("--")).map(|s| s.as_str());
    let t0 = std::time::Instant::now();
    let dir = std::path::Path::new(&a[1]);
    let id = if dir.join("e2e_tokenizer.model").exists() { "gigaam" } else { "accurate" };
    let mut t = Transcriber::load(id, Some(dir), &mut |_, _| true)?;
    eprintln!("loaded in {:.1}s", t0.elapsed().as_secs_f64());
    // --plain reads 16 kHz mono as is (like openai-whisper); otherwise like the app
    let (sr, ch) = if plain { (16000, 1) } else { (44100, 2) };
    let audio = vocal_splitter::audio::load(std::path::Path::new(&a[2]), sr, ch)?;
    let no_song = a.iter().any(|x| x == "--no-song");
    let settings = if no_song { Settings { song_mode: false, ..Settings::default() } } else if plain { Settings { temperatures: vec![0.0], skip_silence: false, clean_up: false, song_mode: false } } else { Settings::default() };
    let t1 = std::time::Instant::now();
    let l = t.transcribe_with(&audio, sr, lang, &settings, &mut |_| true, &mut |m| println!("{m}"))?;
    eprintln!("transcribed in {:.1}s", t1.elapsed().as_secs_f64());
    for s in &l.segments {
        println!("SEG {:.2} {:.2} {}", s.start, s.end, s.text);
    }
    println!("---- lrc\n{}", lyrics::to_lrc(&l, "test"));
    Ok(())
}
