//! Command-line interface: `vocal-splitter-cli song.mp3 [more...] [options]`

use std::io::Write;
use std::path::PathBuf;
use std::time::Instant;

use anyhow::{Context, Result};
use clap::Parser;
use vocal_splitter::audio::Format;
use vocal_splitter::hub::MODELS;
use vocal_splitter::lyrics::{self, Transcriber};
use vocal_splitter::separate::{collect_audio_files, fmt_time, output_dir, song_base_name, JobOptions, Mode, Separator};

#[derive(Parser)]
#[command(name = "vocal-splitter-cli", version, about = "Separate vocals from songs with the Demucs AI model")]
struct Args {
    /// Songs or folders of songs
    #[arg(required_unless_present = "delete_models")]
    files: Vec<PathBuf>,
    /// htdemucs_ft (best, default), htdemucs (fast) or htdemucs_6s (6 stems)
    #[arg(short, long, default_value = "htdemucs_ft")]
    model: String,
    /// Output folder (default: a "Vocal Splitter" folder next to each song)
    #[arg(short, long)]
    output: Option<PathBuf>,
    /// Save every stem instead of vocals + instrumental
    #[arg(long)]
    stems: bool,
    /// Save MP3 (320 kbps) instead of 24-bit WAV
    #[arg(long)]
    mp3: bool,
    /// Instrumental = song minus vocals (about 4x faster with htdemucs_ft)
    #[arg(long)]
    minus: bool,
    /// Extra random-shift passes for a slightly cleaner result (slower)
    #[arg(long, default_value_t = 1)]
    shifts: usize,
    /// Use model files from this folder instead of downloading
    #[arg(long)]
    model_dir: Option<PathBuf>,
    /// Number of CPU threads (default: all)
    #[arg(long)]
    threads: Option<usize>,
    /// Also write out the lyrics (.txt + .lrc) with this lyrics model: accurate, fast or gigaam.
    /// It only affects the text, not the vocal separation.
    #[arg(long, value_name = "MODEL")]
    lyrics: Option<String>,
    /// Language of the lyrics, e.g. en, az, ru, tr (default: detect)
    #[arg(long)]
    language: Option<String>,
    /// Delete the downloaded AI models (for example before removing the app), then exit
    #[arg(long)]
    delete_models: bool,
}

fn main() {
    if let Err(e) = run() {
        eprintln!("error: {e:#}");
        std::process::exit(1);
    }
}

fn run() -> Result<()> {
    let args = Args::parse();
    if args.delete_models {
        let dir = vocal_splitter::hub::cache_root();
        if !dir.exists() {
            println!("No downloaded models in {}", dir.display());
            return Ok(());
        }
        std::fs::remove_dir_all(&dir).with_context(|| format!("deleting {}", dir.display()))?;
        println!("Deleted the downloaded AI models in {}", dir.display());
        return Ok(());
    }
    if let Some(n) = args.threads {
        rayon::ThreadPoolBuilder::new().num_threads(n).build_global().ok();
    }
    let files = collect_audio_files(&args.files);
    if files.is_empty() {
        anyhow::bail!("no audio files found");
    }
    if args.model_dir.is_none() && !MODELS.iter().any(|m| m.0 == args.model) {
        eprintln!("note: '{}' is not one of the tested models ({})", args.model,
                  MODELS.iter().map(|m| m.0).collect::<Vec<_>>().join(", "));
    }
    println!("Vocal Splitter {} | model {} | {} CPU threads", env!("CARGO_PKG_VERSION"), args.model,
             rayon::current_num_threads());

    let mut last = Instant::now();
    let sep = Separator::load(&args.model, args.model_dir.as_deref(), &mut |done, total| {
        if last.elapsed().as_millis() > 250 {
            print!("\rDownloading model: {:.0} / {:.0} MB", done as f64 / 1e6, total as f64 / 1e6);
            let _ = std::io::stdout().flush();
            last = Instant::now();
        }
        true
    })?;
    println!();

    let opts = JobOptions {
        mode: if args.stems { Mode::Stems } else { Mode::Vocals },
        format: if args.mp3 { Format::Mp3 } else { Format::Wav },
        shifts: args.shifts,
        minus: args.minus,
        out_root: args.output.clone(),
    };
    let mut transcriber = match &args.lyrics {
        Some(id) => {
            if !lyrics::LYRICS_MODELS.iter().any(|m| m.0 == id) {
                anyhow::bail!("--lyrics must be 'accurate', 'fast' or 'gigaam'");
            }
            let mut last = Instant::now();
            let t = Transcriber::load(id, None, &mut |done, total| {
                if last.elapsed().as_millis() > 250 {
                    print!("\rDownloading lyrics model: {:.0} / {:.0} MB", done as f64 / 1e6, total as f64 / 1e6);
                    let _ = std::io::stdout().flush();
                    last = Instant::now();
                }
                true
            })?;
            println!();
            Some(t)
        }
        None => None,
    };
    let mut failures = 0;
    for (i, song) in files.iter().enumerate() {
        println!("\n[{}/{}] {}", i + 1, files.len(), song.display());
        let start = Instant::now();
        let mut bar = |f: f32| {
            let w = 40;
            let n = (f * w as f32) as usize;
            let eta = if f > 0.02 { start.elapsed().as_secs_f64() * (1.0 - f as f64) / f as f64 } else { 0.0 };
            print!("\r  [{}{}] {:5.1}%  ETA {}", "#".repeat(n), ".".repeat(w - n), f * 100.0, fmt_time(eta));
            let _ = std::io::stdout().flush();
            true
        };
        let result = sep.separate_stems(song, &opts, &mut bar, &mut |m| println!("\n  {m}")).and_then(|outputs| {
            let written = sep.save_outputs(song, &outputs, &opts)?;
            println!("\n  separated in {}", fmt_time(start.elapsed().as_secs_f64()));
            for w in &written {
                println!("  saved: {}", w.display());
            }
            if let Some(t) = transcriber.as_mut() {
                let vocals = outputs.iter().find(|o| o.0 == "Vocals").map(|o| &o.1);
                let vocals = vocals.ok_or_else(|| anyhow::anyhow!("no vocals to transcribe"))?;
                println!("  transcribing the lyrics...");
                let l = t.transcribe(vocals, sep.bag.samplerate(), args.language.as_deref(), &mut |_| true, &mut |m| println!("    {m}"))?;
                let (txt, lrc) = lyrics::save(&l, &output_dir(song, opts.out_root.as_deref()), &song_base_name(song))?;
                println!("  saved: {}\n  saved: {}", txt.display(), lrc.display());
            }
            Ok(())
        });
        match result {
            Ok(()) => {}
            Err(e) => {
                failures += 1;
                println!("\n  FAILED: {e:#}");
            }
        }
    }
    if failures > 0 {
        anyhow::bail!("{failures} song(s) failed");
    }
    Ok(())
}
