//! Command-line interface: `vocal-splitter song.mp3 [more...] [options]`

use std::io::Write;
use std::path::PathBuf;
use std::time::Instant;

use anyhow::Result;
use clap::Parser;
use vocal_splitter::audio::Format;
use vocal_splitter::hub::MODELS;
use vocal_splitter::separate::{collect_audio_files, fmt_time, JobOptions, Mode, Separator};

#[derive(Parser)]
#[command(name = "vocal-splitter", version, about = "Separate vocals from songs with the Demucs AI model")]
struct Args {
    /// Songs or folders of songs
    #[arg(required = true)]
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
}

fn main() {
    if let Err(e) = run() {
        eprintln!("error: {e:#}");
        std::process::exit(1);
    }
}

fn run() -> Result<()> {
    let args = Args::parse();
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
        match sep.separate(song, &opts, &mut bar, &mut |m| println!("\n  {m}")) {
            Ok(written) => {
                for w in written {
                    println!("  saved: {}", w.display());
                }
            }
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
