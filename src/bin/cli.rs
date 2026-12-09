//! Command-line interface: `vocal-splitter-cli song.mp3 [more...] [options]`

use std::io::Write;
use std::path::PathBuf;
use std::time::Instant;

use anyhow::{Context, Result};
use clap::Parser;
use vocal_splitter::audio::Format;
use vocal_splitter::apply::Planar;
use vocal_splitter::hub::{self, MODELS};
use vocal_splitter::onnx::Backend;
use vocal_splitter::lyrics::{self, Transcriber};
use vocal_splitter::separate::{collect_audio_files, fmt_time, output_dir, song_base_name, JobOptions, Mode, Separator};

#[derive(Parser)]
#[command(name = "vocal-splitter-cli", version, about = "Separate vocals from songs with the Demucs AI model")]
struct Args {
    /// Songs or folders of songs
    #[arg(required_unless_present_any = ["delete_models", "bench"])]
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
    /// Separation engine: auto (graphics card if it works, else processor), gpu, cpu
    /// (ONNX Runtime) or builtin (the app's own engine, slower)
    #[arg(long, default_value = "auto")]
    engine: String,
    /// Time each separation engine on one 7.8 s piece of the first song (or a test
    /// signal) and exit
    #[arg(long)]
    bench: bool,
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
    let engine = Backend::from_id(&args.engine).context("--engine must be auto, gpu, cpu or builtin")?;
    if args.bench {
        return bench(&args);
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
    let sep = Separator::load_with(&args.model, args.model_dir.as_deref(), engine, &mut |done, total| {
        if last.elapsed().as_millis() > 250 {
            print!("\rDownloading model: {:.0} / {:.0} MB", done as f64 / 1e6, total as f64 / 1e6);
            let _ = std::io::stdout().flush();
            last = Instant::now();
        }
        true
    }, &mut |n| println!("note: {n}"))?;
    println!("Engine: {}", sep.engine.used_label());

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

/// `--bench`: time one forward pass of the "Fast" model with each engine.
fn bench(args: &Args) -> Result<()> {
    let name = if args.model == "htdemucs_ft" { "htdemucs" } else { args.model.as_str() };
    println!("Vocal Splitter {} engine test | model {name} | {} processor threads", env!("CARGO_PKG_VERSION"),
             std::thread::available_parallelism().map(|n| n.get()).unwrap_or(0));
    let have_gpu = print_graphics_cards();
    let dir = match &args.model_dir {
        Some(d) => d.clone(),
        None => {
            let mut last = Instant::now();
            let d = hub::ensure_model(name, &mut |done, total| {
                if last.elapsed().as_millis() > 250 {
                    print!("\rDownloading model: {:.0} / {:.0} MB", done as f64 / 1e6, total as f64 / 1e6);
                    let _ = std::io::stdout().flush();
                    last = Instant::now();
                }
                true
            })?;
            println!();
            d
        }
    };
    let probe = hub::load_bag_from_dir(&dir, name, &candle_core::Device::Cpu)?;
    let sr = probe.samplerate();
    let seg = probe.models[0].training_length();
    drop(probe);
    let files = collect_audio_files(&args.files);
    let mix: Planar = match files.first() {
        Some(f) => {
            println!("Test audio: {} (from 30 s in)", f.display());
            let a = vocal_splitter::audio::load(f, sr, 2).map_err(|e| anyhow::anyhow!("{e}"))?;
            let start = (30 * sr).min(a[0].len().saturating_sub(seg));
            a.iter().map(|c| { let mut v = c[start.min(c.len())..].to_vec(); v.resize(seg, 0.0); v.truncate(seg); v }).collect()
        }
        None => {
            println!("Test audio: a synthetic test signal");
            (0..2).map(|c| (0..seg).map(|i| {
                let t = i as f32 / sr as f32;
                0.3 * (2.0 * std::f32::consts::PI * (220.0 + 110.0 * c as f32) * t).sin() * (1.0 + (3.0 * t).sin()) * 0.5
                    + 0.05 * (((i * 7919 + c * 104729) % 1000) as f32 / 500.0 - 1.0)
            }).collect()).collect()
        }
    };
    let mut reference: Option<Vec<Vec<Vec<f32>>>> = None;
    let mut base_time = None;
    let mut gpu_ok = false;
    for b in [Backend::Builtin, Backend::Cpu, Backend::Gpu] {
        print!("\n{:<32}", b.used_label());
        let _ = std::io::stdout().flush();
        let t = Instant::now();
        let bag = match hub::load_bag_with(&dir, name, &candle_core::Device::Cpu, b, &mut |_| {}) {
            Ok((bag, _)) => bag,
            Err(e) => {
                println!("not available: {e:#}");
                continue;
            }
        };
        let load = t.elapsed().as_secs_f64();
        if b == Backend::Gpu {
            if let Some(setup) = vocal_splitter::onnx::gpu_setup() {
                print!("[settings: {}] ", vocal_splitter::onnx::setup_name(setup));
            }
        }
        let m = &bag.models[0];
        let mut times = Vec::new();
        let mut out = Vec::new();
        for _ in 0..3 {
            let t = Instant::now();
            out = match m.forward(&mix) {
                Ok(o) => o,
                Err(e) => {
                    print!("failed: {e:#}");
                    break;
                }
            };
            times.push(t.elapsed().as_secs_f64());
        }
        if times.len() < 3 {
            println!();
            continue;
        }
        let best = times[1].min(times[2]);
        print!("load {load:5.1} s | first run {:5.2} s | then {best:5.2} s per piece", times[0]);
        match base_time {
            None => base_time = Some(best),
            Some(b0) => print!(" | {:.1}x the built-in speed", b0 / best),
        }
        if let Some(r) = &reference {
            let (mut sig, mut err) = (0f64, 0f64);
            for (a, b) in r.iter().flatten().flatten().zip(out.iter().flatten().flatten()) {
                sig += (*a as f64).powi(2);
                err += (*a as f64 - *b as f64).powi(2);
            }
            let db = 10.0 * (sig / err.max(1e-30)).log10();
            print!(" | same result: {db:.0} dB");
            if b == Backend::Gpu {
                gpu_ok = db > 40.0;
                if !gpu_ok {
                    print!("  <-- WRONG RESULT");
                }
            }
        } else {
            reference = Some(out);
        }
        println!();
    }
    println!("\n(Higher dB = closer to the built-in result; above 40 dB is the same to the ear.)");

    let default_ok = gpu_ok && vocal_splitter::onnx::gpu_setup().map(|s| s == vocal_splitter::onnx::DML_SETUPS[0].1).unwrap_or(false);
    if have_gpu && vocal_splitter::onnx::available() && !default_ok {
        println!("\nThe graphics card is wrong with its default settings. Checking each stage with each setting...");
        let sig = {
            let spec = hub::read_bag_models(&dir, name)?;
            spec.into_iter().next().ok_or_else(|| anyhow::anyhow!("no model"))?
        };
        let (cfg, tensors) = hub::load_weights(&dir.join(format!("{sig}.safetensors")))?;
        if cfg.sources.len() != 4 {
            println!("(only possible with the 4-part models)");
            return Ok(());
        }
        let m = hub::load_bag_from_dir(&dir, name, &candle_core::Device::Cpu)?;
        let (mag, ms, mx, xs) = m.models[0].network_inputs(&mix);
        drop(m);
        match vocal_splitter::onnx::gpu_diagnose(&tensors, ms, mag, xs, mx) {
            Ok((stages, times)) => {
                use vocal_splitter::onnx::DML_SETUPS;
                println!("Match with the processor in dB (40+ is right), for each graphics-card setting:");
                print!("{:<11}", "stage");
                for (n, _) in DML_SETUPS {
                    print!("{n:>11}");
                }
                println!();
                let mut first_bad: Vec<Option<String>> = vec![None; DML_SETUPS.len()];
                for st in &stages {
                    print!("{:<11}", st.stage);
                    for (k, db) in st.snr_db.iter().enumerate() {
                        let bad = !(*db > 40.0);
                        if bad && first_bad[k].is_none() {
                            first_bad[k] = Some(st.stage.clone());
                        }
                        print!("{:>10.0}{}", db, if bad { "!" } else { " " });
                    }
                    println!();
                }
                print!("{:<11}", "time (s)");
                for t in &times {
                    match t {
                        Ok(t) => print!("{t:>10.2} "),
                        Err(_) => print!("{:>10} ", "failed"),
                    }
                }
                println!("\n");
                for (((n, _), f), t) in DML_SETUPS.iter().zip(&first_bad).zip(&times) {
                    match (f, t) {
                        (_, Err(e)) => println!("{n:<10} could not run: {e}"),
                        (Some(s), _) => println!("{n:<10} first wrong stage: {s}"),
                        (None, _) => println!("{n:<10} every stage right"),
                    }
                }
            }
            Err(e) => println!("check failed: {e:#}"),
        }
    }
    Ok(())
}

/// List the graphics cards Windows offers (the DirectML engine uses the fastest
/// one). Returns whether there is one.
fn print_graphics_cards() -> bool {
    let instance = wgpu::Instance::new(&wgpu::InstanceDescriptor { backends: wgpu::Backends::PRIMARY, ..Default::default() });
    let mut seen = Vec::new();
    for a in instance.enumerate_adapters(wgpu::Backends::PRIMARY) {
        let i = a.get_info();
        if i.device_type == wgpu::DeviceType::Cpu || seen.contains(&i.name) {
            continue;
        }
        println!("Graphics: {} ({:?}, driver {})", i.name, i.device_type, i.driver_info);
        seen.push(i.name);
    }
    if seen.is_empty() {
        println!("Graphics: none found");
    }
    !seen.is_empty()
}
