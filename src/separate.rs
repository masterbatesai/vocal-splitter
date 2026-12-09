//! High level "separate this song" job, shared by the CLI and the GUI.

use std::path::{Path, PathBuf};
use std::time::Instant;

use anyhow::{anyhow, Context, Result};
use candle_core::Device;

use std::sync::OnceLock;

use crate::apply::{apply_bag, ApplyOptions, Bag, Cancelled, Planar};
use crate::onnx::Backend;
use crate::audio::{self, Format};
use crate::hub;

pub const APP_NAME: &str = "Vocal Splitter";

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Mode {
    /// Vocals + Instrumental
    Vocals,
    /// Every stem the model produces
    Stems,
}

#[derive(Clone, Debug)]
pub struct JobOptions {
    pub mode: Mode,
    pub format: Format,
    /// Random time shifts averaged together (1 = default, more = slightly cleaner, slower).
    pub shifts: usize,
    /// Instrumental = song minus vocals. With the "Best quality" bag this only runs
    /// the vocals model, about 4x faster.
    pub minus: bool,
    /// Output root; each song gets its own folder inside. None: next to the song.
    pub out_root: Option<PathBuf>,
}

impl Default for JobOptions {
    fn default() -> Self {
        Self { mode: Mode::Vocals, format: Format::Wav, shifts: 1, minus: false, out_root: None }
    }
}

pub struct Separator {
    pub name: String,
    pub bag: Bag,
    /// The engine running the model.
    pub engine: Backend,
    /// The engine that was asked for (Auto may pick another).
    pub requested: Backend,
    dir: PathBuf,
    /// Built-in engine copy, loaded if the ONNX Runtime engine fails mid-way.
    fallback: OnceLock<(Bag, Backend)>,
}

impl Separator {
    /// Load a model by name from the cache (downloading if needed), or from `model_dir`.
    pub fn load(name: &str, model_dir: Option<&Path>, download_progress: &mut dyn FnMut(u64, u64) -> bool) -> Result<Self> {
        Self::load_with(name, model_dir, Backend::Auto, download_progress, &mut |_| {})
    }

    /// Like [`Separator::load`] with a choice of engine. `note` hears why a
    /// faster engine was skipped.
    pub fn load_with(
        name: &str,
        model_dir: Option<&Path>,
        backend: Backend,
        download_progress: &mut dyn FnMut(u64, u64) -> bool,
        note: &mut dyn FnMut(String),
    ) -> Result<Self> {
        let dir = match model_dir {
            Some(d) => d.to_path_buf(),
            None => hub::ensure_model(name, download_progress)?,
        };
        let (bag, engine) = hub::load_bag_with(&dir, name, &Device::Cpu, backend, note)
            .with_context(|| format!("loading model '{name}'"))?;
        Ok(Self { name: name.to_string(), bag, engine, requested: backend, dir, fallback: OnceLock::new() })
    }

    /// The engine separating now (after a fallback, the fallback's).
    pub fn engine_now(&self) -> Backend {
        self.fallback.get().map(|f| f.1).unwrap_or(self.engine)
    }

    pub fn sources(&self) -> &[String] {
        self.bag.sources()
    }

    /// Separate one song and write the result files. `progress` receives a
    /// fraction and returns false to cancel.
    pub fn separate(
        &self,
        song: &Path,
        opts: &JobOptions,
        progress: &mut dyn FnMut(f32) -> bool,
        log: &mut dyn FnMut(&str),
    ) -> Result<Vec<PathBuf>> {
        let t0 = Instant::now();
        let outputs = self.separate_stems(song, opts, progress, log)?;
        let written = self.save_outputs(song, &outputs, opts)?;
        if let Some(dir) = written.first().and_then(|p| p.parent()) {
            log(&format!("Done in {} -> {}", fmt_time(t0.elapsed().as_secs_f64()), dir.display()));
        }
        Ok(written)
    }

    /// Write separated outputs to `<out_root>/<song name>/<song name> (<Label>).<ext>`.
    pub fn save_outputs(&self, song: &Path, outputs: &[(String, Planar)], opts: &JobOptions) -> Result<Vec<PathBuf>> {
        let dir = output_dir(song, opts.out_root.as_deref());
        std::fs::create_dir_all(&dir).with_context(|| format!("creating {}", dir.display()))?;
        let base = song_base_name(song);
        let mut written = Vec::new();
        for (label, data) in outputs {
            let path = dir.join(format!("{base} ({label}).{}", opts.format.extension()));
            audio::save(&path, data, self.bag.samplerate(), opts.format)?;
            written.push(path);
        }
        Ok(written)
    }

    /// Separate one song and return the outputs as (label, audio) without saving.
    pub fn separate_stems(
        &self,
        song: &Path,
        opts: &JobOptions,
        progress: &mut dyn FnMut(f32) -> bool,
        log: &mut dyn FnMut(&str),
    ) -> Result<Vec<(String, Planar)>> {
        let sr = self.bag.samplerate();
        let name = song.file_name().map(|n| n.to_string_lossy().into_owned()).unwrap_or_default();
        log(&format!("Reading {name}..."));
        let mix = audio::load(song, sr, self.bag.audio_channels()).map_err(|e| anyhow!("could not read '{name}': {e}"))?;
        let len = mix[0].len();
        log(&format!("Separating {name} ({})...", fmt_time(len as f64 / sr as f64)));

        let sources = self.sources().to_vec();
        let vocals_idx = sources.iter().position(|s| s == "vocals");
        if opts.mode == Mode::Vocals && vocals_idx.is_none() {
            return Err(anyhow!("this model has no 'vocals' output"));
        }

        // Normalise like demucs.api.Separator
        let nch = mix.len();
        let reference: Vec<f64> = (0..len).map(|i| mix.iter().map(|c| c[i] as f64).sum::<f64>() / nch as f64).collect();
        let mean = reference.iter().sum::<f64>() / len as f64;
        let var = reference.iter().map(|x| (x - mean).powi(2)).sum::<f64>() / (len as f64 - 1.0).max(1.0);
        let std = var.sqrt() + 1e-8;
        let norm: Planar = mix
            .iter()
            .map(|c| c.iter().map(|&x| ((x as f64 - mean) / std) as f32).collect())
            .collect();

        let needed = if opts.mode == Mode::Vocals && opts.minus {
            Some(sources.iter().map(|s| s == "vocals").collect())
        } else {
            None
        };
        // VS_FIXED_SHIFT: same time shift every run (for comparing engines).
        let fixed_shift = std::env::var("VS_FIXED_SHIFT").ok().and_then(|v| v.parse().ok());
        let aopts = ApplyOptions { shifts: opts.shifts, needed, fixed_shift, ..Default::default() };
        let first = if self.fallback.get().is_some() { None } else { Some(apply_bag(&self.bag, &norm, &aopts, progress)) };
        let mut stems = match first {
            Some(Ok(st)) => st,
            Some(Err(e)) if self.engine != Backend::Builtin && e.downcast_ref::<Cancelled>().is_none() => {
                // Graphics card failed: try ONNX Runtime on the processor, then the built-in
                // engine, and keep using that for the following songs.
                let next = if self.engine == Backend::Gpu { Backend::Cpu } else { Backend::Builtin };
                let (bag, used) = hub::load_bag_with(&self.dir, &self.name, &Device::Cpu, next, &mut |_| {})
                    .or_else(|_| hub::load_bag_with(&self.dir, &self.name, &Device::Cpu, Backend::Builtin, &mut |_| {}))?;
                log(&format!("The {} failed ({e:#}). Separating again on the {}...", self.engine.used_label(), used.used_label()));
                let _ = self.fallback.set((bag, used));
                apply_bag(&self.fallback.get().unwrap().0, &norm, &aopts, progress)?
            }
            Some(Err(e)) => return Err(e),
            None => apply_bag(&self.fallback.get().unwrap().0, &norm, &aopts, progress)?,
        };
        drop(norm);
        for st in stems.iter_mut() {
            for c in st.iter_mut() {
                for v in c.iter_mut() {
                    *v = (*v as f64 * std + mean) as f32;
                }
            }
        }

        // Decide what to write
        let mut outputs: Vec<(String, Planar)> = Vec::new();
        match opts.mode {
            Mode::Vocals => {
                let vi = vocals_idx.unwrap();
                let vocals = std::mem::take(&mut stems[vi]);
                let instrumental: Planar = if opts.minus {
                    mix.iter().zip(&vocals).map(|(m, v)| m.iter().zip(v).map(|(a, b)| a - b).collect()).collect()
                } else {
                    let mut acc = vec![vec![0f32; len]; nch];
                    for (k, st) in stems.iter().enumerate() {
                        if k == vi {
                            continue;
                        }
                        for (a, c) in acc.iter_mut().zip(st) {
                            for (x, y) in a.iter_mut().zip(c) {
                                *x += y;
                            }
                        }
                    }
                    acc
                };
                outputs.push(("Vocals".into(), vocals));
                outputs.push(("Instrumental".into(), instrumental));
            }
            Mode::Stems => {
                let mut order: Vec<usize> = (0..sources.len()).collect();
                order.sort_by_key(|&k| (sources[k] != "vocals", k));
                for k in order {
                    outputs.push((capitalize(&sources[k]), std::mem::take(&mut stems[k])));
                }
            }
        }

        Ok(outputs)
    }
}

pub fn song_base_name(song: &Path) -> String {
    safe_name(&song.file_stem().map(|s| s.to_string_lossy().into_owned()).unwrap_or_default())
}

/// Folder for a song's results.
pub fn output_dir(song: &Path, out_root: Option<&Path>) -> PathBuf {
    let root = match out_root {
        Some(r) => r.to_path_buf(),
        None => song.parent().unwrap_or(Path::new(".")).join(APP_NAME),
    };
    root.join(song_base_name(song))
}

pub fn fmt_time(seconds: f64) -> String {
    let s = seconds.round() as u64;
    let (h, m, s) = (s / 3600, (s / 60) % 60, s % 60);
    if h > 0 {
        format!("{h}:{m:02}:{s:02}")
    } else {
        format!("{m}:{s:02}")
    }
}

fn capitalize(s: &str) -> String {
    let mut c = s.chars();
    match c.next() {
        Some(f) => f.to_uppercase().collect::<String>() + c.as_str(),
        None => String::new(),
    }
}

pub fn safe_name(name: &str) -> String {
    let cleaned: String = name
        .chars()
        .map(|c| if "<>:\"/\\|?*".contains(c) || (c as u32) < 32 { '_' } else { c })
        .collect();
    let t = cleaned.trim().trim_end_matches('.').to_string();
    if t.is_empty() { "song".into() } else { t }
}

/// Expand folders and keep audio files only, without duplicates.
pub fn collect_audio_files(paths: &[PathBuf]) -> Vec<PathBuf> {
    fn is_audio(p: &Path) -> bool {
        p.extension()
            .and_then(|e| e.to_str())
            .map(|e| audio::AUDIO_EXTENSIONS.contains(&e.to_ascii_lowercase().as_str()))
            .unwrap_or(false)
    }
    fn walk(p: &Path, out: &mut Vec<PathBuf>) {
        if p.is_dir() {
            if let Ok(rd) = std::fs::read_dir(p) {
                let mut entries: Vec<PathBuf> = rd.filter_map(|e| e.ok().map(|e| e.path())).collect();
                entries.sort();
                for e in entries {
                    walk(&e, out);
                }
            }
        } else if p.is_file() && is_audio(p) {
            out.push(p.to_path_buf());
        }
    }
    let mut out = Vec::new();
    for p in paths {
        walk(p, &mut out);
    }
    let mut seen = std::collections::HashSet::new();
    out.retain(|p| seen.insert(p.canonicalize().unwrap_or_else(|_| p.clone()).to_string_lossy().to_lowercase()));
    out
}
