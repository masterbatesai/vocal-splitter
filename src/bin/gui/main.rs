//! Vocal Splitter desktop app (egui).
#![cfg_attr(all(windows, not(debug_assertions)), windows_subsystem = "windows")]

use std::collections::{HashMap, HashSet};
use std::panic::AssertUnwindSafe;
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::mpsc::{self, Receiver, Sender};
use std::sync::{Arc, Mutex};
use std::time::{Duration, Instant};

use eframe::egui::{self, Color32};

mod taskbar;
mod theme;
use serde::{Deserialize, Serialize};
use vocal_splitter::apply::Cancelled;
use vocal_splitter::audio::{self, Format, AUDIO_EXTENSIONS};
use vocal_splitter::hub::{cache_root, MODELS};
use vocal_splitter::onnx::Backend;
use vocal_splitter::lyrics::{self, Lyrics, Transcriber, LYRICS_MODELS};
use vocal_splitter::player::{Player, Track};
use vocal_splitter::separate::{
    collect_audio_files, fmt_time, output_dir, song_base_name, JobOptions, Mode, Separator, APP_NAME,
};

enum Ev {
    Log(String),
    Song(usize, usize, String),
    Progress(f32),
    Download(u64, u64),
    Track(Arc<Track>),
    /// new status line and progress label, progress reset
    Stage(String, String),
    Lyrics(PathBuf, Lyrics),
    /// ok, total, cancelled, the last failure (if any)
    Finished(usize, usize, bool, Option<String>),
    /// a lyrics job ended, with this status
    Done(String),
    Error(String),
    /// the parts of this song were written to disk
    Saved(PathBuf),
}

#[derive(Serialize, Deserialize, Clone)]
#[serde(default)]
struct Settings {
    model: String,
    stems: bool,
    mp3: bool,
    minus: bool,
    save_files: bool,
    out_dir: String,
    /// Volume per stem name (in %), e.g. "Vocals" -> 20
    volumes: HashMap<String, f32>,
    /// lyrics: "accurate" or "fast"
    lyrics_model: String,
    /// language code, or "auto"
    lyrics_language: String,
    /// transcribe every song right after separating it
    auto_lyrics: bool,
    /// separation engine: auto, gpu, cpu or builtin
    engine: String,
}

impl Default for Settings {
    fn default() -> Self {
        let base = dirs::audio_dir().or_else(dirs::home_dir).unwrap_or_else(|| PathBuf::from("."));
        Self {
            model: MODELS[0].0.into(),
            stems: false,
            mp3: false,
            minus: false,
            save_files: false,
            out_dir: base.join(APP_NAME).to_string_lossy().into_owned(),
            volumes: HashMap::new(),
            lyrics_model: LYRICS_MODELS[0].0.into(),
            lyrics_language: "auto".into(),
            auto_lyrics: false,
            engine: "auto".into(),
        }
    }
}

fn settings_path() -> Option<PathBuf> {
    dirs::config_dir().map(|d| d.join("VocalSplitter").join("settings.json"))
}

fn load_settings() -> Settings {
    settings_path()
        .and_then(|p| std::fs::read_to_string(p).ok())
        .and_then(|s| serde_json::from_str(&s).ok())
        .unwrap_or_default()
}

fn save_settings(s: &Settings) {
    if let Some(p) = settings_path() {
        let _ = std::fs::create_dir_all(p.parent().unwrap());
        let _ = std::fs::write(p, serde_json::to_string_pretty(s).unwrap_or_default());
    }
}

fn open_in_file_manager(p: &Path) {
    let _ = std::fs::create_dir_all(p);
    #[cfg(windows)]
    let _ = std::process::Command::new("explorer").arg(p).spawn();
    #[cfg(target_os = "macos")]
    let _ = std::process::Command::new("open").arg(p).spawn();
    #[cfg(all(unix, not(target_os = "macos")))]
    let _ = std::process::Command::new("xdg-open").arg(p).spawn();
}

fn mb(bytes: usize) -> String {
    format!("{:.0} MB", bytes as f64 / 1e6)
}

/// A short, plain cause for the Status box; the full error goes to the log.
fn friendly_error(e: &str) -> String {
    let l = e.to_lowercase();
    if l.contains("download") || l.contains("dns") || l.contains("connect") || l.contains("timed out") || l.contains("huggingface") {
        "Could not download the AI model - check your internet connection.".into()
    } else if l.contains("not enough space") || l.contains("no space") || l.contains("os error 112") || l.contains("os error 28") {
        "The disk is full - free some space and try again.".into()
    } else if l.contains("access is denied") || l.contains("permission denied") {
        "Windows didn't allow access to a file or folder - try another Save To folder.".into()
    } else if l.contains("decod") || l.contains("unsupported") || l.contains("probe") {
        "Could not read this audio file - it may be damaged or in an unsupported format.".into()
    } else {
        let first = e.split(": ").next().unwrap_or(e);
        let short: String = first.chars().take(110).collect();
        format!("Error: {short}")
    }
}

/// Total size of the files in a folder (recursively).
fn folder_size(dir: &Path) -> u64 {
    let Ok(rd) = std::fs::read_dir(dir) else { return 0 };
    rd.flatten()
        .map(|e| match e.metadata() {
            Ok(m) if m.is_dir() => folder_size(&e.path()),
            Ok(m) => m.len(),
            Err(_) => 0,
        })
        .sum()
}

fn size_text(bytes: u64) -> String {
    if bytes >= 1_000_000_000 { format!("{:.1} GB", bytes as f64 / 1e9) } else { format!("{:.0} MB", bytes as f64 / 1e6) }
}

/// Transcribe a separated song's vocals, loading (or downloading) the lyrics model first if needed.
fn run_lyrics(
    engine: &Mutex<Option<Transcriber>>,
    model: &str,
    language: &str,
    track: &Track,
    cancel: &AtomicBool,
    send: &dyn Fn(Ev),
) -> anyhow::Result<Lyrics> {
    let vi = track
        .labels
        .iter()
        .position(|l| l == "Vocals")
        .ok_or_else(|| anyhow::anyhow!("this song has no vocals part"))?;
    let mut guard = engine.lock().unwrap();
    if guard.as_ref().map(|t| t.id != model).unwrap_or(true) {
        *guard = None;
        send(Ev::Log(format!("Loading the {} lyrics model (downloaded once, the first time)...", lyrics::model_short_name(model))));
        let mut last_pct = u64::MAX;
        let t = Transcriber::load(model, None, &mut |d, t| {
            let pct = if t > 0 { d * 1000 / t } else { 0 };
            if pct != last_pct {
                last_pct = pct;
                send(Ev::Download(d, t));
            }
            !cancel.load(Ordering::SeqCst)
        })?;
        *guard = Some(t);
    }
    let tr = guard.as_mut().unwrap();
    send(Ev::Stage(format!("Lyrics: {}", track.name), String::new()));
    send(Ev::Log(format!("Transcribing the lyrics of {} with the {} model...", track.name, lyrics::model_short_name(model))));
    let lang = (language != "auto").then_some(language);
    let t0 = Instant::now();
    let l = tr.transcribe(
        &track.stem_planar(vi),
        track.samplerate,
        lang,
        &mut |p| {
            send(Ev::Progress(p));
            !cancel.load(Ordering::SeqCst)
        },
        &mut |m| send(Ev::Log(m.to_string())),
    )?;
    send(Ev::Log(format!(
        "Lyrics done in {}: {} lines ({}).",
        fmt_time(t0.elapsed().as_secs_f64()),
        l.segments.len(),
        l.language_name()
    )));
    Ok(l)
}

struct App {
    files: Vec<PathBuf>,
    settings: Settings,
    busy: bool,
    cancel: Arc<AtomicBool>,
    tx: Sender<Ev>,
    rx: Receiver<Ev>,
    status: String,
    progress: f32,
    progress_text: String,
    taskbar: taskbar::Taskbar,
    /// Progress shown in the title and on the taskbar (None: idle).
    shown_progress: Option<Option<u32>>,
    log: Vec<String>,
    engine: Arc<Mutex<Option<Separator>>>,
    lyrics_engine: Arc<Mutex<Option<Transcriber>>>,
    /// transcribed lyrics by song file
    lyrics: HashMap<PathBuf, Lyrics>,
    song_started: Instant,
    // listening
    results: Vec<Arc<Track>>,
    selected: Option<usize>,
    player: Player,
    exporting: Arc<AtomicBool>,
    logo: theme::Logo,
    show_about: bool,
    /// songs whose parts were saved to disk (nothing to lose on quit)
    saved: HashSet<PathBuf>,
    /// the "quit anyway?" question is showing
    confirm_quit: bool,
    allow_close: bool,
    /// fitted the window to the screen
    fitted: bool,
    /// size of the downloaded models, measured when About opens
    models_size: Option<u64>,
    confirm_delete_models: bool,
}

impl App {
    fn new(cc: &eframe::CreationContext<'_>, initial: Vec<PathBuf>) -> Self {
        theme::apply(&cc.egui_ctx);
        let (tx, rx) = mpsc::channel();
        let mut app = Self {
            files: Vec::new(),
            settings: load_settings(),
            busy: false,
            cancel: Arc::new(AtomicBool::new(false)),
            tx,
            rx,
            status: "Add some songs to get started.".into(),
            progress: 0.0,
            progress_text: String::new(),
            taskbar: Default::default(),
            shown_progress: None,
            log: vec![format!(
                "{APP_NAME} {} - {} processor threads.",
                env!("CARGO_PKG_VERSION"),
                rayon::current_num_threads()
            )],
            engine: Arc::new(Mutex::new(None)),
            lyrics_engine: Arc::new(Mutex::new(None)),
            lyrics: HashMap::new(),
            song_started: Instant::now(),
            results: Vec::new(),
            selected: None,
            player: Player::new(),
            exporting: Arc::new(AtomicBool::new(false)),
            logo: theme::Logo::default(),
            show_about: false,
            saved: HashSet::new(),
            confirm_quit: false,
            allow_close: false,
            fitted: false,
            models_size: None,
            confirm_delete_models: false,
        };
        app.add_paths(initial);
        app
    }

    fn add_paths(&mut self, paths: Vec<PathBuf>) {
        if paths.is_empty() {
            return;
        }
        let found = collect_audio_files(&paths);
        if found.is_empty() {
            self.log.push("No audio files found in what you added.".into());
        }
        for f in found {
            if !self.files.contains(&f) {
                self.files.push(f);
            }
        }
        self.refresh_status();
    }

    fn refresh_status(&mut self) {
        if !self.busy {
            let n = self.files.len();
            self.status = if n == 0 {
                "Add some songs to get started.".into()
            } else {
                format!("{n} song{} ready.", if n == 1 { "" } else { "s" })
            };
        }
    }

    fn model_label(&self) -> &'static str {
        MODELS.iter().find(|m| m.0 == self.settings.model).map(|m| m.1).unwrap_or(MODELS[0].1)
    }

    fn job_options(&self) -> JobOptions {
        JobOptions {
            mode: if self.settings.stems { Mode::Stems } else { Mode::Vocals },
            format: if self.settings.mp3 { Format::Mp3 } else { Format::Wav },
            shifts: 1,
            minus: self.settings.minus && !self.settings.stems,
            out_root: Some(PathBuf::from(self.settings.out_dir.trim())),
        }
    }

    fn start(&mut self, ctx: &egui::Context) {
        if self.settings.save_files {
            let out = PathBuf::from(self.settings.out_dir.trim());
            if self.settings.out_dir.trim().is_empty() {
                self.log.push("Choose where to save the results first.".into());
                return;
            }
            if let Err(e) = std::fs::create_dir_all(&out) {
                self.log.push(format!("Can't use that folder: {e}"));
                return;
            }
        }
        save_settings(&self.settings);
        let files = self.files.clone();
        let model = self.settings.model.clone();
        let backend = Backend::from_id(&self.settings.engine).unwrap_or(Backend::Auto);
        let opts = self.job_options();
        let save_files = self.settings.save_files;
        let auto_lyrics = self.settings.auto_lyrics;
        let lyrics_model = self.settings.lyrics_model.clone();
        let lyrics_language = self.settings.lyrics_language.clone();
        let lyrics_engine = self.lyrics_engine.clone();
        self.busy = true;
        self.progress = 0.0;
        self.cancel.store(false, Ordering::SeqCst);
        let cancel = self.cancel.clone();
        let engine = self.engine.clone();
        let tx = self.tx.clone();
        let ctx = ctx.clone();
        std::thread::spawn(move || {
            let send = |e: Ev| {
                let _ = tx.send(e);
                ctx.request_repaint();
            };
            let total = files.len();
            let res = std::panic::catch_unwind(AssertUnwindSafe(|| -> anyhow::Result<()> {
                let mut guard = engine.lock().unwrap();
                if guard.as_ref().map(|s| s.name != model || s.requested != backend).unwrap_or(true) {
                    *guard = None;
                    send(Ev::Log(format!("Loading model '{model}' (downloaded once, the first time)...")));
                    let mut last_pct = u64::MAX;
                    let mut notes = Vec::new();
                    let sep = Separator::load_with(&model, None, backend, &mut |d, t| {
                        let pct = if t > 0 { d * 1000 / t } else { 0 };
                        if pct != last_pct {
                            last_pct = pct;
                            send(Ev::Download(d, t));
                        }
                        !cancel.load(Ordering::SeqCst)
                    }, &mut |n| notes.push(n))?;
                    for n in notes {
                        send(Ev::Log(format!("Note: {n}")));
                    }
                    let settings = match (sep.engine, vocal_splitter::onnx::gpu_setup()) {
                        (Backend::Gpu, Some(d)) if d != vocal_splitter::onnx::DML_SETUPS[0].1 => {
                            format!(" (settings: {})", vocal_splitter::onnx::setup_name(d))
                        }
                        _ => String::new(),
                    };
                    send(Ev::Log(format!("Running on the {}{settings}.", sep.engine.used_label())));
                    *guard = Some(sep);
                }
                let sep = guard.as_ref().unwrap();
                let mut ok = 0;
                let mut last_error = None;
                for (i, f) in files.iter().enumerate() {
                    if cancel.load(Ordering::SeqCst) {
                        break;
                    }
                    let name = f.file_name().map(|n| n.to_string_lossy().into_owned()).unwrap_or_default();
                    send(Ev::Song(i, total, name.clone()));
                    let t0 = Instant::now();
                    let r = sep.separate_stems(
                        f,
                        &opts,
                        &mut |p| {
                            send(Ev::Progress(p));
                            !cancel.load(Ordering::SeqCst)
                        },
                        &mut |m| send(Ev::Log(m.to_string())),
                    );
                    match r {
                        Ok(outputs) => {
                            ok += 1;
                            let took = fmt_time(t0.elapsed().as_secs_f64());
                            if save_files {
                                match sep.save_outputs(f, &outputs, &opts) {
                                    Ok(w) => {
                                        send(Ev::Log(format!("Saved {} files to {}", w.len(), w[0].parent().unwrap_or(Path::new("")).display())));
                                        send(Ev::Saved(f.clone()));
                                    }
                                    Err(e) => send(Ev::Log(format!("Could not save files for {name}: {e:#}"))),
                                }
                            }
                            let track = Arc::new(Track::new(name.clone(), f.clone(), &outputs, sep.bag.samplerate()));
                            drop(outputs);
                            send(Ev::Log(format!("Done in {took} - ready to listen ({} in memory).", mb(track.memory()))));
                            send(Ev::Track(track.clone()));
                            if auto_lyrics {
                                match run_lyrics(&lyrics_engine, &lyrics_model, &lyrics_language, &track, &cancel, &send) {
                                    Ok(l) => {
                                        if save_files {
                                            match lyrics::save(&l, &output_dir(f, opts.out_root.as_deref()), &song_base_name(f)) {
                                                Ok((_, lrc)) => send(Ev::Log(format!("Saved the lyrics (.txt + .lrc) to {}", lrc.parent().unwrap_or(Path::new("")).display()))),
                                                Err(e) => send(Ev::Log(format!("Could not save the lyrics: {e:#}"))),
                                            }
                                        }
                                        send(Ev::Lyrics(f.clone(), l));
                                    }
                                    Err(e) if e.chain().any(|c| c.is::<Cancelled>()) => break,
                                    Err(e) => send(Ev::Log(format!("Lyrics FAILED on {name}: {e:#}"))),
                                }
                            }
                        }
                        Err(e) if e.chain().any(|c| c.is::<Cancelled>()) => break,
                        Err(e) => {
                            send(Ev::Log(format!("FAILED on {name}: {e:#}")));
                            last_error = Some(format!("{e:#}"));
                        }
                    }
                }
                let cancelled = cancel.load(Ordering::SeqCst);
                if cancelled {
                    send(Ev::Log("Cancelled.".into()));
                }
                send(Ev::Finished(ok, total, cancelled, last_error));
                Ok(())
            }));
            match res {
                Ok(Ok(())) => {}
                Ok(Err(e)) if e.chain().any(|c| c.is::<Cancelled>()) => {
                    send(Ev::Log("Cancelled.".into()));
                    send(Ev::Finished(0, total, true, None));
                }
                Ok(Err(e)) => send(Ev::Error(format!("{e:#}"))),
                Err(_) => send(Ev::Error("internal error - please report it".into())),
            }
        });
    }

    fn poll(&mut self) {
        while let Ok(ev) = self.rx.try_recv() {
            match ev {
                Ev::Log(m) => self.log.push(m),
                Ev::Song(i, n, name) => {
                    self.status = format!("Working on: {name}");
                    self.progress = 0.0;
                    self.progress_text = format!("Song {} of {n}", i + 1);
                    self.song_started = Instant::now();
                }
                Ev::Progress(p) => {
                    self.progress = p;
                    let el = self.song_started.elapsed().as_secs_f64();
                    let eta = if p > 0.03 { format!(" - about {} left", fmt_time(el * (1.0 - p as f64) / p as f64)) } else { String::new() };
                    let head = self.progress_text.split(" - ").next().unwrap_or("").to_string();
                    self.progress_text = if head.is_empty() || head.ends_with('%') {
                        format!("{:.0}%{eta}", p * 100.0)
                    } else {
                        format!("{head} - {:.0}%{eta}", p * 100.0)
                    };
                }
                Ev::Download(d, t) => {
                    self.status = "Downloading the AI model (first time only)...".into();
                    self.progress = if t > 0 { d as f32 / t as f32 } else { 0.0 };
                    self.progress_text = format!("{:.0} of {:.0} MB", d as f64 / 1e6, t as f64 / 1e6);
                }
                Ev::Stage(status, head) => {
                    self.status = status;
                    self.progress = 0.0;
                    self.progress_text = head;
                    self.song_started = Instant::now();
                }
                Ev::Lyrics(song, l) => {
                    self.lyrics.insert(song, l);
                }
                Ev::Done(status) => {
                    self.busy = false;
                    self.status = status;
                    self.progress_text.clear();
                }
                Ev::Track(t) => {
                    self.results.push(t);
                    // show the first result right away; don't interrupt something playing
                    if self.selected.is_none() || !self.player.is_playing() {
                        self.select(self.results.len() - 1);
                    }
                }
                Ev::Finished(ok, n, cancelled, last_error) => {
                    self.busy = false;
                    let songs = if n == 1 { "song" } else { "songs" };
                    let cause = last_error.as_deref().map(friendly_error).unwrap_or_else(|| "see the log below.".into());
                    self.status = match (cancelled, ok) {
                        (true, 0) => "Cancelled.".into(),
                        (true, _) => format!("Cancelled - finished {ok} of {n} {songs}."),
                        (false, 0) => format!("Nothing was finished. {cause}"),
                        (false, _) if ok < n => format!("Finished {ok} of {n} {songs} - {} failed, see the log.", n - ok),
                        (false, _) => format!("Finished {ok} of {n} {songs} - listen below."),
                    };
                    if ok == n && n > 0 {
                        self.progress = 1.0;
                    }
                    self.progress_text.clear();
                }
                Ev::Error(e) => {
                    self.busy = false;
                    self.log.push(format!("Error: {e}"));
                    self.status = friendly_error(&e);
                    self.progress_text.clear();
                }
                Ev::Saved(song) => {
                    self.saved.insert(song);
                }
            }
        }
    }

    /// Percentage in the window title (also in the taskbar preview) and a
    /// progress bar on the taskbar button, while working.
    fn show_progress_outside(&mut self, ctx: &egui::Context, frame: &eframe::Frame) {
        let now = self.busy.then(|| (self.progress.clamp(0.0, 1.0) * 100.0).floor() as u32);
        if self.shown_progress == Some(now) {
            return;
        }
        self.shown_progress = Some(now);
        let title = match now {
            Some(p) => format!("{p}% - {APP_NAME}"),
            None => APP_NAME.to_string(),
        };
        ctx.send_viewport_cmd(egui::ViewportCommand::Title(title));
        self.taskbar.set(frame, now);
    }

    // ---------------------------------------------------------------- listening

    fn volume(&self, label: &str) -> f32 {
        *self.settings.volumes.get(label).unwrap_or(&100.0)
    }

    fn apply_volumes(&self) {
        if let Some(t) = self.player.track() {
            for (i, l) in t.labels.iter().enumerate() {
                self.player.set_gain(i, self.volume(l) / 100.0);
            }
        }
    }

    fn select(&mut self, i: usize) {
        if i >= self.results.len() {
            return;
        }
        self.selected = Some(i);
        self.player.load(self.results[i].clone());
        self.apply_volumes();
    }

    fn remove_selected(&mut self) {
        if let Some(i) = self.selected {
            self.player.unload();
            self.results.remove(i);
            self.selected = None;
            if !self.results.is_empty() {
                self.select(i.min(self.results.len() - 1));
            }
        }
    }

    fn mix_label(&self, t: &Track) -> String {
        let parts: Vec<String> = t.labels.iter().map(|l| format!("{l} {:.0}%", self.volume(l))).collect();
        parts.join(", ")
    }

    fn save_mix(&mut self, ctx: &egui::Context) {
        let Some(t) = self.player.track() else { return };
        let base = song_base_name(&t.song);
        let ext = if self.settings.mp3 { "mp3" } else { "wav" };
        let suggested = format!("{base} ({}).{ext}", self.mix_label(&t));
        let mut dlg = rfd::FileDialog::new()
            .set_title("Save this mix")
            .set_file_name(&suggested)
            .add_filter("WAV (lossless)", &["wav"])
            .add_filter("MP3 (320 kbps)", &["mp3"]);
        let dir = PathBuf::from(self.settings.out_dir.trim());
        if dir.is_dir() {
            dlg = dlg.set_directory(&dir);
        }
        let Some(mut path) = dlg.save_file() else { return };
        let format = match path.extension().and_then(|e| e.to_str()).map(|e| e.to_ascii_lowercase()) {
            Some(e) if e == "mp3" => Format::Mp3,
            Some(e) if e == "wav" => Format::Wav,
            _ => {
                path.set_extension(ext);
                if ext == "mp3" { Format::Mp3 } else { Format::Wav }
            }
        };
        let gains: Vec<f32> = t.labels.iter().map(|l| self.volume(l) / 100.0).collect();
        let song = t.song.clone();
        self.run_export(ctx, song, move || {
            audio::save(&path, &t.mix(&gains), t.samplerate, format)?;
            Ok(format!("Saved mix: {}", path.display()))
        });
    }

    fn save_stems(&mut self, ctx: &egui::Context) {
        let Some(t) = self.player.track() else { return };
        let opts = self.job_options();
        let dir = output_dir(&t.song, opts.out_root.as_deref());
        let song = t.song.clone();
        self.run_export(ctx, song, move || {
            std::fs::create_dir_all(&dir)?;
            let base = song_base_name(&t.song);
            for (i, label) in t.labels.iter().enumerate() {
                let path = dir.join(format!("{base} ({label}).{}", opts.format.extension()));
                audio::save(&path, &t.stem_planar(i), t.samplerate, opts.format)?;
            }
            open_in_file_manager(&dir);
            Ok(format!("Saved {} files to {}", t.labels.len(), dir.display()))
        });
    }

    fn start_lyrics(&mut self, ctx: &egui::Context, track: Arc<Track>) {
        save_settings(&self.settings);
        self.busy = true;
        self.progress = 0.0;
        self.cancel.store(false, Ordering::SeqCst);
        let cancel = self.cancel.clone();
        let engine = self.lyrics_engine.clone();
        let model = self.settings.lyrics_model.clone();
        let language = self.settings.lyrics_language.clone();
        let save_to = self.settings.save_files.then(|| self.job_options().out_root).flatten();
        let tx = self.tx.clone();
        let ctx = ctx.clone();
        std::thread::spawn(move || {
            let send = |e: Ev| {
                let _ = tx.send(e);
                ctx.request_repaint();
            };
            let res = std::panic::catch_unwind(AssertUnwindSafe(|| run_lyrics(&engine, &model, &language, &track, &cancel, &send)));
            match res {
                Ok(Ok(l)) => {
                    if let Some(root) = save_to {
                        match lyrics::save(&l, &output_dir(&track.song, Some(&root)), &song_base_name(&track.song)) {
                            Ok((_, lrc)) => send(Ev::Log(format!("Saved the lyrics (.txt + .lrc) to {}", lrc.parent().unwrap_or(Path::new("")).display()))),
                            Err(e) => send(Ev::Log(format!("Could not save the lyrics: {e:#}"))),
                        }
                    }
                    let n = l.segments.len();
                    send(Ev::Lyrics(track.song.clone(), l));
                    send(Ev::Done(if n == 0 { "No lyrics found - is there singing in this song?".into() } else { format!("Lyrics ready: {n} lines - see below.") }));
                }
                Ok(Err(e)) if e.chain().any(|c| c.is::<Cancelled>()) => {
                    send(Ev::Log("Cancelled.".into()));
                    send(Ev::Done("Cancelled.".into()));
                }
                Ok(Err(e)) => {
                    send(Ev::Log(format!("Lyrics FAILED: {e:#}")));
                    send(Ev::Done(format!("Lyrics failed. {}", friendly_error(&format!("{e:#}")))));
                }
                Err(_) => send(Ev::Error("internal error - please report it".into())),
            }
        });
    }

    fn save_lyrics(&mut self, ctx: &egui::Context) {
        let Some(t) = self.player.track() else { return };
        let Some(l) = self.lyrics.get(&t.song).cloned() else { return };
        let dir = output_dir(&t.song, self.job_options().out_root.as_deref());
        let _ = ctx;
        match lyrics::save(&l, &dir, &song_base_name(&t.song)) {
            Ok((txt, lrc)) => {
                self.log.push(format!("Saved {} and {}", txt.display(), lrc.file_name().unwrap_or_default().to_string_lossy()));
                open_in_file_manager(&dir);
            }
            Err(e) => self.log.push(format!("Could not save the lyrics: {e:#}")),
        }
    }

    fn lyrics_ui(&mut self, ui: &mut egui::Ui, ctx: &egui::Context, track: &Arc<Track>) {
        theme::label(ui, "Lyrics:");
        let has_vocals = track.labels.iter().any(|l| l == "Vocals");
        let have = self.lyrics.get(&track.song).cloned();
        theme::field_frame().show(ui, |ui| {
            ui.set_width(ui.available_width());
            match &have {
                Some(l) if !l.segments.is_empty() => {
                    ui.label(
                        egui::RichText::new(format!("{} - {} lines - {}", l.language_name(), l.segments.len(), lyrics::model_label(&l.model)))
                            .color(theme::STEEL_DIM),
                    );
                    let text = lyrics::to_text(l);
                    egui::ScrollArea::vertical().id_salt("lyrics").max_height(240.0).min_scrolled_height(170.0).auto_shrink([false, true]).show(ui, |ui| {
                        ui.add(
                            egui::TextEdit::multiline(&mut text.as_str())
                                .frame(false)
                                .desired_width(f32::INFINITY)
                                .desired_rows(text.lines().count().clamp(3, 12)),
                        );
                    });
                }
                Some(_) => {
                    ui.label(egui::RichText::new("No lyrics were found in this song's vocals.").color(theme::STEEL_DIM));
                }
                None => {
                    let msg = if has_vocals {
                        "Turn the vocals into text: a plain .txt and a timed .lrc file for music players."
                    } else {
                        "This result has no vocals part."
                    };
                    ui.label(egui::RichText::new(msg).color(theme::STEEL_DIM));
                }
            }
        });
        ui.add_space(2.0);
        let can_run = !self.busy && has_vocals;
        let found = have.as_ref().map(|l| !l.segments.is_empty()).unwrap_or(false);
        let first = if have.is_some() { "Transcribe Again" } else { "Transcribe Lyrics" };
        match theme::button_row(ui, &[(first, can_run), ("Copy Text", found), ("Save .txt + .lrc", found)]) {
            Some(0) => self.start_lyrics(ctx, track.clone()),
            Some(1) => {
                if let Some(l) = &have {
                    ctx.copy_text(lyrics::to_text(l));
                    self.log.push("Lyrics copied to the clipboard.".into());
                }
            }
            Some(2) => self.save_lyrics(ctx),
            _ => {}
        }
    }

    fn run_export(&mut self, ctx: &egui::Context, song: PathBuf, job: impl FnOnce() -> anyhow::Result<String> + Send + 'static) {
        self.exporting.store(true, Ordering::SeqCst);
        self.log.push("Saving...".into());
        let tx = self.tx.clone();
        let flag = self.exporting.clone();
        let ctx = ctx.clone();
        std::thread::spawn(move || {
            let msg = match job() {
                Ok(m) => {
                    let _ = tx.send(Ev::Saved(song));
                    m
                }
                Err(e) => format!("Could not save: {e:#}"),
            };
            let _ = tx.send(Ev::Log(msg));
            flag.store(false, Ordering::SeqCst);
            ctx.request_repaint();
        });
    }

    fn settings_ui(&mut self, ui: &mut egui::Ui) {
        ui.add_enabled_ui(!self.busy, |ui| {
            // ---- quality / engine / mode ----
            ui.columns(2, |cols| {
                let cw0 = cols[0].available_width();
                theme::label(&mut cols[0], "Separation Quality:");
                let current = self.model_label();
                egui::ComboBox::from_id_salt("model").width(cw0 - 8.0).selected_text(current).show_ui(&mut cols[0], |ui| {
                    for (name, label, size) in MODELS {
                        ui.selectable_value(&mut self.settings.model, name.to_string(), *label)
                            .on_hover_text(format!("Model '{name}', about {size} MB download"));
                    }
                });
                let cw1 = cols[1].available_width();
                theme::label(&mut cols[1], "Run On:");
                let current = Backend::from_id(&self.settings.engine).unwrap_or(Backend::Auto);
                egui::ComboBox::from_id_salt("engine").width(cw1 - 8.0).selected_text(current.label()).show_ui(&mut cols[1], |ui| {
                    for b in Backend::ALL {
                        let tip = match b {
                            Backend::Auto => "Graphics card if it works on this PC, otherwise the processor.",
                            Backend::Gpu => "Uses the graphics card (DirectML). Usually the fastest.",
                            Backend::Cpu => "Uses the processor with ONNX Runtime. About 2x faster than the built-in engine.",
                            Backend::Builtin => "The app's own engine. Slowest, but needs nothing extra.",
                        };
                        ui.selectable_value(&mut self.settings.engine, b.id().to_string(), b.label()).on_hover_text(tip);
                    }
                });
            });
            ui.columns(2, |cols| {
                let cw0 = cols[0].available_width();
                theme::label(&mut cols[0], "Split Into:");
                let mode_text = if self.settings.stems { "All parts" } else { "Vocals + Instrumental" };
                egui::ComboBox::from_id_salt("mode").width(cw0 - 8.0).selected_text(mode_text).show_ui(&mut cols[0], |ui| {
                    ui.selectable_value(&mut self.settings.stems, false, "Vocals + Instrumental");
                    ui.selectable_value(&mut self.settings.stems, true, "All parts (vocals, drums, bass, other...)");
                });
                let cw1 = cols[1].available_width();
                theme::label(&mut cols[1], "File Format:");
                let fmt = if self.settings.mp3 { "MP3 (320 kbps)" } else { "WAV (lossless)" };
                egui::ComboBox::from_id_salt("fmt").width(cw1 - 8.0).selected_text(fmt).show_ui(&mut cols[1], |ui| {
                    ui.selectable_value(&mut self.settings.mp3, false, "WAV (lossless)");
                    ui.selectable_value(&mut self.settings.mp3, true, "MP3 (320 kbps)");
                });
            });
            ui.add_space(2.0);
            ui.add_enabled(!self.settings.stems, egui::Checkbox::new(&mut self.settings.minus, "Faster: instrumental = song minus vocals"))
                .on_hover_text("Only runs the vocals part of the model (about 4x faster with Best quality).\nAny vocal the model misses stays in the instrumental.");
            ui.checkbox(&mut self.settings.save_files, "Also save the separated parts automatically")
                .on_hover_text("Off: just listen in the app, and save only what you want with the buttons below.");

            // ---- lyrics ----
            ui.add_space(2.0);
            ui.separator();
            ui.columns(2, |cols| {
                let cw0 = cols[0].available_width();
                theme::label(&mut cols[0], "Lyrics Model (text only):");
                let current = lyrics::model_label(&self.settings.lyrics_model);
                egui::ComboBox::from_id_salt("lyrics_model").width(cw0 - 8.0).selected_text(current).show_ui(&mut cols[0], |ui| {
                    for (id, label, _, size, about) in LYRICS_MODELS {
                        ui.selectable_value(&mut self.settings.lyrics_model, id.to_string(), *label)
                            .on_hover_text(format!("{about}\nAbout {:.1} GB download, once.", *size as f64 / 1000.0));
                    }
                });
                let cw1 = cols[1].available_width();
                theme::label(&mut cols[1], "Lyrics Language:");
                // only the languages the chosen lyrics model knows
                let langs: Vec<(&str, &str)> = Transcriber::languages(&self.settings.lyrics_model);
                if self.settings.lyrics_language != "auto" && !langs.iter().any(|l| l.0 == self.settings.lyrics_language) {
                    self.settings.lyrics_language = "auto".into();
                }
                let shown = if self.settings.lyrics_language == "auto" { "Detect automatically" } else { lyrics::language_name(&self.settings.lyrics_language) };
                let mut sorted = langs.clone();
                sorted.sort_by_key(|l| l.1);
                egui::ComboBox::from_id_salt("lyrics_lang").width(cw1 - 8.0).height(320.0).selected_text(shown).show_ui(&mut cols[1], |ui| {
                    ui.selectable_value(&mut self.settings.lyrics_language, "auto".into(), "Detect automatically");
                    for (code, name) in sorted {
                        ui.selectable_value(&mut self.settings.lyrics_language, code.to_string(), name);
                    }
                });
            });
            ui.label(
                egui::RichText::new("Only affects the lyrics text, not the vocal separation.")
                    .size(12.0)
                    .color(theme::STEEL_DIM),
            );
            ui.checkbox(&mut self.settings.auto_lyrics, "Also transcribe the lyrics after separating")
                .on_hover_text("Shows the lyrics under Listen. With \"save automatically\" on, also saves a .txt and a .lrc file.");

            // ---- output ----
            theme::label(ui, "Save To:");
            ui.horizontal(|ui| {
                let gap = ui.spacing().item_spacing.x;
                let text_w = (ui.available_width() - 40.0 - 64.0 - 2.0 * gap - 6.0).max(80.0);
                ui.add(egui::TextEdit::singleline(&mut self.settings.out_dir).desired_width(text_w));
                if ui.add(egui::Button::new("...").min_size(egui::vec2(40.0, 24.0))).on_hover_text("Choose folder").clicked() {
                    if let Some(p) = rfd::FileDialog::new().set_directory(&self.settings.out_dir).pick_folder() {
                        self.settings.out_dir = p.to_string_lossy().into_owned();
                    }
                }
                if ui.add(egui::Button::new("Open").min_size(egui::vec2(64.0, 24.0))).clicked() {
                    open_in_file_manager(Path::new(&self.settings.out_dir));
                }
            });
        });

    }

    fn status_ui(&mut self, ui: &mut egui::Ui, ctx: &egui::Context) {
        // ---- status ----
        theme::label(ui, "Status:");
        theme::field_frame().show(ui, |ui| {
            ui.set_width(ui.available_width());
            let line = if self.progress_text.is_empty() { self.status.clone() } else { format!("{}  -  {}", self.status, self.progress_text) };
            ui.add(egui::Label::new(egui::RichText::new(line).monospace().size(13.0).color(Color32::WHITE)).wrap());
        });
        ui.add_space(8.0);

        // ---- main buttons ----
        let can_start = !self.files.is_empty();
        let cancelling = self.cancel.load(Ordering::SeqCst);
        let main = if self.busy { ("Cancel", !cancelling) } else { ("Separate", can_start) };
        match theme::button_row(ui, &[("Add Songs...", !self.busy), main, ("About", true), ("Exit", true)]) {
            Some(0) => {
                if let Some(p) = rfd::FileDialog::new().add_filter("Audio", AUDIO_EXTENSIONS).pick_files() {
                    self.add_paths(p);
                }
            }
            Some(1) => {
                if self.busy {
                    self.cancel.store(true, Ordering::SeqCst);
                    self.status = "Cancelling...".into();
                } else {
                    self.start(ctx);
                }
            }
            Some(2) => {
                self.show_about = true;
                self.models_size = None;
            }
            Some(3) => ctx.send_viewport_cmd(egui::ViewportCommand::Close),
            _ => {}
        }
        ui.add_space(10.0);
        ui.separator();
    }

    fn listen_ui(&mut self, ui: &mut egui::Ui, ctx: &egui::Context) {
        theme::label(ui, "Now Playing:");
        if self.results.is_empty() {
            theme::field_frame().show(ui, |ui| {
                ui.set_width(ui.available_width());
                ui.label(egui::RichText::new("Separated songs appear here - play them and set the volume of each part.").color(theme::STEEL_DIM));
            });
            return;
        }
        let total_mem: usize = self.results.iter().map(|t| t.memory()).sum();
        ui.horizontal(|ui| {
            let current = self.selected.and_then(|i| self.results.get(i));
            let text = current.map(|t| format!("{}  [{}]", t.name, fmt_time(t.duration()))).unwrap_or_default();
            let mut pick = None;
            let full_name = current.map(|t| t.name.clone()).unwrap_or_default();
            // a fixed width, so a long name is cut short instead of pushing Remove off the window
            let combo_w = ui.available_width() - 96.0;
            ui.allocate_ui(egui::vec2(combo_w, 24.0), |ui| {
                ui.set_max_width(combo_w);
                let combo = egui::ComboBox::from_id_salt("result").width(combo_w).truncate().selected_text(text).show_ui(ui, |ui| {
                    ui.set_max_width(combo_w);
                    ui.style_mut().wrap_mode = Some(egui::TextWrapMode::Truncate);
                    for (i, t) in self.results.iter().enumerate() {
                        if ui.selectable_label(Some(i) == self.selected, format!("{}  [{}]", t.name, fmt_time(t.duration()))).on_hover_text(&t.name).clicked() {
                            pick = Some(i);
                        }
                    }
                });
                combo.response.on_hover_text(full_name);
            });
            if let Some(i) = pick {
                if Some(i) != self.selected {
                    self.select(i);
                }
            }
            if ui.add(egui::Button::new("Remove").min_size(egui::vec2(88.0, 24.0))).on_hover_text(format!("Free its memory (all songs use {})", mb(total_mem))).clicked() {
                self.remove_selected();
            }
        });
        let Some(track) = self.player.track() else { return };

        // transport
        ui.add_space(2.0);
        ui.horizontal(|ui| {
            let playing = self.player.is_playing();
            let label = if playing { "⏸ Pause" } else { "▶ Play" };
            if ui.add(egui::Button::new(egui::RichText::new(label).size(15.0).strong()).min_size(egui::vec2(96.0, 28.0))).clicked() {
                if playing { self.player.pause() } else { self.player.play() }
            }
            if ui.add(egui::Button::new(egui::RichText::new("■").size(15.0)).min_size(egui::vec2(34.0, 28.0))).on_hover_text("Stop").clicked() {
                self.player.pause();
                self.player.seek(0.0);
            }
            let dur = track.duration();
            let mut pos = self.player.position().min(dur);
            ui.label(egui::RichText::new(fmt_time(pos)).monospace());
            ui.spacing_mut().slider_width = (ui.available_width() - 52.0).max(80.0);
            if ui.add(egui::Slider::new(&mut pos, 0.0..=dur).show_value(false)).changed() {
                self.player.seek(pos);
            }
            ui.label(egui::RichText::new(fmt_time(dur)).monospace());
        });
        if let Some(err) = &self.player.error {
            ui.colored_label(theme::WARN, format!("Can't play audio: {err}"));
        }
        ui.add_space(4.0);

        // volumes
        let mut changed = false;
        theme::label(ui, "Volume:");
        theme::field_frame().show(ui, |ui| {
            ui.set_width(ui.available_width());
            let name_w = 120.0;
            for label in &track.labels {
                ui.horizontal(|ui| {
                    ui.allocate_ui_with_layout(egui::vec2(name_w, 22.0), egui::Layout::left_to_right(egui::Align::Center), |ui| {
                        ui.set_min_width(name_w);
                        ui.label(egui::RichText::new(label).color(theme::LABEL));
                    });
                    let mut v = self.volume(label);
                    ui.spacing_mut().slider_width = (ui.available_width() - 160.0).max(80.0);
                    let resp = ui.add(egui::Slider::new(&mut v, 0.0..=100.0).suffix("%").step_by(1.0).fixed_decimals(0));
                    if resp.changed() {
                        self.settings.volumes.insert(label.clone(), v);
                        changed = true;
                    }
                    let muted = v == 0.0;
                    if ui.add(egui::Button::new(if muted { "Unmute" } else { "Mute" }).min_size(egui::vec2(64.0, 20.0))).clicked() {
                        self.settings.volumes.insert(label.clone(), if muted { 100.0 } else { 0.0 });
                        changed = true;
                    }
                });
            }
        });
        let has_vocals = track.labels.iter().any(|l| l == "Vocals");
        let mut presets: Vec<(&str, f32, f32)> = vec![("Original", 100.0, 100.0)];
        if has_vocals {
            presets.extend([("Karaoke", 0.0, 100.0), ("Vocals Only", 100.0, 0.0), ("Quiet Vocals", 20.0, 80.0)]);
        }
        ui.add_space(2.0);
        let labels: Vec<(&str, bool)> = presets.iter().map(|p| (p.0, true)).collect();
        if let Some(i) = theme::button_row(ui, &labels) {
            let (_, vocals, others) = presets[i];
            for l in &track.labels {
                self.settings.volumes.insert(l.clone(), if l == "Vocals" { vocals } else { others });
            }
            changed = true;
        }
        if changed {
            self.apply_volumes();
        }
        ui.add_space(4.0);
        let busy = self.exporting.load(Ordering::SeqCst);
        match theme::button_row(ui, &[("Save Mix...", !busy), ("Save Stems", !busy)]) {
            Some(0) => self.save_mix(ctx),
            Some(1) => self.save_stems(ctx),
            _ => {}
        }
        ui.add_space(6.0);
        self.lyrics_ui(ui, ctx, &track);
    }

    fn about_window(&mut self, ctx: &egui::Context) {
        let mut open = self.show_about;
        egui::Window::new(format!("About {APP_NAME}"))
            .collapsible(false)
            .resizable(false)
            .anchor(egui::Align2::CENTER_CENTER, egui::vec2(0.0, 0.0))
            .open(&mut open)
            .show(ctx, |ui| {
                ui.set_width(380.0);
                ui.label(egui::RichText::new(format!("{APP_NAME} v{}", env!("CARGO_PKG_VERSION"))).size(18.0).strong());
                ui.add_space(4.0);
                ui.label("Separates vocals from songs with the Demucs (HTDemucs) AI model, rewritten in pure Rust, and writes out the lyrics with Whisper or GigaAM.");
                ui.add_space(6.0);
                ui.label(egui::RichText::new("Credits").color(theme::ACCENT));
                ui.label("Demucs model & weights: Alexandre Défossez / Meta AI (MIT licence)");
                ui.label("Lyrics: Whisper by OpenAI, GigaAM by Sber / SaluteDevices (both MIT licence)");
                ui.label("Logo font: Russo One by Jovanny Lemonad (SIL Open Font License)");
                ui.label("Built with candle, ONNX Runtime + DirectML (Microsoft), egui, symphonia, rubato, cpal and LAME.");
                ui.add_space(6.0);
                let engine = match self.engine.try_lock().ok().and_then(|g| g.as_ref().map(|s| s.engine_now())) {
                    Some(b) => format!("Separation runs on the {}.", b.used_label()),
                    None if vocal_splitter::onnx::available() => "ONNX Runtime found: separation can use the graphics card.".to_string(),
                    None => "ONNX Runtime not found: separation uses the built-in engine.".to_string(),
                };
                ui.label(egui::RichText::new(engine).color(theme::STEEL_DIM));
                ui.label(egui::RichText::new(format!("Processor: {} threads.", rayon::current_num_threads())).color(theme::STEEL_DIM));

                // ---- downloaded models
                ui.add_space(8.0);
                ui.label(egui::RichText::new("Downloaded AI models").color(theme::ACCENT));
                let dir = cache_root();
                let size = *self.models_size.get_or_insert_with(|| folder_size(&dir));
                ui.label(if size > 0 {
                    format!("{} on this PC. They download again when needed.", size_text(size))
                } else {
                    "None on this PC right now.".to_string()
                });
                ui.add(egui::Label::new(egui::RichText::new(dir.display().to_string()).size(11.0).color(theme::STEEL_DIM)).truncate())
                    .on_hover_text(dir.display().to_string());
                ui.add_space(2.0);
                if !self.confirm_delete_models {
                    let can_delete = size > 0 && !self.busy;
                    match theme::button_row(ui, &[("Open Folder", dir.exists()), ("Delete Models...", can_delete)]) {
                        Some(0) => open_in_file_manager(&dir),
                        Some(1) => self.confirm_delete_models = true,
                        _ => {}
                    }
                    if self.busy && size > 0 {
                        ui.label(egui::RichText::new("Wait until the current job is done to delete them.").size(12.0).color(theme::STEEL_DIM));
                    }
                } else {
                    ui.colored_label(theme::WARN, format!("Delete {} of AI models? Nothing else is deleted.", size_text(size)));
                    match theme::button_row(ui, &[("Keep Them", true), ("Delete", !self.busy)]) {
                        Some(0) => self.confirm_delete_models = false,
                        Some(1) => {
                            self.delete_models();
                            self.confirm_delete_models = false;
                        }
                        _ => {}
                    }
                }
            });
        if !open {
            self.confirm_delete_models = false;
            self.models_size = None;
        }
        self.show_about = open;
    }

    /// Delete the downloaded AI models (for example before removing the app).
    fn delete_models(&mut self) {
        // unload them first: Windows won't delete files that are open
        *self.engine.lock().unwrap() = None;
        *self.lyrics_engine.lock().unwrap() = None;
        let dir = cache_root();
        let before = folder_size(&dir);
        let _ = std::fs::remove_dir_all(&dir);
        let left = folder_size(&dir);
        if left == 0 {
            self.log.push(format!("Deleted the downloaded AI models ({}).", size_text(before)));
            self.status = "AI models deleted - they download again when needed.".into();
        } else {
            self.log.push(format!("Could not delete everything in {} ({} left).", dir.display(), size_text(left)));
            self.status = "Some model files could not be deleted - see the log below.".into();
        }
        self.models_size = Some(left);
    }

    fn unsaved_songs(&self) -> usize {
        self.results.iter().filter(|t| !self.saved.contains(&t.song)).count()
    }

    fn quit_dialog(&mut self, ctx: &egui::Context) {
        let unsaved = self.unsaved_songs();
        let what = if self.busy {
            "A job is still running and will be stopped.".to_string()
        } else if unsaved == 1 {
            "1 separated song hasn't been saved and will be lost.".to_string()
        } else {
            format!("{unsaved} separated songs haven't been saved and will be lost.")
        };
        // a modal: dims the window and blocks it; Escape or a click outside = keep working
        let r = egui::Modal::new(egui::Id::new("quit"))
            .backdrop_color(Color32::from_black_alpha(190))
            .frame(egui::Frame::window(&ctx.style()).fill(theme::FIELD).stroke(egui::Stroke::new(1.0_f32, theme::STEEL)))
            .show(ctx, |ui| {
                ui.set_width(340.0);
                ui.label(egui::RichText::new(format!("Quit {APP_NAME}?")).size(16.0).strong().color(Color32::WHITE));
                ui.add_space(4.0);
                ui.label(what);
                ui.add_space(8.0);
                theme::button_row(ui, &[("Keep Working", true), ("Quit Anyway", true)])
            });
        match r.inner {
            Some(1) => {
                self.allow_close = true;
                ctx.send_viewport_cmd(egui::ViewportCommand::Close);
            }
            Some(_) => self.confirm_quit = false,
            None if r.should_close() => self.confirm_quit = false,
            None => {}
        }
    }
}

impl eframe::App for App {
    fn update(&mut self, ctx: &egui::Context, frame: &mut eframe::Frame) {
        self.poll();
        self.show_progress_outside(ctx, frame);

        // On small screens (a 768p laptop), shrink the window to fit above the taskbar.
        if !self.fitted {
            if let Some(monitor) = ctx.input(|i| i.viewport().monitor_size) {
                self.fitted = true;
                let h = ctx.input(|i| i.viewport().inner_rect.map(|r| r.height())).unwrap_or(980.0);
                let room = monitor.y - 110.0;
                if h > room && room >= 520.0 {
                    ctx.send_viewport_cmd(egui::ViewportCommand::InnerSize(egui::vec2(640.0, room)));
                    ctx.send_viewport_cmd(egui::ViewportCommand::OuterPosition(egui::pos2(((monitor.x - 640.0) / 2.0).max(0.0), 10.0)));
                }
            }
        }

        // Ask before quitting if that would stop a job or lose unsaved results.
        if ctx.input(|i| i.viewport().close_requested()) && !self.allow_close {
            if self.busy || self.unsaved_songs() > 0 {
                ctx.send_viewport_cmd(egui::ViewportCommand::CancelClose);
                self.confirm_quit = true;
            }
        }

        let dropped: Vec<PathBuf> = ctx.input(|i| i.raw.dropped_files.iter().filter_map(|f| f.path.clone()).collect());
        if !dropped.is_empty() && !self.busy {
            self.add_paths(dropped);
        }
        let hovering = ctx.input(|i| !i.raw.hovered_files.is_empty());
        if self.player.track().is_some() && !ctx.wants_keyboard_input() && ctx.input(|i| i.key_pressed(egui::Key::Space)) {
            if self.player.is_playing() { self.player.pause() } else { self.player.play() }
        }
        if self.player.is_playing() || self.busy {
            ctx.request_repaint_after(Duration::from_millis(if self.busy { 50 } else { 100 }));
        }

        egui::TopBottomPanel::bottom("log")
            .resizable(true)
            .default_height(64.0)
            .frame(egui::Frame::new().fill(theme::FIELD).inner_margin(egui::Margin::symmetric(10, 6)).stroke(egui::Stroke::new(1.0_f32, theme::STEEL_DIM)))
            .show(ctx, |ui| {
                egui::ScrollArea::vertical().stick_to_bottom(true).auto_shrink([false, false]).show(ui, |ui| {
                    for line in &self.log {
                        ui.label(egui::RichText::new(line).monospace().color(theme::ACCENT));
                    }
                });
            });

        egui::CentralPanel::default().frame(egui::Frame::new().inner_margin(egui::Margin::symmetric(14, 12))).show(ctx, |ui| {
            theme::paint_background(ui);
            egui::ScrollArea::vertical().auto_shrink([false, false]).show(ui, |ui| {
                let cw = ui.available_width() - 6.0;
                ui.set_width(cw);
                ui.set_max_width(cw);
                self.logo.show(ui);
                ui.add_space(4.0);
                theme::progress_strip(ui, self.progress, self.busy);
                ui.add_space(6.0);

                // ---- songs ----
                theme::label(ui, "Songs:");
                let mut remove = None;
                theme::field_frame().show(ui, |ui| {
                    ui.set_width(ui.available_width());
                    egui::ScrollArea::vertical().id_salt("songs").max_height(96.0).auto_shrink([false, true]).show(ui, |ui| {
                        if self.files.is_empty() {
                            ui.add_space(10.0);
                            ui.vertical_centered(|ui| {
                                ui.label(egui::RichText::new("Drag & drop songs or folders here").color(theme::STEEL_DIM));
                            });
                            ui.add_space(10.0);
                        }
                        for (i, f) in self.files.iter().enumerate() {
                            ui.horizontal(|ui| {
                                if ui.add_enabled(!self.busy, egui::Button::new("x").small()).on_hover_text("Remove").clicked() {
                                    remove = Some(i);
                                }
                                // truncated, so a long name can't push the layout past the window edge
                                let name = f.file_name().map(|n| n.to_string_lossy().into_owned()).unwrap_or_default();
                                ui.add(egui::Label::new(name).truncate()).on_hover_text(f.display().to_string());
                            });
                        }
                    });
                });
                if let Some(i) = remove {
                    self.files.remove(i);
                    self.refresh_status();
                }

                let has_results = !self.results.is_empty();
                if !has_results {
                    self.settings_ui(ui);
                }
                self.status_ui(ui, ctx);

                // ---- listening ----
                self.listen_ui(ui, ctx);
                // Once there are results, they come first and the settings fold away below.
                if has_results {
                    ui.add_space(8.0);
                    egui::CollapsingHeader::new(egui::RichText::new("Settings").color(theme::LABEL).size(14.0))
                        .id_salt("settings")
                        .default_open(false)
                        .show(ui, |ui| self.settings_ui(ui));
                }
                ui.add_space(6.0);
            });
        });

        self.about_window(ctx);
        if self.confirm_quit {
            self.quit_dialog(ctx);
        }

        if hovering && !self.busy {
            let screen = ctx.content_rect();
            let painter = ctx.layer_painter(egui::LayerId::new(egui::Order::Foreground, egui::Id::new("drop")));
            painter.rect_filled(screen, 0.0, Color32::from_black_alpha(170));
            painter.rect_stroke(screen.shrink(12.0), 0.0, egui::Stroke::new(2.0_f32, theme::STEEL), egui::StrokeKind::Inside);
            painter.text(screen.center(), egui::Align2::CENTER_CENTER, "DROP SONGS TO ADD THEM", egui::FontId::proportional(24.0), Color32::WHITE);
        }
    }

    fn on_exit(&mut self, _gl: Option<&eframe::glow::Context>) {
        self.cancel.store(true, Ordering::SeqCst);
        self.player.pause();
        save_settings(&self.settings);
    }
}

fn log_dir() -> PathBuf {
    dirs::data_local_dir().unwrap_or_else(std::env::temp_dir).join("VocalSplitter")
}

/// Shows an error box (the app has no console window on Windows, so errors
/// would otherwise be invisible) and writes it to a log file.
fn show_error(msg: &str) {
    let dir = log_dir();
    let _ = std::fs::create_dir_all(&dir);
    let log = dir.join("error.log");
    let _ = std::fs::write(&log, msg);
    rfd::MessageDialog::new()
        .set_level(rfd::MessageLevel::Error)
        .set_title(APP_NAME)
        .set_description(format!("{msg}\n\n(This message was also saved to {})", log.display()))
        .set_buttons(rfd::MessageButtons::Ok)
        .show();
}

fn main() {
    std::panic::set_hook(Box::new(|info| {
        let msg = format!(
            "{APP_NAME} {} crashed.\n\n{info}\n\nSystem: {} {}, {} CPU threads.",
            env!("CARGO_PKG_VERSION"),
            std::env::consts::OS,
            std::env::consts::ARCH,
            std::thread::available_parallelism().map(|n| n.get()).unwrap_or(0)
        );
        eprintln!("{msg}");
        show_error(&msg);
    }));

    let initial: Vec<PathBuf> = std::env::args_os().skip(1).map(PathBuf::from).collect();
    // OpenGL first; if that fails, restart this program with Direct3D/Vulkan (wgpu).
    // (A process can only open one event loop, hence the restart.)
    let fallback = std::env::var("VS_RENDERER").map(|v| v == "wgpu").unwrap_or(false);
    let renderer = if fallback { eframe::Renderer::Wgpu } else { eframe::Renderer::Glow };
    let options = eframe::NativeOptions {
        renderer,
        viewport: egui::ViewportBuilder::default()
            .with_title(APP_NAME)
            .with_inner_size([640.0, 980.0])
            .with_min_inner_size([520.0, 520.0])
            .with_drag_and_drop(true),
        ..Default::default()
    };
    let files = initial.clone();
    let Err(e) = eframe::run_native(APP_NAME, options, Box::new(move |cc| Ok(Box::new(App::new(cc, files))))) else {
        return;
    };
    eprintln!("{renderer:?} renderer failed: {e}");
    if !fallback {
        if let Ok(exe) = std::env::current_exe() {
            let started = std::process::Command::new(exe)
                .args(&initial)
                .env("VS_RENDERER", "wgpu")
                .env("VS_FIRST_ERROR", e.to_string())
                .spawn();
            if started.is_ok() {
                return;
            }
        }
    }
    let first = std::env::var("VS_FIRST_ERROR").unwrap_or_default();
    show_error(&format!(
        "{APP_NAME} could not open its window - no graphics renderer worked.\n\n\
         OpenGL: {}\nDirect3D/Vulkan: {e}\n\n\
         Updating the graphics card driver (from the NVIDIA, AMD or Intel website) usually fixes this.\n\
         The command-line version (vocal-splitter-cli.exe) works without graphics.",
        if first.is_empty() { "(not tried)".to_string() } else { first }
    ));
}
