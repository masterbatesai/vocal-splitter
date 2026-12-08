//! Lyrics transcription with OpenAI's Whisper, run on the separated vocals.
//!
//! The decoding follows openai-whisper's `transcribe()`: 30 s windows, timestamp
//! tokens, temperature fallback for repetitive or unlikely text, and skipping
//! windows the model thinks have no speech. On top of that, stretches where the
//! vocals stem is silent are skipped, which avoids most made-up text during
//! instrumental parts.

mod consts;
pub mod mel;
pub mod model;
pub mod tokenizer;

use std::fs;
use std::io::Write;
use std::path::{Path, PathBuf};

use anyhow::{anyhow, Context, Result};
use candle_core::{DType, Device, Tensor};
use candle_nn::VarBuilder;
use rand::{rngs::StdRng, Rng, SeedableRng};

pub use consts::LANGUAGES;
use mel::{HOP, N_FRAMES, SAMPLE_RATE};
use model::{Config, Whisper};
use tokenizer::{Tokenizer, BLANK};

use crate::apply::{Cancelled, Planar};

/// The lyrics models offered: (id, label, HuggingFace repo, approximate download in MB, description).
pub const LYRICS_MODELS: &[(&str, &str, &str, u32, &str)] = &[
    ("accurate", "Accurate text (slower)", "openai/whisper-large-v3-turbo", 1620, "Whisper large-v3-turbo: fewest misheard words. Uses about 4 GB of memory."),
    ("fast", "Fast text (quicker)", "openai/whisper-small", 970, "Whisper small: several times faster, more misheard words. Uses about 1.5 GB of memory."),
];

const SAMPLE_LEN: usize = 224;
const TEMPERATURES: [f32; 6] = [0.0, 0.2, 0.4, 0.6, 0.8, 1.0];
const COMPRESSION_RATIO_THRESHOLD: f32 = 2.4;
const SONG_COMPRESSION_RATIO_THRESHOLD: f32 = 3.0;
const LOGPROB_THRESHOLD: f32 = -1.0;
const NO_SPEECH_THRESHOLD: f32 = 0.6;
/// first timestamp of a window may be at most 1.0 s
const MAX_INITIAL_TIMESTAMP_INDEX: u32 = 50;
/// seconds per timestamp token
const TIME_PRECISION: f64 = 0.02;

#[derive(Clone, Debug, PartialEq)]
pub struct Segment {
    pub start: f64,
    pub end: f64,
    pub text: String,
}

#[derive(Clone, Debug, Default)]
pub struct Lyrics {
    /// language code, e.g. "en"
    pub language: String,
    /// id of the lyrics model that wrote it
    pub model: String,
    pub segments: Vec<Segment>,
}

impl Lyrics {
    pub fn language_name(&self) -> &'static str {
        language_name(&self.language)
    }
}

pub fn language_name(code: &str) -> &'static str {
    LANGUAGES.iter().find(|l| l.0 == code).map(|l| l.1).unwrap_or("Unknown")
}

/// "Accurate" or "Fast"
pub fn model_short_name(id: &str) -> &'static str {
    model_label(id).split(' ').next().unwrap_or("")
}

pub fn model_label(id: &str) -> &'static str {
    LYRICS_MODELS.iter().find(|m| m.0 == id).map(|m| m.1).unwrap_or(LYRICS_MODELS[0].1)
}

/// Download the model's files if needed; returns its folder.
pub fn ensure_model(id: &str, progress: &mut dyn FnMut(u64, u64) -> bool) -> Result<PathBuf> {
    let (_, _, repo, size_mb, _) = *LYRICS_MODELS.iter().find(|m| m.0 == id).ok_or_else(|| anyhow!("unknown lyrics model '{id}'"))?;
    let dir = crate::hub::cache_root().join(format!("whisper-{id}"));
    fs::create_dir_all(&dir).with_context(|| format!("creating {}", dir.display()))?;
    let config = dir.join("config.json");
    if !config.exists() {
        crate::hub::download(repo, "config.json", &config, &mut |_, _| true)?;
    }
    let weights = dir.join("model.safetensors");
    if !weights.exists() {
        let guess = size_mb as u64 * 1_000_000;
        crate::hub::download(repo, "model.safetensors", &weights, &mut |d, t| progress(d, if t > 0 { t } else { guess }))?;
    }
    Ok(dir)
}

pub struct Transcriber {
    pub id: String,
    model: Whisper,
    tok: Tokenizer,
    suppress: Vec<u32>,
}

/// Decoding settings; the defaults are what the app uses.
#[derive(Clone, Debug)]
pub struct Settings {
    pub temperatures: Vec<f32>,
    /// skip stretches where the vocals are silent
    pub skip_silence: bool,
    /// drop empty lines and lines over silent vocals
    pub clean_up: bool,
    /// changes for songs over plain openai-whisper decoding: don't skip windows
    /// with singing, continue after the last line, second pass over missed singing
    pub song_mode: bool,
}

impl Default for Settings {
    fn default() -> Self {
        Self { temperatures: TEMPERATURES.to_vec(), skip_silence: true, clean_up: true, song_mode: true }
    }
}

struct Window {
    segments: Vec<Segment>,
    /// mel frames to move on
    advance: usize,
}

struct Decoded {
    tokens: Vec<u32>,
    avg_logprob: f32,
    no_speech_prob: f32,
    compression_ratio: f32,
}

impl Transcriber {
    /// Load a model by id (downloading it the first time), or from `model_dir`.
    pub fn load(id: &str, model_dir: Option<&Path>, progress: &mut dyn FnMut(u64, u64) -> bool) -> Result<Self> {
        let dir = match model_dir {
            Some(d) => d.to_path_buf(),
            None => ensure_model(id, progress)?,
        };
        let cfg_text = fs::read_to_string(dir.join("config.json")).with_context(|| format!("reading {}", dir.join("config.json").display()))?;
        let config: Config = serde_json::from_str(&cfg_text).context("parsing the Whisper config.json")?;
        let tok = Tokenizer::new(config.vocab_size)?;
        let weights = dir.join("model.safetensors");
        // SAFETY: the file is only read; it is not changed while mapped.
        let vb = unsafe { VarBuilder::from_mmaped_safetensors(&[&weights], DType::F32, &Device::Cpu) }
            .with_context(|| format!("reading {}", weights.display()))?;
        let model = Whisper::load(vb, config).with_context(|| format!("loading the lyrics model from {}", weights.display()))?;
        let mut suppress: Vec<u32> = consts::NON_SPEECH_TOKENS.to_vec();
        suppress.extend([tok.transcribe, tok.translate, tok.sot, tok.sot_prev, tok.sot_lm, tok.no_speech]);
        Ok(Self { id: id.to_string(), model, tok, suppress })
    }

    pub fn multilingual_languages(&self) -> &'static [(&'static str, &'static str)] {
        &LANGUAGES[..self.tok.n_languages]
    }

    /// Transcribe the lyrics from a vocals track. `language`: a code like "en",
    /// or None to detect it. `progress` gets a fraction and returns false to cancel.
    pub fn transcribe(
        &mut self,
        vocals: &Planar,
        samplerate: usize,
        language: Option<&str>,
        progress: &mut dyn FnMut(f32) -> bool,
        log: &mut dyn FnMut(&str),
    ) -> Result<Lyrics> {
        self.transcribe_with(vocals, samplerate, language, &Settings::default(), progress, log)
    }

    pub fn transcribe_with(
        &mut self,
        vocals: &Planar,
        samplerate: usize,
        language: Option<&str>,
        settings: &Settings,
        progress: &mut dyn FnMut(f32) -> bool,
        log: &mut dyn FnMut(&str),
    ) -> Result<Lyrics> {
        let mono = to_mono_16k(vocals, samplerate)?;
        let voiced = if settings.skip_silence { voice_activity(&mono) } else { vec![true; mono.len() / HOP] };
        let content_frames = mono.len() / HOP;
        let Some(first) = voiced.iter().position(|&v| v) else {
            log("No singing found in the vocals.");
            return Ok(Lyrics { language: language.unwrap_or("en").to_string(), model: self.id.clone(), segments: vec![] });
        };
        let n_mels = self.model.config.num_mel_bins;
        let (mel, n_frames) = mel::log_mel(&mono, n_mels);
        let window_tensor = |seek: usize| -> Result<Tensor> {
            let len = N_FRAMES.min(content_frames.saturating_sub(seek));
            Ok(Tensor::from_vec(mel::window(&mel, n_mels, n_frames, seek, len), (1, n_mels, N_FRAMES), &Device::Cpu)?)
        };
        // rough work estimate for the progress bar, in 30 s windows to encode
        // (detecting the language costs about one window)
        let mut total = (content_frames.saturating_sub(first) as f32 / N_FRAMES as f32).max(1.0);
        let mut done = 0f32;
        if language.is_none() {
            total += 1.0;
            done = 1.0;
        }

        // ---- language
        let lang_token = match language {
            Some(code) => self.tok.language_token(code).ok_or_else(|| anyhow!("this model doesn't know the language '{code}'"))?,
            None => {
                // the 30 s window with the most singing
                let mut best = (first, 0usize);
                let mut s = first;
                while s < content_frames {
                    let n = voiced[s..(s + N_FRAMES).min(voiced.len())].iter().filter(|&&v| v).count();
                    if n > best.1 {
                        best = (s, n);
                    }
                    s += 100;
                }
                let xa = self.model.encode(&window_tensor(best.0)?)?;
                self.model.set_audio(&xa)?;
                let logits = self.model.decode(&[self.tok.sot])?.get(0)?.to_vec1::<f32>()?;
                let langs = self.tok.language_tokens();
                let t = langs.clone().max_by(|&a, &b| logits[a as usize].total_cmp(&logits[b as usize])).unwrap();
                let code = self.tok.language_code(t).unwrap();
                log(&format!("Language: {} (detected)", language_name(code)));
                t
            }
        };
        let lang_code = self.tok.language_code(lang_token).unwrap().to_string();
        if !progress(done / total) {
            return Err(Cancelled.into());
        }

        // ---- windows
        let song = settings.song_mode;
        let mut segments: Vec<Segment> = Vec::new();
        let mut seek = 0usize;
        while seek < content_frames {
            // jump over silence in the vocals
            let Some(next) = voiced[seek..].iter().position(|&v| v).map(|i| seek + i) else { break };
            if next > seek + 50 {
                seek = next - 20;
            }
            let segment_size = N_FRAMES.min(content_frames - seek);
            let xa = self.model.encode(&window_tensor(seek)?)?;
            self.model.set_audio(&xa)?;
            let w = self.decode_window(seek, segment_size, lang_token, settings, &voiced)?;
            done += segment_size as f32 / N_FRAMES as f32;
            if !progress((done / total).min(0.99)) {
                return Err(Cancelled.into());
            }
            for s in &w.segments {
                if !s.text.is_empty() {
                    log(&format!("[{}] {}", lrc_time(s.start), s.text));
                }
            }
            segments.extend(w.segments);
            seek += w.advance;
        }

        // ---- second pass: singing that no line covers (Whisper sometimes stops
        // early in a window or skips a passage), transcribed again on its own
        if song {
            let gaps = uncovered_singing(&voiced, &segments, content_frames);
            if !gaps.is_empty() {
                log(&format!("Checking {} part(s) with singing but no lyrics yet...", gaps.len()));
            }
            for (a, b) in gaps {
                let seek = a.saturating_sub(20);
                let segment_size = N_FRAMES.min(content_frames - seek);
                let xa = self.model.encode(&window_tensor(seek)?)?;
                self.model.set_audio(&xa)?;
                let w = self.decode_window(seek, segment_size, lang_token, settings, &voiced)?;
                let (ga, gb) = (a as f64 / 100.0 - 0.5, b as f64 / 100.0 + 0.5);
                let mut added = 0;
                for s in w.segments {
                    let mid = (s.start + s.end) / 2.0;
                    if mid >= ga && mid <= gb && !s.text.is_empty() {
                        log(&format!("[{}] {}", lrc_time(s.start), s.text));
                        segments.push(s);
                        added += 1;
                    }
                }
                let _ = added;
                if !progress((done / total).min(0.99)) {
                    return Err(Cancelled.into());
                }
            }
            segments.sort_by(|x, y| x.start.total_cmp(&y.start));
        }

        if !settings.clean_up {
            return Ok(Lyrics { language: lang_code, model: self.id.clone(), segments });
        }
        // ---- clean up: empty or symbol-only lines, and lines over silent vocals
        let dur = mono.len() as f64 / SAMPLE_RATE as f64;
        segments.retain(|s| s.text.chars().any(|c| c.is_alphanumeric()));
        segments.retain(|s| {
            let fake = is_known_hallucination(&s.text);
            if fake {
                log(&format!("Removed a line the model made up: \"{}\"", s.text));
            }
            !fake
        });
        segments.retain(|s| {
            let a = ((s.start * 100.0) as usize).min(voiced.len());
            let b = ((s.end * 100.0).ceil() as usize).clamp(a, voiced.len());
            b > a && voiced[a..b].iter().filter(|&&v| v).count() * 5 >= b - a
        });
        for s in segments.iter_mut() {
            s.end = s.end.min(dur).max(s.start);
        }
        if settings.song_mode {
            segments = segments.into_iter().flat_map(split_sentences).collect();
        }
        Ok(Lyrics { language: lang_code, model: self.id.clone(), segments })
    }

    /// Decode the window at `seek` (its audio already set on the model): the
    /// lines found, and how far to move on.
    fn decode_window(&mut self, seek: usize, segment_size: usize, lang: u32, settings: &Settings, voiced: &[bool]) -> Result<Window> {
        let song = settings.song_mode;
        let r = self.decode_with_fallback(lang, &settings.temperatures, song)?;
        let window_end = (seek + segment_size).min(voiced.len());
        let singing = |a: usize, b: usize| voiced[a.min(window_end)..b.min(window_end)].iter().filter(|&&v| v).count();
        if std::env::var_os("VS_LYRICS_DEBUG").is_some() {
            eprintln!(
                "  window {:.1}s: no_speech {:.2} logprob {:.2} compression {:.2} tokens {}",
                seek as f64 / 100.0, r.no_speech_prob, r.avg_logprob, r.compression_ratio, r.tokens.len()
            );
        }
        if r.no_speech_prob > NO_SPEECH_THRESHOLD && r.avg_logprob <= LOGPROB_THRESHOLD {
            // Whisper thinks there's no speech. Over music, sung parts often get
            // this too, so in songs trust the vocals track when it clearly has singing.
            let n = singing(seek, window_end);
            if !song || n < 300 || n * 4 < segment_size {
                return Ok(Window { segments: vec![], advance: segment_size });
            }
        }
        let tb = self.tok.timestamp_begin;
        let toks = &r.tokens;
        let time_offset = (seek * HOP) as f64 / SAMPLE_RATE as f64;
        let is_ts: Vec<bool> = toks.iter().map(|&t| t >= tb).collect();
        let single_ending = is_ts.len() >= 2 && !is_ts[is_ts.len() - 2] && is_ts[is_ts.len() - 1];
        let mut slices: Vec<usize> = (1..toks.len()).filter(|&i| is_ts[i - 1] && is_ts[i]).collect();
        let mut segments = Vec::new();
        let advance;
        if !slices.is_empty() {
            if single_ending {
                slices.push(toks.len());
            }
            let mut last = 0;
            for &cur in &slices {
                let s = &toks[last..cur];
                let start = time_offset + (s[0].saturating_sub(tb)) as f64 * TIME_PRECISION;
                let end = time_offset + (s[s.len() - 1].saturating_sub(tb)) as f64 * TIME_PRECISION;
                segments.push(Segment { start, end, text: self.tok.decode(s).trim().to_string() });
                last = cur;
            }
            let last_ts = (toks[toks.len() - 1].saturating_sub(tb) as usize) * 2;
            advance = if single_ending {
                // openai-whisper moves on by the whole window here. In songs, only
                // do that if there's no more singing after the last line; otherwise
                // continue from the end of the last line, so later lines aren't lost.
                if song && last_ts >= 100 && singing(seek + last_ts, window_end) >= 200 {
                    last_ts
                } else {
                    segment_size
                }
            } else {
                (toks[last - 1].saturating_sub(tb) as usize) * 2
            };
        } else {
            let mut duration = segment_size as f64 * HOP as f64 / SAMPLE_RATE as f64;
            if let Some(&t) = toks.iter().rev().find(|&&t| t >= tb) {
                if t != tb {
                    duration = (t - tb) as f64 * TIME_PRECISION;
                }
            }
            segments.push(Segment { start: time_offset, end: time_offset + duration, text: self.tok.decode(toks).trim().to_string() });
            advance = segment_size;
        }
        if song && r.no_speech_prob > NO_SPEECH_THRESHOLD {
            // When Whisper thinks there's no speech, a word or two on its own is
            // almost always made up ("you", "Thank you.").
            segments.retain(|s| s.text.split_whitespace().count() >= 3);
        }
        Ok(Window { segments, advance: if advance == 0 { segment_size } else { advance } })
    }

    fn decode_with_fallback(&mut self, lang: u32, temperatures: &[f32], song: bool) -> Result<Decoded> {
        // Song lyrics repeat (choruses), so text has to repeat more before it
        // counts as the model being stuck in a loop.
        let max_ratio = if song { SONG_COMPRESSION_RATIO_THRESHOLD } else { COMPRESSION_RATIO_THRESHOLD };
        let mut tries: Vec<Decoded> = Vec::new();
        for (i, &t) in temperatures.iter().enumerate() {
            let r = self.decode(lang, t, i as u64)?;
            let mut fallback = r.compression_ratio > max_ratio || r.avg_logprob < LOGPROB_THRESHOLD;
            if r.no_speech_prob > NO_SPEECH_THRESHOLD && r.avg_logprob < LOGPROB_THRESHOLD {
                fallback = false; // silence: don't retry
            }
            tries.push(r);
            if !fallback {
                return Ok(tries.pop().unwrap());
            }
        }
        if !song {
            return Ok(tries.pop().unwrap()); // openai-whisper keeps the last try
        }
        // None was good: keep the most likely one that isn't a loop. Random
        // sampling at high temperatures tends to drop and garble lines.
        let best = (0..tries.len())
            .filter(|&i| tries[i].compression_ratio <= max_ratio)
            .max_by(|&a, &b| tries[a].avg_logprob.total_cmp(&tries[b].avg_logprob))
            .unwrap_or(0);
        Ok(tries.swap_remove(best))
    }

    fn decode(&mut self, lang: u32, temperature: f32, seed: u64) -> Result<Decoded> {
        let tok = &self.tok;
        let prompt = [tok.sot, lang, tok.transcribe];
        self.model.reset_tokens();
        let first = self.model.decode(&prompt)?;
        let no_speech_prob = softmax(&first.get(0)?.to_vec1::<f32>()?)[self.tok.no_speech as usize];
        let mut logits = first.get(prompt.len() - 1)?.to_vec1::<f32>()?;
        let mut rng = StdRng::seed_from_u64(seed);
        let mut out: Vec<u32> = Vec::new();
        let mut sum_logprob = 0f32;
        let max_ctx = self.model.config.max_target_positions;
        for _ in 0..SAMPLE_LEN {
            self.apply_filters(&mut logits, &out);
            let lp = log_softmax(&logits);
            let next = if temperature == 0.0 {
                argmax(&logits)
            } else {
                let p = softmax(&logits.iter().map(|x| x / temperature).collect::<Vec<_>>());
                sample(&p, &mut rng)
            };
            sum_logprob += lp[next as usize];
            if next == self.tok.eot || prompt.len() + out.len() + 1 >= max_ctx {
                break;
            }
            out.push(next);
            logits = self.model.decode_last(&[next])?;
        }
        let text = self.tok.decode(&out);
        Ok(Decoded {
            avg_logprob: sum_logprob / (out.len() + 1) as f32,
            compression_ratio: compression_ratio(&text),
            tokens: out,
            no_speech_prob,
        })
    }

    /// SuppressBlank, SuppressTokens and ApplyTimestampRules from openai-whisper.
    fn apply_filters(&self, logits: &mut [f32], sampled: &[u32]) {
        let tok = &self.tok;
        let ninf = f32::NEG_INFINITY;
        if sampled.is_empty() {
            logits[BLANK as usize] = ninf;
            logits[tok.eot as usize] = ninf;
        }
        for &t in &self.suppress {
            logits[t as usize] = ninf;
        }
        let tb = tok.timestamp_begin as usize;
        logits[tok.no_timestamps as usize] = ninf;
        let n = sampled.len();
        let last_ts = n >= 1 && sampled[n - 1] as usize >= tb;
        let penult_ts = n < 2 || sampled[n - 2] as usize >= tb;
        if last_ts {
            if penult_ts {
                logits[tb..].fill(ninf);
            } else {
                logits[..tok.eot as usize].fill(ninf);
            }
        }
        if let Some(&last) = sampled.iter().rev().find(|&&t| t as usize >= tb) {
            let limit = if last_ts && !penult_ts { last as usize } else { last as usize + 1 };
            let end = limit.min(logits.len());
            logits[tb..end].fill(ninf);
        }
        if n == 0 {
            logits[..tb].fill(ninf);
            let last_allowed = tb + MAX_INITIAL_TIMESTAMP_INDEX as usize;
            if last_allowed + 1 < logits.len() {
                logits[last_allowed + 1..].fill(ninf);
            }
        }
        // if the timestamps together are more likely than any text token, force a timestamp
        let lp = log_softmax(logits);
        let ts = logsumexp(&lp[tb..]);
        let text_max = lp[..tb].iter().cloned().fold(ninf, f32::max);
        if ts > text_max {
            logits[..tb].fill(ninf);
        }
    }
}

/// Text Whisper is known to invent where there's no speech: subtitle credits and
/// video sign-offs it learned from internet videos (for example
/// "Субтитры сделал DimaTorzok" or "Thanks for watching!").
pub fn is_known_hallucination(text: &str) -> bool {
    let t = text.to_lowercase();
    // anywhere in the line
    const CONTAINS: &[&str] = &[
        "dimatorzok",
        "amara.org",
        "субтитры сделал",
        "субтитры создавал",
        "субтитры делал",
        "субтитры подготовил",
        "редактор субтитров",
        "корректор а.",
        "thanks for watching",
        "thank you for watching",
        "спасибо за просмотр",
        "подписывайтесь на канал",
        "izlediğiniz için teşekkür",
        "altyazı m.k",
        "altyazılar",
        "untertitel",
        "sous-titres",
        "sottotitoli",
        "napisy stworzone",
        "ご視聴ありがとうございました",
        "字幕由",
        "字幕志愿者",
        "mbc 뉴스",
    ];
    if CONTAINS.iter().any(|p| t.contains(p)) {
        return true;
    }
    // the whole line, ignoring punctuation
    let bare: String = t.chars().filter(|c| c.is_alphanumeric() || c.is_whitespace()).collect();
    const WHOLE: &[&str] = &["продолжение следует", "to be continued", "please subscribe", "subscribe to my channel"];
    WHOLE.contains(&bare.split_whitespace().collect::<Vec<_>>().join(" ").as_str())
}

fn argmax(x: &[f32]) -> u32 {
    let mut best = 0;
    for (i, &v) in x.iter().enumerate() {
        if v > x[best] {
            best = i;
        }
    }
    best as u32
}

fn logsumexp(x: &[f32]) -> f32 {
    let m = x.iter().cloned().fold(f32::NEG_INFINITY, f32::max);
    if m == f32::NEG_INFINITY {
        return m;
    }
    m + x.iter().map(|v| ((v - m) as f64).exp()).sum::<f64>().ln() as f32
}

fn log_softmax(x: &[f32]) -> Vec<f32> {
    let l = logsumexp(x);
    x.iter().map(|v| v - l).collect()
}

fn softmax(x: &[f32]) -> Vec<f32> {
    log_softmax(x).into_iter().map(f32::exp).collect()
}

fn sample(p: &[f32], rng: &mut StdRng) -> u32 {
    let r: f32 = rng.random::<f32>() * p.iter().sum::<f32>();
    let mut acc = 0f32;
    for (i, &v) in p.iter().enumerate() {
        acc += v;
        if acc >= r && v > 0.0 {
            return i as u32;
        }
    }
    argmax(p)
}

fn compression_ratio(text: &str) -> f32 {
    let b = text.as_bytes();
    if b.is_empty() {
        return 0.0;
    }
    let mut enc = flate2::write::ZlibEncoder::new(Vec::new(), flate2::Compression::default());
    enc.write_all(b).unwrap();
    let z = enc.finish().unwrap();
    b.len() as f32 / z.len() as f32
}

fn to_mono_16k(chans: &Planar, samplerate: usize) -> Result<Vec<f32>> {
    let n = chans.first().map(|c| c.len()).unwrap_or(0);
    let k = chans.len().max(1) as f32;
    let mono: Vec<f32> = (0..n).map(|i| chans.iter().map(|c| c[i]).sum::<f32>() / k).collect();
    if samplerate == SAMPLE_RATE {
        return Ok(mono);
    }
    Ok(crate::audio::resample(&vec![mono], samplerate, SAMPLE_RATE)?.remove(0))
}

/// Which 10 ms frames have singing, from the loudness of the vocals stem.
pub fn voice_activity(audio: &[f32]) -> Vec<bool> {
    let n = audio.len() / HOP;
    let db: Vec<f32> = (0..n)
        .map(|f| {
            // 30 ms window centred on the frame
            let a = (f * HOP).saturating_sub(HOP);
            let b = ((f + 2) * HOP).min(audio.len());
            let e = audio[a..b].iter().map(|x| x * x).sum::<f32>() / (b - a).max(1) as f32;
            10.0 * (e + 1e-12).log10()
        })
        .collect();
    let mut loud: Vec<f32> = db.iter().cloned().filter(|&d| d > -70.0).collect();
    if loud.is_empty() {
        return vec![false; n];
    }
    loud.sort_by(|a, b| a.total_cmp(b));
    let reference = loud[((loud.len() - 1) as f32 * 0.95) as usize];
    let threshold = (reference - 30.0).max(-55.0);
    let raw: Vec<bool> = db.iter().map(|&d| d > threshold).collect();
    // widen by 0.25 s each side, then fill gaps shorter than 0.5 s
    let mut v = vec![false; n];
    for (i, _) in raw.iter().enumerate().filter(|(_, &r)| r) {
        for j in i.saturating_sub(25)..(i + 26).min(n) {
            v[j] = true;
        }
    }
    let mut i = 0;
    while i < n {
        if !v[i] {
            let start = i;
            while i < n && !v[i] {
                i += 1;
            }
            if start > 0 && i < n && i - start < 50 {
                v[start..i].fill(true);
            }
        } else {
            i += 1;
        }
    }
    v
}

/// One line per sentence: Whisper often puts two sung lines in one segment
/// ("Line one. Line two."). The time is shared out by length.
fn split_sentences(s: Segment) -> Vec<Segment> {
    let chars: Vec<char> = s.text.chars().collect();
    let mut parts: Vec<String> = Vec::new();
    let mut cur = String::new();
    for (i, &c) in chars.iter().enumerate() {
        cur.push(c);
        let end_mark = matches!(c, '.' | '!' | '?' | '…' | '。' | '！' | '？');
        let next_starts = chars.get(i + 1).map(|n| n.is_whitespace()).unwrap_or(false)
            && chars[i + 1..].iter().find(|c| !c.is_whitespace()).map(|c| !c.is_lowercase()).unwrap_or(false);
        if end_mark && next_starts && cur.trim().chars().filter(|c| c.is_alphanumeric()).count() >= 6 {
            parts.push(cur.trim().to_string());
            cur.clear();
        }
    }
    if !cur.trim().is_empty() {
        parts.push(cur.trim().to_string());
    }
    if parts.len() < 2 {
        return vec![s];
    }
    let total: usize = parts.iter().map(|p| p.chars().count()).sum();
    let span = s.end - s.start;
    let mut t = s.start;
    parts
        .into_iter()
        .map(|p| {
            let d = span * p.chars().count() as f64 / total as f64;
            let seg = Segment { start: t, end: t + d, text: p };
            t += d;
            seg
        })
        .collect()
}

/// Runs of singing (frame ranges, at least 1.5 s) that no line covers.
fn uncovered_singing(voiced: &[bool], segments: &[Segment], frames: usize) -> Vec<(usize, usize)> {
    let mut covered = vec![false; frames.min(voiced.len())];
    for s in segments.iter().filter(|s| s.text.chars().any(|c| c.is_alphanumeric())) {
        let a = ((s.start * 100.0) as usize).min(covered.len());
        let b = ((s.end * 100.0).ceil() as usize + 30).min(covered.len());
        covered[a.saturating_sub(30)..b].fill(true);
    }
    let mut gaps = Vec::new();
    let mut i = 0;
    while i < covered.len() {
        if voiced[i] && !covered[i] {
            let a = i;
            while i < covered.len() && voiced[i] && !covered[i] {
                i += 1;
            }
            if i - a >= 150 {
                gaps.push((a, i));
            }
        } else {
            i += 1;
        }
    }
    gaps
}

// ---------------------------------------------------------------- output

/// `mm:ss.xx`, as used in .lrc files
pub fn lrc_time(t: f64) -> String {
    let cs = (t.max(0.0) * 100.0).round() as u64;
    format!("{:02}:{:02}.{:02}", cs / 6000, (cs / 100) % 60, cs % 100)
}

/// Gap (seconds) between lines that starts a new verse in the text output.
const VERSE_GAP: f64 = 4.0;

pub fn to_text(l: &Lyrics) -> String {
    let mut out = String::new();
    for (i, s) in l.segments.iter().enumerate() {
        if i > 0 && s.start - l.segments[i - 1].end >= VERSE_GAP {
            out.push('\n');
        }
        out.push_str(&s.text);
        out.push('\n');
    }
    out
}

pub fn to_lrc(l: &Lyrics, title: &str) -> String {
    let mut out = format!("[ti:{title}]\n[re:Vocal Splitter {}]\n\n", env!("CARGO_PKG_VERSION"));
    for (i, s) in l.segments.iter().enumerate() {
        out.push_str(&format!("[{}]{}\n", lrc_time(s.start), s.text));
        let next = l.segments.get(i + 1).map(|n| n.start);
        // a blank line when the singing stops for a while, so players clear the text
        if next.map(|n| n - s.end >= VERSE_GAP).unwrap_or(true) {
            out.push_str(&format!("[{}]\n", lrc_time(s.end)));
        }
    }
    out
}

/// Write `<base> (Lyrics).txt` and `<base>.lrc` into `dir`.
pub fn save(l: &Lyrics, dir: &Path, base: &str) -> Result<(PathBuf, PathBuf)> {
    fs::create_dir_all(dir).with_context(|| format!("creating {}", dir.display()))?;
    let txt = dir.join(format!("{base} (Lyrics).txt"));
    let lrc = dir.join(format!("{base}.lrc"));
    fs::write(&txt, to_text(l)).with_context(|| format!("writing {}", txt.display()))?;
    fs::write(&lrc, to_lrc(l, base)).with_context(|| format!("writing {}", lrc.display()))?;
    Ok((txt, lrc))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn special_tokens_match_openai_whisper() {
        // large-v3 (100 languages)
        let t = Tokenizer::new(51866).unwrap();
        assert_eq!((t.sot, t.transcribe, t.no_speech, t.no_timestamps, t.timestamp_begin), (50258, 50360, 50363, 50364, 50365));
        assert_eq!(t.language_token("en"), Some(50259));
        assert_eq!(t.language_code(50259 + 99), Some("yue"));
        // earlier models (99 languages)
        let t = Tokenizer::new(51865).unwrap();
        assert_eq!((t.transcribe, t.no_timestamps, t.timestamp_begin), (50359, 50363, 50364));
        assert_eq!(t.language_token("yue"), None);
    }

    #[test]
    fn decodes_text() {
        let t = Tokenizer::new(51866).unwrap();
        let ids = [15947, 11, 1002, 0, 5996, 335, 11, 19378, 7457, 13, 38932, 50365];
        assert_eq!(t.decode(&ids), "Hello, world! Salam, dünya. Привет");
    }

    #[test]
    fn lrc_and_text() {
        assert_eq!(lrc_time(83.456), "01:23.46");
        let l = Lyrics {
            language: "en".into(),
            model: "fast".into(),
            segments: vec![
                Segment { start: 1.0, end: 2.5, text: "one".into() },
                Segment { start: 3.0, end: 4.0, text: "two".into() },
                Segment { start: 10.0, end: 11.0, text: "three".into() },
            ],
        };
        assert_eq!(to_text(&l), "one\ntwo\n\nthree\n");
        let lrc = to_lrc(&l, "Song");
        assert!(lrc.contains("[00:01.00]one\n[00:03.00]two\n[00:04.00]\n[00:10.00]three\n[00:11.00]\n"), "{lrc}");
    }

    #[test]
    fn splits_sentences() {
        let s = Segment { start: 10.0, end: 20.0, text: "Oh my heart is calling. Every night I'm falling.".into() };
        let v = split_sentences(s);
        assert_eq!(v.len(), 2);
        assert_eq!(v[0].text, "Oh my heart is calling.");
        assert_eq!(v[1].text, "Every night I'm falling.");
        assert!((v[1].start - 14.9).abs() < 0.1 && (v[1].end - 20.0).abs() < 1e-9);
        // abbreviations / short bits and lowercase continuations stay together
        let s = Segment { start: 0.0, end: 4.0, text: "Mr. Smith went... and then he left.".into() };
        assert_eq!(split_sentences(s).len(), 1);
    }

    #[test]
    fn known_made_up_lines() {
        for t in ["Субтитры сделал DimaTorzok", "Субтитры создавал DimaTorzok", "Thanks for watching!", "Продолжение следует...", "Редактор субтитров А.Семкин Корректор А.Егорова"] {
            assert!(is_known_hallucination(t), "{t}");
        }
        for t in ["И через десять лет всё повторило.", "Thank you, my love", "Продолжение следует за тобой", "Sabah tezdən dənizin sahilində gəzirdim"] {
            assert!(!is_known_hallucination(t), "{t}");
        }
    }

    #[test]
    fn silence_is_not_voiced() {
        let mut a = vec![0f32; SAMPLE_RATE * 6];
        for (i, v) in a[SAMPLE_RATE * 2..SAMPLE_RATE * 4].iter_mut().enumerate() {
            *v = 0.3 * (i as f32 * 0.07).sin();
        }
        let v = voice_activity(&a);
        assert!(!v[50] && v[300] && !v[550]);
    }
}
