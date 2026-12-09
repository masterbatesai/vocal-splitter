//! Loading Demucs models in the HuggingFace layout (`<name>.yaml` + one
//! `<sig>.safetensors` per sub-model, hyper-parameters in the safetensors
//! metadata), and downloading them from huggingface.co/adefossez.

use std::collections::HashMap;
use std::fs;
use std::io::{Read, Write};
use std::path::{Path, PathBuf};

use anyhow::{anyhow, bail, Context, Result};
use candle_core::{Device, Tensor};
use serde_json::Value;

use crate::apply::Bag;
use crate::config::HtConfig;
use crate::htdemucs::HTDemucs;
use crate::nn::Weights;
use crate::onnx::Backend;

pub const HF_NAMESPACE: &str = "adefossez";

/// The models offered in the app: (name, label, approximate download size in MB).
pub const MODELS: &[(&str, &str, u32)] = &[
    ("htdemucs_ft", "Best quality (slower)", 336),
    ("htdemucs", "Fast", 84),
    ("htdemucs_6s", "6 stems: adds guitar + piano", 55),
];

pub fn hf_repo_name(name: &str) -> String {
    if name == "htdemucs" {
        "HTDemucs".into()
    } else if let Some(rest) = name.strip_prefix("htdemucs_") {
        format!("HTDemucs-{rest}")
    } else {
        format!("Demucs-{name}")
    }
}

pub fn cache_root() -> PathBuf {
    dirs::data_local_dir()
        .or_else(dirs::home_dir)
        .unwrap_or_else(|| PathBuf::from("."))
        .join("VocalSplitter")
        .join("models")
}

struct BagSpec {
    models: Vec<String>,
    weights: Option<Vec<Vec<f32>>>,
}

/// The sub-model signatures listed in `<dir>/<name>.yaml`.
pub fn read_bag_models(dir: &Path, name: &str) -> Result<Vec<String>> {
    Ok(read_bag_yaml(&dir.join(format!("{name}.yaml")))?.models)
}

fn read_bag_yaml(path: &Path) -> Result<BagSpec> {
    let text = fs::read_to_string(path).with_context(|| format!("reading {}", path.display()))?;
    let v: serde_yaml::Value = serde_yaml::from_str(&text).with_context(|| format!("parsing {}", path.display()))?;
    let to_s = |x: &serde_yaml::Value| -> String {
        match x {
            serde_yaml::Value::String(s) => s.clone(),
            other => serde_yaml::to_string(other).unwrap_or_default().trim().to_string(),
        }
    };
    let models = v
        .get("models")
        .and_then(|m| m.as_sequence())
        .ok_or_else(|| anyhow!("{} has no 'models' list", path.display()))?
        .iter()
        .map(to_s)
        .collect();
    let weights = v.get("weights").and_then(|w| w.as_sequence()).map(|rows| {
        rows.iter()
            .map(|r| {
                r.as_sequence()
                    .map(|vals| vals.iter().map(|x| x.as_f64().unwrap_or(0.0) as f32).collect())
                    .unwrap_or_default()
            })
            .collect()
    });
    Ok(BagSpec { models, weights })
}

/// Load one sub-model from a safetensors file (built-in engine).
pub fn load_safetensors_model(path: &Path, device: &Device) -> Result<HTDemucs> {
    load_safetensors_model_with(path, device, Backend::Builtin, &mut |_| {}).map(|(m, _)| m)
}

/// Read a model's hyper-parameters and weights (by state-dict name).
pub fn load_weights(path: &Path) -> Result<(HtConfig, HashMap<String, Tensor>)> {
    let bytes = fs::read(path).with_context(|| format!("reading {}", path.display()))?;
    let (_, meta) = safetensors::SafeTensors::read_metadata(&bytes)
        .map_err(|e| anyhow!("{}: bad safetensors header: {e}", path.display()))?;
    let md = meta.metadata().clone().unwrap_or_default();
    let klass = md.get("klass").cloned().unwrap_or_default();
    if !klass.ends_with("HTDemucs") {
        bail!("{}: model class '{klass}' is not supported (only HTDemucs models are)", path.display());
    }
    let args: Value = serde_json::from_str(md.get("args").map(|s| s.as_str()).unwrap_or("[]"))?;
    let kwargs: Value = serde_json::from_str(md.get("kwargs").map(|s| s.as_str()).unwrap_or("{}"))?;
    let cfg = HtConfig::from_json(&args, &kwargs).with_context(|| format!("model {}", path.display()))?;

    let mut tensors: HashMap<String, Tensor> = candle_core::safetensors::load_buffer(&bytes, &Device::Cpu)?;
    if let Some(structure) = md.get("structure") {
        tensors = remap_structure(tensors, structure)?;
    }
    Ok((cfg, tensors))
}

pub fn load_safetensors_model_with(path: &Path, device: &Device, backend: Backend, note: &mut dyn FnMut(String)) -> Result<(HTDemucs, Backend)> {
    let (cfg, tensors) = load_weights(path)?;
    let tries: &[Backend] = match backend {
        Backend::Auto => &[Backend::Gpu, Backend::Cpu],
        Backend::Gpu => &[Backend::Gpu],
        Backend::Cpu => &[Backend::Cpu],
        Backend::Builtin => &[],
    };
    for &b in tries {
        match HTDemucs::load_onnx(cfg.clone(), tensors.clone(), b == Backend::Gpu, device) {
            Ok(m) => return Ok((m, b)),
            Err(e) if backend == Backend::Auto => note(format!("{} not used: {e:#}", b.used_label())),
            Err(e) => return Err(e.context(format!("could not start the {}", b.used_label()))),
        }
    }
    let ws = Weights::new(tensors, device)?;
    let m = HTDemucs::load(cfg, &ws, device).with_context(|| format!("building model from {}", path.display()))?;
    Ok((m, Backend::Builtin))
}

/// Plain state dicts may be stored with a json "structure" describing a dict of tensors.
fn remap_structure(tensors: HashMap<String, Tensor>, structure: &str) -> Result<HashMap<String, Tensor>> {
    let v: Value = serde_json::from_str(structure)?;
    let items = v
        .get("_dict")
        .and_then(|d| d.as_array())
        .ok_or_else(|| anyhow!("unsupported (quantized?) model state"))?;
    let mut out = HashMap::new();
    for item in items {
        let key = item.get(0).and_then(|k| k.as_str()).ok_or_else(|| anyhow!("bad structure"))?;
        let tname = item
            .get(1)
            .and_then(|n| n.get("_tensor"))
            .and_then(|t| t.as_str())
            .ok_or_else(|| anyhow!("unsupported (quantized?) model state"))?;
        let t = tensors.get(tname).ok_or_else(|| anyhow!("missing tensor {tname}"))?;
        out.insert(key.to_string(), t.clone());
    }
    Ok(out)
}

/// Load a bag of models from a local directory containing `<name>.yaml`
/// (or a single `.safetensors` file path).
pub fn load_bag_from_dir(dir: &Path, name: &str, device: &Device) -> Result<Bag> {
    load_bag_with(dir, name, device, Backend::Builtin, &mut |_| {}).map(|(b, _)| b)
}

/// Like [`load_bag_from_dir`] with a choice of engine; returns the engine used.
pub fn load_bag_with(dir: &Path, name: &str, device: &Device, backend: Backend, note: &mut dyn FnMut(String)) -> Result<(Bag, Backend)> {
    if dir.extension().and_then(|e| e.to_str()) == Some("safetensors") {
        let (m, used) = load_safetensors_model_with(dir, device, backend, note)?;
        let n = m.sources().len();
        return Ok((Bag { models: vec![m], weights: vec![vec![1.0; n]] }, used));
    }
    let spec = read_bag_yaml(&dir.join(format!("{name}.yaml")))?;
    let mut models = Vec::new();
    let mut backend = backend;
    for sig in &spec.models {
        // The first model decides the engine for the rest.
        let (m, used) = load_safetensors_model_with(&dir.join(format!("{sig}.safetensors")), device, backend, note)?;
        backend = used;
        models.push(m);
    }
    let n = models[0].sources().len();
    for m in &models {
        if m.sources() != models[0].sources() || m.samplerate() != models[0].samplerate() {
            bail!("models in the bag disagree on sources or sample rate");
        }
    }
    let weights = spec.weights.unwrap_or_else(|| vec![vec![1.0; n]; models.len()]);
    if weights.len() != models.len() || weights.iter().any(|w| w.len() != n) {
        bail!("bad weights in {name}.yaml");
    }
    Ok((Bag { models, weights }, backend))
}

/// Make sure the model files are in the cache, downloading what is missing.
/// `progress(done_bytes, total_bytes)` is called during downloads and returns false to cancel.
pub fn ensure_model(name: &str, progress: &mut dyn FnMut(u64, u64) -> bool) -> Result<PathBuf> {
    let dir = cache_root().join(name);
    fs::create_dir_all(&dir).with_context(|| format!("creating {}", dir.display()))?;
    let repo = format!("{HF_NAMESPACE}/{}", hf_repo_name(name));
    let yaml = dir.join(format!("{name}.yaml"));
    if !yaml.exists() {
        download(&repo, &format!("{name}.yaml"), &yaml, &mut |_, _| true)?;
    }
    let spec = read_bag_yaml(&yaml)?;
    let missing: Vec<String> = spec
        .models
        .iter()
        .filter(|sig| !dir.join(format!("{sig}.safetensors")).exists())
        .cloned()
        .collect();
    if missing.is_empty() {
        return Ok(dir);
    }
    // Rough total for progress: ~84 MB per sub-model.
    let per_file_guess = 84_000_000u64;
    let total = per_file_guess * missing.len() as u64;
    let mut done_before = 0u64;
    for sig in &missing {
        let file = format!("{sig}.safetensors");
        let mut last_size = per_file_guess;
        download(&repo, &file, &dir.join(&file), &mut |d, t| {
            if t > 0 {
                last_size = t;
            }
            progress(done_before + d, total.max(done_before + t))
        })?;
        done_before += last_size;
    }
    Ok(dir)
}

pub(crate) fn download(repo: &str, file: &str, dest: &Path, progress: &mut dyn FnMut(u64, u64) -> bool) -> Result<()> {
    let url = format!("https://huggingface.co/{repo}/resolve/main/{file}");
    let resp = ureq::get(&url)
        .call()
        .map_err(|e| anyhow!("could not download the AI model - check your internet connection.\n({url}: {e})"))?;
    let total: u64 = resp.header("Content-Length").and_then(|s| s.parse().ok()).unwrap_or(0);
    let tmp = dest.with_extension("part");
    let mut out = fs::File::create(&tmp).with_context(|| format!("creating {}", tmp.display()))?;
    let mut reader = resp.into_reader();
    let mut buf = vec![0u8; 1 << 16];
    let mut done = 0u64;
    loop {
        let n = reader.read(&mut buf)?;
        if n == 0 {
            break;
        }
        out.write_all(&buf[..n])?;
        done += n as u64;
        if !progress(done, total) {
            drop(out);
            let _ = fs::remove_file(&tmp);
            return Err(crate::apply::Cancelled.into());
        }
    }
    out.flush()?;
    drop(out);
    if total > 0 && done != total {
        let _ = fs::remove_file(&tmp);
        bail!("download of {file} was incomplete ({done} of {total} bytes)");
    }
    fs::rename(&tmp, dest)?;
    Ok(())
}
