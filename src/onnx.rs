//! Optional ONNX Runtime engine for the HTDemucs network core (everything
//! between the STFT and the iSTFT, which stay in Rust).
//!
//! The app ships only the model *graphs* (assets/htdemucs-{4,6}.onnx.z, made by
//! tools/make_onnx_templates.py); the weights come from the same safetensors
//! files the built-in engine uses and are appended to the graph at load time.
//! ONNX Runtime itself is loaded at run time from `onnxruntime.dll` next to the
//! exe (the DirectML build, so it can also use the graphics card). If anything
//! is missing or fails, the built-in Rust engine is used instead.

use std::collections::HashMap;
use std::io::Read;
use std::path::PathBuf;
use std::sync::{Arc, Mutex, OnceLock};

use anyhow::{anyhow, bail, Result};
use candle_core::{DType, Tensor};
use ort::environment::Environment;
use ort::session::Session;

/// Which engine runs the separation network.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Backend {
    /// Graphics card if it works, else ONNX Runtime on the processor, else built-in.
    Auto,
    /// ONNX Runtime with DirectML (graphics card).
    Gpu,
    /// ONNX Runtime on the processor.
    Cpu,
    /// The pure-Rust engine.
    Builtin,
}

impl Backend {
    pub const ALL: [Backend; 4] = [Backend::Auto, Backend::Gpu, Backend::Cpu, Backend::Builtin];

    pub fn id(self) -> &'static str {
        match self {
            Backend::Auto => "auto",
            Backend::Gpu => "gpu",
            Backend::Cpu => "cpu",
            Backend::Builtin => "builtin",
        }
    }
    pub fn from_id(s: &str) -> Option<Self> {
        Self::ALL.into_iter().find(|b| b.id() == s)
    }
    /// Short label for settings.
    pub fn label(self) -> &'static str {
        match self {
            Backend::Auto => "Auto (fastest available)",
            Backend::Gpu => "Graphics card",
            Backend::Cpu => "Processor",
            Backend::Builtin => "Processor (built-in)",
        }
    }
    /// What actually ran, for logs.
    pub fn used_label(self) -> &'static str {
        match self {
            Backend::Auto => "auto",
            Backend::Gpu => "graphics card (DirectML)",
            Backend::Cpu => "processor (ONNX Runtime)",
            Backend::Builtin => "processor (built-in engine)",
        }
    }
}

fn lib_path() -> PathBuf {
    if let Some(p) = std::env::var_os("VS_ORT_LIB") {
        return PathBuf::from(p);
    }
    let name = if cfg!(windows) {
        "onnxruntime.dll"
    } else if cfg!(target_os = "macos") {
        "libonnxruntime.dylib"
    } else {
        "libonnxruntime.so"
    };
    std::env::current_exe()
        .ok()
        .and_then(|p| p.parent().map(|d| d.join(name)))
        .unwrap_or_else(|| PathBuf::from(name))
}

static ENV: OnceLock<std::result::Result<Environment, String>> = OnceLock::new();

/// Load ONNX Runtime (once). Errors are remembered.
pub fn environment() -> Result<&'static Environment> {
    let r = ENV.get_or_init(|| {
        let path = lib_path();
        if !path.exists() {
            return Err(format!("{} not found", path.display()));
        }
        // ONNX Runtime aborts the process on some load failures instead of
        // returning an error, so catch panics from the wrapper at least.
        let res = std::panic::catch_unwind(|| -> std::result::Result<Environment, String> {
            let b = ort::init_from(&path).map_err(|e| format!("loading {}: {e}", path.display()))?;
            b.with_name("VocalSplitter").build().map_err(|e| e.to_string())
        });
        match res {
            Ok(r) => r,
            Err(_) => Err(format!("loading {} crashed", path.display())),
        }
    });
    r.as_ref().map_err(|e| anyhow!("ONNX Runtime unavailable: {e}"))
}

/// True if ONNX Runtime could be loaded.
pub fn available() -> bool {
    environment().is_ok()
}

fn template(sources: usize) -> Result<Vec<u8>> {
    let z: &[u8] = match sources {
        4 => include_bytes!("../assets/htdemucs-4.onnx.z"),
        6 => include_bytes!("../assets/htdemucs-6.onnx.z"),
        n => bail!("no ONNX graph for a model with {n} sources"),
    };
    unzip(z)
}

/// The 4-source graph with the activations after every stage as extra outputs.
fn debug_template() -> Result<Vec<u8>> {
    unzip(include_bytes!("../assets/htdemucs-4-debug.onnx.z"))
}

/// Output names of the debug graph, after "spec" and "wave".
pub const DEBUG_STAGES: [&str; 18] = [
    "enc0", "tenc0", "enc1", "tenc1", "enc2", "tenc2", "enc3", "tenc3", "tr", "tr_t",
    "dec0", "tdec0", "dec1", "tdec1", "dec2", "tdec2", "dec3", "tdec3",
];

fn unzip(z: &[u8]) -> Result<Vec<u8>> {
    let mut out = Vec::new();
    flate2::read::ZlibDecoder::new(z).read_to_end(&mut out)?;
    Ok(out)
}

fn varint(out: &mut Vec<u8>, mut v: u64) {
    loop {
        let b = (v & 0x7f) as u8;
        v >>= 7;
        if v == 0 {
            out.push(b);
            return;
        }
        out.push(b | 0x80);
    }
}

fn field_bytes(out: &mut Vec<u8>, tag: u8, data: &[u8]) {
    out.push(tag);
    varint(out, data.len() as u64);
    out.extend_from_slice(data);
}

/// Serialise `ModelProto { graph { initializer: [TensorProto] } }` for one
/// float tensor. Concatenated protobuf messages merge, so appending this to a
/// serialised model adds the weight to its graph.
fn initializer(name: &str, t: &Tensor) -> Result<Vec<u8>> {
    let mut tp = Vec::new();
    for &d in t.dims() {
        tp.push(0x08); // dims (1, varint)
        varint(&mut tp, d as u64);
    }
    tp.push(0x10); // data_type (2) = FLOAT
    varint(&mut tp, 1);
    field_bytes(&mut tp, 0x42, name.as_bytes()); // name (8)
    let v: Vec<f32> = t.to_dtype(DType::F32)?.flatten_all()?.to_vec1()?;
    let raw: Vec<u8> = v.iter().flat_map(|x| x.to_le_bytes()).collect();
    field_bytes(&mut tp, 0x4a, &raw); // raw_data (9)
    let mut g = Vec::new();
    field_bytes(&mut g, 0x2a, &tp); // GraphProto.initializer (5)
    let mut m = Vec::new();
    field_bytes(&mut m, 0x3a, &g); // ModelProto.graph (7)
    Ok(m)
}

/// The network core of one HTDemucs model in ONNX Runtime.
///
/// The session is built on first use, and only one session is kept alive in
/// the whole app (the "Best quality" bag has four models, and each session
/// holds its weights plus up to ~2 GB of working memory).
pub struct Core {
    slot: Arc<Mutex<Option<Session>>>,
    sources: usize,
    gpu: bool,
    /// Weights by state-dict name (as loaded, usually f16), to (re)build the session.
    tensors: HashMap<String, Tensor>,
    /// Input shapes the graph was exported with.
    pub mag_shape: [usize; 4],
    pub mix_shape: [usize; 3],
}

/// The slot of the session that is currently alive.
static LIVE: Mutex<Option<Arc<Mutex<Option<Session>>>>> = Mutex::new(None);

fn build_session(sources: usize, tensors: &HashMap<String, Tensor>, gpu: bool) -> Result<Session> {
    build_session_from(template(sources)?, tensors, gpu)
}

fn build_session_from(mut bytes: Vec<u8>, tensors: &HashMap<String, Tensor>, gpu: bool) -> Result<Session> {
    let env = environment()?;
    let mut keys: Vec<&String> = tensors.keys().collect();
    keys.sort();
    for k in keys {
        bytes.extend(initializer(&format!("m.{k}"), &tensors[k])?);
    }
    let mut b = Session::builder(env)?;
    b = b.with_optimization_level(ort::session::builder::GraphOptimizationLevel::Level3).map_err(|e| anyhow!("{e}"))?;
    // Planning all buffers up front doubles the peak memory; DirectML also requires it off.
    b = b.with_memory_pattern(false).map_err(|e| anyhow!("{e}"))?;
    // Don't busy-wait between work items: that keeps every core at 100% and
    // makes the rest of the PC (and the app's player) stutter.
    b = b.with_intra_op_spinning(false).map_err(|e| anyhow!("{e}"))?;
    b = b.with_inter_op_spinning(false).map_err(|e| anyhow!("{e}"))?;
    if gpu {
        b = b.with_parallel_execution(false).map_err(|e| anyhow!("{e}"))?;
        b = b
            .with_execution_providers([ort::ep::DirectML::default()
                .with_performance_preference(ort::ep::directml::PerformancePreference::HighPerformance)
                .build()
                .error_on_failure()])
            .map_err(|e| anyhow!("graphics card: {e}"))?;
    } else {
        b = b.with_intra_threads(cpu_threads()).map_err(|e| anyhow!("{e}"))?;
    }
    b.commit_from_memory(&bytes).map_err(|e| anyhow!("{e}"))
}

/// Threads for the processor engine: all but one on 4+ thread CPUs, so the
/// window and the music player stay smooth.
pub fn cpu_threads() -> usize {
    let n = std::thread::available_parallelism().map(|n| n.get()).unwrap_or(4);
    if n >= 4 { n - 1 } else { n }
}

fn peak(v: &[f32]) -> f32 {
    v.iter().fold(0f32, |m, x| m.max(x.abs()))
}

/// Error unless the outputs are finite numbers, and not (near) silent when the
/// input isn't. `input_peak`: largest input value.
fn check_output(what: &str, out: &[f32], input_peak: f32) -> Result<()> {
    if let Some(i) = out.iter().position(|v| !v.is_finite()) {
        bail!("{what} returned an invalid result ({} at position {i})", out[i]);
    }
    if input_peak > 1e-3 && peak(out) < input_peak * 1e-5 {
        bail!("{what} returned silence");
    }
    Ok(())
}

/// Prepare the ONNX Runtime engine for a model. The session is built right
/// away (so a failure shows up now), and becomes the live one.
pub fn build(sources: usize, tensors: HashMap<String, Tensor>, mag_shape: [usize; 4], mix_shape: [usize; 3], gpu: bool) -> Result<Core> {
    let core = Core { slot: Arc::new(Mutex::new(None)), sources, gpu, tensors, mag_shape, mix_shape };
    core.activate()?;
    Ok(core)
}

impl Core {
    /// Make this model's session the live one, dropping any other.
    fn activate(&self) -> Result<()> {
        let mut live = LIVE.lock().map_err(|_| anyhow!("engine poisoned"))?;
        if let Some(other) = live.as_ref() {
            if !Arc::ptr_eq(other, &self.slot) {
                if let Ok(mut o) = other.lock() {
                    *o = None;
                }
            }
        }
        let mut slot = self.slot.lock().map_err(|_| anyhow!("engine poisoned"))?;
        if slot.is_none() {
            *slot = Some(build_session(self.sources, &self.tensors, self.gpu)?);
        }
        *live = Some(self.slot.clone());
        Ok(())
    }

    /// mag: (1, 2C, F, T) raw complex-as-channels spectrogram; mix: (1, C, L).
    /// Returns (spec (1, S, 2C, F, T), wave (1, S, C, L)) flattened.
    pub fn run(&self, mag: Vec<f32>, mix: Vec<f32>) -> Result<(Vec<f32>, Vec<f32>)> {
        use ort::value::Tensor as OTensor;
        self.activate()?;
        let (mag_peak, mix_peak) = (peak(&mag), peak(&mix));
        let m = OTensor::from_array((self.mag_shape.map(|d| d as i64).to_vec(), mag))?;
        let x = OTensor::from_array((self.mix_shape.map(|d| d as i64).to_vec(), mix))?;
        let mut opts = ort::session::RunOptions::new()?;
        if !self.gpu {
            // Give the working memory back after each piece.
            opts.set("memory.enable_memory_arena_shrinkage", "cpu:0")?;
        }
        let mut slot = self.slot.lock().map_err(|_| anyhow!("engine poisoned"))?;
        let s = slot.as_mut().ok_or_else(|| anyhow!("engine was unloaded"))?;
        let out = s.run_with_options(ort::inputs!["mag" => m, "mix" => x], &opts)?;
        let (_, spec) = out["spec"].try_extract_tensor::<f32>()?;
        let (_, wave) = out["wave"].try_extract_tensor::<f32>()?;
        let what = if self.gpu { "the graphics card" } else { "ONNX Runtime" };
        check_output(what, spec, mag_peak)?;
        check_output(what, wave, mix_peak)?;
        Ok((spec.to_vec(), wave.to_vec()))
    }
}

/// One stage of [`gpu_diagnose`]: how close the graphics card's activations are
/// to the processor's (dB, higher is closer), and whether they hold NaN/inf.
pub struct StageCheck {
    pub stage: String,
    pub snr_db: f64,
    pub invalid: usize,
    pub gpu_max: f32,
}

/// Run the debug graph of a 4-source model on the processor and on the
/// graphics card, and compare every stage. Finds where the graphics card goes wrong.
pub fn gpu_diagnose(tensors: &HashMap<String, Tensor>, mag_shape: [usize; 4], mag: Vec<f32>, mix_shape: [usize; 3], mix: Vec<f32>) -> Result<Vec<StageCheck>> {
    use ort::value::Tensor as OTensor;
    let mut names = vec!["spec", "wave"];
    names.extend(DEBUG_STAGES);
    let mut results: Vec<Vec<Vec<f32>>> = Vec::new();
    for gpu in [false, true] {
        let mut s = build_session_from(debug_template()?, tensors, gpu)?;
        let m = OTensor::from_array((mag_shape.map(|d| d as i64).to_vec(), mag.clone()))?;
        let x = OTensor::from_array((mix_shape.map(|d| d as i64).to_vec(), mix.clone()))?;
        let out = s.run(ort::inputs!["mag" => m, "mix" => x])?;
        let mut v = Vec::new();
        for n in &names {
            v.push(out[*n].try_extract_tensor::<f32>()?.1.to_vec());
        }
        results.push(v);
    }
    let mut order: Vec<usize> = (2..names.len()).collect();
    order.extend([0, 1]);
    Ok(order
        .into_iter()
        .map(|i| {
            let (c, g) = (&results[0][i], &results[1][i]);
            let invalid = g.iter().filter(|v| !v.is_finite()).count();
            let (mut sig, mut err) = (0f64, 0f64);
            for (a, b) in c.iter().zip(g) {
                if b.is_finite() {
                    sig += (*a as f64).powi(2);
                    err += (*a as f64 - *b as f64).powi(2);
                }
            }
            let snr_db = if invalid > 0 { f64::NAN } else { 10.0 * (sig / err.max(1e-30)).log10() };
            let gpu_max = g.iter().filter(|v| v.is_finite()).fold(0f32, |m, v| m.max(v.abs()));
            StageCheck { stage: names[i].to_string(), snr_db, invalid, gpu_max }
        })
        .collect())
}

impl Drop for Core {
    fn drop(&mut self) {
        if let Ok(mut live) = LIVE.lock() {
            if live.as_ref().is_some_and(|l| Arc::ptr_eq(l, &self.slot)) {
                *live = None;
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn templates_unpack() {
        for n in [4, 6] {
            let t = template(n).unwrap();
            assert!(t.len() > 1_000_000, "{n}: {}", t.len());
        }
        assert!(template(5).is_err());
    }

    #[test]
    fn initializer_bytes() {
        let t = Tensor::from_vec(vec![1f32, -2.0], (1, 2), &candle_core::Device::Cpu).unwrap();
        let b = initializer("w", &t).unwrap();
        // TensorProto: dims 1, 2 | FLOAT | name "w" | 8 raw bytes
        let mut tp = vec![0x08, 1, 0x08, 2, 0x10, 1, 0x42, 1, b'w', 0x4a, 8];
        tp.extend(1f32.to_le_bytes());
        tp.extend((-2f32).to_le_bytes());
        let mut g = vec![0x2a, tp.len() as u8];
        g.extend(&tp);
        let mut m = vec![0x3a, g.len() as u8];
        m.extend(&g);
        assert_eq!(b, m);
        let mut v = Vec::new();
        varint(&mut v, 300);
        assert_eq!(v, [0xac, 0x02]);
    }
}
