//! HTDemucs hyper-parameters, read from the JSON `args`/`kwargs` stored in the
//! safetensors metadata of each model (same defaults as `demucs.htdemucs.HTDemucs`).

use anyhow::{bail, Context, Result};
use serde_json::Value;

#[derive(Debug, Clone)]
pub struct HtConfig {
    pub sources: Vec<String>,
    pub audio_channels: usize,
    pub channels: usize,
    pub channels_time: Option<usize>,
    pub growth: f64,
    pub nfft: usize,
    pub wiener_iters: i64,
    pub cac: bool,
    pub depth: usize,
    pub rewrite: bool,
    pub multi_freqs: Vec<f64>,
    pub freq_emb: f64,
    pub emb_scale: f64,
    pub kernel_size: usize,
    pub time_stride: usize,
    pub stride: usize,
    pub context: usize,
    pub context_enc: usize,
    pub norm_starts: usize,
    pub norm_groups: usize,
    pub dconv_mode: usize,
    pub dconv_depth: i64,
    pub dconv_comp: f64,
    pub bottom_channels: usize,
    pub t_layers: usize,
    pub t_emb: String,
    pub t_hidden_scale: f64,
    pub t_heads: usize,
    pub t_norm_in: bool,
    pub t_norm_in_group: usize,
    pub t_group_norm: usize,
    pub t_norm_first: bool,
    pub t_norm_out: usize,
    pub t_max_period: f64,
    pub t_layer_scale: bool,
    pub t_gelu: bool,
    pub t_weight_pos_embed: f64,
    pub t_sin_random_shift: i64,
    pub t_cape_mean_normalize: bool,
    pub t_sparse_self_attn: bool,
    pub t_sparse_cross_attn: bool,
    pub t_cross_first: bool,
    pub samplerate: usize,
    /// Training segment as an exact fraction (numerator, denominator) of seconds.
    pub segment: (i64, i64),
    pub use_train_segment: bool,
}

fn as_fraction(v: &Value) -> Option<(i64, i64)> {
    match v {
        Value::Object(m) if m.get("_type").and_then(|t| t.as_str()) == Some("fraction") => {
            Some((m.get("numerator")?.as_i64()?, m.get("denominator")?.as_i64()?))
        }
        Value::Number(n) => {
            if let Some(i) = n.as_i64() {
                Some((i, 1))
            } else {
                // float: keep 6 decimals exactly
                let f = n.as_f64()?;
                let den = 1_000_000i64;
                Some(((f * den as f64).round() as i64, den))
            }
        }
        _ => None,
    }
}

fn as_f64(v: &Value) -> Option<f64> {
    if let Some((n, d)) = as_fraction(v) {
        return Some(n as f64 / d as f64);
    }
    match v {
        Value::Bool(b) => Some(if *b { 1.0 } else { 0.0 }),
        _ => None,
    }
}

struct Kw<'a>(&'a serde_json::Map<String, Value>);

impl Kw<'_> {
    fn get(&self, k: &str) -> Option<&Value> {
        self.0.get(k).filter(|v| !v.is_null())
    }
    fn f(&self, k: &str, d: f64) -> f64 {
        self.get(k).and_then(as_f64).unwrap_or(d)
    }
    fn u(&self, k: &str, d: usize) -> usize {
        self.get(k).and_then(as_f64).map(|x| x as usize).unwrap_or(d)
    }
    fn i(&self, k: &str, d: i64) -> i64 {
        self.get(k).and_then(as_f64).map(|x| x as i64).unwrap_or(d)
    }
    fn b(&self, k: &str, d: bool) -> bool {
        match self.get(k) {
            Some(Value::Bool(b)) => *b,
            Some(v) => as_f64(v).map(|x| x != 0.0).unwrap_or(d),
            None => d,
        }
    }
    fn s(&self, k: &str, d: &str) -> String {
        self.get(k).and_then(|v| v.as_str()).unwrap_or(d).to_string()
    }
}

impl HtConfig {
    pub fn from_json(args: &Value, kwargs: &Value) -> Result<Self> {
        let empty = serde_json::Map::new();
        let kwm = kwargs.as_object().unwrap_or(&empty);
        let kw = Kw(kwm);

        let sources_v = match kw.get("sources") {
            Some(v) => v.clone(),
            None => args
                .as_array()
                .and_then(|a| a.first().cloned())
                .context("model metadata has no 'sources'")?,
        };
        let sources: Vec<String> = sources_v
            .as_array()
            .context("'sources' is not a list")?
            .iter()
            .map(|s| s.as_str().unwrap_or("?").to_string())
            .collect();

        let multi_freqs = kw
            .get("multi_freqs")
            .and_then(|v| v.as_array().cloned())
            .unwrap_or_default()
            .iter()
            .filter_map(as_f64)
            .collect();

        let segment = kw.get("segment").and_then(as_fraction).unwrap_or((10, 1));

        let cfg = HtConfig {
            sources,
            audio_channels: kw.u("audio_channels", 2),
            channels: kw.u("channels", 48),
            channels_time: kw.get("channels_time").and_then(as_f64).map(|x| x as usize),
            growth: kw.f("growth", 2.0),
            nfft: kw.u("nfft", 4096),
            wiener_iters: kw.i("wiener_iters", 0),
            cac: kw.b("cac", true),
            depth: kw.u("depth", 4),
            rewrite: kw.b("rewrite", true),
            multi_freqs,
            freq_emb: kw.f("freq_emb", 0.2),
            emb_scale: kw.f("emb_scale", 10.0),
            kernel_size: kw.u("kernel_size", 8),
            time_stride: kw.u("time_stride", 2),
            stride: kw.u("stride", 4),
            context: kw.u("context", 1),
            context_enc: kw.u("context_enc", 0),
            norm_starts: kw.u("norm_starts", 4),
            norm_groups: kw.u("norm_groups", 4),
            dconv_mode: kw.u("dconv_mode", 1),
            dconv_depth: kw.i("dconv_depth", 2),
            dconv_comp: kw.f("dconv_comp", 8.0),
            bottom_channels: kw.u("bottom_channels", 0),
            t_layers: kw.u("t_layers", 5),
            t_emb: kw.s("t_emb", "sin"),
            t_hidden_scale: kw.f("t_hidden_scale", 4.0),
            t_heads: kw.u("t_heads", 8),
            t_norm_in: kw.b("t_norm_in", true),
            t_norm_in_group: kw.u("t_norm_in_group", 0),
            t_group_norm: kw.u("t_group_norm", 0),
            t_norm_first: kw.b("t_norm_first", true),
            t_norm_out: kw.u("t_norm_out", 1),
            t_max_period: kw.f("t_max_period", 10000.0),
            t_layer_scale: kw.b("t_layer_scale", true),
            t_gelu: kw.b("t_gelu", true),
            t_weight_pos_embed: kw.f("t_weight_pos_embed", 1.0),
            t_sin_random_shift: kw.i("t_sin_random_shift", 0),
            t_cape_mean_normalize: kw.b("t_cape_mean_normalize", true),
            t_sparse_self_attn: kw.b("t_sparse_self_attn", false),
            t_sparse_cross_attn: kw.b("t_sparse_cross_attn", false),
            t_cross_first: kw.b("t_cross_first", false),
            samplerate: kw.u("samplerate", 44100),
            segment,
            use_train_segment: kw.b("use_train_segment", true),
        };
        cfg.check()?;
        Ok(cfg)
    }

    fn check(&self) -> Result<()> {
        if !self.cac {
            bail!("this model uses Wiener filtering (cac=False), which is not supported");
        }
        if !self.multi_freqs.is_empty() {
            bail!("multi_freqs models are not supported");
        }
        if self.t_sparse_self_attn || self.t_sparse_cross_attn {
            bail!("sparse-attention models are not supported");
        }
        if !matches!(self.t_emb.as_str(), "sin" | "cape" | "scaled") {
            bail!("unknown positional embedding '{}'", self.t_emb);
        }
        if self.nfft / 4 * 4 != self.nfft {
            bail!("nfft must be a multiple of 4");
        }
        Ok(())
    }

    /// Number of samples in one training segment (`int(segment * samplerate)`).
    pub fn training_length(&self) -> usize {
        let (n, d) = self.segment;
        (n * self.samplerate as i64 / d) as usize
    }
}
