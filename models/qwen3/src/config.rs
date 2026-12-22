//! `config.json`: the numbers of a Qwen3 model, and the refusal of every option this engine
//! does not implement.
//!
//! A refusal names the field and the value found, and happens before anything is loaded: a
//! model that would run with a silently ignored option (a scaled RoPE, a sliding window,
//! biases) gives plausible but wrong text, the worst kind of failure.

use serde_json::{Map, Value};
use torclm_model::quant::{
    declares_input_scales, declares_kv_cache_scales, is_compressed_tensors,
    parse_quantization_config,
};
use torclm_model::{HfOverrides, ModelError, ModelShape, WeightFormat, Yarn};

/// The values of `config.json` the forward pass uses.
#[derive(Debug, Clone, PartialEq)]
pub struct Qwen3Config {
    /// Width of the residual stream.
    pub hidden_size: usize,
    /// Decoder layers.
    pub num_hidden_layers: usize,
    /// Query heads.
    pub num_attention_heads: usize,
    /// Key/value heads (grouped-query attention: each serves `heads / kv_heads` query heads).
    pub num_key_value_heads: usize,
    /// Values per head.
    pub head_dim: usize,
    /// Width of the feed-forward layer.
    pub intermediate_size: usize,
    /// Embedding rows and logits.
    pub vocab_size: usize,
    /// The epsilon of every RMSNorm, the per-head norms included.
    pub rms_norm_eps: f64,
    /// The RoPE base.
    pub rope_theta: f64,
    /// The longest context the model supports.
    pub max_position_embeddings: usize,
    /// The output head is the embedding table (`tie_word_embeddings`; Qwen3-0.6B, 1.7B and 4B):
    /// the checkpoint has no `lm_head.weight` and the head reads `model.embed_tokens.weight`.
    pub tie_word_embeddings: bool,
    /// How the projections are stored (`quantization_config`): BF16, FP8 with block or
    /// per-tensor scales, or NVFP4.
    pub weight_format: WeightFormat,
    /// The checkpoint ships a `k_scale` and a `v_scale` per layer (a ModelOpt
    /// `kv_cache_scheme`): checked and not used (an FP8 KV cache computes its own scales).
    pub kv_cache_scales: bool,
    /// The checkpoint ships a static input scale per projection (ModelOpt's `input_scale`,
    /// compressed-tensors' `input_global_scale`), which FP4 activations (W4A4) need: false for a
    /// weight-only NVFP4 file (`-NVFP4A16`), which serves W4A16 only.
    pub input_scales: bool,
    /// The checkpoint is compressed-tensors' (Red Hat's NVFP4 files): served in W4A16 only in
    /// 0.6.0, W4A4 on it not being checked yet.
    pub compressed_tensors: bool,
    /// `--hf-overrides` (YaRN), checked against this configuration; empty unless given.
    pub hf_overrides: HfOverrides,
    /// For checks only, never from the command line: the RoPE `pos_freq` of each pair
    /// (`theta^(2i / head_dim)`) to build the table from instead of the correctly rounded ones,
    /// so the engine can run on a reference implementation's own frequencies. Private: set only
    /// by `Qwen3Config::with_rope_pos_freqs`; `None` everywhere else.
    rope_pos_freqs: Option<Vec<f32>>,
}

/// The one head size the attention kernel serves.
const HEAD_DIM: usize = 128;

/// The most positions served without YaRN: those of the checkpoint this engine is checked with.
/// A model that declares more (Qwen3-4B 2507: 262,144) is served up to this number, not refused.
/// The RoPE table is built at `bind` for every served position (10 MiB at this cap) and sized by
/// the memory plan, so the cap keeps it small. A longer context needs YaRN, which only
/// `--hf-overrides` turns on.
pub const MAX_POSITIONS: usize = 40_960;

/// The `rope_theta` the YaRN table check covers (Qwen3-8B's): YaRN is refused for another.
pub const YARN_CHECKED_THETA: f64 = 1_000_000.0;

/// The context Qwen3 was pretrained at, YaRN's `original_max_position_embeddings` (Qwen's model
/// card, "Processing Long Texts"): what the hint of a refused long context proposes.
pub const YARN_ORIGINAL_POSITIONS: usize = 32_768;

fn refuse(field: &str, detail: impl Into<String>) -> ModelError {
    ModelError::Config {
        field: field.to_string(),
        detail: detail.into(),
    }
}

impl Qwen3Config {
    /// [`Qwen3Config::parse`], then `--hf-overrides` applied: YaRN's settings, with a
    /// `rope_theta`, if given, that must be the model's. YaRN is refused outside what the checks
    /// cover for this family ([`Qwen3Config::yarn_refusal`]).
    pub fn parse_with(json: &str, overrides: &HfOverrides) -> Result<Qwen3Config, ModelError> {
        let mut config = Qwen3Config::parse(json)?;
        if let Some(theta) = overrides.rope_theta
            && theta != config.rope_theta
        {
            return Err(refuse(
                "--hf-overrides rope_theta",
                format!("{theta}, but the model's is {}", config.rope_theta),
            ));
        }
        if let Some(yarn) = overrides.yarn {
            if let Some(why) = config.yarn_refusal() {
                return Err(refuse("--hf-overrides rope_parameters", why));
            }
            if yarn.original_positions != YARN_ORIGINAL_POSITIONS {
                return Err(refuse(
                    "--hf-overrides original_max_position_embeddings",
                    format!(
                        "{}; YaRN is checked for this family from {YARN_ORIGINAL_POSITIONS} \
                         original positions only (Qwen's pretraining context)",
                        yarn.original_positions
                    ),
                ));
            }
            let plain = config.positions();
            config.hf_overrides = *overrides;
            if config.positions() <= plain {
                return Err(refuse(
                    "--hf-overrides rope_parameters.factor",
                    format!(
                        "{} serves {} positions with YaRN, no more than the {plain} served \
                         without it: YaRN would change every position and gain nothing",
                        yarn.factor,
                        config.positions()
                    ),
                ));
            }
        }
        config.hf_overrides = *overrides;
        Ok(config)
    }

    /// Why this checkpoint may not take YaRN, or `None`: the YaRN table and outputs are checked
    /// for a model pretrained at [`YARN_ORIGINAL_POSITIONS`] with `rope_theta`
    /// [`YARN_CHECKED_THETA`]. A checkpoint that declares more than [`MAX_POSITIONS`] natively
    /// (Qwen3-4B 2507: 262,144, θ 5,000,000) was pretrained otherwise.
    pub fn yarn_refusal(&self) -> Option<String> {
        if self.max_position_embeddings > MAX_POSITIONS {
            return Some(format!(
                "YaRN is not checked for a checkpoint that declares {} positions natively \
                 (the engine serves it at {MAX_POSITIONS} without YaRN)",
                self.max_position_embeddings
            ));
        }
        if self.rope_theta != YARN_CHECKED_THETA {
            return Some(format!(
                "YaRN is checked for rope_theta {YARN_CHECKED_THETA} only; this checkpoint's is {}",
                self.rope_theta
            ));
        }
        None
    }

    /// Reads `config.json` and refuses anything the forward pass in this crate would not compute
    /// exactly: a RoPE scaling (YaRN comes from `--hf-overrides` only, [`Qwen3Config::parse_with`]),
    /// a sliding window, a layer that is not full attention,
    /// attention biases, a dtype other than BF16, an activation other than SiLU,
    /// query heads that do not divide into the key/value heads, a head size other than 128, a
    /// `quantization_config` other than the two FP8 layouts read
    /// ([`torclm_model::quant::parse_quantization_config`]).
    pub fn parse(json: &str) -> Result<Qwen3Config, ModelError> {
        let value: Value = serde_json::from_str(json)
            .map_err(|e| refuse("config.json", format!("not valid JSON: {e}")))?;
        let fields = value
            .as_object()
            .ok_or_else(|| refuse("config.json", "not a JSON object"))?;
        let c = Fields(fields);

        let config = Qwen3Config {
            hidden_size: c.count("hidden_size")?,
            num_hidden_layers: c.count("num_hidden_layers")?,
            num_attention_heads: c.count("num_attention_heads")?,
            num_key_value_heads: c.count("num_key_value_heads")?,
            head_dim: c.count("head_dim")?,
            intermediate_size: c.count("intermediate_size")?,
            vocab_size: c.count("vocab_size")?,
            rms_norm_eps: c.positive("rms_norm_eps")?,
            rope_theta: rope_theta(&c)?,
            max_position_embeddings: c.count("max_position_embeddings")?,
            tie_word_embeddings: c.flag("tie_word_embeddings")?,
            // FP8 checkpoints declare `torch_dtype` bfloat16 too (the dtype of what is not
            // quantized), so the check below holds for both.
            weight_format: parse_quantization_config(fields)?,
            kv_cache_scales: declares_kv_cache_scales(fields),
            input_scales: declares_input_scales(fields),
            compressed_tensors: is_compressed_tensors(fields),
            hf_overrides: HfOverrides::default(),
            rope_pos_freqs: None,
        };

        // Options with one implemented value. Absent means the Qwen3 default, which is that value.
        if let Some(value) = c.get("rope_scaling") {
            return Err(refuse(
                "rope_scaling",
                format!(
                    "{value}; this engine reads only `null` here: YaRN is turned on with \
                     `--hf-overrides` (see docs/serving.md)"
                ),
            ));
        }
        c.flag_false("use_sliding_window")?;
        c.flag_false("attention_bias")?;
        c.string_is("hidden_act", "silu")?;
        c.string_is("torch_dtype", "bfloat16")?;
        c.string_is("dtype", "bfloat16")?;
        layer_types(&c, config.num_hidden_layers)?;

        config.check_dimensions()?;
        Ok(config)
    }

    /// The numbers the shared model layer works with.
    pub fn shape(&self) -> ModelShape {
        ModelShape {
            hidden: self.hidden_size,
            layers: self.num_hidden_layers,
            heads: self.num_attention_heads,
            kv_heads: self.num_key_value_heads,
            head_dim: self.head_dim,
            intermediate: self.intermediate_size,
            vocab: self.vocab_size,
            max_positions: self.positions(),
        }
    }

    /// The positions the engine serves: without YaRN, the model's `max_position_embeddings`, at
    /// most [`MAX_POSITIONS`]; with YaRN, `original_max_position_embeddings x factor`, at most an
    /// overridden `max_position_embeddings` and 131,072 ([`HfOverrides::yarn_positions`]).
    /// Everything that is sized by positions (the RoPE table, the attention scratch, the context
    /// a request may use, the memory plan) takes this number.
    pub fn positions(&self) -> usize {
        self.hf_overrides
            .yarn_positions()
            .unwrap_or(self.max_position_embeddings.min(MAX_POSITIONS))
    }

    /// For checks only: the configuration with the table built from `pos_freqs` (one per pair)
    /// instead of the computed ones.
    #[doc(hidden)]
    pub fn with_rope_pos_freqs(&self, pos_freqs: &[f32]) -> Result<Qwen3Config, ModelError> {
        if pos_freqs.len() != self.head_dim / 2 {
            return Err(refuse(
                "rope frequencies",
                format!("{} given for {} pairs", pos_freqs.len(), self.head_dim / 2),
            ));
        }
        Ok(Qwen3Config {
            rope_pos_freqs: Some(pos_freqs.to_vec()),
            ..self.clone()
        })
    }

    /// For checks only: the frequencies [`Qwen3Config::with_rope_pos_freqs`] gave, if any.
    #[doc(hidden)]
    pub fn given_rope_pos_freqs(&self) -> Option<&[f32]> {
        self.rope_pos_freqs.as_deref()
    }

    /// YaRN's settings, when `--hf-overrides` gave them.
    pub fn yarn(&self) -> Option<Yarn> {
        self.hf_overrides.yarn
    }

    /// The RoPE table's values (float64, BF16-exact) for `positions`: the reference's one
    /// definition with this configuration's `rope_theta`, head size and YaRN.
    pub fn rope_table(&self, positions: &[usize]) -> Vec<f64> {
        let own = torclm_reference::ops::rope_pos_freqs(self.head_dim, self.rope_theta);
        torclm_reference::ops::rope_table_from(
            self.head_dim,
            self.rope_theta,
            self.yarn().as_ref(),
            self.rope_pos_freqs.as_deref().unwrap_or(&own),
            positions,
        )
    }

    /// A line for `inspect` and `serve` when YaRN is on, or when the model declares more positions
    /// than the engine serves; `None` otherwise.
    pub fn positions_note(&self) -> Option<String> {
        if let Some(yarn) = self.yarn() {
            return Some(format!(
                "positions: {} with YaRN (factor {}, from {} original positions; --hf-overrides)",
                self.positions(),
                yarn.factor,
                yarn.original_positions
            ));
        }
        (self.max_position_embeddings > MAX_POSITIONS).then(|| {
            format!(
                "positions: {} of the model's {}",
                self.positions(),
                self.max_position_embeddings
            )
        })
    }

    /// For a context longer than the positions served without YaRN, the `--hf-overrides` that
    /// serves it: YaRN from [`YARN_ORIGINAL_POSITIONS`] at the smallest whole factor that
    /// reaches it (Qwen's card: a factor fitted to the context the application needs). `None`
    /// when YaRN is already on, or when no factor up to 4 reaches the context.
    pub fn context_hint(&self, context: usize) -> Option<String> {
        if self.yarn().is_some() || context <= self.positions() || self.yarn_refusal().is_some() {
            return None;
        }
        let factor = context.div_ceil(YARN_ORIGINAL_POSITIONS);
        let positions = factor * YARN_ORIGINAL_POSITIONS;
        (factor as f64 <= torclm_model::MAX_YARN_FACTOR).then(|| {
            format!(
                "contexts past {} need YaRN, which is off unless asked for; to serve up to \
                 {positions} tokens, add --hf-overrides '{{\"rope_parameters\":{{\"rope_type\":\
                 \"yarn\",\"factor\":{factor}.0,\"original_max_position_embeddings\":\
                 {YARN_ORIGINAL_POSITIONS}}},\"max_position_embeddings\":{positions}}}' (YaRN \
                 changes every position, short prompts included)",
                self.positions()
            )
        })
    }

    /// The sizes the kernels need: heads in whole groups, a head of 128, every matrix width a
    /// multiple of 8 (the kernels read 16-byte words); with FP8 weights, a multiple of 128 (every
    /// projection made of whole 128 x 128 scale blocks; the head size already is).
    fn check_dimensions(&self) -> Result<(), ModelError> {
        if !self
            .num_attention_heads
            .is_multiple_of(self.num_key_value_heads)
        {
            return Err(refuse(
                "num_attention_heads",
                format!(
                    "{} query heads do not divide into {} key/value heads",
                    self.num_attention_heads, self.num_key_value_heads
                ),
            ));
        }
        if self.head_dim != HEAD_DIM {
            return Err(refuse(
                "head_dim",
                format!(
                    "{}; the attention kernel serves heads of {HEAD_DIM}",
                    self.head_dim
                ),
            ));
        }
        let multiple = if self.weight_format.is_fp8() {
            torclm_model::fp8::FP8_BLOCK
        } else if self.weight_format.is_nvfp4() {
            torclm_model::nvfp4::GROUP
        } else {
            8
        };
        for (field, width) in [
            ("hidden_size", self.hidden_size),
            ("intermediate_size", self.intermediate_size),
        ] {
            if !width.is_multiple_of(multiple) {
                return Err(refuse(
                    field,
                    format!("{width} is not a multiple of {multiple}"),
                ));
            }
        }
        Ok(())
    }
}

/// `rope_theta` at the top level (the checkpoint's layout) or inside `rope_parameters` (the
/// newer layout, whose `rope_type` must then be `default`: anything else is a scaling).
fn rope_theta(c: &Fields<'_>) -> Result<f64, ModelError> {
    let Some(parameters) = c.get("rope_parameters") else {
        return c.positive("rope_theta");
    };
    let parameters = parameters
        .as_object()
        .ok_or_else(|| refuse("rope_parameters", format!("{parameters}, not an object")))?;
    let unscaled = parameters.get("rope_type").and_then(Value::as_str) == Some("default")
        && parameters
            .keys()
            .all(|k| k == "rope_type" || k == "rope_theta");
    if !unscaled {
        return Err(refuse(
            "rope_parameters",
            format!(
                "{}: only the default RoPE (`rope_type` \"default\", no scaling) is read here; \
                 YaRN is turned on with `--hf-overrides`",
                Value::Object(parameters.clone())
            ),
        ));
    }
    let nested = Fields(parameters);
    match (c.get("rope_theta"), nested.get("rope_theta")) {
        (Some(_), Some(_)) => {
            let (top, inner) = (c.positive("rope_theta")?, nested.positive("rope_theta")?);
            if top != inner {
                return Err(refuse(
                    "rope_theta",
                    format!("{top} at the top level but {inner} in `rope_parameters`"),
                ));
            }
            Ok(top)
        }
        (Some(_), None) => c.positive("rope_theta"),
        (None, _) => nested.positive("rope_theta"),
    }
}

/// `layer_types`, when present: one entry per layer, each `full_attention`.
fn layer_types(c: &Fields<'_>, layers: usize) -> Result<(), ModelError> {
    let Some(types) = c.get("layer_types") else {
        return Ok(());
    };
    let types = types
        .as_array()
        .ok_or_else(|| refuse("layer_types", format!("{types}, not a list")))?;
    if types.len() != layers {
        return Err(refuse(
            "layer_types",
            format!("{} entries for {layers} layers", types.len()),
        ));
    }
    match types
        .iter()
        .position(|t| t.as_str() != Some("full_attention"))
    {
        Some(layer) => Err(refuse(
            "layer_types",
            format!(
                "layer {layer} is {}; only full attention is implemented",
                types[layer]
            ),
        )),
        None => Ok(()),
    }
}

/// The fields of `config.json`, read one by one so each error names its field.
struct Fields<'a>(&'a Map<String, Value>);

impl Fields<'_> {
    /// The field, unless absent or `null`.
    fn get(&self, field: &str) -> Option<&Value> {
        self.0.get(field).filter(|v| !v.is_null())
    }

    /// A positive integer.
    fn count(&self, field: &str) -> Result<usize, ModelError> {
        let value = self.get(field).ok_or_else(|| refuse(field, "missing"))?;
        value
            .as_u64()
            .filter(|&n| n > 0)
            .and_then(|n| usize::try_from(n).ok())
            .ok_or_else(|| refuse(field, format!("{value}, not a positive integer")))
    }

    /// A positive, finite number.
    fn positive(&self, field: &str) -> Result<f64, ModelError> {
        let value = self.get(field).ok_or_else(|| refuse(field, "missing"))?;
        value
            .as_f64()
            .filter(|x| x.is_finite() && *x > 0.0)
            .ok_or_else(|| refuse(field, format!("{value}, not a positive number")))
    }

    /// Absent or `false` is `false`, `true` is `true`; anything else is refused.
    fn flag(&self, field: &str) -> Result<bool, ModelError> {
        match self.get(field) {
            None | Some(Value::Bool(false)) => Ok(false),
            Some(Value::Bool(true)) => Ok(true),
            Some(value) => Err(refuse(
                field,
                format!("{value}; this engine implements `true` and `false`"),
            )),
        }
    }

    /// Absent, `null` or `false`.
    fn flag_false(&self, field: &str) -> Result<(), ModelError> {
        match self.get(field) {
            None | Some(Value::Bool(false)) => Ok(()),
            Some(value) => Err(refuse(
                field,
                format!("{value}; this engine implements only `false`"),
            )),
        }
    }

    /// Absent, `null` or the string `expected`.
    fn string_is(&self, field: &str, expected: &str) -> Result<(), ModelError> {
        match self.get(field) {
            None => Ok(()),
            Some(value) if value.as_str() == Some(expected) => Ok(()),
            Some(value) => Err(refuse(
                field,
                format!("{value}; this engine implements only \"{expected}\""),
            )),
        }
    }
}
