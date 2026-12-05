//! `config.json`: the numbers of a Qwen3 model, and the refusal of every option this engine
//! does not implement.
//!
//! A refusal names the field and the value found, and happens before anything is loaded: a
//! model that would run with a silently ignored option (a scaled RoPE, a sliding window,
//! biases) gives plausible but wrong text, the worst kind of failure.

use serde_json::{Map, Value};
use torclm_model::{ModelError, ModelShape};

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
}

/// The one head size the attention kernel serves.
const HEAD_DIM: usize = 128;

/// The most positions served: those of the checkpoint this engine is checked with. A model that
/// declares more (Qwen3-4B 2507: 262,144) is served up to this number, not refused. The RoPE
/// table is built at `bind` for every served position (10 MiB at this cap) and sized by the
/// memory plan, so the cap keeps it small; a longer context needs a RoPE scaling, which is
/// refused anyway.
pub const MAX_POSITIONS: usize = 40_960;

fn refuse(field: &str, detail: impl Into<String>) -> ModelError {
    ModelError::Config {
        field: field.to_string(),
        detail: detail.into(),
    }
}

impl Qwen3Config {
    /// Reads `config.json` and refuses anything the forward pass in this crate would not compute
    /// exactly: a RoPE scaling, a sliding window, a layer that is not full attention,
    /// attention biases, a dtype other than BF16, an activation other than SiLU,
    /// query heads that do not divide into the key/value heads, a head size other than 128.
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
        };

        // Options with one implemented value. Absent means the Qwen3 default, which is that value.
        c.null_or_absent("rope_scaling")?;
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

    /// The positions the engine serves: the model's `max_position_embeddings`, at most
    /// [`MAX_POSITIONS`]. Everything that is sized by positions (the RoPE table, the attention
    /// scratch, the context a request may use, the memory plan) takes this number.
    pub fn positions(&self) -> usize {
        self.max_position_embeddings.min(MAX_POSITIONS)
    }

    /// A line for `inspect` and `serve` when the model declares more positions than the engine
    /// serves; `None` when it serves them all.
    pub fn positions_note(&self) -> Option<String> {
        (self.max_position_embeddings > MAX_POSITIONS).then(|| {
            format!(
                "positions: {} of the model's {}",
                self.positions(),
                self.max_position_embeddings
            )
        })
    }

    /// The sizes the kernels need: heads in whole groups, a head of 128, every matrix width a
    /// multiple of 8 (the kernels read 16-byte words).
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
        for (field, width) in [
            ("hidden_size", self.hidden_size),
            ("intermediate_size", self.intermediate_size),
        ] {
            if !width.is_multiple_of(8) {
                return Err(refuse(field, format!("{width} is not a multiple of 8")));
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
                "{}: only the default RoPE (`rope_type` \"default\", no scaling) is implemented",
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

    /// Absent or `null` (the option is off).
    fn null_or_absent(&self, field: &str) -> Result<(), ModelError> {
        match self.get(field) {
            None => Ok(()),
            Some(value) => Err(refuse(
                field,
                format!("{value}; this engine implements only `null`"),
            )),
        }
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
