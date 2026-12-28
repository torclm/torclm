//! How a checkpoint stores its weights: `config.json`'s `quantization_config`, read into a
//! [`WeightFormat`], every layout this engine does not implement refused naming its field.
//!
//! Two FP8 layouts are read (design §5 of M4b), both e4m3 projections with the embedding, the
//! norms and `lm_head` left in BF16:
//!
//! - `quant_method: "fp8"` (transformers' `FineGrainedFP8Config`): `fmt` `e4m3`,
//!   `weight_block_size` `[128, 128]`, one BF16 `weight_scale_inv` per 128 × 128 block.
//!   `activation_scheme` only matters to a runtime that quantizes the activations too, which
//!   this one does not: any is accepted.
//! - `quant_method: "modelopt"` (NVIDIA's ModelOpt checkpoints): `quant_algo` `FP8`, one
//!   config group whose weights and input activations are 8-bit floats with static scales
//!   (`dynamic: false`), `ignore` exactly `["lm_head"]`, and a `kv_cache_scheme`, if any, of
//!   8-bit floats with static scales. One FP32 `weight_scale` per matrix.
//!
//! One NVFP4 layout is read (0.6.0), ModelOpt's `quant_algo: NVFP4`: one config group whose
//! weights and input activations are 4-bit floats (E2M1) in groups of 16 values with static
//! scales, `ignore` exactly `["lm_head"]`, and a `kv_cache_scheme`, if any, of 8-bit floats with
//! static scales. Each projection ships its packed values (two a byte), one E4M3 block scale per
//! 16 values and one FP32 global scale ([`crate::nvfp4`]). compressed-tensors' NVFP4 files
//! (Red Hat's, `format: nvfp4-pack-quantized`) are the same format under other names, their
//! global scales stored inverted ([`compressed_tensors`]); any other compressed-tensors scheme is
//! refused with its format named.
//!
//! The weight format belongs to the checkpoint, not to the precision configuration: the engine
//! computes with BF16 activations by default (W8A16, W4A16), so `--exact` changes nothing here.

use serde_json::{Map, Value};

use crate::ModelError;

pub mod compressed_tensors;

/// How a checkpoint stores the projections of its layers.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, PartialOrd, Ord, Default)]
pub enum WeightFormat {
    /// Every weight in BF16 (no `quantization_config`).
    #[default]
    Bf16,
    /// e4m3 projections, one BF16 scale per 128 × 128 block (`weight_scale_inv`).
    Fp8Block128,
    /// e4m3 projections, one FP32 scale per matrix (`weight_scale`).
    Fp8PerTensor,
    /// NVFP4 projections (ModelOpt): E2M1 values two a byte (`weight`), one E4M3 scale per 16
    /// values (`weight_scale`), one FP32 global scale per matrix (`weight_scale_2`).
    Nvfp4,
}

impl WeightFormat {
    /// The format `blocks::linear` picks a projection's kernel family by.
    pub fn linear_format(self) -> crate::blocks::LinearFormat {
        use crate::blocks::LinearFormat;
        match self {
            WeightFormat::Bf16 => LinearFormat::Bf16,
            WeightFormat::Fp8Block128 | WeightFormat::Fp8PerTensor => LinearFormat::Fp8,
            WeightFormat::Nvfp4 => LinearFormat::Nvfp4,
        }
    }

    /// The start-up line naming the linear route's decode rows for weights of this format:
    /// `decode rows: tc (nvfp4)` (the tc formats this checkpoint can use) when `route` sends
    /// them to the tensor-core decode kernel, `decode rows: gemv` on the GEMV kernels,
    /// `decode rows: gemm (reproducible)` under the reproducible route.
    pub fn decode_rows_line(self, route: torclm_kernels::registry::LinearRoute) -> String {
        use torclm_kernels::registry::LinearRoute;
        if crate::blocks::decode_rows_on_tc(route, self.linear_format()) {
            format!(
                "decode rows: {}",
                crate::blocks::route_label(route, self.linear_format())
            )
        } else if route == LinearRoute::MmaAlways {
            "decode rows: gemm (reproducible)".to_string()
        } else {
            "decode rows: gemv".to_string()
        }
    }
    /// The start-up line naming the format (`weights bf16`, `weights fp8 e4m3, 128x128 block
    /// scales`, `weights fp8 e4m3, per-tensor scales`), printed beside the precision line.
    pub fn line(&self) -> String {
        match self {
            WeightFormat::Bf16 => "weights bf16",
            WeightFormat::Fp8Block128 => "weights fp8 e4m3, 128x128 block scales",
            WeightFormat::Fp8PerTensor => "weights fp8 e4m3, per-tensor scales",
            WeightFormat::Nvfp4 => {
                "weights nvfp4 e2m1, 16-value e4m3 scales, per-tensor fp32 scale"
            }
        }
        .to_string()
    }

    /// A short name for a CSV column: `bf16`, `fp8-e4m3-block128`, `fp8-e4m3-per-tensor`,
    /// `nvfp4`.
    pub fn name(&self) -> &'static str {
        match self {
            WeightFormat::Bf16 => "bf16",
            WeightFormat::Fp8Block128 => "fp8-e4m3-block128",
            WeightFormat::Fp8PerTensor => "fp8-e4m3-per-tensor",
            WeightFormat::Nvfp4 => "nvfp4",
        }
    }

    /// Bytes `params` projection values take as stored, with the scales stored beside each value
    /// in the arena: 2 a value (BF16), 1 (FP8; its FP32 scale grids are counted apart), or half a
    /// byte plus one E4M3 block scale per 16 values (NVFP4: `params / 2 + params / 16`, the
    /// FP32 global scales left out). `params` is a whole number of 16-value groups for NVFP4.
    pub fn stored_bytes(&self, params: u64) -> u64 {
        match self {
            WeightFormat::Bf16 => 2 * params,
            WeightFormat::Fp8Block128 | WeightFormat::Fp8PerTensor => params,
            WeightFormat::Nvfp4 => params / 2 + params / crate::nvfp4::GROUP as u64,
        }
    }

    /// What a projection's scale tensor is called after the projection's `…weight` name:
    /// `weight_scale_inv` (block scales; the value is multiplied despite the name), `weight_scale`
    /// (per-tensor FP8; NVFP4's E4M3 block scales), or `None` for BF16.
    pub fn scale_suffix(&self) -> Option<&'static str> {
        match self {
            WeightFormat::Bf16 => None,
            WeightFormat::Fp8Block128 => Some("weight_scale_inv"),
            WeightFormat::Fp8PerTensor | WeightFormat::Nvfp4 => Some("weight_scale"),
        }
    }

    /// True for the FP8 formats.
    pub fn is_fp8(&self) -> bool {
        matches!(self, WeightFormat::Fp8Block128 | WeightFormat::Fp8PerTensor)
    }

    /// True for NVFP4.
    pub fn is_nvfp4(&self) -> bool {
        *self == WeightFormat::Nvfp4
    }
}

/// The key of `config.json` read here.
const FIELD: &str = "quantization_config";

fn refuse(path: &str, detail: impl Into<String>) -> ModelError {
    ModelError::Config {
        field: path.to_string(),
        detail: detail.into(),
    }
}

/// The object at `path` (`value` itself), refused when it is not one.
fn object<'a>(value: &'a Value, path: &str) -> Result<&'a Map<String, Value>, ModelError> {
    value
        .as_object()
        .ok_or_else(|| refuse(path, format!("{value}, not an object")))
}

/// Refuses a key of `map` outside `known` whose value is not `null`, naming it: a key this
/// engine does not read may change what the others mean.
fn only(map: &Map<String, Value>, path: &str, known: &[&str]) -> Result<(), ModelError> {
    match map
        .iter()
        .find(|(key, value)| !value.is_null() && !known.contains(&key.as_str()))
    {
        // A key comes from a downloaded file: escaped, so it cannot carry control characters
        // to the terminal (values are printed as JSON, which escapes them).
        Some((key, value)) => Err(refuse(
            &format!("{path}.{}", key.escape_debug()),
            format!("{value}; this engine does not read this key"),
        )),
        None => Ok(()),
    }
}

/// `map[key]` must be `want`, naming `path.key` otherwise.
fn equals(map: &Map<String, Value>, path: &str, key: &str, want: &Value) -> Result<(), ModelError> {
    match map.get(key) {
        Some(found) if found == want => Ok(()),
        found => Err(refuse(
            &format!("{path}.{key}"),
            format!(
                "{}; this engine reads only {want}",
                found.map_or_else(|| "missing".to_string(), Value::to_string)
            ),
        )),
    }
}

/// The format of the checkpoint whose `config.json` is `config`: [`WeightFormat::Bf16`] when it
/// has no `quantization_config` (or `null`), an FP8 format for the two layouts of the module
/// documentation, and a [`ModelError::Config`] naming the field (as a JSON path, such as
/// `quantization_config.weight_block_size`) for anything else.
pub fn parse_quantization_config(config: &Map<String, Value>) -> Result<WeightFormat, ModelError> {
    let Some(value) = config.get(FIELD).filter(|v| !v.is_null()) else {
        return Ok(WeightFormat::Bf16);
    };
    let q = object(value, FIELD)?;
    match q.get("quant_method").and_then(Value::as_str) {
        Some("fp8") => fine_grained_fp8(q),
        Some("modelopt") if q.get("quant_algo") == Some(&Value::from("NVFP4")) => modelopt_nvfp4(q),
        Some("modelopt") => modelopt_fp8(q),
        Some("compressed-tensors") => compressed_tensors::parse(q),
        _ => Err(refuse(
            &format!("{FIELD}.quant_method"),
            format!(
                "{}; this engine reads \"fp8\" (128 x 128 block scales), \"modelopt\" \
                 (FP8, per-tensor scales; NVFP4) and \"compressed-tensors\" (NVFP4)",
                q.get("quant_method")
                    .map_or_else(|| "missing".to_string(), Value::to_string)
            ),
        )),
    }
}

/// The block-scale layout: `fmt` e4m3 (or absent), `weight_block_size` `[128, 128]`.
fn fine_grained_fp8(q: &Map<String, Value>) -> Result<WeightFormat, ModelError> {
    only(
        q,
        FIELD,
        &[
            "quant_method",
            "fmt",
            "weight_block_size",
            "activation_scheme",
        ],
    )?;
    // Absent is accepted (transformers' `FineGrainedFP8Config` has no such key); the tensors'
    // dtype is checked against the headers in any case.
    if q.get("fmt").is_some_and(|v| !v.is_null()) {
        equals(q, FIELD, "fmt", &Value::from("e4m3"))?;
    }
    equals(
        q,
        FIELD,
        "weight_block_size",
        &serde_json::json!([128, 128]),
    )?;
    Ok(WeightFormat::Fp8Block128)
}

/// The ModelOpt layout: FP8, static scales, only `lm_head` left out.
fn modelopt_fp8(q: &Map<String, Value>) -> Result<WeightFormat, ModelError> {
    modelopt(q, "FP8", static_fp8).map(|()| WeightFormat::Fp8PerTensor)
}

/// The ModelOpt NVFP4 layout: 4-bit floats in groups of 16 with static scales, only `lm_head`
/// left out.
fn modelopt_nvfp4(q: &Map<String, Value>) -> Result<WeightFormat, ModelError> {
    modelopt(q, "NVFP4", static_nvfp4).map(|()| WeightFormat::Nvfp4)
}

/// A ModelOpt configuration of `quant_algo` `algo`: one config group whose weights and input
/// activations are each a `scheme`, targets `["Linear"]`, `ignore` exactly `["lm_head"]`, and a
/// `kv_cache_scheme`, if any, of 8-bit floats with static scales.
fn modelopt(
    q: &Map<String, Value>,
    algo: &str,
    scheme: fn(&Map<String, Value>, &str) -> Result<(), ModelError>,
) -> Result<(), ModelError> {
    only(
        q,
        FIELD,
        &[
            "quant_method",
            "quant_algo",
            "config_groups",
            "ignore",
            "kv_cache_scheme",
            "producer",
        ],
    )?;
    equals(q, FIELD, "quant_algo", &Value::from(algo))?;
    let groups_path = format!("{FIELD}.config_groups");
    let groups = object(
        q.get("config_groups")
            .ok_or_else(|| refuse(&groups_path, "missing"))?,
        &groups_path,
    )?;
    if groups.len() != 1 {
        return Err(refuse(
            &groups_path,
            format!("{} groups; this engine reads exactly one", groups.len()),
        ));
    }
    for (name, group) in groups {
        let path = format!("{groups_path}.{}", name.escape_debug());
        let group = object(group, &path)?;
        only(group, &path, &["weights", "input_activations", "targets"])?;
        for part in ["weights", "input_activations"] {
            let part_path = format!("{path}.{part}");
            let part_scheme = object(
                group
                    .get(part)
                    .ok_or_else(|| refuse(&part_path, "missing"))?,
                &part_path,
            )?;
            scheme(part_scheme, &part_path)?;
        }
        equals(group, &path, "targets", &serde_json::json!(["Linear"]))?;
    }
    equals(q, FIELD, "ignore", &serde_json::json!(["lm_head"]))?;
    if let Some(kv) = q.get("kv_cache_scheme").filter(|v| !v.is_null()) {
        let path = format!("{FIELD}.kv_cache_scheme");
        static_fp8(object(kv, &path)?, &path)?;
    }
    Ok(())
}

/// A ModelOpt scheme of 4-bit floats in groups of 16 with static scales: `num_bits` 4, `type`
/// `float`, `group_size` 16, `dynamic` false.
fn static_nvfp4(scheme: &Map<String, Value>, path: &str) -> Result<(), ModelError> {
    only(scheme, path, &["num_bits", "type", "dynamic", "group_size"])?;
    equals(scheme, path, "num_bits", &Value::from(4))?;
    equals(scheme, path, "type", &Value::from("float"))?;
    equals(
        scheme,
        path,
        "group_size",
        &Value::from(crate::nvfp4::GROUP),
    )?;
    equals(scheme, path, "dynamic", &Value::from(false))
}

/// A ModelOpt scheme of 8-bit floats with static scales: `num_bits` 8, `type` `float`,
/// `dynamic` false.
fn static_fp8(scheme: &Map<String, Value>, path: &str) -> Result<(), ModelError> {
    only(scheme, path, &["num_bits", "type", "dynamic"])?;
    equals(scheme, path, "num_bits", &Value::from(8))?;
    equals(scheme, path, "type", &Value::from("float"))?;
    equals(scheme, path, "dynamic", &Value::from(false))
}

/// True when `config.json` declares a static input (activation) scale per projection, which FP4
/// activations (W4A4) multiply by: every ModelOpt configuration (`input_scale`), and a
/// compressed-tensors NVFP4 one with input activations (`input_global_scale`); false for BF16,
/// `fp8` block scales and compressed-tensors' weight-only files (`-NVFP4A16`). Read after
/// [`parse_quantization_config`] accepted the configuration.
pub fn declares_input_scales(config: &Map<String, Value>) -> bool {
    let Some(q) = config.get(FIELD).and_then(Value::as_object) else {
        return false;
    };
    match q.get("quant_method").and_then(Value::as_str) {
        Some("modelopt") => true,
        Some("compressed-tensors") => compressed_tensors::declares_input_scales(q),
        _ => false,
    }
}

/// True when `config.json`'s `quantization_config` is compressed-tensors' (Red Hat's NVFP4
/// files).
pub fn is_compressed_tensors(config: &Map<String, Value>) -> bool {
    config
        .get(FIELD)
        .and_then(|q| q.get("quant_method"))
        .is_some_and(|m| m == "compressed-tensors")
}

/// True when `config.json` declares KV cache scales (a ModelOpt `kv_cache_scheme`): the
/// checkpoint then ships a `k_scale` and a `v_scale` per layer. Read after
/// [`parse_quantization_config`] accepted the configuration.
pub fn declares_kv_cache_scales(config: &Map<String, Value>) -> bool {
    config
        .get(FIELD)
        .and_then(|q| q.get("kv_cache_scheme"))
        .is_some_and(|kv| !kv.is_null())
}

#[cfg(test)]
mod tests {
    use super::*;

    fn parse(value: Value) -> Result<WeightFormat, ModelError> {
        parse_quantization_config(value.as_object().unwrap())
    }

    #[test]
    fn the_lines_and_sizes_of_each_format() {
        assert_eq!(WeightFormat::default(), WeightFormat::Bf16);
        assert_eq!(WeightFormat::Bf16.line(), "weights bf16");
        assert_eq!(
            WeightFormat::Fp8Block128.line(),
            "weights fp8 e4m3, 128x128 block scales"
        );
        assert_eq!(
            WeightFormat::Fp8PerTensor.line(),
            "weights fp8 e4m3, per-tensor scales"
        );
        assert_eq!(WeightFormat::Bf16.stored_bytes(32), 64);
        assert_eq!(WeightFormat::Fp8Block128.stored_bytes(32), 32);
        // 32 NVFP4 values: 16 bytes of packed pairs and 2 block scales.
        assert_eq!(WeightFormat::Nvfp4.stored_bytes(32), 18);
        assert_eq!(
            WeightFormat::Nvfp4.line(),
            "weights nvfp4 e2m1, 16-value e4m3 scales, per-tensor fp32 scale"
        );
        assert_eq!(WeightFormat::Nvfp4.name(), "nvfp4");
        assert!(WeightFormat::Nvfp4.is_nvfp4() && !WeightFormat::Nvfp4.is_fp8());
        assert_eq!(
            WeightFormat::Fp8PerTensor.scale_suffix(),
            Some("weight_scale")
        );
        assert_eq!(WeightFormat::Bf16.scale_suffix(), None);
    }

    #[test]
    fn an_unknown_key_is_named_escaped() {
        let refused = parse(serde_json::json!({ "quantization_config": {
            "quant_method": "fp8", "weight_block_size": [128, 128], "x\u{1b}[2Jy": 1
        }}))
        .unwrap_err();
        let ModelError::Config { field, .. } = &refused else {
            panic!("{refused:?}")
        };
        assert_eq!(field, "quantization_config.x\\u{1b}[2Jy");
        assert!(!refused.to_string().contains('\u{1b}'));
    }

    #[test]
    fn absent_or_null_is_bf16_and_a_non_object_is_refused() {
        assert_eq!(parse(serde_json::json!({})).unwrap(), WeightFormat::Bf16);
        assert_eq!(
            parse(serde_json::json!({ "quantization_config": null })).unwrap(),
            WeightFormat::Bf16
        );
        let refused = parse(serde_json::json!({ "quantization_config": 3 })).unwrap_err();
        assert!(refused.to_string().contains("quantization_config"));
    }
}
