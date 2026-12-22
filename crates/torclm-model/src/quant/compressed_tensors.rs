//! compressed-tensors' NVFP4 files (Red Hat's `-NVFP4` and `-NVFP4A16` checkpoints), read as
//! ModelOpt's NVFP4 ([`crate::nvfp4`]): the same packed values and block scales under other names,
//! and global scales stored inverted.
//!
//! The layout read (`quant_method: compressed-tensors`, `format: nvfp4-pack-quantized`): one
//! config group whose weights are 4-bit floats in groups of 16 (`strategy: tensor_group`,
//! symmetric, static), whose input activations are the same with `dynamic: "local"` (a static
//! global scale, block scales computed per call) or absent (`null`: the weight-only `-NVFP4A16`
//! files), no output activations, `targets` `["Linear"]`, `ignore` exactly `["lm_head"]`, no KV
//! cache scheme, `quantization_status: compressed`, empty sparsity and transform configurations.
//! Any other compressed-tensors scheme is refused with its format named.
//!
//! Each projection ships:
//!
//! | compressed-tensors | ModelOpt (what the engine reads) |
//! | --- | --- |
//! | `weight_packed`, U8 `[out, in/2]`, first value in the low nibble | `weight` |
//! | `weight_scale`, F8_E4M3 `[out, in/16]` | `weight_scale` |
//! | `weight_global_scale`, F32 `[1]`, **the reciprocal** of the global scale | `weight_scale_2` = `1 / x` |
//! | `input_global_scale`, F32 `[1]`, **the reciprocal** (absent in `-NVFP4A16`) | `input_scale` = `1 / x` |
//!
//! compressed-tensors stores the scale that quantizes (`x = 448 · 6 / amax`), ModelOpt the one
//! that dequantizes; vLLM reads these files by taking `1.0 / weight_global_scale` once, in FP32,
//! at load, then dequantizes as for ModelOpt (see `CREDITS.md`). [`Checkpoint::open`](crate::Checkpoint::open)
//! does the same: [`modelopt_view`] renames the tensors and marks the two scalars
//! [`TensorInfo::inverted`], whose reads give `fp32(1 / x)` ([`invert_scalar`]), rounded once.
//! From there on the checkpoint is a ModelOpt one: the same checks, kernels and dequantization
//! rule, on the inverted value.

use std::collections::BTreeMap;
use std::path::Path;

use serde_json::{Map, Value};

use super::{FIELD, WeightFormat, equals, object, only, refuse};
use crate::{LoadError, ModelError, TensorInfo};

/// The `format` read.
pub const FORMAT: &str = "nvfp4-pack-quantized";

/// The configuration `q` (`quantization_config`, `quant_method` `compressed-tensors`) checked
/// field by field: [`WeightFormat::Nvfp4`] for the layout of the module documentation, a
/// [`ModelError::Config`] naming the field otherwise (another scheme: its `format` named).
pub fn parse(q: &Map<String, Value>) -> Result<WeightFormat, ModelError> {
    let format = q.get("format").and_then(Value::as_str);
    if format != Some(FORMAT) {
        return Err(refuse(
            &format!("{FIELD}.format"),
            format!(
                "compressed-tensors scheme {} is not read; this engine reads compressed-tensors' \
                 \"{FORMAT}\" (NVFP4), ModelOpt's FP8 and NVFP4, and \"fp8\" block scales",
                q.get("format")
                    .map_or_else(|| "missing".to_string(), Value::to_string)
            ),
        ));
    }
    only(
        q,
        FIELD,
        &[
            "quant_method",
            "format",
            "config_groups",
            "ignore",
            "quantization_status",
            "sparsity_config",
            "transform_config",
            "version",
            "global_compression_ratio",
        ],
    )?;
    equals(q, FIELD, "quantization_status", &Value::from("compressed"))?;
    for key in ["sparsity_config", "transform_config"] {
        if let Some(v) = q.get(key).filter(|v| !v.is_null())
            && v != &Value::Object(Map::new())
        {
            return Err(refuse(
                &format!("{FIELD}.{key}"),
                format!("{v}; this engine reads only an empty one"),
            ));
        }
    }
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
        only(
            group,
            &path,
            &["format", "weights", "input_activations", "targets"],
        )?;
        if group.get("format").is_some_and(|v| !v.is_null()) {
            equals(group, &path, "format", &Value::from(FORMAT))?;
        }
        let weights_path = format!("{path}.weights");
        let weights = object(
            group
                .get("weights")
                .ok_or_else(|| refuse(&weights_path, "missing"))?,
            &weights_path,
        )?;
        scheme(weights, &weights_path, &Value::from(false))?;
        if let Some(inputs) = group.get("input_activations").filter(|v| !v.is_null()) {
            let inputs_path = format!("{path}.input_activations");
            scheme(
                object(inputs, &inputs_path)?,
                &inputs_path,
                &Value::from("local"),
            )?;
        }
        equals(group, &path, "targets", &serde_json::json!(["Linear"]))?;
    }
    equals(q, FIELD, "ignore", &serde_json::json!(["lm_head"]))?;
    Ok(WeightFormat::Nvfp4)
}

/// A compressed-tensors NVFP4 scheme: `num_bits` 4, `type` `float`, `strategy` `tensor_group`,
/// `group_size` 16, `symmetric` true, `dynamic` `dynamic` (false for weights, `"local"` for
/// input activations); `observer` (how the scales were chosen) and `observer_kwargs` accepted
/// whatever they hold, `actorder` and `block_structure` only `null`.
fn scheme(s: &Map<String, Value>, path: &str, dynamic: &Value) -> Result<(), ModelError> {
    only(
        s,
        path,
        &[
            "num_bits",
            "type",
            "strategy",
            "group_size",
            "symmetric",
            "dynamic",
            "observer",
            "observer_kwargs",
        ],
    )?;
    equals(s, path, "num_bits", &Value::from(4))?;
    equals(s, path, "type", &Value::from("float"))?;
    equals(s, path, "strategy", &Value::from("tensor_group"))?;
    equals(s, path, "group_size", &Value::from(crate::nvfp4::GROUP))?;
    equals(s, path, "symmetric", &Value::from(true))?;
    equals(s, path, "dynamic", dynamic)
}

/// True when the compressed-tensors configuration `q` declares input activations (a static input
/// global scale per projection, W4A4's); false for a weight-only (`-NVFP4A16`) one.
pub(super) fn declares_input_scales(q: &Map<String, Value>) -> bool {
    q.get("config_groups")
        .and_then(Value::as_object)
        .is_some_and(|groups| {
            groups
                .values()
                .any(|g| g.get("input_activations").is_some_and(|v| !v.is_null()))
        })
}

/// True when `config.json` in `dir` declares compressed-tensors' NVFP4 format (`quant_method`
/// `compressed-tensors`, `format` `nvfp4-pack-quantized`): [`Checkpoint::open`](crate::Checkpoint::open)
/// then reads the tensors through [`modelopt_view`]. False without a readable `config.json`
/// (the family refuses such a folder when it opens it); the rest of the configuration is
/// checked by [`parse`].
pub fn declared_in(dir: &Path) -> bool {
    let Ok(text) = crate::read_config(dir) else {
        return false;
    };
    let Ok(config) = serde_json::from_str::<Value>(&text) else {
        return false;
    };
    let q = &config[FIELD];
    q["quant_method"] == "compressed-tensors" && q["format"] == FORMAT
}

/// The checkpoint's tensors under ModelOpt's names (module documentation): `….weight_packed` as
/// `….weight`, `….weight_global_scale` as `….weight_scale_2` and `….input_global_scale` as
/// `….input_scale`, each of these two an FP32 scalar (shape `[]`) marked
/// [`TensorInfo::inverted`]; every other tensor unchanged. Refused, naming the tensor, when a
/// global scale is not one FP32 value or a new name is already taken.
pub fn modelopt_view(
    tensors: BTreeMap<String, TensorInfo>,
) -> Result<BTreeMap<String, TensorInfo>, LoadError> {
    let mut out = BTreeMap::new();
    for (name, mut info) in tensors {
        let renamed =
            |from: &str, to: &str| name.strip_suffix(from).map(|base| format!("{base}{to}"));
        if let Some(new) = renamed(".weight_packed", ".weight") {
            info.name = new;
        } else if let Some(new) = renamed(".weight_global_scale", ".weight_scale_2")
            .or_else(|| renamed(".input_global_scale", ".input_scale"))
        {
            if info.dtype != crate::Dtype::F32 || info.bytes != 4 || info.shape.len() > 1 {
                return Err(LoadError::CompressedTensors {
                    tensor: name,
                    detail: format!(
                        "{:?} {:?}; a global scale is one FP32 value",
                        info.dtype, info.shape
                    ),
                });
            }
            info.name = new;
            info.shape = Vec::new();
            info.inverted = true;
        }
        let key = info.name.clone();
        if out.contains_key(&key) {
            return Err(LoadError::CompressedTensors {
                tensor: name,
                detail: format!("read as `{key}`, a name the checkpoint already has"),
            });
        }
        out.insert(key, info);
    }
    Ok(out)
}

/// The bytes of `fp32(1 / x)`, `x` the FP32 value of the four little-endian `bytes` (of tensor
/// `name`): one division, rounded once to nearest, as vLLM's `1.0 / weight_global_scale` in
/// FP32. A value that is not positive and finite gives one that is not either, which the NVFP4
/// scalar checks refuse ([`crate::nvfp4::one_scale`]).
pub fn invert_scalar(name: &str, bytes: &[u8]) -> Result<Vec<u8>, LoadError> {
    let bytes: [u8; 4] = bytes.try_into().map_err(|_| LoadError::CompressedTensors {
        tensor: name.to_string(),
        detail: format!("{} bytes; a global scale is one FP32 value", bytes.len()),
    })?;
    Ok((1.0f32 / f32::from_le_bytes(bytes)).to_le_bytes().to_vec())
}

#[cfg(test)]
mod tests {
    use std::path::PathBuf;

    use super::*;
    use crate::Dtype;

    fn info(name: &str, dtype: Dtype, shape: Vec<u64>, bytes: u64) -> (String, TensorInfo) {
        (
            name.to_string(),
            TensorInfo {
                name: name.to_string(),
                dtype,
                shape,
                file: PathBuf::from("a.safetensors"),
                offset: 0,
                bytes,
                inverted: false,
            },
        )
    }

    #[test]
    fn the_view_renames_and_marks_the_global_scales() {
        let p = "model.layers.0.mlp.down_proj";
        let tensors: BTreeMap<_, _> = [
            info(&format!("{p}.weight_packed"), Dtype::U8, vec![4, 8], 32),
            info(&format!("{p}.weight_scale"), Dtype::F8E4M3, vec![4, 1], 4),
            info(&format!("{p}.weight_global_scale"), Dtype::F32, vec![1], 4),
            info(&format!("{p}.input_global_scale"), Dtype::F32, vec![1], 4),
            info("model.norm.weight", Dtype::BF16, vec![16], 32),
        ]
        .into_iter()
        .collect();
        let view = modelopt_view(tensors).unwrap();
        let names: Vec<&str> = view.keys().map(String::as_str).collect();
        assert_eq!(
            names,
            [
                "model.layers.0.mlp.down_proj.input_scale",
                "model.layers.0.mlp.down_proj.weight",
                "model.layers.0.mlp.down_proj.weight_scale",
                "model.layers.0.mlp.down_proj.weight_scale_2",
                "model.norm.weight",
            ]
        );
        for (name, t) in &view {
            assert_eq!(&t.name, name);
            let scalar = name.ends_with("_scale_2") || name.ends_with("input_scale");
            assert_eq!(t.inverted, scalar, "{name}");
            if scalar {
                assert!(t.shape.is_empty());
            }
        }
    }

    #[test]
    fn a_clash_or_a_wide_global_scale_is_refused() {
        let p = "model.layers.0.self_attn.q_proj";
        let clash: BTreeMap<_, _> = [
            info(&format!("{p}.weight_packed"), Dtype::U8, vec![4, 8], 32),
            info(&format!("{p}.weight"), Dtype::U8, vec![4, 8], 32),
        ]
        .into_iter()
        .collect();
        let text = modelopt_view(clash).unwrap_err().to_string();
        assert!(
            text.contains("weight_packed") && text.contains("already"),
            "{text}"
        );
        let wide: BTreeMap<_, _> = [info(
            &format!("{p}.weight_global_scale"),
            Dtype::F32,
            vec![2],
            8,
        )]
        .into_iter()
        .collect();
        let text = modelopt_view(wide).unwrap_err().to_string();
        assert!(text.contains("weight_global_scale"), "{text}");
    }

    #[test]
    fn inverting_is_one_fp32_division() {
        // Layer 0 of Red Hat's 8B: 1.056e4 (q/k/v) and 3.872e3 (down_proj) become ModelOpt-range
        // global scales.
        for x in [10560.0f32, 3872.0, 4608.0, 0.1] {
            let got = invert_scalar("s", &x.to_le_bytes()).unwrap();
            assert_eq!(got, (1.0f32 / x).to_le_bytes());
        }
        assert!(invert_scalar("s", &[0; 3]).is_err());
    }
}
