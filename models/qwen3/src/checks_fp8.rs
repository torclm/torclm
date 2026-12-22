//! FP8 weights in the family's checks: the tiny model with e4m3 projections, and reading a
//! checkpoint's projections as float64 whatever their format.
//!
//! - [`tiny_fp8_forward_matches_cpu`] and [`tiny_fp8_forward_tied_matches_cpu`]: the tiny model
//!   of `checks` (`tie_word_embeddings` false, then true) with its seven projections a layer
//!   stored in e4m3, each with a BF16 `weight_scale_inv` grid of distinct scales, written as a
//!   real checkpoint (`quantization_config` included) and loaded as one, so the forward pass
//!   runs the FP8 kernels (prompt rows on the FP8 GEMM, decode rows on the FP8 GEMV). The
//!   float64 reference runs on the dequantized weights (`torclm_reference::fp8::dequantize`, the
//!   rule the kernels follow), with the tiny BF16 check's bound. Planted, besides that check's
//!   faults: the reference with every projection's grid shifted by one block along `k` (block
//!   `(r, c)` scaled by block `(r, c + 1)`'s scale) must fail.
//!   Before the reference, the same steps on the model's dequantized BF16 copy (written as a BF16
//!   checkpoint) must give the same logits bit for bit: the FP8 kernels against the BF16 ones.
//! - [`tiny_fp8_per_tensor_forward_matches_cpu`]: the same with NVIDIA's ModelOpt layout, one
//!   FP32 `weight_scale` per projection (q, k and v three different scalars, so the fused q/k/v
//!   grid has three bands), the unused `input_scale`, `k_scale` and `v_scale` shipped too. A
//!   shifted grid is the same grid here, so its planted fault is the reference with each fused
//!   member read with its neighbour's scalar (q with k's, k with v's, v with q's; gate and up
//!   swapped): a band boundary read on the wrong side.
//! - [`read_weight_f64`]: a tensor as float64, an FP8 projection dequantized first; the layer
//!   check reads the real weights with it, so it runs on an FP8 checkpoint too.

use std::path::Path;

use safetensors::tensor::TensorView;
use torclm_model::fp8::{FP8_BLOCK, scale_grid};
use torclm_model::{Checkpoint, Dtype, ModelError, WeightFormat};
use torclm_reference::fp8::{dequantize, e4m3_to_f32};

use crate::checks::Stream;
use crate::reference::{LayerWeightsF64, ModelWeightsF64};
use crate::weights::{projection_names, read_f64, scale_name};
use crate::{EMBED, FINAL_NORM, LM_HEAD, LayerTensors, Qwen3Config, expected_tensors};

fn text(e: impl std::fmt::Display) -> String {
    e.to_string()
}

/// The tiny FP8 model against its float64 reference on the dequantized weights.
pub fn tiny_fp8_forward_matches_cpu(gpu: &torclm_gpu::Gpu, scratch: &Path) -> Result<(), String> {
    crate::checks::tiny_forward_with(gpu, scratch, false, WeightFormat::Fp8Block128)
}

/// [`tiny_fp8_forward_matches_cpu`] with tied embeddings (no `lm_head.weight`).
pub fn tiny_fp8_forward_tied_matches_cpu(
    gpu: &torclm_gpu::Gpu,
    scratch: &Path,
) -> Result<(), String> {
    crate::checks::tiny_forward_with(gpu, scratch, true, WeightFormat::Fp8Block128)
}

/// The tiny per-tensor FP8 model against its float64 reference on the dequantized weights.
pub fn tiny_fp8_per_tensor_forward_matches_cpu(
    gpu: &torclm_gpu::Gpu,
    scratch: &Path,
) -> Result<(), String> {
    crate::checks::tiny_forward_with(gpu, scratch, false, WeightFormat::Fp8PerTensor)
}

/// `config` with the `quantization_config` of `format`: 128 × 128 block scales (the model
/// makers' layout), or ModelOpt's per-tensor scales with static KV cache scales (NVIDIA's).
pub(crate) fn with_fp8(mut config: serde_json::Value, format: WeightFormat) -> serde_json::Value {
    let static_fp8 = serde_json::json!({ "dynamic": false, "num_bits": 8, "type": "float" });
    config["quantization_config"] = match format {
        WeightFormat::Fp8PerTensor => serde_json::json!({
            "quant_method": "modelopt",
            "quant_algo": "FP8",
            "config_groups": { "group_0": {
                "input_activations": static_fp8,
                "weights": static_fp8,
                "targets": ["Linear"]
            }},
            "ignore": ["lm_head"],
            "kv_cache_scheme": static_fp8
        }),
        _ => serde_json::json!({
            "quant_method": "fp8",
            "fmt": "e4m3",
            "weight_block_size": [128, 128],
            "activation_scheme": "dynamic"
        }),
    };
    config
}

/// How the float64 reference reads the FP8 projections' scales: as they are, or with one of the
/// planted faults of the tiny FP8 checks.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ScaleReading {
    /// Each projection with its own scales.
    AsStored,
    /// Every grid moved by one block along `k`: block `(r, c)` takes the scale of
    /// `(r, (c + 1) mod (k / 128))`.
    ShiftedOneBlock,
    /// Each fused member with its neighbour's scales: q with k's, k with v's, v with q's, gate
    /// with up's and up with gate's (the members' shapes must allow it: per-tensor scalars).
    Neighbours,
}

/// The projection whose scales `name` reads under [`ScaleReading::Neighbours`]: the next member
/// of its fused weight, round the members; `o_proj` and `down_proj` their own.
fn neighbour(name: &str) -> String {
    const ROUNDS: [(&str, &str); 5] = [
        ("self_attn.q_proj.", "self_attn.k_proj."),
        ("self_attn.k_proj.", "self_attn.v_proj."),
        ("self_attn.v_proj.", "self_attn.q_proj."),
        ("mlp.gate_proj.", "mlp.up_proj."),
        ("mlp.up_proj.", "mlp.gate_proj."),
    ];
    ROUNDS
        .iter()
        .find(|(from, _)| name.contains(from))
        .map_or_else(|| name.to_string(), |(from, to)| name.replace(from, to))
}

/// The finite e4m3 codes with their values, for the nearest-code search.
fn codes() -> Vec<(u8, f32)> {
    (0..=255u8)
        .filter_map(|b| e4m3_to_f32(b).map(|v| (b, v)))
        .collect()
}

/// The e4m3 code nearest `x` (one of them on a tie).
fn nearest(codes: &[(u8, f32)], x: f32) -> u8 {
    let mut best = codes[0];
    for &c in codes {
        if (c.1 - x).abs() < (best.1 - x).abs() {
            best = c;
        }
    }
    best.0
}

/// BF16 bits of `x` (rounded through float64, to nearest even).
fn bf16_bits(x: f64) -> u16 {
    ((torclm_reference::bf16::round(x) as f32).to_bits() >> 16) as u16
}

/// Writes `config.json` and a `model.safetensors` of a tiny FP8 model of `format` into `dir`:
/// the projections e4m3 (codes nearest uniform values in `[-448, 448]`), each with its scales,
/// `sqrt(3 / k) / 448` times a factor in `[0.5, 1.5]` (so the dequantized projections keep values
/// near 1 as the BF16 tiny model's): a BF16 grid with every block its own scale, or one FP32
/// scalar (with an `input_scale`, and `k_scale`, `v_scale` for k and v, which the engine does
/// not use), refused unless q, k and v get three different scalars. Everything else BF16 as
/// there.
pub(crate) fn write_tiny_fp8_model(
    dir: &Path,
    config: &serde_json::Value,
    format: WeightFormat,
) -> Result<(), String> {
    let parsed = Qwen3Config::parse(&config.to_string()).map_err(text)?;
    if parsed.weight_format != format || !format.is_fp8() {
        return Err(format!(
            "the tiny FP8 configuration is read as `{}`, not `{}`",
            parsed.weight_format.line(),
            format.line()
        ));
    }
    std::fs::write(dir.join("config.json"), config.to_string()).map_err(text)?;
    let projections: Vec<String> = (0..parsed.num_hidden_layers)
        .flat_map(projection_names)
        .collect();
    let codes = codes();
    let mut stream = Stream(0x6670_3865_3466);
    let mut tensors: Vec<(String, safetensors::Dtype, Vec<usize>, Vec<u8>)> = Vec::new();
    let mut scalars: Vec<(String, f32)> = Vec::new();
    let bf16 = |values: &[f64]| -> Vec<u8> {
        values
            .iter()
            .flat_map(|&v| bf16_bits(v).to_le_bytes())
            .collect()
    };
    for (name, shape) in expected_tensors(&parsed) {
        let shape: Vec<usize> = shape.iter().map(|&d| d as usize).collect();
        let len: usize = shape.iter().product();
        if !projections.contains(&name) {
            // As the BF16 tiny model: norms near 1, `lm_head` scaled like a projection.
            let values: Vec<f64> = match shape[..] {
                [_] => (0..len).map(|_| 1.0 + stream.next(0.25)).collect(),
                [_, k] if name != EMBED => (0..len)
                    .map(|_| stream.next((3.0 / k as f64).sqrt()))
                    .collect(),
                _ => (0..len).map(|_| stream.next(1.0)).collect(),
            };
            tensors.push((name, safetensors::Dtype::BF16, shape, bf16(&values)));
            continue;
        }
        let (n, k) = (shape[0], shape[1]);
        let bytes: Vec<u8> = (0..len)
            .map(|_| nearest(&codes, stream.next(448.0) as f32))
            .collect();
        let unit = (3.0 / k as f64).sqrt() / 448.0;
        let scale = scale_name(&name, format).ok_or("no scale name")?;
        let base = name.trim_end_matches("weight").to_string();
        tensors.push((name, safetensors::Dtype::F8_E4M3, shape, bytes));
        if format == WeightFormat::Fp8Block128 {
            let grid: Vec<f64> = (0..(n / FP8_BLOCK) * (k / FP8_BLOCK))
                .map(|_| unit * (1.0 + stream.next(0.5)))
                .collect();
            let grid_shape = vec![n / FP8_BLOCK, k / FP8_BLOCK];
            tensors.push((scale, safetensors::Dtype::BF16, grid_shape, bf16(&grid)));
            continue;
        }
        let scalar = |v: f32| v.to_le_bytes().to_vec();
        let value = (unit * (1.0 + stream.next(0.5))) as f32;
        scalars.push((base.clone(), value));
        tensors.push((scale, safetensors::Dtype::F32, Vec::new(), scalar(value)));
        let input = format!("{base}input_scale");
        tensors.push((input, safetensors::Dtype::F32, Vec::new(), scalar(0.01)));
        for (member, cache) in [
            ("self_attn.k_proj.", "k_scale"),
            ("self_attn.v_proj.", "v_scale"),
        ] {
            if parsed.kv_cache_scales && base.ends_with(member) {
                let name = format!("{base}{cache}");
                tensors.push((name, safetensors::Dtype::F32, Vec::new(), scalar(1.0)));
            }
        }
    }
    // Three bands in each fused q/k/v grid: q, k and v scalars all different.
    for qkv in scalars.chunks(7) {
        if !(qkv[0].0.ends_with("q_proj.") && qkv[2].0.ends_with("v_proj.")) {
            return Err(format!(
                "the scalars are not in layer order at {}",
                qkv[0].0
            ));
        }
        let (q, k, v) = (qkv[0].1, qkv[1].1, qkv[2].1);
        if q == k || k == v || q == v {
            return Err(format!(
                "{}: the q, k and v scalars ({q}, {k}, {v}) are not three different values",
                qkv[0].0
            ));
        }
    }
    let views = tensors
        .iter()
        .map(|(name, dtype, shape, bytes)| {
            TensorView::new(*dtype, shape.clone(), bytes).map(|view| (name.clone(), view))
        })
        .collect::<Result<Vec<_>, _>>()
        .map_err(text)?;
    safetensors::serialize_to_file(views, None, &dir.join("model.safetensors")).map_err(text)
}

/// A BF16 checkpoint of the tiny FP8 model in `ckpt` (configuration `config`, without
/// `quantization_config`) in a new folder under `scratch`: every projection dequantized on the
/// CPU by the kernels' rule, every other tensor as it is.
pub(crate) fn dequantized_tiny_copy(
    scratch: &Path,
    ckpt: &Checkpoint,
    c: &Qwen3Config,
    config: serde_json::Value,
) -> Result<tempfile::TempDir, String> {
    let dir = tempfile::Builder::new()
        .prefix("tiny-copy-")
        .tempdir_in(scratch)
        .map_err(text)?;
    std::fs::write(dir.path().join("config.json"), config.to_string()).map_err(text)?;
    let tensors = expected_tensors(c)
        .into_iter()
        .map(|(name, shape)| {
            let values = read_weight_f64(ckpt, &name, c.weight_format, ScaleReading::AsStored)
                .map_err(text)?;
            let bytes: Vec<u8> = values
                .iter()
                .flat_map(|&v| bf16_bits(v).to_le_bytes())
                .collect();
            Ok((name, shape.iter().map(|&d| d as usize).collect(), bytes))
        })
        .collect::<Result<Vec<(String, Vec<usize>, Vec<u8>)>, String>>()?;
    let views = tensors
        .iter()
        .map(|(name, shape, bytes)| {
            TensorView::new(safetensors::Dtype::BF16, shape.clone(), bytes)
                .map(|view| (name.clone(), view))
        })
        .collect::<Result<Vec<_>, _>>()
        .map_err(text)?;
    safetensors::serialize_to_file(views, None, &dir.path().join("model.safetensors"))
        .map_err(text)?;
    Ok(dir)
}

/// Refuses two runs' logits (`fp8`, then `copy`'s) that differ in any bit; prints the count.
pub(crate) fn same_bits(fp8: &[Vec<f64>], copy: &[Vec<f64>], label: &str) -> Result<(), String> {
    if fp8.len() != copy.len() {
        return Err(format!(
            "{label}: {} steps on FP8 weights, {} on the copy",
            fp8.len(),
            copy.len()
        ));
    }
    for (step, (a, b)) in fp8.iter().zip(copy).enumerate() {
        if a.len() != b.len() {
            return Err(format!(
                "{label}, step {step}: {} logits on FP8 weights, {} on the copy",
                a.len(),
                b.len()
            ));
        }
        if let Some(j) = (0..a.len()).find(|&j| a[j].to_bits() != b[j].to_bits()) {
            return Err(format!(
                "{label}, step {step}, logit {j}: {} on FP8 weights, {} on the dequantized BF16 \
                 copy",
                a[j], b[j]
            ));
        }
    }
    println!(
        "INFO {label}: the dequantized BF16 copy gives the same logits, bit for bit ({} steps of \
         {} logits)",
        fp8.len(),
        fp8.first().map_or(0, Vec::len)
    );
    Ok(())
}

/// Tensor `name` of `ckpt` as float64: BF16 widened ([`read_f64`]), or an e4m3 projection
/// dequantized to BF16 with its grid (scale tensor of `format`), then widened. `reading` says
/// whose scales and where ([`ScaleReading`]): as stored for the weights, or a planted fault.
pub fn read_weight_f64(
    ckpt: &Checkpoint,
    name: &str,
    format: WeightFormat,
    reading: ScaleReading,
) -> Result<Vec<f64>, ModelError> {
    if format.is_nvfp4()
        && let Some(info) = ckpt.tensors.get(name).filter(|t| t.dtype == Dtype::U8)
    {
        return read_nvfp4_f64(ckpt, name, info, reading);
    }
    let Some(info) = ckpt.tensors.get(name).filter(|t| t.dtype == Dtype::F8E4M3) else {
        return read_f64(ckpt, name);
    };
    let refuse = |detail: String| ModelError::Scale {
        name: name.to_string(),
        detail,
    };
    let [n, k] = info.shape[..] else {
        return Err(refuse(format!("an FP8 tensor of shape {:?}", info.shape)));
    };
    let (n, k) = (n as usize, k as usize);
    let owner = match reading {
        ScaleReading::Neighbours => neighbour(name),
        _ => name.to_string(),
    };
    let scale = scale_name(&owner, format).ok_or_else(|| refuse("no scale tensor".to_string()))?;
    let scale_info = ckpt
        .tensors
        .get(&scale)
        .ok_or_else(|| ModelError::MissingTensor {
            name: scale.clone(),
        })?;
    let mut grid = scale_grid(scale_info, &scale_info.read_bytes()?, format, n, k)?;
    let width = k / FP8_BLOCK;
    let shift = usize::from(reading == ScaleReading::ShiftedOneBlock);
    for row in grid.chunks_mut(width) {
        row.rotate_left(shift % width);
    }
    let bits = dequantize(&info.read_bytes()?, &grid, n, k).map_err(refuse)?;
    Ok(bits
        .into_iter()
        .map(|b| f64::from(f32::from_bits(u32::from(b) << 16)))
        .collect())
}

/// An NVFP4 projection `name` (packed `[n][k / 2]`) dequantized by the CPU reference
/// (`torclm_model::nvfp4::dequantize_reference`, ModelOpt's rule) with its block scales and
/// `weight_scale_2` (its neighbour's under [`ScaleReading::Neighbours`]), then widened.
fn read_nvfp4_f64(
    ckpt: &Checkpoint,
    name: &str,
    info: &torclm_model::TensorInfo,
    reading: ScaleReading,
) -> Result<Vec<f64>, ModelError> {
    let [n, half_k] = info.shape[..] else {
        return Err(ModelError::Scale {
            name: name.to_string(),
            detail: format!("NVFP4 values of shape {:?}", info.shape),
        });
    };
    let owner = match reading {
        ScaleReading::Neighbours => neighbour(name),
        _ => name.to_string(),
    };
    let base = owner.trim_end_matches("weight");
    let scales = ckpt.read_tensor_bytes(&format!("{base}weight_scale"))?;
    let global_name = format!("{base}weight_scale_2");
    let global =
        torclm_model::nvfp4::f32_scalar(&global_name, &ckpt.read_tensor_bytes(&global_name)?)?;
    let packed = ckpt.read_tensor_bytes(name)?;
    let w = torclm_model::nvfp4::dequantize_reference(
        &packed,
        &scales,
        global,
        n as usize,
        2 * half_k as usize,
    )?;
    Ok(w.into_iter().map(|v| f64::from(v.to_f32())).collect())
}

/// The whole model's weights read back from the checkpoint's files, as float64 (FP8 projections
/// dequantized, their scales read as `reading` says: [`read_weight_f64`]).
pub(crate) fn read_model_f64(
    c: &Qwen3Config,
    ckpt: &Checkpoint,
    reading: ScaleReading,
) -> Result<ModelWeightsF64, String> {
    let read = |name: &str| read_f64(ckpt, name).map_err(text);
    Ok(ModelWeightsF64 {
        embed: read(EMBED)?,
        layers: (0..c.num_hidden_layers)
            .map(|layer| read_layer_f64(ckpt, layer, c.weight_format, reading))
            .collect::<Result<_, _>>()?,
        final_norm: read(FINAL_NORM)?,
        // Tied embeddings: the head is the embedding table.
        lm_head: read(if c.tie_word_embeddings {
            EMBED
        } else {
            LM_HEAD
        })?,
    })
}

pub(crate) fn read_layer_f64(
    ckpt: &Checkpoint,
    layer: usize,
    format: WeightFormat,
    reading: ScaleReading,
) -> Result<LayerWeightsF64, String> {
    LayerTensors::names(layer)
        .try_map(|name| read_weight_f64(ckpt, name, format, reading).map_err(text))
}

#[cfg(test)]
mod tests {
    use torclm_model::Family;

    use super::*;

    #[test]
    fn neighbours_go_round_each_fused_weight() {
        let n = |s: &str| neighbour(&format!("model.layers.3.{s}.weight"));
        assert_eq!(
            n("self_attn.q_proj"),
            "model.layers.3.self_attn.k_proj.weight"
        );
        assert_eq!(
            n("self_attn.k_proj"),
            "model.layers.3.self_attn.v_proj.weight"
        );
        assert_eq!(
            n("self_attn.v_proj"),
            "model.layers.3.self_attn.q_proj.weight"
        );
        assert_eq!(n("mlp.gate_proj"), "model.layers.3.mlp.up_proj.weight");
        assert_eq!(n("mlp.up_proj"), "model.layers.3.mlp.gate_proj.weight");
        assert_eq!(
            n("self_attn.o_proj"),
            "model.layers.3.self_attn.o_proj.weight"
        );
        assert_eq!(n("mlp.down_proj"), "model.layers.3.mlp.down_proj.weight");
    }

    /// The tiny per-tensor model is NVIDIA's layout as the family reads it (KV cache scales
    /// included), and reading it with the neighbours' scalars changes every fused member.
    #[test]
    fn tiny_per_tensor_model_has_the_modelopt_layout() {
        let format = WeightFormat::Fp8PerTensor;
        let dir = tempfile::tempdir().unwrap();
        let config = with_fp8(crate::checks::tiny_config(false), format);
        write_tiny_fp8_model(dir.path(), &config, format).unwrap();
        let c = Qwen3Config::parse(&config.to_string()).unwrap();
        assert_eq!(c.weight_format, format);
        assert!(c.kv_cache_scales);
        let ckpt = Checkpoint::open(dir.path()).unwrap();
        let family = crate::Qwen3::new(c.clone());
        family.check_weights(&ckpt).unwrap();
        assert!(
            ckpt.tensors["model.layers.1.self_attn.v_proj.v_scale"]
                .shape
                .is_empty()
        );
        for name in projection_names(0) {
            let stored = read_weight_f64(&ckpt, &name, format, ScaleReading::AsStored).unwrap();
            let swapped = read_weight_f64(&ckpt, &name, format, ScaleReading::Neighbours).unwrap();
            let fused = !(name.contains("o_proj") || name.contains("down_proj"));
            assert_eq!(stored != swapped, fused, "{name}");
        }
        // The block layout is refused for a per-tensor writer.
        let block = with_fp8(crate::checks::tiny_config(false), WeightFormat::Fp8Block128);
        assert!(write_tiny_fp8_model(dir.path(), &block, format).is_err());
    }
}
