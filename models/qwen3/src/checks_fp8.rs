//! FP8 weights in the family's checks: the tiny model with 128 × 128 block-scaled e4m3
//! projections, and reading a checkpoint's projections as float64 whatever their format.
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
    crate::checks::tiny_forward_with(gpu, scratch, false, true)
}

/// [`tiny_fp8_forward_matches_cpu`] with tied embeddings (no `lm_head.weight`).
pub fn tiny_fp8_forward_tied_matches_cpu(
    gpu: &torclm_gpu::Gpu,
    scratch: &Path,
) -> Result<(), String> {
    crate::checks::tiny_forward_with(gpu, scratch, true, true)
}

/// `config` with a 128 × 128 block-scale `quantization_config` (the model makers' layout).
pub(crate) fn with_block_fp8(mut config: serde_json::Value) -> serde_json::Value {
    config["quantization_config"] = serde_json::json!({
        "quant_method": "fp8",
        "fmt": "e4m3",
        "weight_block_size": [128, 128],
        "activation_scheme": "dynamic"
    });
    config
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

/// Writes `config.json` and a `model.safetensors` of a tiny FP8 model into `dir`: the
/// projections e4m3 (codes nearest uniform values in `[-448, 448]`) with a BF16 grid each (every
/// block its own scale, `sqrt(3 / k) / 448` times a factor in `[0.5, 1.5]`, so the dequantized
/// projections keep values near 1 as the BF16 tiny model's), everything else BF16 as there.
pub(crate) fn write_tiny_fp8_model(dir: &Path, config: &serde_json::Value) -> Result<(), String> {
    let parsed = Qwen3Config::parse(&config.to_string()).map_err(text)?;
    if parsed.weight_format != WeightFormat::Fp8Block128 {
        return Err("the tiny FP8 configuration is not read as 128 x 128 block scales".to_string());
    }
    std::fs::write(dir.join("config.json"), config.to_string()).map_err(text)?;
    let projections: Vec<String> = (0..parsed.num_hidden_layers)
        .flat_map(projection_names)
        .collect();
    let codes = codes();
    let mut stream = Stream(0x6670_3865_3466);
    let mut tensors: Vec<(String, safetensors::Dtype, Vec<usize>, Vec<u8>)> = Vec::new();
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
        let grid: Vec<f64> = (0..(n / FP8_BLOCK) * (k / FP8_BLOCK))
            .map(|_| unit * (1.0 + stream.next(0.5)))
            .collect();
        let scale = scale_name(&name, WeightFormat::Fp8Block128).ok_or("no scale name")?;
        tensors.push((name, safetensors::Dtype::F8_E4M3, shape, bytes));
        let grid_shape = vec![n / FP8_BLOCK, k / FP8_BLOCK];
        tensors.push((scale, safetensors::Dtype::BF16, grid_shape, bf16(&grid)));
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
            let values = read_weight_f64(ckpt, &name, c.weight_format, 0).map_err(text)?;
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
/// dequantized to BF16 with its grid (scale tensor of `format`), then widened. `shift` moves
/// every grid by that many blocks along `k` first (block `(r, c)` takes the scale of
/// `(r, (c + shift) mod (k / 128))`): 0 for the weights, 1 for the planted fault.
pub fn read_weight_f64(
    ckpt: &Checkpoint,
    name: &str,
    format: WeightFormat,
    shift: usize,
) -> Result<Vec<f64>, ModelError> {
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
    let scale = scale_name(name, format).ok_or_else(|| refuse("no scale tensor".to_string()))?;
    let scale_info = ckpt
        .tensors
        .get(&scale)
        .ok_or_else(|| ModelError::MissingTensor {
            name: scale.clone(),
        })?;
    let mut grid = scale_grid(scale_info, &scale_info.read_bytes()?, format, n, k)?;
    let width = k / FP8_BLOCK;
    for row in grid.chunks_mut(width) {
        row.rotate_left(shift % width);
    }
    let bits = dequantize(&info.read_bytes()?, &grid, n, k).map_err(refuse)?;
    Ok(bits
        .into_iter()
        .map(|b| f64::from(f32::from_bits(u32::from(b) << 16)))
        .collect())
}

/// The whole model's weights read back from the checkpoint's files, as float64 (FP8 projections
/// dequantized, their grids shifted by `shift` blocks: [`read_weight_f64`]).
pub(crate) fn read_model_f64(
    c: &Qwen3Config,
    ckpt: &Checkpoint,
    shift: usize,
) -> Result<ModelWeightsF64, String> {
    let read = |name: &str| read_f64(ckpt, name).map_err(text);
    Ok(ModelWeightsF64 {
        embed: read(EMBED)?,
        layers: (0..c.num_hidden_layers)
            .map(|layer| read_layer_f64(ckpt, layer, c.weight_format, shift))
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
    shift: usize,
) -> Result<LayerWeightsF64, String> {
    LayerTensors::names(layer)
        .try_map(|name| read_weight_f64(ckpt, name, format, shift).map_err(text))
}
