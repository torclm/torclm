//! Scale grids: the one scale layout the engine keeps for both FP8 checkpoints (design §3 of
//! M4b).
//!
//! Every FP8 matrix `[n][k]` gets an FP32 grid of one scale per 128 × 128 block,
//! `[n / 128][k / 128]`, row-major. A block-scale checkpoint's BF16 `weight_scale_inv` is that
//! grid already, widened to FP32 (exact); a ModelOpt checkpoint's FP32 `weight_scale` scalar is
//! repeated over it. The fused q/k/v and gate/up weights stack their members' rows, and every
//! boundary between them is a multiple of 128, so their grids stack row-wise too
//! ([`stack_grids`]): a ModelOpt checkpoint's three different q, k and v scalars become three
//! bands of one grid.
//!
//! The grids are built on the host at bind time from the scale tensors (read with
//! [`TensorInfo::read_bytes`]), never placed in the weight arena.

use crate::{Dtype, ModelError, ModelShape, TensorInfo, WeightFormat};

/// The side of the square block of weights that shares one scale.
pub const FP8_BLOCK: usize = 128;

/// Cells of the grid of an `[n][k]` matrix: `(n / 128) · (k / 128)`.
pub fn grid_cells(n: usize, k: usize) -> usize {
    (n / FP8_BLOCK) * (k / FP8_BLOCK)
}

/// Cells of the grids of every projection of a model of `shape` (q, k, v, o, gate, up, down in
/// each layer): the one count the memory plan and the bench's byte count share (423,936 for
/// the 8B checkpoint the engine is measured on, 4 bytes each).
pub fn projection_grid_cells(shape: &ModelShape) -> u64 {
    let (hidden, inter) = (shape.hidden, shape.intermediate);
    let (q, kv) = (
        shape.heads * shape.head_dim,
        shape.kv_heads * shape.head_dim,
    );
    let layer = grid_cells(q, hidden)
        + 2 * grid_cells(kv, hidden)
        + grid_cells(hidden, q)
        + 2 * grid_cells(inter, hidden)
        + grid_cells(hidden, inter);
    (shape.layers as u64).saturating_mul(layer as u64)
}

fn refuse(name: &str, detail: impl Into<String>) -> ModelError {
    ModelError::Scale {
        name: name.to_string(),
        detail: detail.into(),
    }
}

/// The FP32 grid of the `[n][k]` matrix whose scale tensor is `info`, with its bytes `bytes`,
/// for a checkpoint of `format`. Refused, naming the tensor, when `n` or `k` is not a multiple of
/// 128, when the tensor's dtype or shape is not the format's (BF16 `[n / 128, k / 128]`; FP32
/// `[]`), when the bytes do not match, or when a scale is not finite and positive.
pub fn scale_grid(
    info: &TensorInfo,
    bytes: &[u8],
    format: WeightFormat,
    n: usize,
    k: usize,
) -> Result<Vec<f32>, ModelError> {
    let name = info.name.as_str();
    if !n.is_multiple_of(FP8_BLOCK) || !k.is_multiple_of(FP8_BLOCK) {
        return Err(refuse(
            name,
            format!("a [{n}][{k}] matrix is not made of whole {FP8_BLOCK} x {FP8_BLOCK} blocks"),
        ));
    }
    let cells = grid_cells(n, k);
    let (dtype, shape) = match format {
        WeightFormat::Bf16 => return Err(refuse(name, "a BF16 checkpoint has no scales")),
        WeightFormat::Nvfp4 => return Err(refuse(name, "NVFP4 scales are not FP8 grids")),
        WeightFormat::Fp8Block128 => (
            Dtype::BF16,
            vec![(n / FP8_BLOCK) as u64, (k / FP8_BLOCK) as u64],
        ),
        WeightFormat::Fp8PerTensor => (Dtype::F32, Vec::new()),
    };
    if info.dtype != dtype {
        return Err(ModelError::TensorDtype {
            name: name.to_string(),
            expected: dtype,
            found: info.dtype,
        });
    }
    if info.shape != shape {
        return Err(ModelError::TensorShape {
            name: name.to_string(),
            expected: shape,
            found: info.shape.clone(),
        });
    }
    let values: Vec<f32> = match format {
        WeightFormat::Fp8Block128 => {
            let (pairs, rest) = bytes.as_chunks::<2>();
            if pairs.len() != cells || !rest.is_empty() {
                return Err(refuse(
                    name,
                    format!("{} bytes for {cells} BF16 scales", bytes.len()),
                ));
            }
            // A BF16 value is the upper half of an `f32`: widening is exact.
            pairs
                .iter()
                .map(|&pair| f32::from_bits(u32::from(u16::from_le_bytes(pair)) << 16))
                .collect()
        }
        _ => {
            let Ok(word) = <[u8; 4]>::try_from(bytes) else {
                return Err(refuse(
                    name,
                    format!("{} bytes for one FP32 scale", bytes.len()),
                ));
            };
            vec![f32::from_le_bytes(word); cells]
        }
    };
    if let Some((cell, value)) = values
        .iter()
        .enumerate()
        .find(|(_, v)| !(v.is_finite() && **v > 0.0))
    {
        return Err(refuse(
            name,
            format!(
                "scale {value} at block row {}, column {}: every scale must be finite and positive",
                cell / (k / FP8_BLOCK),
                cell % (k / FP8_BLOCK)
            ),
        ));
    }
    Ok(values)
}

/// The grid of a fused weight whose members' rows are stacked: the members' grids, one after
/// the other. Every part must be whole rows of `width` cells (`k / 128`, the members sharing
/// their row width `k`); a part of another width would stack into a wrong grid, so it is refused
/// (`width` 0 too).
pub fn stack_grids(parts: &[&[f32]], width: usize) -> Result<Vec<f32>, ModelError> {
    if let Some((i, part)) = parts
        .iter()
        .enumerate()
        .find(|(_, p)| width == 0 || !p.len().is_multiple_of(width))
    {
        return Err(ModelError::Shape {
            block: "stack_grids",
            detail: format!(
                "part {i} has {} cells, not whole rows of {width}",
                part.len()
            ),
        });
    }
    Ok(parts.concat())
}

#[cfg(test)]
mod tests {
    use std::path::PathBuf;

    use super::*;

    fn info(name: &str, dtype: Dtype, shape: Vec<u64>) -> TensorInfo {
        let bytes = shape.iter().product::<u64>() * dtype.size_bytes();
        TensorInfo {
            name: name.to_string(),
            dtype,
            shape,
            file: PathBuf::from("model.safetensors"),
            offset: 0,
            bytes,
            inverted: false,
        }
    }

    fn scalar(name: &str, value: f32) -> Result<Vec<f32>, ModelError> {
        let bytes = value.to_le_bytes();
        let n = if name.contains("q_proj") { 4096 } else { 1024 };
        scale_grid(
            &info(name, Dtype::F32, Vec::new()),
            &bytes,
            WeightFormat::Fp8PerTensor,
            n,
            4096,
        )
    }

    #[test]
    fn block_grid_is_widened_exactly() {
        // q_proj's [32, 32] grid of BF16 1.0 (0x3f80), with 2^-8 (0x3b80) at block (3, 5).
        let mut bits = vec![0x3f80u16; 32 * 32];
        bits[3 * 32 + 5] = 0x3b80;
        let bytes: Vec<u8> = bits.iter().flat_map(|b| b.to_le_bytes()).collect();
        let scale = info("q.weight_scale_inv", Dtype::BF16, vec![32, 32]);
        let grid = scale_grid(&scale, &bytes, WeightFormat::Fp8Block128, 4096, 4096).unwrap();
        assert_eq!(grid.len(), grid_cells(4096, 4096));
        assert_eq!(grid[3 * 32 + 5], 2f32.powi(-8));
        assert_eq!(grid.iter().filter(|&&v| v == 1.0).count(), 32 * 32 - 1);
        // The wrong shape or dtype is refused, naming the tensor.
        let wrong = info("q.weight_scale_inv", Dtype::BF16, vec![32, 31]);
        let refused = scale_grid(&wrong, &bytes, WeightFormat::Fp8Block128, 4096, 4096);
        assert!(
            matches!(refused, Err(ModelError::TensorShape { name, .. }) if name == "q.weight_scale_inv")
        );
        let f32_grid = info("q.weight_scale_inv", Dtype::F32, vec![32, 32]);
        let refused = scale_grid(&f32_grid, &bytes, WeightFormat::Fp8Block128, 4096, 4096);
        assert!(matches!(refused, Err(ModelError::TensorDtype { .. })));
        assert!(scale_grid(&scale, &bytes, WeightFormat::Fp8Block128, 4096, 4000).is_err());
    }

    #[test]
    fn per_tensor_scalar_fills_the_grid() {
        let q = scalar("self_attn.q_proj.weight_scale", 0.5).unwrap();
        let k = scalar("self_attn.k_proj.weight_scale", 0.25).unwrap();
        let v = scalar("self_attn.v_proj.weight_scale", 0.125).unwrap();
        let qkv = stack_grids(&[&q, &k, &v], 32).unwrap();
        assert_eq!(qkv.len(), 48 * 32);
        assert!(qkv[..32 * 32].iter().all(|&s| s == 0.5));
        assert!(qkv[32 * 32..40 * 32].iter().all(|&s| s == 0.25));
        assert!(qkv[40 * 32..].iter().all(|&s| s == 0.125));
        // A scalar stored as [1] is not the layout read.
        let one = info("x.weight_scale", Dtype::F32, vec![1]);
        let refused = scale_grid(
            &one,
            &1f32.to_le_bytes(),
            WeightFormat::Fp8PerTensor,
            128,
            128,
        );
        assert!(matches!(refused, Err(ModelError::TensorShape { .. })));
    }

    #[test]
    fn stacking_refuses_a_part_of_another_width() {
        let (a, b) = (vec![1.0f32; 2 * 32], vec![2.0f32; 3 * 96]);
        assert_eq!(stack_grids(&[&a, &a], 32).unwrap().len(), 4 * 32);
        let refused = stack_grids(&[&a, &b[..95]], 32).unwrap_err().to_string();
        assert!(refused.contains("part 1 has 95 cells"), "{refused}");
        assert!(stack_grids(&[&a], 0).is_err());
        let eight_b = ModelShape {
            hidden: 4096,
            layers: 36,
            heads: 32,
            kv_heads: 8,
            head_dim: 128,
            intermediate: 12_288,
            vocab: 151_936,
            max_positions: 40_960,
        };
        assert_eq!(projection_grid_cells(&eight_b), 423_936);
    }

    #[test]
    fn non_finite_or_non_positive_scale_is_refused() {
        for bad in [f32::NAN, f32::INFINITY, 0.0, -1.0] {
            let refused = scalar("self_attn.k_proj.weight_scale", bad).unwrap_err();
            let text = refused.to_string();
            assert!(text.contains("self_attn.k_proj.weight_scale"), "{text}");
            assert!(text.contains("finite and positive"), "{text}");
        }
        // In a block grid, the bad cell is named.
        let mut bits = vec![0x3f80u16; 8 * 32];
        bits[2 * 32 + 7] = 0x0000;
        let bytes: Vec<u8> = bits.iter().flat_map(|b| b.to_le_bytes()).collect();
        let scale = info("k.weight_scale_inv", Dtype::BF16, vec![8, 32]);
        let text = scale_grid(&scale, &bytes, WeightFormat::Fp8Block128, 1024, 4096)
            .unwrap_err()
            .to_string();
        assert!(text.contains("block row 2, column 7"), "{text}");
    }
}
