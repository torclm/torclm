//! FP8 (e4m3) weights on the CPU: what each byte means, and the one rule that turns a stored FP8
//! matrix and its scales into the BF16 matrix every FP8 check compares against.
//!
//! An e4m3 byte is a sign bit, 4 exponent bits (bias 7) and 3 mantissa bits. Exponent 0 holds
//! the subnormals `(-1)^s 2^-6 m/8`; the others the normals `(-1)^s 2^(e-7) (1 + m/8)`, up to
//! ±448 (`0x7e`, `0xfe`). There are no infinities: `0x7f` and `0xff` are NaN, and a served
//! checkpoint must hold none ([`find_nan`]).
//!
//! The rule (design §3, approved 9 December 2026): each weight is widened to FP32 (exact: every
//! e4m3 value is an FP32 value), multiplied by its 128 × 128 block's scale in FP32, and rounded
//! once to BF16, to nearest even. For a BF16 scale (block-scale checkpoints) the FP32 product
//! is exact (4 significant bits times 8), so that is one rounding of the true product; for an
//! FP32 scale (per-tensor ModelOpt checkpoints) it is the FP32 rounding, then the BF16 one, the
//! two steps the kernels take.

use crate::bf16;

/// The side of a square block of weights that shares one scale.
const BLOCK: usize = 128;

/// The value of the e4m3 byte `byte`, or `None` for the two NaN codes (`0x7f`, `0xff`).
/// `0x80` is −0.0.
pub fn e4m3_to_f32(byte: u8) -> Option<f32> {
    let sign = if byte & 0x80 == 0 { 1.0f32 } else { -1.0f32 };
    let exponent = i32::from((byte >> 3) & 0x0f);
    let mantissa = f32::from(byte & 0x07);
    if exponent == 0x0f && mantissa == 7.0 {
        return None;
    }
    // Powers of two and small integers: every operation below is exact in FP32.
    let magnitude = if exponent == 0 {
        2f32.powi(-6) * mantissa / 8.0
    } else {
        2f32.powi(exponent - 7) * (1.0 + mantissa / 8.0)
    };
    Some(sign * magnitude)
}

/// The index of the first NaN byte (`0x7f` or `0xff`) of an e4m3 tensor, or `None`.
pub fn find_nan(bytes: &[u8]) -> Option<usize> {
    bytes.iter().position(|&b| b & 0x7f == 0x7f)
}

/// The BF16 bits of the FP32 value `x`, rounded to nearest, ties to even (exact through float64:
/// every FP32 value is a float64 value).
pub(crate) fn bf16_bits(x: f32) -> u16 {
    ((bf16::round(f64::from(x)) as f32).to_bits() >> 16) as u16
}

/// The `[n][k]` e4m3 matrix `weight` (row-major) dequantized to BF16 bits, row-major: value
/// `(r, c)` is `bf16_rne(e4m3_to_f32(weight[r k + c]) × grid[(r / 128) (k / 128) + c / 128])`,
/// the product in FP32. `grid` holds one FP32 scale per 128 × 128 block, `[n / 128][k / 128]`.
/// Refused when `n` or `k` is zero or not a multiple of 128, when the lengths do not match, or
/// at the first NaN byte (named by its row and column).
pub fn dequantize(weight: &[u8], grid: &[f32], n: usize, k: usize) -> Result<Vec<u16>, String> {
    if n == 0 || k == 0 || !n.is_multiple_of(BLOCK) || !k.is_multiple_of(BLOCK) {
        return Err(format!(
            "a [{n}][{k}] matrix is not made of whole {BLOCK} x {BLOCK} blocks"
        ));
    }
    let cells = (n / BLOCK) * (k / BLOCK);
    let values = n
        .checked_mul(k)
        .ok_or_else(|| format!("a [{n}][{k}] matrix has more values than this machine counts"))?;
    if weight.len() != values || grid.len() != cells {
        return Err(format!(
            "a [{n}][{k}] matrix needs {values} bytes and {cells} scales; given {} and {}",
            weight.len(),
            grid.len()
        ));
    }
    let width = k / BLOCK;
    let mut out = Vec::with_capacity(values);
    for (row, bytes) in weight.chunks_exact(k).enumerate() {
        let scales = &grid[(row / BLOCK) * width..][..width];
        for (col, &byte) in bytes.iter().enumerate() {
            let value = e4m3_to_f32(byte)
                .ok_or_else(|| format!("byte {byte:#04x} at row {row}, column {col} is NaN"))?;
            out.push(bf16_bits(value * scales[col / BLOCK]));
        }
    }
    Ok(out)
}
