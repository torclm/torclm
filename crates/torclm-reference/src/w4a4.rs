//! W4A4 on the CPU (0.6.0 N6): FP4 activations quantized as `oracle/w4a4.py`'s `quantize_rows`,
//! and the product as its `mma64` order with the accumulation the GB10 measured (`rz`). The
//! engine's kernels (`torclm_kernels::gemm_w4a4`) must give these bits; the committed vectors
//! (`tests/data/w4a4_vectors.json`, written by `oracle/w4a4_vectors.py` from `w4a4.py` itself)
//! hold this file and the script together.
//!
//! *Quantize a block* of 16 BF16 values `x` (widened exactly) with the projection's FP32
//! `input_scale`: `amax = max |x|`; `s = amax / fp32(6 · input_scale)`, `1` when it is 0, clamped
//! to `[2^-9, 448]`, rounded to E4M3 (to nearest, ties to even); `inv = 1 / fp32(s_e4m3 ·
//! input_scale)`, clamped to FP32's largest value; each `fp32(x · inv)` to E2M1 by ModelOpt's
//! `_cast_fp4` ([`cast_fp4`]).
//!
//! *The product* `y[r][c]`: an FP32 accumulator from `+0`; for each step of 64 values of `k`,
//! ascending, the step's 64 products `a · w` (each `e2m1 · e4m3` on both sides, exact) summed
//! exactly and added to the accumulator with one rounding toward zero ([`rz32_add`]); then
//! `bf16(fp32(acc · alpha))`, `alpha = fp32(input_scale · weight_scale_2)`.

use crate::fp8::e4m3_to_f32;
use crate::fp8_rows::{bf16_to_f32, e4m3_rne_satfinite};

/// Values that share one block scale.
pub const GROUP: usize = 16;
/// `k` of one FP4 MMA.
pub const MMA_K: usize = 64;
/// ModelOpt's `e2m1_bounds`: the midpoints between E2M1 magnitudes.
const BOUNDS: [f32; 7] = [0.25, 0.75, 1.25, 1.75, 2.5, 3.5, 5.0];
/// The magnitudes of codes 0 to 7.
pub const E2M1: [f64; 8] = [0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0];

/// The E2M1 code of FP32 `x` by ModelOpt's `_cast_fp4`: the index of the first midpoint not
/// below `|x|`, one more at the midpoints 0.75, 1.75 and 3.5 (so a tie goes to the even code),
/// saturated at 6, and the sign bit as bit 3 (a negative value rounding to 0 is code 8).
pub fn cast_fp4(x: f32) -> u8 {
    let sign = u8::from(x.is_sign_negative()) << 3;
    let mag = x.abs();
    let order = BOUNDS.iter().take_while(|&&b| b < mag).count() as u8;
    let tie_up = u8::from(mag == 0.75 || mag == 1.75 || mag == 3.5);
    sign | (order + tie_up)
}

/// The value of an E2M1 code (code 8, `-0`, is 0).
pub fn e2m1_value(code: u8) -> f64 {
    let v = E2M1[usize::from(code & 7)];
    if code & 8 == 0 { v } else { -v }
}

/// One block of 16 values (BF16 widened to FP32) quantized with `input_scale`: its 16 codes and
/// its E4M3 scale byte.
pub fn quantize_block(x: &[f32], input_scale: f32) -> ([u8; GROUP], u8) {
    assert_eq!(x.len(), GROUP);
    let amax = x.iter().fold(0.0f32, |m, v| m.max(v.abs()));
    let mut s = amax / (6.0 * input_scale);
    if s == 0.0 {
        s = 1.0;
    }
    let s = s.clamp(1.0 / 512.0, 448.0);
    let byte = e4m3_rne_satfinite(s);
    let s8 = e4m3_to_f32(byte).expect("a clamped scale is finite");
    let inv = (1.0 / (s8 * input_scale)).min(f32::MAX);
    let mut codes = [0u8; GROUP];
    for (c, &v) in codes.iter_mut().zip(x) {
        *c = cast_fp4(v * inv);
    }
    (codes, byte)
}

/// The BF16 activations `x` (bits, `[m][k]`) quantized with `input_scale`: the packed codes
/// `[m][k / 2]` (two a byte, the first in the low nibble) and the block scales `[m][k / 16]`.
/// Refused when `k` is not a multiple of 16 or `x` is not `m · k` values.
pub fn quantize_rows(
    x: &[u16],
    m: usize,
    k: usize,
    input_scale: f32,
) -> Result<(Vec<u8>, Vec<u8>), String> {
    if !k.is_multiple_of(GROUP) || x.len() != m * k {
        return Err(format!(
            "{} values for [{m}][{k}] in blocks of {GROUP}",
            x.len()
        ));
    }
    let mut packed = Vec::with_capacity(m * k / 2);
    let mut scales = Vec::with_capacity(m * k / GROUP);
    for block in x.as_chunks::<GROUP>().0 {
        let v: Vec<f32> = block.iter().map(|&b| bf16_to_f32(b)).collect();
        let (codes, scale) = quantize_block(&v, input_scale);
        packed.extend(codes.as_chunks::<2>().0.iter().map(|p| p[0] | (p[1] << 4)));
        scales.push(scale);
    }
    Ok((packed, scales))
}

/// The values of an NVFP4 matrix `[rows][k]` (codes times their block scales), exact in float64.
fn values(packed: &[u8], scales: &[u8], rows: usize, k: usize) -> Vec<f64> {
    let mut out = Vec::with_capacity(rows * k);
    for (i, &byte) in packed[..rows * k / 2].iter().enumerate() {
        let s = f64::from(e4m3_to_f32(scales[2 * i / GROUP]).unwrap_or(f32::NAN));
        out.push(e2m1_value(byte & 0xf) * s);
        out.push(e2m1_value(byte >> 4) * s);
    }
    out
}

/// FP64 `x` rounded toward zero to FP32.
pub fn rz32(x: f64) -> f32 {
    let r = x as f32;
    if f64::from(r).abs() > x.abs() {
        toward_zero(r)
    } else {
        r
    }
}

/// The FP32 value next to `r` toward zero (`r` not zero).
fn toward_zero(r: f32) -> f32 {
    f32::from_bits(r.to_bits() - 1)
}

/// `rz32(a + b)` for exact float64 `a` and `b`: the sum taken exactly and truncated toward zero
/// (TwoSum's error decides when the float64 sum is itself an FP32 value).
pub fn rz32_add(a: f64, b: f64) -> f32 {
    let s = a + b;
    let bb = s - a;
    let e = (a - (s - bb)) + (b - bb);
    let r = rz32(s);
    if f64::from(r) == s && s != 0.0 && e != 0.0 && (e > 0.0) != (s > 0.0) {
        toward_zero(r)
    } else {
        r
    }
}

/// The checks of [`gemm`] and [`exact`]: `k` a multiple of 64, the lengths.
fn check(
    (a, a_scales): (&[u8], &[u8]),
    (b, b_scales): (&[u8], &[u8]),
    (m, n, k): (usize, usize, usize),
) -> Result<(), String> {
    if !k.is_multiple_of(MMA_K) {
        return Err(format!("k {k} is not a multiple of {MMA_K}"));
    }
    if a.len() != m * k / 2
        || a_scales.len() != m * k / GROUP
        || b.len() != n * k / 2
        || b_scales.len() != n * k / GROUP
    {
        return Err(format!("lengths do not match [{m}][{n}][{k}]"));
    }
    Ok(())
}

/// `y = bf16(fp32(acc · alpha))` by the module's rule (`mma64`, `rz`): `a` the activations'
/// packed codes `[m][k / 2]` and scales `[m][k / 16]`, `b` the weight's `[n][k / 2]` and
/// `[n][k / 16]`. BF16 bits, `[m][n]`.
#[allow(clippy::too_many_arguments)]
pub fn gemm(
    (a, a_scales): (&[u8], &[u8]),
    (b, b_scales): (&[u8], &[u8]),
    alpha: f32,
    m: usize,
    n: usize,
    k: usize,
) -> Result<Vec<u16>, String> {
    check((a, a_scales), (b, b_scales), (m, n, k))?;
    let (av, bv) = (values(a, a_scales, m, k), values(b, b_scales, n, k));
    let mut y = Vec::with_capacity(m * n);
    for r in 0..m {
        let ar = &av[r * k..][..k];
        for c in 0..n {
            let bc = &bv[c * k..][..k];
            let mut acc = 0.0f32;
            for (sa, sb) in ar
                .as_chunks::<MMA_K>()
                .0
                .iter()
                .zip(bc.as_chunks::<MMA_K>().0)
            {
                // Each product is a multiple of 2^-20 below 2^23 and 64 of them stay below 2^29:
                // the float64 sum is exact.
                let part: f64 = sa.iter().zip(sb).map(|(x, w)| x * w).sum();
                acc = rz32_add(f64::from(acc), part);
            }
            y.push(crate::fp8::bf16_bits(acc * alpha));
        }
    }
    Ok(y)
}

/// The exact value of each output before any rounding, `alpha · sum over k of a · w` in float64,
/// and the sum of `|alpha · a · w|` (for the error bound of a check). `[m][n]`.
#[allow(clippy::too_many_arguments)]
pub fn exact(
    (a, a_scales): (&[u8], &[u8]),
    (b, b_scales): (&[u8], &[u8]),
    alpha: f32,
    m: usize,
    n: usize,
    k: usize,
) -> Result<Vec<(f64, f64)>, String> {
    check((a, a_scales), (b, b_scales), (m, n, k))?;
    let (av, bv) = (values(a, a_scales, m, k), values(b, b_scales, n, k));
    let alpha = f64::from(alpha);
    let mut y = Vec::with_capacity(m * n);
    for r in 0..m {
        let ar = &av[r * k..][..k];
        for c in 0..n {
            let bc = &bv[c * k..][..k];
            let (sum, abs) = ar
                .iter()
                .zip(bc)
                .fold((0.0, 0.0), |(s, t), (x, w)| (s + x * w, t + (x * w).abs()));
            y.push((sum * alpha, abs * alpha.abs()));
        }
    }
    Ok(y)
}

/// The bound of a W4A4 output against its exact value: the accumulator's truncations (at most
/// one FP32 ulp of the running magnitude a step, `k / 64` steps, bounded by `2^-23 · sum_abs`
/// each), the product with `alpha` (half an FP32 ulp) and the BF16 rounding (half a BF16 ulp,
/// `2^-9` relative), all relative to `sum_abs` (the sum of the terms' magnitudes, times `alpha`).
pub fn bound(sum_abs: f64, k: usize) -> f64 {
    let steps = (k / MMA_K) as f64;
    sum_abs * (steps * 2f64.powi(-23) + 2f64.powi(-24) + 2f64.powi(-8))
        + f64::from(f32::MIN_POSITIVE)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn cast_fp4_rounds_to_nearest_even_code_and_keeps_the_sign() {
        let cases: [(f32, u8); 16] = [
            (0.0, 0),
            (-0.0, 8),
            (0.25, 0),
            (0.26, 1),
            (0.75, 2),
            (1.25, 2),
            (1.75, 4),
            (2.5, 4),
            (3.5, 6),
            (5.0, 6),
            (5.1, 7),
            (100.0, 7),
            (f32::INFINITY, 7),
            (-0.1, 8),
            (-1.75, 12),
            (-6.0, 15),
        ];
        for (x, code) in cases {
            assert_eq!(cast_fp4(x), code, "{x}");
        }
    }

    #[test]
    fn rz32_add_truncates_the_exact_sum() {
        // 1 + 2^-30: the float64 sum is exact and not an FP32 value: truncated to 1.
        assert_eq!(rz32_add(1.0, 2f64.powi(-30)), 1.0);
        // 1 - 2^-60: float64 rounds the sum to 1, the exact sum is just below: next below 1.
        assert_eq!(rz32_add(1.0, -2f64.powi(-60)), toward_zero(1.0));
        assert_eq!(rz32_add(-1.0, 2f64.powi(-60)), -toward_zero(1.0));
        assert_eq!(rz32_add(3.0, -3.0), 0.0);
        assert_eq!(rz32(-1.0 - 2f64.powi(-30)), -1.0);
    }

    #[test]
    fn a_block_quantizes_as_modelopt_does() {
        // input_scale 1: amax 6 gives scale 1 (0x38), the values themselves.
        let mut x = [0.0f32; GROUP];
        x[..8].copy_from_slice(&[6.0, -3.0, 0.5, 0.25, 0.75, -0.0, 1.0, -1.25]);
        let (codes, scale) = quantize_block(&x, 1.0);
        assert_eq!(scale, 0x38);
        assert_eq!(&codes[..8], &[7, 13, 1, 0, 2, 8, 2, 10]);
        // An all-zero block takes scale 1.
        assert_eq!(quantize_block(&[0.0; GROUP], 0.01).1, 0x38);
    }

    #[test]
    fn the_product_follows_the_steps() {
        // One row and one column of 128 values: every code 2 (1.0) with scale 1, alpha 0.5.
        let (m, n, k) = (1, 1, 128);
        let packed = vec![0x22u8; k / 2];
        let scales = vec![0x38u8; k / GROUP];
        let y = gemm((&packed, &scales), (&packed, &scales), 0.5, m, n, k).unwrap();
        assert_eq!(crate::fp8_rows::bf16_to_f32(y[0]), 64.0);
        assert!(gemm((&packed, &scales), (&packed, &scales), 0.5, m, n, 96).is_err());
        let e = exact((&packed, &scales), (&packed, &scales), 0.5, m, n, k).unwrap();
        assert_eq!(e[0], (64.0, 64.0));
    }
}
