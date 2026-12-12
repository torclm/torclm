//! The two FP8 roundings of 0.4.0 on the CPU: a row of values quantized to e4m3 codes with one
//! FP32 scale, and a code read back as BF16. The FP8 KV cache and the FP8 activations of the GEMM
//! route (W8A8) share them; the kernels, this reference and the oracle must give the same bits,
//! which the committed vectors (`tests/data/fp8_rows_vectors.json`) pin.
//!
//! *Quantize a row* `x` (each value a BF16 value widened exactly to FP32): `amax = max |x|`;
//! `s = amax / 448` (an FP32 division, no flush to zero), or `s = 1` when `amax` is 0; each code
//! is `x / s` (a division per value, never a multiplication by `1 / s`) rounded to nearest e4m3,
//! ties to even, and saturated to ±448 (`cvt.rn.satfinite.e4m3`). `x / s` can exceed 448 by the
//! rounding of `s`: it saturates to 448.
//!
//! *Read a code* `c` with its scale `s`: `bf16_rne(e4m3_to_f32(c) * s)`, the product rounded to
//! FP32 first, then once to BF16: the rule of the FP8 weights' dequantization ([`fp8`]).

use crate::fp8::{self, e4m3_to_f32};

/// The largest finite e4m3 value (`0x7e`).
pub const E4M3_MAX: f32 = 448.0;

/// Values that share one scale, in a KV row (one head of one position) and in an activation
/// block of W8A8.
pub const ROW: usize = 128;

/// The e4m3 code of `x`: rounded to nearest, ties to even, saturated to ±448 (an infinity too),
/// as `cvt.rn.satfinite.e4m3x2.f32` does for one value. The sign of zero is kept (`-0.0` is
/// `0x80`); a value below the smallest subnormal's half rounds to a signed zero; NaN gives
/// `0x7f`.
pub fn e4m3_rne_satfinite(x: f32) -> u8 {
    if x.is_nan() {
        return 0x7f;
    }
    let sign = if x.is_sign_negative() { 0x80 } else { 0x00 };
    // Every FP32 value is a float64 value, and the scalings below are by powers of two: exact.
    let a = f64::from(x.abs());
    if a >= f64::from(E4M3_MAX) {
        return sign | 0x7e;
    }
    // Below 2^-6 the spacing is the subnormals' 2^-9; a result of 8 steps is 2^-6, which is
    // also the code of the smallest normal (exponent 1, mantissa 0).
    if a < 2f64.powi(-6) {
        let steps = (a * 2f64.powi(9)).round_ties_even() as u8;
        return sign | steps;
    }
    // A normal: 1.m × 2^e with 3 mantissa bits, so the spacing is 2^(e - 3).
    let mut e = ((a.to_bits() >> 52) & 0x7ff) as i32 - 1023;
    let mut q = (a * 2f64.powi(3 - e)).round_ties_even() as u8;
    if q == 16 {
        e += 1;
        q = 8;
    }
    // `a < 448` keeps `e <= 8` and `q <= 14` at `e = 8`: never the NaN code.
    sign | (((e + 7) as u8) << 3) | (q - 8)
}

/// The e4m3 codes of `x` and their FP32 scale, by the module's rule. NaN values are not expected
/// (the inputs are finite BF16 values): `max` skips them, as the kernels' `fmaxf` does.
pub fn quantize_row(x: &[f32]) -> (Vec<u8>, f32) {
    let amax = x.iter().fold(0.0f32, |m, v| m.max(v.abs()));
    let scale = if amax == 0.0 { 1.0 } else { amax / E4M3_MAX };
    let codes = x.iter().map(|&v| e4m3_rne_satfinite(v / scale)).collect();
    (codes, scale)
}

/// The BF16 bits a pool code `code` of scale `scale` reads as: `bf16_rne(e4m3_to_f32(code) *
/// scale)`, the product in FP32. A NaN code (`0x7f`, `0xff`) reads as the BF16 NaN `0x7fc0`.
pub fn kv_read(code: u8, scale: f32) -> u16 {
    match e4m3_to_f32(code) {
        Some(value) => fp8::bf16_bits(value * scale),
        None => 0x7fc0,
    }
}

/// What the BF16 row `row` (bits) reads back as from an FP8 pool: quantized ([`quantize_row`])
/// and each code read ([`kv_read`]).
pub fn round_trip_bf16_row(row: &[u16]) -> Vec<u16> {
    let widened: Vec<f32> = row.iter().map(|&b| bf16_to_f32(b)).collect();
    let (codes, scale) = quantize_row(&widened);
    codes.iter().map(|&c| kv_read(c, scale)).collect()
}

/// The FP8 activations of a GEMM step: `x` is `[m][k]` BF16 bits, row-major; each row's every
/// block of [`ROW`] values is quantized by [`quantize_row`]. Returns the `[m][k]` codes and the
/// `[m][k / 128]` scales. Refused when `k` is zero or not a multiple of 128, or `x` does not hold
/// `m * k` values.
pub fn quantize_activations(x: &[u16], m: usize, k: usize) -> Result<(Vec<u8>, Vec<f32>), String> {
    if k == 0 || !k.is_multiple_of(ROW) {
        return Err(format!(
            "rows of {k} values are not whole blocks of {ROW} values"
        ));
    }
    let values = m
        .checked_mul(k)
        .ok_or_else(|| format!("[{m}][{k}] values overflow"))?;
    if x.len() != values {
        return Err(format!(
            "a [{m}][{k}] input needs {values} values; given {}",
            x.len()
        ));
    }
    let mut codes = Vec::with_capacity(values);
    let mut scales = Vec::with_capacity(m * (k / ROW));
    for block in x.as_chunks::<ROW>().0 {
        let widened: Vec<f32> = block.iter().map(|&b| bf16_to_f32(b)).collect();
        let (c, s) = quantize_row(&widened);
        codes.extend(c);
        scales.push(s);
    }
    Ok((codes, scales))
}

/// The FP32 value of the BF16 bits `bits` (exact: BF16 is the upper half of FP32).
pub fn bf16_to_f32(bits: u16) -> f32 {
    f32::from_bits(u32::from(bits) << 16)
}
