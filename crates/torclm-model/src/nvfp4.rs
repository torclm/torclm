//! NVFP4 weights (0.6.0): the format, the CPU dequantization the kernels are checked against, and
//! the checks a checkpoint's scales must pass before anything is allocated.
//!
//! An NVFP4 matrix `[rows][cols]` (ModelOpt's `quant_algo: NVFP4`) is stored as:
//!
//! - `weight`, U8 `[rows, cols / 2]`: two E2M1 values a byte, **the first in the low nibble**.
//!   E2M1 is sign, two exponent bits and one mantissa bit: the magnitudes 0, 0.5, 1, 1.5, 2, 3, 4
//!   and 6 ([`E2M1`]).
//! - `weight_scale`, F8_E4M3 `[rows, cols / 16]`: one block scale per [`GROUP`] consecutive
//!   values of a row, positive.
//! - `weight_scale_2`, an FP32 scalar: the global scale of the matrix.
//!
//! A weight is `bf16(e2m1 × fp32(fp32(scale) × global))`, in that order: the block scale widened
//! to FP32 (exact) times the global scale, rounded once to FP32; times the E2M1 value, rounded
//! once more to FP32; then to BF16, to nearest even. That is the non-fast path of ModelOpt's
//! `NVFP4QTensor.dequantize` (see `CREDITS.md`), and [`dequantize_reference`] here. ModelOpt's
//! table of E2M1 values maps code 8 (the format's `-0`) to `+0`, so a dequantized weight is
//! never `-0` ([`e2m1_weight`]); a kernel that is to give the BF16 copy's bits does the same. The
//! kernels dequantize by this rule in registers, so an NVFP4 run gives the bits of a run of the
//! dequantized BF16 copy.
//!
//! The engine stacks fused partners (q, k and v; gate and up) row-wise, packed values and block
//! scales alike, and keeps one global scale (and one `input_scale`, for FP4 activations) per
//! fused region: ModelOpt writes the same value for every partner, and [`one_scale`] refuses a
//! file where they differ rather than use the first.

use torclm_kernels::Bf16;
use torclm_reference::fp8::e4m3_to_f32;

use crate::ModelError;

/// Values that share one block scale (`group_size`).
pub const GROUP: usize = 16;

/// The magnitudes of the eight E2M1 codes `0` to `7`; codes `8` to `15` are their negatives.
pub const E2M1: [f32; 8] = [0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0];

/// The value of the E2M1 code in the low four bits of `nibble` (the high bits are ignored).
pub fn e2m1_to_f32(nibble: u8) -> f32 {
    let magnitude = E2M1[usize::from(nibble & 0x7)];
    if nibble & 0x8 == 0 {
        magnitude
    } else {
        -magnitude
    }
}

/// The value ModelOpt's dequantization gives the code in the low four bits of `nibble`:
/// [`e2m1_to_f32`], except code 8 (`-0`), which its table maps to `+0`.
pub fn e2m1_weight(nibble: u8) -> f32 {
    if nibble & 0x7 == 0 {
        0.0
    } else {
        e2m1_to_f32(nibble)
    }
}

/// The E2M1 code of `x` rounded to nearest, ties to the even code, magnitudes past 6 saturated to
/// 6 (`cvt.rn.satfinite.e2m1x2.f32`'s rounding), the sign kept (a negative value that rounds to
/// zero is `-0`, code `8`). For finite and infinite `x`; a NaN is not an input of this rounding.
pub fn e2m1_round(x: f32) -> u8 {
    let sign = if x.is_sign_negative() { 0x8 } else { 0 };
    let a = x.abs();
    if a > E2M1[7] {
        return sign | 0x7;
    }
    // The nearest code; on an exact tie (0.25, 0.75, 1.25, 1.75, 2.5, 3.5, 5) the even one of
    // the two neighbours, the one whose mantissa bit is 0.
    let mut best = 0u8;
    for code in 1..8u8 {
        let (d_best, d) = (
            (a - E2M1[usize::from(best)]).abs(),
            (a - E2M1[usize::from(code)]).abs(),
        );
        if d < d_best || (d == d_best && code % 2 == 0) {
            best = code;
        }
    }
    sign | best
}

/// The weight values of an NVFP4 matrix `[rows][cols]` dequantized to BF16 by ModelOpt's rule
/// (module documentation), row-major: `packed` holds `rows · cols / 2` bytes (first value in the
/// low nibble), `scales` `rows · cols / 16` E4M3 bytes, `global` the matrix's global scale.
/// Refused when `cols` is not a multiple of 16, when a buffer has the wrong length, or when a
/// block scale is refused by [`check_block_scales`].
pub fn dequantize_reference(
    packed: &[u8],
    scales: &[u8],
    global: f32,
    rows: usize,
    cols: usize,
) -> Result<Vec<Bf16>, ModelError> {
    let refuse = |detail: String| ModelError::Scale {
        name: "nvfp4 matrix".to_string(),
        detail,
    };
    if !cols.is_multiple_of(GROUP) {
        return Err(refuse(format!("{cols} columns are not groups of {GROUP}")));
    }
    let values = rows
        .checked_mul(cols)
        .ok_or_else(|| refuse(format!("{rows} x {cols} values overflow")))?;
    if packed.len() != values / 2 || scales.len() != values / GROUP {
        return Err(refuse(format!(
            "{} packed bytes and {} scales for [{rows}][{cols}]; it needs {} and {}",
            packed.len(),
            scales.len(),
            values / 2,
            values / GROUP
        )));
    }
    check_block_scales("nvfp4 matrix", scales)?;
    let mut out = Vec::with_capacity(values);
    for (i, &byte) in packed.iter().enumerate() {
        // Byte i holds values 2i (low nibble) and 2i + 1 (high nibble); both are in the group of
        // value 2i, since a group is 16 values and starts at an even index.
        let scale = e4m3_to_f32(scales[2 * i / GROUP])
            .expect("check_block_scales refused every NaN byte above");
        let per_block = scale * global;
        for nibble in [byte & 0x0f, byte >> 4] {
            out.push(Bf16::from_f32(e2m1_weight(nibble) * per_block));
        }
    }
    Ok(out)
}

/// Refuses (naming `name`) an E4M3 block scale that is a NaN (`0x7f`, `0xff`) or negative (the
/// sign bit set, `-0` excepted): a block scale is positive, and either would give plausible but
/// wrong weights. Zero scales (`0x00`, and `-0`, `0x80`) are accepted: an all-zero block has one,
/// and a `-0` scale gives zero weights, as ModelOpt's dequantization does. The family scans every
/// block scale with it before a load (`Family::check_values`).
pub fn check_block_scales(name: &str, scales: &[u8]) -> Result<(), ModelError> {
    match scales
        .iter()
        .position(|&b| b & 0x7f == 0x7f || (b & 0x80 != 0 && b != 0x80))
    {
        Some(i) => Err(ModelError::Scale {
            name: name.to_string(),
            detail: format!(
                "block scale {i} is 0x{:02x}, {}; block scales are positive E4M3 values",
                scales[i],
                if scales[i] & 0x7f == 0x7f {
                    "a NaN"
                } else {
                    "negative"
                }
            ),
        }),
        None => Ok(()),
    }
}

/// The one value the members of the fused region `region` share for the scalar `what`
/// (`weight_scale_2`, `input_scale`): `members` lists each member tensor's name and value.
/// Refused, naming the region and the first two that differ (compared bit for bit), when they do
/// not share it, and when it is not a positive finite number.
pub fn one_scale(region: &str, what: &str, members: &[(String, f32)]) -> Result<f32, ModelError> {
    let refuse = |detail: String| ModelError::Scale {
        name: region.to_string(),
        detail,
    };
    let Some((first_name, first)) = members.first() else {
        return Err(refuse(format!("no member to read `{what}` from")));
    };
    if let Some((name, value)) = members.iter().find(|(_, v)| v.to_bits() != first.to_bits()) {
        return Err(refuse(format!(
            "`{first_name}` is {first:e} but `{name}` is {value:e}; fused partners need one \
             `{what}`"
        )));
    }
    if !(first.is_finite() && *first > 0.0) {
        return Err(refuse(format!(
            "`{first_name}` is {first:e}; `{what}` must be a positive finite number"
        )));
    }
    Ok(*first)
}

/// An FP32 scalar tensor's value from its little-endian bytes, naming `name` when it is not four
/// bytes.
pub fn f32_scalar(name: &str, bytes: &[u8]) -> Result<f32, ModelError> {
    let bytes: [u8; 4] = bytes.try_into().map_err(|_| ModelError::Scale {
        name: name.to_string(),
        detail: format!("{} bytes; an FP32 scalar is 4", bytes.len()),
    })?;
    Ok(f32::from_le_bytes(bytes))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn nibble_order_low_first() {
        // 0x2f: low nibble 0xf (-6) first, high nibble 0x2 (1) second. Scale 1.0 (0x38), global 1.
        let w = dequantize_reference(&[0x2f; 8], &[0x38], 1.0, 1, 16).unwrap();
        assert_eq!(w[0].to_f32(), -6.0);
        assert_eq!(w[1].to_f32(), 1.0);
        // Swapping the nibbles swaps the values: a planted swap is visible.
        let swapped = dequantize_reference(&[0xf2; 8], &[0x38], 1.0, 1, 16).unwrap();
        assert_eq!((swapped[0].to_f32(), swapped[1].to_f32()), (1.0, -6.0));
    }

    #[test]
    fn negative_zero_dequantizes_to_positive_zero() {
        assert!(e2m1_to_f32(0x8).is_sign_negative());
        assert!(e2m1_weight(0x8).is_sign_positive() && e2m1_weight(0x8) == 0.0);
        assert_eq!(e2m1_weight(0x9), -0.5);
        let w = dequantize_reference(&[0x88; 8], &[0x38], 1.0, 1, 16).unwrap();
        assert!(w.iter().all(|v| v.to_bits() == 0));
    }

    #[test]
    fn every_code_decodes_to_its_value() {
        for code in 0..16u8 {
            let v = e2m1_to_f32(code);
            assert_eq!(v.abs(), E2M1[usize::from(code & 7)]);
            assert_eq!(v.is_sign_negative(), code >= 8);
            // Every value rounds back to its own code.
            assert_eq!(e2m1_round(v), code);
        }
    }

    #[test]
    fn rounding_is_to_nearest_even_and_saturates() {
        let cases = [
            (0.25, 0x0),
            (0.26, 0x1),
            (0.75, 0x2),
            (1.25, 0x2),
            (1.75, 0x4),
            (2.5, 0x4),
            (3.5, 0x6),
            (5.0, 0x6),
            (5.1, 0x7),
            (100.0, 0x7),
            (f32::INFINITY, 0x7),
            (-0.1, 0x8),
            (-2.6, 0xd),
            (f32::NEG_INFINITY, 0xf),
        ];
        for (x, code) in cases {
            assert_eq!(e2m1_round(x), code, "{x}");
        }
    }

    #[test]
    fn the_rule_rounds_in_its_order() {
        // global 0.1 (not exact): scale 2 (0x40) x 0.1 rounds once in FP32, then x 6 once more,
        // then to BF16.
        let global = 0.1f32;
        let w = dequantize_reference(&[0x07; 8], &[0x40], global, 1, 16).unwrap();
        let want = Bf16::from_f32(6.0 * (2.0 * global));
        assert_eq!(w[0], want);
        assert_eq!(w[1].to_f32(), 0.0);
    }

    #[test]
    fn nan_or_negative_block_scale_refused() {
        for bad in [0x7f, 0xff, 0xb8, 0x81] {
            let text = dequantize_reference(&[0x11; 8], &[bad], 1.0, 1, 16)
                .unwrap_err()
                .to_string();
            assert!(text.contains(&format!("0x{bad:02x}")), "{text}");
        }
        // Zero, -0 and the largest finite value are accepted.
        for good in [0x00, 0x80, 0x7e] {
            check_block_scales("s", &[good]).unwrap();
        }
    }

    #[test]
    fn shapes_are_checked() {
        assert!(dequantize_reference(&[0; 8], &[0x38], 1.0, 1, 15).is_err());
        assert!(dequantize_reference(&[0; 7], &[0x38], 1.0, 1, 16).is_err());
        assert!(dequantize_reference(&[0; 8], &[0x38, 0x38], 1.0, 1, 16).is_err());
        assert!(f32_scalar("x", &[0; 3]).is_err());
        assert_eq!(f32_scalar("x", &1.5f32.to_le_bytes()).unwrap(), 1.5);
    }

    #[test]
    fn fused_partners_need_one_scale() {
        let m = |v: &[f32]| -> Vec<(String, f32)> {
            v.iter()
                .enumerate()
                .map(|(i, &x)| (format!("p{i}"), x))
                .collect()
        };
        assert_eq!(
            one_scale("qkv", "weight_scale_2", &m(&[2e-4; 3])).unwrap(),
            2e-4
        );
        let text = one_scale("qkv", "weight_scale_2", &m(&[2e-4, 2e-4, 3e-4]))
            .unwrap_err()
            .to_string();
        assert!(text.contains("qkv") && text.contains("`p2`"), "{text}");
        for bad in [0.0, -1.0, f32::NAN, f32::INFINITY] {
            assert!(one_scale("gu", "input_scale", &m(&[bad, bad])).is_err());
        }
        assert!(one_scale("gu", "input_scale", &[]).is_err());
    }
}
