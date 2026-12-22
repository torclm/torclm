//! E2M1 decoding for the NVFP4 GEMV: the two routes from a packed byte to an FP16 pair, the block
//! scale, and a group's eight dequantized values (see the parent module's documentation).

use cuda_device::convert::{
    cvt_bf16x2_f32, cvt_f32_f16x2_lo, cvt_f32x2_f16x2, cvt_rn_f16x2_e4m3x2,
};
use cuda_device::prmt::prmt;

use super::GROUP_VALUES;

/// How an E2M1 code becomes an FP32 value on the device (see the module documentation). Both
/// give the same bits; [`KERNEL_ROUTE`] is the one the kernels use.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum DecodeRoute {
    /// The FP16 high byte from a `prmt` table.
    Lookup,
    /// The bits moved into an FP16, the scale multiplied by `2^14`.
    Integer,
}

impl DecodeRoute {
    /// How the checks and the documentation name it.
    pub fn as_str(self) -> &'static str {
        match self {
            DecodeRoute::Lookup => "lookup",
            DecodeRoute::Integer => "integer",
        }
    }
}

/// The route the kernels take.
pub const KERNEL_ROUTE: DecodeRoute = DecodeRoute::Lookup;

/// The FP16 high bytes of the E2M1 magnitudes 0, 0.5, 1, 1.5 (byte 0 to 3) ...
pub const F16_HIGH_LOW: u32 = 0x3e3c_3800;
/// ... and of 2, 3, 4, 6 (byte 4 to 7, as `prmt` numbers the second word's bytes).
pub const F16_HIGH_HIGH: u32 = 0x4644_4240;

/// What the route's FP16 value is multiplied by, besides the scale: 1, or `2^14` for the integer
/// route.
const ROUTE_FACTOR: f32 = match KERNEL_ROUTE {
    DecodeRoute::Lookup => 1.0,
    DecodeRoute::Integer => 16384.0,
};

/// The `prmt` selector that puts the FP16 high bytes of the two codes of `byte` (the low nibble
/// first) in bytes 1 and 3, and byte 0 of the table (`0x00`) in bytes 0 and 2. The magnitude bits
/// only (a selector nibble with bit 3 set would replicate a sign instead).
#[inline(always)]
pub const fn lookup_selector(byte: u32) -> u32 {
    ((byte & 0x7) << 4) | ((byte & 0x70) << 8)
}

/// The sign bits of the two codes of `byte`, at bits 15 and 31 of an FP16 pair.
#[inline(always)]
pub const fn sign_bits(byte: u32) -> u32 {
    ((byte & 0x8) << 12) | ((byte & 0x80) << 24)
}

/// The sign bits of the two codes of `byte` where the code's magnitude is not zero, at bits 15 and
/// 31 of an FP16 pair: [`sign_bits`] with code 8 (`-0`) read as `+0`, as ModelOpt's table reads
/// it. `(byte & 0x77) + 0x77` sets bit 3 (bit 7) exactly when the low (high) magnitude is not zero
/// (the low sum is at most 14, so it never carries into the high nibble).
#[inline(always)]
pub const fn nonzero_sign_bits(byte: u32) -> u32 {
    sign_bits(byte & ((byte & 0x77) + 0x77))
}

/// The integer route's FP16 pair for the two codes of `byte`: each code's exponent and mantissa
/// bits at bits 11-9 of its half (the value times `2^-14`), its sign at bit 15.
#[inline(always)]
pub const fn integer_pair(byte: u32) -> u32 {
    ((byte & 0x7) << 9) | ((byte & 0x70) << 21) | sign_bits(byte)
}

/// The FP16 pair of the two codes of `byte` (bits 0-7 of it; the low nibble in the low half), by
/// [`KERNEL_ROUTE`]: the values themselves (lookup), or times `2^-14` (integer).
#[inline(always)]
fn f16_pair(byte: u32) -> u32 {
    match KERNEL_ROUTE {
        DecodeRoute::Lookup => {
            prmt(F16_HIGH_LOW, F16_HIGH_HIGH, lookup_selector(byte)) | sign_bits(byte)
        }
        DecodeRoute::Integer => integer_pair(byte),
    }
}

/// The scale a group's FP16 values are multiplied by: the E4M3 block scale `scale` widened to
/// FP32 (exact, through FP16), times `global` rounded once in FP32 (the rule's
/// `fp32(scale × global)`), times the route's factor (a power of two: exact).
#[inline(always)]
pub(crate) fn block_scale(scale: u8, global: f32) -> f32 {
    let widened = cvt_f32_f16x2_lo(cvt_rn_f16x2_e4m3x2(u16::from(scale)));
    (widened * global) * ROUTE_FACTOR
}

/// The two values of `byte` (the low nibble first) dequantized with the block scale `scaled`
/// ([`block_scale`]) and packed as one word of two BF16 values, the first in the low half: each
/// product rounded once in FP32, then to BF16 (to nearest even). Code 8 gives `+0`, ModelOpt's
/// value, so the word holds exactly the dequantized copy's bits (the prompt GEMM's tiles, whose
/// tensor-core sums are not argued about signed zeros).
#[inline(always)]
pub(crate) fn dequant_byte_bf16x2(byte: u32, scaled: f32) -> u32 {
    let pair = (f16_pair(byte) & !sign_bits(byte)) | nonzero_sign_bits(byte);
    let (lo, hi) = cvt_f32x2_f16x2(pair);
    cvt_bf16x2_f32(lo * scaled, hi * scaled)
}

/// The value of E2M1 code `code` (4 bits: sign, two exponent bits, one mantissa bit), from
/// the format's definition: `0.5 · m` when the exponent is 0, else `2^(e - 1) · (1 + m / 2)`.
/// Code 8 (`-0`) gives `+0`, as ModelOpt's table does. The readable route, `gemm_nvfp4_reference`'s.
#[inline(always)]
pub fn e2m1_value(code: u32) -> f32 {
    let (e, m) = ((code >> 1) & 3, (code & 1) as f32);
    let magnitude = if e == 0 {
        0.5 * m
    } else {
        ((1u32 << (e - 1)) as f32) * (1.0 + 0.5 * m)
    };
    if code & 8 != 0 && magnitude != 0.0 {
        -magnitude
    } else {
        magnitude
    }
}

/// The eight values of a group (4 bytes, value `j` in nibble `j % 2` of byte `j / 2`, little
/// endian) dequantized with the block scale `scaled` ([`block_scale`]), in value order: each
/// product rounded once in FP32, then to BF16 (to nearest even), returned widened to FP32.
#[inline(always)]
pub(super) fn dequant_group(group: u32, scaled: f32) -> [f32; GROUP_VALUES] {
    let mut out = [0.0f32; GROUP_VALUES];
    let mut j = 0usize;
    while j < 4 {
        let (lo, hi) = cvt_f32x2_f16x2(f16_pair(group >> (8 * j)));
        let (lo, hi) = crate::fp8::round_pair(lo * scaled, hi * scaled);
        out[2 * j] = lo;
        out[2 * j + 1] = hi;
        j += 1;
    }
    out
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::gemv::STAGE_WORDS;
    use crate::gemv_nvfp4::{BLOCK_VALUES, GROUPS_AHEAD, MAX_GLOBAL};

    /// The E2M1 magnitudes of codes 0 to 7, restated from the format (the loader's
    /// `torclm_model::nvfp4::E2M1`; this crate does not depend on the model crate).
    const E2M1: [f32; 8] = [0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0];

    /// `prmt` in its generic mode, on the host: byte `i` of the result is byte `sel` nibble `i`
    /// (bits 0-2) of the 8 bytes `a` (0-3) and `b` (4-7). Bit 3 of a selector nibble (sign
    /// replication) is never set by [`lookup_selector`], so it is not modelled.
    fn prmt_model(a: u32, b: u32, sel: u32) -> u32 {
        let bytes = (u64::from(b) << 32) | u64::from(a);
        (0..4).fold(0u32, |out, i| {
            let n = (sel >> (4 * i)) & 0xf;
            assert!(n < 8, "a selector nibble with the sign bit set");
            out | ((((bytes >> (8 * n)) & 0xff) as u32) << (8 * i))
        })
    }

    fn f16(bits: u16) -> f32 {
        half_to_f32(bits)
    }

    /// FP16 bits to FP32, from the definition (normal and subnormal; no infinity or NaN here).
    fn half_to_f32(bits: u16) -> f32 {
        let sign = if bits & 0x8000 != 0 { -1.0 } else { 1.0 };
        let (e, m) = (i32::from((bits >> 10) & 0x1f), f32::from(bits & 0x3ff));
        assert!(e < 31);
        sign * if e == 0 {
            2f32.powi(-14) * m / 1024.0
        } else {
            2f32.powi(e - 15) * (1.0 + m / 1024.0)
        }
    }

    fn e2m1(code: u32) -> f32 {
        let v = E2M1[(code & 7) as usize];
        if code & 8 != 0 { -v } else { v }
    }

    /// Both routes, modelled on the host, decode every pair of codes to its values: the lookup
    /// exactly, the integer route times `2^-14` (exactly).
    #[test]
    fn both_routes_decode_every_byte() {
        for byte in 0..=255u32 {
            let (lo, hi) = (e2m1(byte & 0xf), e2m1(byte >> 4));
            let looked =
                prmt_model(F16_HIGH_LOW, F16_HIGH_HIGH, lookup_selector(byte)) | sign_bits(byte);
            let moved = integer_pair(byte);
            for (pair, factor) in [(looked, 1.0f32), (moved, 16384.0)] {
                let (got_lo, got_hi) =
                    (f16(pair as u16) * factor, f16((pair >> 16) as u16) * factor);
                assert_eq!((got_lo, got_hi), (lo, hi), "byte {byte:#04x}");
                // The sign of zero too: code 8 is -0 here (the module documentation says why it
                // cannot reach an output).
                assert_eq!(
                    got_lo.is_sign_negative(),
                    byte & 0x8 != 0,
                    "byte {byte:#04x}"
                );
            }
        }
    }

    /// The sign bits the prompt GEMM keeps: every code's sign but code 8's (`-0` read as `+0`).
    #[test]
    fn nonzero_sign_bits_drop_only_the_sign_of_zero() {
        for byte in 0..=255u32 {
            let keep = |nibble: u32| nibble & 0x8 != 0 && nibble & 0x7 != 0;
            let want = (if keep(byte & 0xf) { 0x8000 } else { 0 })
                | (if keep(byte >> 4) { 0x8000_0000 } else { 0 });
            assert_eq!(nonzero_sign_bits(byte), want, "byte {byte:#04x}");
        }
    }

    #[test]
    fn e2m1_value_is_the_format() {
        for code in 0..16u32 {
            let want = if code & 8 != 0 && code != 8 {
                -e2m1(code & 7)
            } else {
                e2m1(code & 7)
            };
            let got = e2m1_value(code);
            assert_eq!(got.to_bits(), want.to_bits(), "code {code}");
        }
    }

    #[test]
    fn the_tables_hold_the_f16_high_bytes() {
        for code in 0..8u32 {
            let table = (u64::from(F16_HIGH_HIGH) << 32) | u64::from(F16_HIGH_LOW);
            let high = ((table >> (8 * code)) & 0xff) as u16;
            assert_eq!(f16(high << 8), E2M1[code as usize]);
        }
    }

    #[test]
    fn a_group_is_a_bf16_word_of_positions() {
        // A group of 8 values (4 bytes) sits beside one 16-byte word of 8 BF16 values of `x`;
        // two groups share a block scale.
        assert_eq!(GROUP_VALUES, 8);
        assert_eq!(BLOCK_VALUES, 2 * GROUP_VALUES);
        assert_eq!(STAGE_WORDS, 64);
        assert!((1..=4).contains(&GROUPS_AHEAD));
    }

    #[test]
    fn the_largest_global_keeps_the_integer_route_finite() {
        assert_eq!(MAX_GLOBAL, 2f32.powi(100));
        assert!((448.0 * MAX_GLOBAL * 16384.0).is_finite());
    }
}
