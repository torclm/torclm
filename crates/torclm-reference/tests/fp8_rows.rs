//! The two FP8 roundings of 0.4.0 (a row quantized with one FP32 scale, a code read back as
//! BF16), their edges written out, and the committed vectors every other implementation (the
//! oracle's Python, the GPU quantizers) is held to.

use std::path::PathBuf;

use serde_json::{Value, json};
use torclm_reference::bf16;
use torclm_reference::fp8::e4m3_to_f32;
use torclm_reference::fp8_rows::{
    E4M3_MAX, ROW, bf16_to_f32, e4m3_rne_satfinite, kv_read, quantize_activations, quantize_row,
    round_trip_bf16_row,
};

/// A row of [`ROW`] values: `values` (BF16 bits) first, zeros after.
fn row(values: &[u16]) -> Vec<f32> {
    let mut row = vec![0.0f32; ROW];
    for (slot, &bits) in row.iter_mut().zip(values) {
        *slot = bf16_to_f32(bits);
    }
    row
}

#[test]
fn quantize_row_edges() {
    // All zero: the scale is 1.0 and every code is +0.
    let (codes, scale) = quantize_row(&[0.0; ROW]);
    assert_eq!(scale, 1.0);
    assert!(codes.iter().all(|&c| c == 0x00));

    // A lone −0 in a zero row keeps its sign.
    let (codes, scale) = quantize_row(&row(&[0x8000]));
    assert_eq!(scale, 1.0);
    assert_eq!(codes[0], 0x80);
    assert!(codes[1..].iter().all(|&c| c == 0x00));

    // The value equal to amax is ±448 whatever its sign: 1.0 and −1.0 in one row.
    let (codes, scale) = quantize_row(&row(&[0x3f80, 0xbf80]));
    assert_eq!(scale, 1.0 / 448.0);
    assert_eq!(&codes[..2], &[0x7e, 0xfe]);

    // `x / s` above 448 by the rounding of `s` saturates: amax 1.0234375 (BF16 0x3f83).
    let amax = bf16_to_f32(0x3f83);
    let s = amax / E4M3_MAX;
    assert!(amax / s > E4M3_MAX, "the case must land above 448");
    let (codes, scale) = quantize_row(&row(&[0x3f83, 0xbf83]));
    assert_eq!(scale, s);
    assert_eq!(&codes[..2], &[0x7e, 0xfe]);

    // RNE ties, both ways, with amax 448 (BF16 0x43e0) so the scale is exactly 1:
    // 1.0625 → 1.0 (0x38), 1.1875 → 1.25 (0x3a), −1.0625 → −1.0 (0xb8); among the subnormals
    // 2^-10 → 0 and 3 × 2^-10 → 2 × 2^-9 (0x02).
    let (codes, scale) = quantize_row(&row(&[0x43e0, 0x3f88, 0x3f98, 0xbf88, 0x3a80, 0x3b40]));
    assert_eq!(scale, 1.0);
    assert_eq!(&codes[..6], &[0x7e, 0x38, 0x3a, 0xb8, 0x00, 0x02]);

    // A subnormal scale: amax is the smallest BF16 subnormal, 2^-133, and `s` is the FP32
    // subnormal 0x00000092 (not flushed to zero); `x / s` is 448.88, saturated.
    let (codes, scale) = quantize_row(&row(&[0x0001]));
    assert_eq!(scale.to_bits(), 0x0000_0092);
    assert!(scale.is_subnormal());
    assert_eq!(codes[0], 0x7e);
}

#[test]
fn e4m3_saturates_and_keeps_the_sign() {
    assert_eq!(e4m3_rne_satfinite(448.0), 0x7e);
    assert_eq!(e4m3_rne_satfinite(1e9), 0x7e);
    assert_eq!(e4m3_rne_satfinite(f32::INFINITY), 0x7e);
    assert_eq!(e4m3_rne_satfinite(f32::NEG_INFINITY), 0xfe);
    assert_eq!(e4m3_rne_satfinite(f32::NAN), 0x7f);
    assert_eq!(e4m3_rne_satfinite(-0.0), 0x80);
    assert_eq!(e4m3_rne_satfinite(-1e-30), 0x80, "a signed zero");
    // 7.5 × 2^-9 rounds to 8 × 2^-9 = 2^-6: the smallest normal's code.
    assert_eq!(e4m3_rne_satfinite(7.5 * 2f32.powi(-9)), 0x08);
    // Every code that is a value is its own rounding.
    for code in (0..=255u8).filter(|c| c & 0x7f != 0x7f) {
        let value = e4m3_to_f32(code).unwrap();
        assert_eq!(e4m3_rne_satfinite(value), code, "{code:#04x}");
    }
}

#[test]
fn division_not_reciprocal() {
    // amax 1.078125 (BF16 0x3f8a): x = BF16 0x3c4f divided by `s` is exactly 5.25, a tie that
    // rounds to even (5.0, 0x4a); multiplied by `1 / s` it is 5.2500005, which rounds up to 5.5.
    let s = bf16_to_f32(0x3f8a) / E4M3_MAX;
    let x = bf16_to_f32(0x3c4f);
    assert_eq!(x / s, 5.25);
    assert_eq!(e4m3_rne_satfinite(x * (1.0 / s)), 0x4b);
    let (codes, scale) = quantize_row(&row(&[0x3f8a, 0x3c4f]));
    assert_eq!(scale, s);
    assert_eq!(&codes[..2], &[0x7e, 0x4a]);
}

#[test]
fn kv_read_rounds_in_fp32_then_bf16() {
    // 1.625 (0x3d) × 1.0024039 (FP32 0x3f804ec5) is 1.62890626…: one rounding to BF16 gives
    // 1.6328125, but the FP32 product is 1.62890625, a BF16 tie, which goes to even: 1.625.
    let scale = f32::from_bits(0x3f80_4ec5);
    let exact = 1.625 * f64::from(scale);
    assert_eq!(bf16::round(exact), 1.6328125);
    assert_eq!(kv_read(0x3d, scale), 0x3fd0);
    assert_eq!(bf16_to_f32(0x3fd0), 1.625);
    // A pool scale reaches it too, among the subnormals: amax BF16 0x0200, code 0x26.
    let scale = bf16_to_f32(0x0200) / E4M3_MAX;
    let exact = f64::from(e4m3_to_f32(0x26).unwrap()) * f64::from(scale);
    assert_ne!(bf16::round(exact), 0.0);
    assert_eq!(kv_read(0x26, scale), 0x0000);
    // NaN codes read as NaN.
    assert_eq!(kv_read(0x7f, 1.0), 0x7fc0);
}

#[test]
fn a_round_trip_keeps_amax_and_zero() {
    let mut bits = vec![0u16; ROW];
    bits[3] = 0x4000; // 2.0, the amax
    bits[7] = 0xc000; // -2.0
    bits[9] = 0x3f80; // 1.0: 224 exactly after the division
    let back = round_trip_bf16_row(&bits);
    assert_eq!(
        (back[3], back[7], back[9], back[0]),
        (0x4000, 0xc000, 0x3f80, 0)
    );
}

#[test]
fn activations_are_quantized_per_row_and_block() {
    let (m, k) = (2, 256);
    let mut x = vec![0x3f80u16; m * k];
    x[k + 200] = 0x4000; // row 1, block 1: amax 2.0
    let (codes, scales) = quantize_activations(&x, m, k).unwrap();
    assert_eq!((codes.len(), scales.len()), (m * k, m * 2));
    assert_eq!(scales[..3], [1.0 / 448.0; 3]);
    assert_eq!(scales[3], 2.0 / 448.0);
    assert_eq!(codes[k + 200], 0x7e);
    assert_eq!(codes[k + 128], e4m3_rne_satfinite(1.0 / (2.0 / 448.0)));
    assert!(quantize_activations(&x, m, 200).is_err());
    assert!(quantize_activations(&x, m, 0).is_err());
    assert!(quantize_activations(&x[1..], m, k).is_err());
}

// ---- the committed vectors ------------------------------------------------------------------

/// The next splitmix64 output: the same rows on every machine.
fn splitmix(state: &mut u64) -> u64 {
    *state = state.wrapping_add(0x9e37_79b9_7f4a_7c15);
    let mut z = *state;
    z = (z ^ (z >> 30)).wrapping_mul(0xbf58_476d_1ce4_e5b9);
    z = (z ^ (z >> 27)).wrapping_mul(0x94d0_49bb_1331_11eb);
    z ^ (z >> 31)
}

/// The BF16 bits of `x` rounded to nearest, ties to even.
fn to_bf16(x: f64) -> u16 {
    ((bf16::round(x) as f32).to_bits() >> 16) as u16
}

/// The rows the vectors hold: the edges above, then 512 random rows, a third each of values up
/// to 2^-8, 1 and 64 in magnitude (activations and keys of small, plain and large rows).
fn vector_rows() -> Vec<(String, Vec<u16>)> {
    let pad = |values: &[u16]| {
        let mut row = vec![0u16; ROW];
        row[..values.len()].copy_from_slice(values);
        row
    };
    let mut rows = vec![
        ("all zero".to_string(), pad(&[])),
        ("a lone -0".to_string(), pad(&[0x8000])),
        ("amax both signs".to_string(), pad(&[0x3f80, 0xbf80])),
        ("x / s above 448".to_string(), pad(&[0x3f83, 0xbf83])),
        (
            "ties both ways".to_string(),
            pad(&[0x43e0, 0x3f88, 0x3f98, 0xbf88, 0x3a80, 0x3b40]),
        ),
        ("subnormal scale".to_string(), pad(&[0x0001])),
        (
            "division, not reciprocal".to_string(),
            pad(&[0x3f8a, 0x3c4f]),
        ),
        (
            "subnormal values".to_string(),
            pad(&[0x0200, 0x0011, 0x8003]),
        ),
    ];
    let mut state = 0x0400_f8f8_u64;
    for i in 0..512 {
        let magnitude = [2f64.powi(-8), 1.0, 64.0][i % 3];
        let values = (0..ROW)
            .map(|_| {
                let unit = (splitmix(&mut state) >> 11) as f64 / (1u64 << 53) as f64;
                to_bf16((2.0 * unit - 1.0) * magnitude)
            })
            .collect();
        rows.push((format!("random {i}"), values));
    }
    rows
}

fn hex16(values: &[u16]) -> String {
    values.iter().map(|v| format!("{v:04x}")).collect()
}

fn hex8(values: &[u8]) -> String {
    values.iter().map(|v| format!("{v:02x}")).collect()
}

/// The vectors document: each row's BF16 bits, its codes, its scale's FP32 bits and its
/// read-back BF16 bits.
fn vectors() -> Value {
    let rows: Vec<Value> = vector_rows()
        .into_iter()
        .map(|(name, bits)| {
            let widened: Vec<f32> = bits.iter().map(|&b| bf16_to_f32(b)).collect();
            let (codes, scale) = quantize_row(&widened);
            json!({
                "name": name,
                "bf16": hex16(&bits),
                "codes": hex8(&codes),
                "scale_bits": format!("{:08x}", scale.to_bits()),
                "read_back": hex16(&round_trip_bf16_row(&bits)),
            })
        })
        .collect();
    json!({
        "about": "TorcLM 0.4.0 FP8 row roundings (crates/torclm-reference/src/fp8_rows.rs). Each row: \
                  128 BF16 values (`bf16`, 4 hex digits a value, the bits most significant first); \
                  amax = max |x| in FP32; s = amax / 448 (FP32 division, no flush to zero), 1.0 when \
                  amax is 0 (`scale_bits`, the FP32 bits); codes = e4m3 round-to-nearest-even \
                  satfinite of x / s (`codes`, 2 hex digits a code); read_back = bf16_rne(e4m3(code) \
                  * s), the product in FP32 (`read_back`). Regenerated only with \
                  TORCLM_WRITE_VECTORS=1.",
        "rows": rows,
    })
}

fn vectors_path() -> PathBuf {
    PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("tests/data/fp8_rows_vectors.json")
}

#[test]
fn fp8_rows_vectors_are_current() {
    let want = vectors();
    let path = vectors_path();
    if std::env::var_os("TORCLM_WRITE_VECTORS").is_some_and(|v| v == "1") {
        let text = serde_json::to_string_pretty(&want).unwrap() + "\n";
        std::fs::write(&path, text).unwrap();
    }
    let text = std::fs::read_to_string(&path)
        .unwrap_or_else(|e| panic!("{}: {e} (TORCLM_WRITE_VECTORS=1 writes it)", path.display()));
    let found: Value = serde_json::from_str(&text).unwrap();
    assert_eq!(found["rows"].as_array().map(Vec::len), Some(8 + 512));
    assert!(
        found == want,
        "{} is not what the functions give: regenerate it with TORCLM_WRITE_VECTORS=1 only for a \
         deliberate change of the rule",
        path.display()
    );
}
