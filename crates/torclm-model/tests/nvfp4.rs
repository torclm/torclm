//! The CPU dequantization of NVFP4 weights against a slice of a real checkpoint.
//!
//! `fixtures/nvfp4/q-proj-slice.json`: the first 64 values (32 bytes, 4 block scales) of rows 0
//! and 1 of layer 0's `q_proj` of `nvidia/Qwen3-8B-NVFP4` at revision
//! `ccd10a893cbca613259517c3efe08e151ddf2b8e` (Apache License 2.0), read by HTTP range requests,
//! with its global scale, and the BF16 bits of each weight computed by a separate script by
//! ModelOpt's rule (`bf16(e2m1 × fp32(fp32(scale) × global))`), written independently of the
//! Rust code. In 0.6.0 N2, the oracle's dequantization script, itself checked against ModelOpt,
//! takes over as the source of these bits.

use torclm_model::nvfp4::dequantize_reference;

#[test]
fn dequantize_reference_matches_fixture() {
    let fixture: serde_json::Value =
        serde_json::from_str(include_str!("fixtures/nvfp4/q-proj-slice.json")).unwrap();
    let bytes = |key: &str| -> Vec<u8> { serde_json::from_value(fixture[key].clone()).unwrap() };
    let (packed, scales) = (bytes("packed"), bytes("scales"));
    let global = f32::from_bits(fixture["global_bits"].as_u64().unwrap() as u32);
    let rows = fixture["rows"].as_u64().unwrap() as usize;
    // The slice is the first 64 columns of each row: dequantized as two [1][64] matrices.
    let cols = fixture["cols"].as_u64().unwrap() as usize;
    let want: Vec<u16> = serde_json::from_value(fixture["bf16_bits"].clone()).unwrap();
    let mut got = Vec::new();
    for r in 0..rows {
        let row = dequantize_reference(
            &packed[r * cols / 2..(r + 1) * cols / 2],
            &scales[r * cols / 16..(r + 1) * cols / 16],
            global,
            1,
            cols,
        )
        .unwrap();
        got.extend(row.iter().map(|w| w.to_bits()));
    }
    assert_eq!(got, want);
    // Some weights are not zero, and a planted fault, each group read with the next group's
    // block scale, changes them.
    assert!(want.iter().filter(|&&b| b & 0x7fff != 0).count() > 64);
    let mut shifted = scales[..cols / 16].to_vec();
    shifted.rotate_left(1);
    let planted = dequantize_reference(&packed[..cols / 2], &shifted, global, 1, cols).unwrap();
    assert_ne!(
        planted.iter().map(|w| w.to_bits()).collect::<Vec<_>>(),
        want[..cols]
    );
}
