//! The W8A8 reference (0.4.0 K5b): the shared vectors `oracle/w8a8.py` computed (the two models
//! of the GPU's arithmetic must give the same bits), the two promotions, the exact case and the
//! refusals.

use std::path::PathBuf;

use serde_json::Value;
use torclm_reference::fp8::e4m3_to_f32;
use torclm_reference::fp8_rows::quantize_activations;
use torclm_reference::mma_accumulation::Accumulation;
use torclm_reference::w8a8::{BLOCK, Promote, block_partial, exact, gemm, output};

const GB10: Accumulation = Accumulation::Truncated { bits: 26 };

fn vectors() -> Value {
    let path = PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("tests/data/w8a8_vectors.json");
    let text = std::fs::read_to_string(&path).expect("the committed W8A8 vectors");
    serde_json::from_str(&text).expect("valid JSON")
}

fn hex(text: &str, digits: usize) -> Vec<u32> {
    assert!(text.len().is_multiple_of(digits));
    (0..text.len() / digits)
        .map(|i| u32::from_str_radix(&text[i * digits..][..digits], 16).expect("hex"))
        .collect()
}

/// A model by the name `oracle/w8a8.py` gives it.
fn model(name: &str) -> Accumulation {
    Accumulation::candidates()
        .into_iter()
        .find(|m| m.oracle_name() == name)
        .unwrap_or_else(|| panic!("no model named {name}"))
}

/// What `w8a8.py` does with each model: `narrower` promotes every MMA, the others per block.
fn promotion_of(name: &str) -> Promote {
    if name.starts_with("narrower") {
        Promote::PerMma
    } else {
        Promote::PerBlock
    }
}

/// Every case and every model of the committed vectors: `quantize_activations` and `gemm` give
/// the bits `oracle/w8a8.py`'s `blocked` order gave, output for output.
#[test]
fn w8a8_vectors() {
    let file = vectors();
    assert_eq!(file["generator"], "oracle/w8a8_vectors.py");
    let cases = file["cases"].as_array().expect("cases");
    assert_eq!(cases.len(), 4);
    let mut checked = 0usize;
    for case in cases {
        let name = case["name"].as_str().expect("name");
        let dim = |key: &str| case[key].as_u64().expect("a size") as usize;
        let (m, n, k) = (dim("m"), dim("n"), dim("k"));
        let x: Vec<u16> = hex(case["x"].as_str().expect("x"), 4)
            .into_iter()
            .map(|v| v as u16)
            .collect();
        let w: Vec<u8> = hex(case["w"].as_str().expect("w"), 2)
            .into_iter()
            .map(|v| v as u8)
            .collect();
        let grid: Vec<f32> = hex(case["grid"].as_str().expect("grid"), 8)
            .into_iter()
            .map(f32::from_bits)
            .collect();
        let (a, a_scales) = quantize_activations(&x, m, k).expect("whole blocks");
        let outputs = case["outputs"].as_object().expect("outputs");
        assert_eq!(outputs.len(), 4, "{name}");
        for (model_name, bits) in outputs {
            let want = hex(bits.as_str().expect("bits"), 4);
            let got = gemm(
                &a,
                &a_scales,
                &w,
                &grid,
                m,
                n,
                k,
                promotion_of(model_name),
                &model(model_name),
            )
            .expect("a valid product");
            assert_eq!(got.len(), want.len(), "{name} {model_name}");
            for (i, (&g, &v)) in got.iter().zip(&want).enumerate() {
                assert_eq!(
                    u32::from(g),
                    v,
                    "{name}, {model_name}: output ({}, {}) is {g:#06x}, w8a8.py gives {v:#06x}",
                    i / n,
                    i % n
                );
            }
            checked += got.len();
        }
        // The case built for it: the two promotions differ on the GB10's model, on most outputs.
        if name == "promotions differ" {
            let other = gemm(&a, &a_scales, &w, &grid, m, n, k, Promote::PerMma, &GB10)
                .expect("a valid product");
            let want = hex(outputs["truncated:26"].as_str().expect("bits"), 4);
            let differ = other
                .iter()
                .zip(&want)
                .filter(|&(&o, &v)| u32::from(o) != v)
                .count();
            assert!(differ * 2 > m * n, "only {differ} of {} differ", m * n);
        }
    }
    assert!(checked > 4 * 1000, "{checked}");
}

/// The e4m3 code of an exact e4m3 value.
fn code(value: f32) -> u8 {
    (0..=255u8)
        .find(|&b| e4m3_to_f32(b) == Some(value) && (value != 0.0 || b == 0))
        .unwrap_or_else(|| panic!("{value} is not an e4m3 value"))
}

/// The two promotions on one hand-built block: 32 products of 448 · 448, then 32 of 1/8 · 1.125
/// (each 0.140625), then 32 of -448 · 448, then zeros. Chained (`PerBlock`, `truncated:26`), the
/// second MMA's terms are aligned with `C` (6,422,528, exponent 22) and truncated to multiples
/// of 2^-3: each becomes 0.125, so the partial is 32 · 0.125 = 4, truncated to FP32 at 0.5 steps
/// (4.0). From zero (`PerMma`), the second MMA keeps 4.5 exactly; 6,422,528 + 4.5 rounds to
/// 6,422,532.5 (an FP32 step of 0.5 holds it), and minus 6,422,528 leaves 4.5.
#[test]
fn promotions_differ_where_the_hardware_truncates() {
    let mut a = vec![code(448.0); 32];
    a.extend([code(0.125); 32]);
    a.extend([code(-448.0); 32]);
    a.extend([0u8; 32]);
    let mut w = vec![code(448.0); 32];
    w.extend([code(1.125); 32]);
    w.extend([code(448.0); 32]);
    w.extend([0u8; 32]);
    assert_eq!(block_partial(&a, &w, Promote::PerBlock, GB10), 4.0);
    assert_eq!(block_partial(&a, &w, Promote::PerMma, GB10), 4.5);
    // Exact models agree with the exact sum either way.
    assert_eq!(
        block_partial(&a, &w, Promote::PerBlock, Accumulation::Wider),
        4.5
    );
    assert_eq!(
        exact((&a, &[1.0]), (&w, &[1.0])),
        (4.5, 2.0 * 6_422_528.0 + 4.5)
    );
}

/// The scale steps of the rule: `t = p · a_scale` rounded in FP32, then one FMA with the grid's
/// cell: a case where rounding `t · g` before adding it (two roundings) differs from the FMA.
#[test]
fn the_scales_take_one_fma_a_block() {
    // Two blocks, each one product 1 · 1 (p = 1), both activation scales s = 1 + 2^-12, the
    // cells s and -s: the exact output is s^2 - s^2 = 0.
    let one = code(1.0);
    let mut a = vec![0u8; 2 * BLOCK];
    let mut w = vec![0u8; 2 * BLOCK];
    a[0] = one;
    w[0] = one;
    a[BLOCK] = one;
    w[BLOCK] = one;
    let s = 1.0f32 + 2f32.powi(-12);
    let scales = [s, s];
    let cells = [s, -s];
    // Exact: s^2 - s^2 = 0. With one FMA a block: acc1 = fl(s^2) = 1 + 2^-11 (the 2^-24 lost),
    // acc2 = fl(-s^2 + acc1) = -2^-24 exactly: the BF16 of -2^-24.
    let want = (-(2f32.powi(-24))).to_bits() >> 16;
    let got = output((&a, &scales), (&w, &cells), Promote::PerBlock, GB10);
    assert_eq!(u32::from(got), want);
    // Two roundings (t · g rounded, then added) would give exactly 0.
    let two_roundings = -(s * s) + s * s;
    assert_eq!(two_roundings, 0.0);
}

/// Integer codes, power-of-two scales: every partial and sum is exact in FP32, so every model
/// and both promotions give the BF16 rounding of the exact value.
#[test]
fn exact_inputs_give_the_exact_value() {
    let (m, n, k) = (3usize, 256usize, 512usize);
    let ints: Vec<u8> = (-8..=8).map(|v| code(v as f32)).collect();
    let mut state = 11u64;
    let mut next = || {
        state = state
            .wrapping_mul(6_364_136_223_846_793_005)
            .wrapping_add(1_442_695_040_888_963_407);
        (state >> 33) as usize
    };
    let a: Vec<u8> = (0..m * k).map(|_| ints[next() % ints.len()]).collect();
    let w: Vec<u8> = (0..n * k).map(|_| ints[next() % ints.len()]).collect();
    let a_scales: Vec<f32> = (0..m * k / BLOCK)
        .map(|i| [1.0, 0.5, 0.25][i % 3])
        .collect();
    let grid: Vec<f32> = (0..(n / BLOCK) * (k / BLOCK))
        .map(|i| [0.25, 1.0, 0.5][i % 3])
        .collect();
    let blocks = k / BLOCK;
    for accumulation in [
        GB10,
        Accumulation::Wider,
        Accumulation::Fp32Rn,
        Accumulation::Narrower { kept_bits: 23 },
    ] {
        for promote in [Promote::PerBlock, Promote::PerMma] {
            let y = gemm(&a, &a_scales, &w, &grid, m, n, k, promote, &accumulation).unwrap();
            for r in 0..m {
                for c in 0..n {
                    let (want, _) = exact(
                        (&a[r * k..][..k], &a_scales[r * blocks..][..blocks]),
                        (&w[c * k..][..k], &grid[(c / BLOCK) * blocks..][..blocks]),
                    );
                    let want = torclm_reference::bf16::round(want) as f32;
                    assert_eq!(
                        u32::from(y[r * n + c]),
                        want.to_bits() >> 16,
                        "{accumulation} {promote:?} ({r}, {c})"
                    );
                }
            }
        }
    }
}

#[test]
fn bad_inputs_are_refused() {
    let (m, n, k) = (2usize, 128usize, 128usize);
    let a = vec![0x38u8; m * k];
    let w = vec![0x38u8; n * k];
    let ok = |a: &[u8], s: &[f32], w: &[u8], g: &[f32], (m, n, k)| {
        gemm(a, s, w, g, m, n, k, Promote::PerBlock, &GB10)
    };
    assert!(ok(&a, &[1.0; 2], &w, &[1.0], (m, n, k)).is_ok());
    for (what, result) in [
        ("n is 0", ok(&a, &[1.0; 2], &[], &[], (m, 0, k))),
        ("n is 64", ok(&a, &[1.0; 2], &w[..64 * k], &[], (m, 64, k))),
        (
            "k is 64",
            ok(&a[..m * 64], &[], &w[..n * 64], &[], (m, n, 64)),
        ),
        ("a_scales holds 1", ok(&a, &[1.0], &w, &[1.0], (m, n, k))),
        ("a_scales holds 3", ok(&a, &[1.0; 3], &w, &[1.0], (m, n, k))),
        ("grid holds 2", ok(&a, &[1.0; 2], &w, &[1.0; 2], (m, n, k))),
        ("a is short", ok(&a[1..], &[1.0; 2], &w, &[1.0], (m, n, k))),
        ("w is short", ok(&a, &[1.0; 2], &w[1..], &[1.0], (m, n, k))),
    ] {
        assert!(result.is_err(), "{what}");
    }
    let mut nan = a.clone();
    nan[130] = 0xff;
    let err = ok(&nan, &[1.0; 2], &w, &[1.0], (m, n, k)).unwrap_err();
    assert!(err.contains("row 1, column 2"), "{err}");
}
