//! The W4A4 reference (0.6.0 N6) against the vectors `oracle/w4a4.py` computed
//! (`oracle/w4a4_vectors.py`): the activations' codes and scales (`quantize_rows`) and the
//! products (`mma64`, `rz`), bit for bit.

use std::path::PathBuf;

use serde_json::Value;
use torclm_reference::w4a4::{exact, gemm, quantize_rows};

fn vectors() -> Value {
    let path = PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("tests/data/w4a4_vectors.json");
    let text = std::fs::read_to_string(&path).expect("the committed W4A4 vectors");
    serde_json::from_str(&text).expect("valid JSON")
}

fn hex(text: &str, digits: usize) -> Vec<u32> {
    assert!(text.len().is_multiple_of(digits));
    (0..text.len() / digits)
        .map(|i| u32::from_str_radix(&text[i * digits..][..digits], 16).expect("hex"))
        .collect()
}

fn bytes(case: &Value, key: &str) -> Vec<u8> {
    hex(case[key].as_str().expect(key), 2)
        .into_iter()
        .map(|v| v as u8)
        .collect()
}

fn scalar(case: &Value, key: &str) -> f32 {
    f32::from_bits(hex(case[key].as_str().expect(key), 8)[0])
}

struct Case {
    name: String,
    m: usize,
    n: usize,
    k: usize,
    x: Vec<u16>,
    input_scale: f32,
    w: Vec<u8>,
    w_scales: Vec<u8>,
    weight_scale_2: f32,
    a_packed: Vec<u8>,
    a_scales: Vec<u8>,
    y: Vec<u16>,
}

fn cases() -> Vec<Case> {
    let file = vectors();
    assert_eq!(file["generator"], "oracle/w4a4_vectors.py");
    assert_eq!(file["accumulation"], "rz");
    let cases = file["cases"].as_array().expect("cases");
    assert_eq!(cases.len(), 4);
    cases
        .iter()
        .map(|c| {
            let dim = |key: &str| c[key].as_u64().expect("a size") as usize;
            Case {
                name: c["name"].as_str().expect("name").to_string(),
                m: dim("m"),
                n: dim("n"),
                k: dim("k"),
                x: hex(c["x"].as_str().expect("x"), 4)
                    .into_iter()
                    .map(|v| v as u16)
                    .collect(),
                input_scale: scalar(c, "input_scale"),
                w: bytes(c, "w"),
                w_scales: bytes(c, "w_scales"),
                weight_scale_2: scalar(c, "weight_scale_2"),
                a_packed: bytes(c, "a_packed"),
                a_scales: bytes(c, "a_scales"),
                y: hex(c["y"].as_str().expect("y"), 4)
                    .into_iter()
                    .map(|v| v as u16)
                    .collect(),
            }
        })
        .collect()
}

/// `quantize_rows` gives the codes and scales the script gave, byte for byte.
#[test]
fn quantize_act_reference_matches_script() {
    for c in cases() {
        let (packed, scales) = quantize_rows(&c.x, c.m, c.k, c.input_scale).unwrap();
        assert_eq!(packed, c.a_packed, "{}: codes", c.name);
        assert_eq!(scales, c.a_scales, "{}: scales", c.name);
    }
}

/// `gemm` gives the outputs the script's `mma64` order gave (accumulation `rz`), bit for bit,
/// and each is within the float64 bound of its exact value.
#[test]
fn w4a4_vectors() {
    for c in cases() {
        let alpha = c.input_scale * c.weight_scale_2;
        let a = (&c.a_packed[..], &c.a_scales[..]);
        let b = (&c.w[..], &c.w_scales[..]);
        let y = gemm(a, b, alpha, c.m, c.n, c.k).unwrap();
        assert_eq!(y, c.y, "{}", c.name);
        let want = exact(a, b, alpha, c.m, c.n, c.k).unwrap();
        for (got, (value, sum_abs)) in y.iter().zip(want) {
            let got = f64::from(torclm_reference::fp8_rows::bf16_to_f32(*got));
            let bound = torclm_reference::w4a4::bound(sum_abs, c.k);
            assert!((got - value).abs() <= bound, "{}: {got} vs {value}", c.name);
        }
    }
}
