//! The weight map: a checkpoint is checked tensor by tensor against the configuration, on
//! headers only, before any GPU allocation. And the float64 layer the GPU is checked against.
//!
//! `fixtures/config.json` is the `config.json` of `Qwen/Qwen3-8B` at revision
//! `b968826d9c46dd6066d109eabc6255188de91218`, copied unchanged (Apache License 2.0).

use std::path::PathBuf;

use torclm_model::{Checkpoint, Dtype, ModelError, TensorInfo};
use torclm_qwen3::reference::{LayerWeightsF64, layer_f64};
use torclm_qwen3::{LayerTensors, Qwen3Config, check_weights, expected_tensors};
use torclm_reference::ops::rope_table;

const FIXTURE: &str = include_str!("fixtures/config.json");

fn config() -> Qwen3Config {
    Qwen3Config::parse(FIXTURE).unwrap()
}

/// A checkpoint (headers only, nothing on disk) holding exactly `tensors`, in BF16.
fn checkpoint(tensors: Vec<(String, Vec<u64>)>) -> Checkpoint {
    let mut offset = 0;
    let tensors = tensors
        .into_iter()
        .map(|(name, shape)| {
            let bytes = shape.iter().product::<u64>() * 2;
            let info = TensorInfo {
                name: name.clone(),
                dtype: Dtype::BF16,
                shape,
                file: PathBuf::from("model.safetensors"),
                offset,
                bytes,
            };
            offset += bytes;
            (name, info)
        })
        .collect();
    Checkpoint {
        dir: PathBuf::from("."),
        tensors,
    }
}

fn full() -> Checkpoint {
    checkpoint(expected_tensors(&config()))
}

#[test]
fn weights_match_the_config() {
    let expected = expected_tensors(&config());
    assert_eq!(expected.len(), 399);
    let lookup = |name: &str| expected.iter().find(|(n, _)| n == name).unwrap().1.clone();
    assert_eq!(lookup("model.embed_tokens.weight"), [151_936, 4096]);
    assert_eq!(lookup("lm_head.weight"), [151_936, 4096]);
    assert_eq!(lookup("model.norm.weight"), [4096]);
    assert_eq!(
        lookup("model.layers.0.self_attn.q_proj.weight"),
        [4096, 4096]
    );
    assert_eq!(
        lookup("model.layers.35.self_attn.k_proj.weight"),
        [1024, 4096]
    );
    assert_eq!(lookup("model.layers.7.self_attn.q_norm.weight"), [128]);
    assert_eq!(lookup("model.layers.7.mlp.down_proj.weight"), [4096, 12288]);
    let parameters: u64 = expected
        .iter()
        .map(|(_, s)| s.iter().product::<u64>())
        .sum();
    assert_eq!(parameters, 8_190_735_360);
    check_weights(&config(), &full()).unwrap();
}

#[test]
fn weights_missing_refused() {
    let mut ckpt = full();
    ckpt.tensors
        .remove("model.layers.17.self_attn.k_norm.weight");
    match check_weights(&config(), &ckpt) {
        Err(ModelError::MissingTensor { name }) => {
            assert_eq!(name, "model.layers.17.self_attn.k_norm.weight")
        }
        other => panic!("{other:?}"),
    }
}

#[test]
fn weights_shape_refused() {
    let mut ckpt = full();
    ckpt.tensors.get_mut("lm_head.weight").unwrap().shape = vec![151_936, 4095];
    match check_weights(&config(), &ckpt) {
        Err(ModelError::TensorShape {
            name,
            expected,
            found,
        }) => {
            assert_eq!(name, "lm_head.weight");
            assert_eq!(expected, [151_936, 4096]);
            assert_eq!(found, [151_936, 4095]);
        }
        other => panic!("{other:?}"),
    }
}

#[test]
fn weights_extra_refused() {
    let mut expected = expected_tensors(&config());
    expected.push((
        "model.layers.36.mlp.up_proj.weight".to_string(),
        vec![12288, 4096],
    ));
    match check_weights(&config(), &checkpoint(expected)) {
        Err(ModelError::UnexpectedTensor { name }) => {
            assert_eq!(name, "model.layers.36.mlp.up_proj.weight")
        }
        other => panic!("{other:?}"),
    }
}

#[test]
fn weights_dtype_refused() {
    let mut ckpt = full();
    ckpt.tensors
        .get_mut("model.layers.3.mlp.gate_proj.weight")
        .unwrap()
        .dtype = Dtype::F16;
    match check_weights(&config(), &ckpt) {
        Err(ModelError::TensorDtype {
            name,
            expected,
            found,
        }) => {
            assert_eq!(name, "model.layers.3.mlp.gate_proj.weight");
            assert_eq!((expected, found), (Dtype::BF16, Dtype::F16));
        }
        other => panic!("{other:?}"),
    }
}

/// A small configuration for the float64 layer (the fixture's numbers would take seconds).
fn small() -> Qwen3Config {
    let mut config: serde_json::Value = serde_json::from_str(FIXTURE).unwrap();
    for (field, value) in [
        ("hidden_size", 256),
        ("num_attention_heads", 4),
        ("num_key_value_heads", 2),
        ("intermediate_size", 512),
        ("num_hidden_layers", 1),
        ("vocab_size", 64),
    ] {
        config[field] = value.into();
    }
    Qwen3Config::parse(&config.to_string()).unwrap()
}

/// A BF16-exact pseudo-random value in about `[-scale, scale]`.
fn value(i: usize, scale: f64) -> f64 {
    let x = ((i as u64).wrapping_mul(0x9E37_79B9_7F4A_7C15) >> 40) as f64 / (1u64 << 24) as f64;
    torclm_reference::bf16::round((2.0 * x - 1.0) * scale)
}

#[test]
fn zero_weights_layer_is_identity() {
    let config = small();
    let (hidden, head_dim) = (config.hidden_size, config.head_dim);
    let shapes = LayerTensors::shapes(&config);
    // Every projection zero, the norms not: the residual adds then return the input.
    let weights: LayerWeightsF64 = shapes.map(|shape| {
        let len = shape.iter().product::<u64>() as usize;
        if shape.len() == 1 {
            (0..len).map(|i| value(i, 1.0)).collect()
        } else {
            vec![0.0; len]
        }
    });
    let rows = 5;
    let x: Vec<f64> = (0..rows * hidden).map(|i| value(i + 7, 3.0)).collect();
    let positions: Vec<u32> = (0..rows as u32).collect();
    let table = rope_table(head_dim, config.rope_theta, &(0..rows).collect::<Vec<_>>());
    assert_eq!(layer_f64(&config, &weights, &x, &positions, &table), x);
}

#[test]
fn moving_every_position_by_one_changes_the_layer() {
    // The planted fault of the GPU checks: the rows' positions all moved by one. RoPE alone
    // would not see it (attention depends on relative positions), but the cache then has an
    // empty slot at position 0 that every row attends to, as the engine's would.
    let config = small();
    let (hidden, head_dim) = (config.hidden_size, config.head_dim);
    let mut i = 0;
    let weights: LayerWeightsF64 = LayerTensors::shapes(&config).map(|shape| {
        let len = shape.iter().product::<u64>() as usize;
        let scale = if shape.len() == 1 {
            1.0
        } else {
            (3.0 / shape[1] as f64).sqrt()
        };
        (0..len)
            .map(|_| {
                i += 1;
                value(i, scale) + if shape.len() == 1 { 1.0 } else { 0.0 }
            })
            .collect()
    });
    let rows = 6;
    let x: Vec<f64> = (0..rows * hidden).map(|i| value(i + 11, 1.0)).collect();
    let table = rope_table(head_dim, config.rope_theta, &(0..=rows).collect::<Vec<_>>());
    let at = |first: u32| {
        let positions: Vec<u32> = (first..first + rows as u32).collect();
        layer_f64(&config, &weights, &x, &positions, &table)
    };
    let (right, moved) = (at(0), at(1));
    let rms = (right.iter().map(|v| v * v).sum::<f64>() / right.len() as f64).sqrt();
    let largest = right
        .iter()
        .zip(&moved)
        .map(|(a, b)| (a - b).abs())
        .fold(0.0, f64::max);
    assert!(largest > rms / 32.0, "largest change {largest}, rms {rms}");
}
