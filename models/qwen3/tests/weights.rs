//! The weight map: a checkpoint is checked tensor by tensor against the configuration, on
//! headers only, before any GPU allocation. And the float64 layer the GPU is checked against.
//!
//! `fixtures/config.json` is the `config.json` of `Qwen/Qwen3-8B` at revision
//! `b968826d9c46dd6066d109eabc6255188de91218`, copied unchanged (Apache License 2.0).

use std::path::PathBuf;

use torclm_model::{Checkpoint, Dtype, Family, ModelError, TensorInfo};
use torclm_qwen3::reference::{LayerWeightsF64, layer_f64};
use torclm_qwen3::{EMBED, LayerTensors, Qwen3, Qwen3Config, check_weights, expected_tensors};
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
                inverted: false,
            };
            offset += bytes;
            (name, info)
        })
        .collect();
    Checkpoint {
        dir: PathBuf::from("."),
        tensors,
        fused: Vec::new(),
        host: Default::default(),
    }
}

fn full() -> Checkpoint {
    checkpoint(expected_tensors(&config()))
}

/// The configuration with `tie_word_embeddings` set to `tied`.
fn config_tied(tied: bool) -> Qwen3Config {
    let mut config: serde_json::Value = serde_json::from_str(FIXTURE).unwrap();
    config["tie_word_embeddings"] = tied.into();
    Qwen3Config::parse(&config.to_string()).unwrap()
}

const HEAD_SHAPE: [u64; 2] = [151_936, 4096];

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

#[test]
fn weights_tied_have_no_head_tensor() {
    let tied = config_tied(true);
    let expected = expected_tensors(&tied);
    assert_eq!(expected.len(), 398);
    assert!(expected.iter().all(|(name, _)| name != "lm_head.weight"));
    let ckpt = checkpoint(expected);
    check_weights(&tied, &ckpt).unwrap();
    // Loaded once: the whole checkpoint, and nothing is skipped from it.
    let family = Qwen3::new(tied);
    assert!(family.tied_embeddings());
    assert_eq!(family.loadable(&ckpt).unwrap().tensors.len(), 398);
    // The memory plan counts the table once: a tied checkpoint is one table smaller.
    let table = HEAD_SHAPE.iter().product::<u64>() * 2;
    assert_eq!(full().device_bytes() - ckpt.device_bytes(), table);
}

#[test]
fn weights_tied_ignore_a_stray_head() {
    let tied = config_tied(true);
    let mut tensors = expected_tensors(&tied);
    // A stray head of the right shape is not loaded.
    tensors.push(("lm_head.weight".to_string(), HEAD_SHAPE.to_vec()));
    let ckpt = checkpoint(tensors);
    check_weights(&tied, &ckpt).unwrap();
    let family = Qwen3::new(tied);
    let loaded = family.loadable(&ckpt).unwrap();
    assert!(!loaded.tensors.contains_key("lm_head.weight"));
    assert!(loaded.tensors.contains_key("model.embed_tokens.weight"));
    assert_eq!(loaded.tensors.len(), 398);
    assert_eq!(
        loaded.device_bytes(),
        checkpoint(expected_tensors(&config_tied(true))).device_bytes()
    );
    // A stray head of the wrong shape or dtype is refused, naming it.
    let mut bad = expected_tensors(&config_tied(true));
    bad.push(("lm_head.weight".to_string(), vec![3, 5]));
    assert!(matches!(
        check_weights(&config_tied(true), &checkpoint(bad)),
        Err(ModelError::TensorShape { name, .. }) if name == "lm_head.weight"
    ));
    let mut ckpt = checkpoint({
        let mut t = expected_tensors(&config_tied(true));
        t.push(("lm_head.weight".to_string(), HEAD_SHAPE.to_vec()));
        t
    });
    ckpt.tensors.get_mut("lm_head.weight").unwrap().dtype = Dtype::F16;
    assert!(matches!(
        check_weights(&config_tied(true), &ckpt),
        Err(ModelError::TensorDtype { name, .. }) if name == "lm_head.weight"
    ));
    // Another unknown tensor is still refused.
    let mut tensors = expected_tensors(&config_tied(true));
    tensors.push(("lm_head.bias".to_string(), vec![5]));
    assert!(matches!(
        check_weights(&config_tied(true), &checkpoint(tensors)),
        Err(ModelError::UnexpectedTensor { name }) if name == "lm_head.bias"
    ));
}

#[test]
fn weights_untied_keep_their_head() {
    for config in [config(), config_tied(false)] {
        let ckpt = full();
        let family = Qwen3::new(config);
        assert!(!family.tied_embeddings());
        assert!(family.skipped_tensors().is_empty());
        let loaded = family.loadable(&ckpt).unwrap();
        assert_eq!(loaded.tensors.len(), 399);
        assert_eq!(loaded.device_bytes(), ckpt.device_bytes());
    }
}

#[test]
fn weights_untied_without_a_head_refused() {
    let mut ckpt = full();
    ckpt.tensors.remove("lm_head.weight");
    for config in [config(), config_tied(false)] {
        match Qwen3::new(config).loadable(&ckpt) {
            Err(ModelError::MissingTensor { name }) => assert_eq!(name, "lm_head.weight"),
            other => panic!("{other:?}"),
        }
    }
}

/// The checkpoint as loaded carries, per layer, q/k/v and gate/up as fused weights (in that
/// order, the checkpoint's names unchanged), and less arena than the unfused plan: the fused
/// regions pad once each.
#[test]
fn every_layer_fuses_qkv_and_gate_up() {
    let family = Qwen3::new(config());
    let loaded = family.loadable(&full()).unwrap();
    assert_eq!(loaded.tensors.len(), 399);
    assert_eq!(loaded.fused.len(), 2 * 36);
    let names = LayerTensors::names(35);
    let qkv = &loaded.fused[70];
    assert_eq!(qkv.name, "model.layers.35.self_attn.qkv_proj");
    assert_eq!(qkv.members, [names.q_proj, names.k_proj, names.v_proj]);
    let gate_up = &loaded.fused[71];
    assert_eq!(gate_up.name, "model.layers.35.mlp.gate_up_proj");
    assert_eq!(gate_up.members, [names.gate_proj, names.up_proj]);
    // Every member is a matrix with the hidden size as its row width: the stacked rows make one.
    for fused in &loaded.fused {
        for member in &fused.members {
            assert_eq!(loaded.tensors[member].shape[1], 4096, "{member}");
        }
    }
}

/// The `config.json` of `Qwen/Qwen3-8B-FP8` at `220b46e3b2180893580a4454f21f22d3ebb187d3` and of
/// `nvidia/Qwen3-8B-FP8` at `2cebc4c89e25abc17668c81b01dceaf3d8b914d5`, unchanged (Apache License
/// 2.0); and the name, dtype and shape of every tensor of each, from their safetensors headers
/// at the same revisions (read by HTTP range requests, no weights).
const FP8_QWEN: &str = include_str!("fixtures/config-fp8-qwen.json");
const FP8_NVIDIA: &str = include_str!("fixtures/config-fp8-nvidia.json");
const FP8_QWEN_TENSORS: &str = include_str!("fixtures/fp8-qwen-tensors.json");
const FP8_NVIDIA_TENSORS: &str = include_str!("fixtures/fp8-nvidia-tensors.json");

/// A checkpoint (headers only, nothing on disk) from a header listing.
fn listed(listing: &str) -> Checkpoint {
    let entries: Vec<serde_json::Value> = serde_json::from_str(listing).unwrap();
    let mut ckpt = checkpoint(Vec::new());
    let mut offset = 0;
    for entry in entries {
        let dtype = match entry["dtype"].as_str().unwrap() {
            "BF16" => Dtype::BF16,
            "F32" => Dtype::F32,
            "F8_E4M3" => Dtype::F8E4M3,
            other => panic!("{other}"),
        };
        let shape: Vec<u64> = serde_json::from_value(entry["shape"].clone()).unwrap();
        let bytes = shape.iter().product::<u64>() * dtype.size_bytes();
        let name = entry["name"].as_str().unwrap().to_string();
        let info = TensorInfo {
            name: name.clone(),
            dtype,
            shape,
            file: PathBuf::from("model.safetensors"),
            offset,
            bytes,
            inverted: false,
        };
        offset += bytes;
        ckpt.tensors.insert(name, info);
    }
    ckpt
}

fn fp8(config: &str, tied: bool) -> Qwen3 {
    let mut config: serde_json::Value = serde_json::from_str(config).unwrap();
    config["tie_word_embeddings"] = tied.into();
    Qwen3::new(Qwen3Config::parse(&config.to_string()).unwrap())
}

/// Every tensor of `ckpt` whose name has `scale` in it.
fn scales(ckpt: &Checkpoint) -> Vec<String> {
    let mut names: Vec<String> = ckpt
        .tensors
        .keys()
        .filter(|n| n.contains("scale"))
        .cloned()
        .collect();
    names.sort();
    names
}

/// The family's host tensors, sorted.
fn host_sorted(family: &Qwen3) -> Vec<String> {
    let mut names = family.host_tensors();
    names.sort();
    names
}

#[test]
fn fp8_qwen_checkpoint_passes_the_weight_check() {
    let ckpt = listed(FP8_QWEN_TENSORS);
    assert_eq!(ckpt.tensors.len(), 651);
    let family = fp8(FP8_QWEN, false);
    family.check_weights(&ckpt).unwrap();
    // Every scale is a host tensor, and nothing else is.
    assert_eq!(scales(&ckpt).len(), 36 * 7);
    assert_eq!(host_sorted(&family), scales(&ckpt));
    let loaded = family.loadable(&ckpt).unwrap();
    assert_eq!(loaded.host.len(), 252);
    // The arena holds the FP8 projections and the BF16 rest; the scales are uploaded at bind.
    let projections: u64 = 6_945_767_424;
    assert!(loaded.device_bytes() >= projections + 2 * 1_244_659_712);
    assert!(family.weight_notes(&ckpt).is_empty());
    assert_eq!(
        torclm_qwen3::weights::scale_name(
            "model.layers.0.self_attn.q_proj.weight",
            torclm_model::WeightFormat::Fp8Block128
        )
        .as_deref(),
        Some("model.layers.0.self_attn.q_proj.weight_scale_inv")
    );
}

#[test]
fn fp8_nvidia_checkpoint_passes_the_weight_check() {
    let ckpt = listed(FP8_NVIDIA_TENSORS);
    assert_eq!(ckpt.tensors.len(), 975);
    let family = fp8(FP8_NVIDIA, false);
    family.check_weights(&ckpt).unwrap();
    // The weight scales, the input scales and the KV cache scales: none is in the arena, and
    // only the weight scales are ever read (FP8 KV and FP8 activations compute their own).
    assert_eq!(scales(&ckpt).len(), 36 * (7 + 7 + 2));
    assert_eq!(host_sorted(&family), scales(&ckpt));
    assert_eq!(family.loadable(&ckpt).unwrap().host.len(), 576);
    let notes = family.weight_notes(&ckpt);
    assert_eq!(notes.len(), 1, "{notes:?}");
    let note = &notes[0];
    assert!(
        note.contains("k_scale") && note.contains("v_scale"),
        "{note}"
    );
    assert_eq!(
        note,
        "KV cache scales (k_scale, v_scale per layer) and input_scale recognised, not used: FP8 \
         KV and FP8 activations compute their own scales"
    );
}

#[test]
fn fp8_layout_mismatches_are_refused() {
    let q_proj = "model.layers.3.self_attn.q_proj.weight";
    let o_proj = "model.layers.3.self_attn.o_proj.weight";
    let qwen = fp8(FP8_QWEN, false);
    let refused = |ckpt: &Checkpoint| qwen.check_weights(ckpt).unwrap_err();

    // A projection without its scale.
    let mut ckpt = listed(FP8_QWEN_TENSORS);
    ckpt.tensors.remove(&format!("{q_proj}_scale_inv"));
    assert!(matches!(
        refused(&ckpt),
        ModelError::MissingTensor { name } if name == format!("{q_proj}_scale_inv")
    ));
    // A block scale of the wrong shape.
    let mut ckpt = listed(FP8_QWEN_TENSORS);
    ckpt.tensors
        .get_mut(&format!("{q_proj}_scale_inv"))
        .unwrap()
        .shape = vec![32, 31];
    assert!(matches!(
        refused(&ckpt),
        ModelError::TensorShape { name, expected, .. }
            if name == format!("{q_proj}_scale_inv") && expected == [32, 32]
    ));
    // One projection left in BF16 (and without a scale).
    let mut ckpt = listed(FP8_QWEN_TENSORS);
    ckpt.tensors.get_mut(o_proj).unwrap().dtype = Dtype::BF16;
    ckpt.tensors.remove(&format!("{o_proj}_scale_inv"));
    assert!(matches!(
        refused(&ckpt),
        ModelError::TensorDtype { name, expected: Dtype::F8E4M3, found: Dtype::BF16 }
            if name == o_proj
    ));
    // An FP8 head.
    let mut ckpt = listed(FP8_QWEN_TENSORS);
    ckpt.tensors.get_mut("lm_head.weight").unwrap().dtype = Dtype::F8E4M3;
    assert!(matches!(
        refused(&ckpt),
        ModelError::TensorDtype { name, expected: Dtype::BF16, .. } if name == "lm_head.weight"
    ));
    // A per-tensor scale in a block checkpoint.
    let mut ckpt = listed(FP8_QWEN_TENSORS);
    let mut stray = ckpt.tensors[&format!("{q_proj}_scale_inv")].clone();
    (stray.name, stray.dtype, stray.shape) = (format!("{q_proj}_scale"), Dtype::F32, vec![]);
    ckpt.tensors.insert(stray.name.clone(), stray);
    assert!(matches!(
        refused(&ckpt),
        ModelError::UnexpectedTensor { name } if name == format!("{q_proj}_scale")
    ));
    // A stray unknown tensor, in either checkpoint.
    for (family, listing) in [
        (fp8(FP8_QWEN, false), FP8_QWEN_TENSORS),
        (fp8(FP8_NVIDIA, false), FP8_NVIDIA_TENSORS),
    ] {
        let mut ckpt = listed(listing);
        let mut stray = ckpt.tensors["model.norm.weight"].clone();
        stray.name = "model.layers.0.self_attn.q_proj.bias".to_string();
        ckpt.tensors.insert(stray.name.clone(), stray);
        assert!(matches!(
            family.check_weights(&ckpt),
            Err(ModelError::UnexpectedTensor { name }) if name.ends_with("q_proj.bias")
        ));
    }
    // NVIDIA's per-tensor scale stored as [1] instead of a scalar, and a BF16 one.
    let nvidia = fp8(FP8_NVIDIA, false);
    let k_scale = "model.layers.0.self_attn.k_proj.weight_scale";
    let mut ckpt = listed(FP8_NVIDIA_TENSORS);
    ckpt.tensors.get_mut(k_scale).unwrap().shape = vec![1];
    assert!(matches!(
        nvidia.check_weights(&ckpt),
        Err(ModelError::TensorShape { name, .. }) if name == k_scale
    ));
    let mut ckpt = listed(FP8_NVIDIA_TENSORS);
    ckpt.tensors.get_mut(k_scale).unwrap().dtype = Dtype::BF16;
    assert!(matches!(
        nvidia.check_weights(&ckpt),
        Err(ModelError::TensorDtype { name, .. }) if name == k_scale
    ));
}

#[test]
fn tied_fp8_checkpoint_passes_the_weight_check() {
    // Review focus 5: a smaller Qwen3 FP8 checkpoint ties its head to the embedding table,
    // which stays BF16; there is no FP8 head path.
    let tied = fp8(FP8_QWEN, true);
    let mut ckpt = listed(FP8_QWEN_TENSORS);
    ckpt.tensors.remove("lm_head.weight");
    tied.check_weights(&ckpt).unwrap();
    let loaded = tied.loadable(&ckpt).unwrap();
    assert_eq!(loaded.tensors[EMBED].dtype, Dtype::BF16);
    assert_eq!(loaded.host.len(), 252);
    // A stray head that is FP8 is refused, naming it.
    let mut stray = listed(FP8_QWEN_TENSORS);
    stray.tensors.get_mut("lm_head.weight").unwrap().dtype = Dtype::F8E4M3;
    assert!(matches!(
        tied.check_weights(&stray),
        Err(ModelError::TensorDtype { name, .. }) if name == "lm_head.weight"
    ));
    // An FP8 embedding table is refused too.
    ckpt.tensors.get_mut(EMBED).unwrap().dtype = Dtype::F8E4M3;
    assert!(matches!(
        tied.check_weights(&ckpt),
        Err(ModelError::TensorDtype { name, .. }) if name == EMBED
    ));
}
