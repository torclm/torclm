//! compressed-tensors' NVFP4 checkpoints (Red Hat's, 0.6.0 N8): the configuration, the tensors
//! read under ModelOpt's names, the inverted global scales, the weight-only files; no GPU.
//!
//! `fixtures/config-nvfp4-redhat.json` is the `config.json` of `RedHatAI/Qwen3-8B-NVFP4` at
//! revision `312e3de703471d60194c6a5cd513e06f4316ee28`, `fixtures/nvfp4-redhat-tensors.json` the
//! name, dtype and shape of each of its 1,155 tensors (safetensors headers at the same revision,
//! read by HTTP range requests, no weights), and `fixtures/config-nvfp4a16-redhat-32b.json` the
//! `config.json` of `RedHatAI/Qwen3-32B-NVFP4A16` at `024ca4920b7e1908fe46c7e40bda8f6cac94015d`,
//! all copied unchanged (Apache License 2.0).

use std::collections::BTreeMap;
use std::path::{Path, PathBuf};

use serde_json::{Value, json};
use torclm_model::quant::compressed_tensors::modelopt_view;
use torclm_model::{
    Checkpoint, Dtype, Family, GemmInput, GemmInputChoice, KvCacheChoice, ModelError,
    PrecisionConfig, PrecisionRequest, TensorInfo, WeightFormat,
};
use torclm_qwen3::{Qwen3, Qwen3Config};

const REDHAT: &str = include_str!("fixtures/config-nvfp4-redhat.json");
const REDHAT_TENSORS: &str = include_str!("fixtures/nvfp4-redhat-tensors.json");
const REDHAT_A16: &str = include_str!("fixtures/config-nvfp4a16-redhat-32b.json");

/// Layer 0 of Red Hat's 8B, as stored: `weight_global_scale` per projection (3.9e3 to 1.1e4;
/// NVIDIA's `weight_scale_2` for the same layer are 1.3e-4 to 4.8e-3).
const LAYER0_GLOBALS: [(&str, f32); 4] = [
    ("self_attn.q_proj", 10560.0),
    ("self_attn.o_proj", 4544.0),
    ("mlp.gate_proj", 4608.0),
    ("mlp.down_proj", 3872.0),
];

fn family(config: &str) -> Qwen3 {
    Qwen3::new(Qwen3Config::parse(config).unwrap())
}

/// `REDHAT` with the JSON pointer `pointer` (inside `quantization_config`) set to `value`.
fn quant_with(pointer: &str, value: Value) -> String {
    let mut config: Value = serde_json::from_str(REDHAT).unwrap();
    *config
        .pointer_mut(&format!("/quantization_config{pointer}"))
        .unwrap() = value;
    config.to_string()
}

fn refused(config: &str) -> (String, String) {
    match Qwen3Config::parse(config) {
        Err(ModelError::Config { field, detail }) => (field, detail),
        other => panic!("expected a refusal naming a field, got {other:?}"),
    }
}

/// The 8B checkpoint from its header listing (nothing on disk), under ModelOpt's names.
fn listed() -> Checkpoint {
    let entries: Vec<Value> = serde_json::from_str(REDHAT_TENSORS).unwrap();
    let mut tensors = BTreeMap::new();
    let mut offset = 0;
    for entry in entries {
        let dtype = match entry["dtype"].as_str().unwrap() {
            "BF16" => Dtype::BF16,
            "F32" => Dtype::F32,
            "F8_E4M3" => Dtype::F8E4M3,
            "U8" => Dtype::U8,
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
        tensors.insert(name, info);
    }
    Checkpoint {
        dir: PathBuf::from("."),
        tensors: modelopt_view(tensors).unwrap(),
        fused: Vec::new(),
        host: Default::default(),
    }
}

#[test]
fn ct_nvfp4_config_parses_redhat_8b() {
    let config = Qwen3Config::parse(REDHAT).unwrap();
    assert_eq!(config.weight_format, WeightFormat::Nvfp4);
    assert!(config.input_scales && !config.kv_cache_scales);
    let bf16 = Qwen3Config::parse(include_str!("fixtures/config.json")).unwrap();
    assert_eq!(config.shape(), bf16.shape());
    let family = Qwen3::new(config);
    assert_eq!(
        family.weight_format().line(),
        "weights nvfp4 e2m1, 16-value e4m3 scales, per-tensor fp32 scale"
    );
    assert!(family.fp4_input_scales());
    // The dequantized copy reads the projections as BF16, without any scalar.
    let copy = family.dequantized().unwrap();
    assert_eq!(copy.weight_format(), WeightFormat::Bf16);
    assert!(copy.host_tensors().is_empty() && !copy.fp4_input_scales());
}

#[test]
fn redhat_8b_passes_the_weight_check_under_modelopt_names() {
    let ckpt = listed();
    assert_eq!(ckpt.tensors.len(), 1155);
    let family = family(REDHAT);
    family.check_weights(&ckpt).unwrap();
    // The host tensors are the global and input scales (no KV cache scales), every one inverted.
    let mut host = family.host_tensors();
    host.sort();
    let mut scalars: Vec<&TensorInfo> = ckpt
        .tensors
        .values()
        .filter(|t| t.dtype == Dtype::F32)
        .collect();
    scalars.sort_by(|a, b| a.name.cmp(&b.name));
    assert_eq!(
        host,
        scalars.iter().map(|t| t.name.clone()).collect::<Vec<_>>()
    );
    assert_eq!(host.len(), 36 * 7 * 2);
    assert!(scalars.iter().all(|t| t.inverted && t.shape.is_empty()));
    assert!(
        ckpt.tensors
            .values()
            .filter(|t| !t.inverted)
            .all(|t| !t.name.contains("global"))
    );
    // Nothing to note: Red Hat's files ship no KV cache scales.
    assert!(family.weight_notes(&ckpt).is_empty());
}

#[test]
fn ct_other_schemes_refused_with_the_scheme_named() {
    for format in ["float-quantized", "pack-quantized", "naive-quantized"] {
        let (field, detail) = refused(&quant_with("/format", json!(format)));
        assert_eq!(field, "quantization_config.format");
        assert!(detail.contains(format), "{detail}");
    }
    let w = "/config_groups/group_0/weights";
    let i = "/config_groups/group_0/input_activations";
    for (pointer, value, field) in [
        (
            "/config_groups/group_0/format",
            json!("float-quantized"),
            "config_groups.group_0.format",
        ),
        (
            &format!("{w}/strategy")[..],
            json!("group"),
            "config_groups.group_0.weights.strategy",
        ),
        (
            &format!("{w}/group_size"),
            json!(32),
            "config_groups.group_0.weights.group_size",
        ),
        (
            &format!("{w}/num_bits"),
            json!(8),
            "config_groups.group_0.weights.num_bits",
        ),
        (
            &format!("{w}/symmetric"),
            json!(false),
            "config_groups.group_0.weights.symmetric",
        ),
        (
            &format!("{w}/dynamic"),
            json!(true),
            "config_groups.group_0.weights.dynamic",
        ),
        (
            &format!("{w}/actorder"),
            json!("group"),
            "config_groups.group_0.weights.actorder",
        ),
        (
            &format!("{i}/dynamic"),
            json!(false),
            "config_groups.group_0.input_activations.dynamic",
        ),
        (
            "/config_groups/group_0/output_activations",
            json!({"num_bits": 4}),
            "config_groups.group_0.output_activations",
        ),
        (
            "/kv_cache_scheme",
            json!({"num_bits": 8}),
            "kv_cache_scheme",
        ),
        (
            "/sparsity_config",
            json!({"format": "dense"}),
            "sparsity_config",
        ),
        (
            "/quantization_status",
            json!("frozen"),
            "quantization_status",
        ),
        ("/ignore", json!([]), "ignore"),
    ] {
        let (got, _) = refused(&quant_with(pointer, value));
        assert_eq!(got, format!("quantization_config.{field}"), "{pointer}");
    }
}

fn req(gemm_a: GemmInputChoice) -> PrecisionRequest {
    PrecisionRequest {
        exact: false,
        kv: KvCacheChoice::Auto,
        gemm_a,
    }
}

/// `--gemm-a fp4` refused on `family` with `reason` in the message; `auto` and `bf16` W4A16.
fn fp4_refused(family: &Qwen3, reason: &str) {
    let resolve = |gemm_a| {
        PrecisionConfig::resolve_for(
            req(gemm_a),
            WeightFormat::Nvfp4,
            family.fp4_refusal().as_deref(),
        )
    };
    let text = resolve(GemmInputChoice::Fp4).unwrap_err().to_string();
    assert!(
        text.contains("--gemm-a fp4") && text.contains(reason),
        "{text}"
    );
    for choice in [GemmInputChoice::Auto, GemmInputChoice::Bf16] {
        assert_eq!(resolve(choice).unwrap().gemm_a, GemmInput::Bf16);
    }
}

#[test]
fn ct_a16_refuses_gemm_a_fp4() {
    let config = Qwen3Config::parse(REDHAT_A16).unwrap();
    assert_eq!(config.weight_format, WeightFormat::Nvfp4);
    assert!(!config.input_scales);
    let family = Qwen3::new(config);
    assert!(!family.fp4_input_scales());
    fp4_refused(&family, "not checked yet; use --gemm-a bf16");
}

#[test]
fn ct_with_input_scales_refuses_gemm_a_fp4_too() {
    // 0.6.0: W4A4 on compressed-tensors files is not checked, so refused even when the file
    // ships input scales (Red Hat's 8B and 14B); W4A16 stays served.
    let family = family(REDHAT);
    assert!(family.fp4_input_scales());
    fp4_refused(
        &family,
        "W4A4 on compressed-tensors checkpoints is not checked yet; use --gemm-a bf16",
    );
    // NVIDIA's ModelOpt files keep `--gemm-a fp4`.
    let nvidia =
        Qwen3::new(Qwen3Config::parse(include_str!("fixtures/config-nvfp4-nvidia.json")).unwrap());
    assert_eq!(nvidia.fp4_refusal(), None);
    assert_eq!(
        PrecisionConfig::resolve_for(req(GemmInputChoice::Fp4), WeightFormat::Nvfp4, None)
            .unwrap()
            .gemm_a,
        GemmInput::Fp4
    );
}

#[test]
fn a_weight_only_modelopt_style_family_names_the_missing_scales() {
    let mut config = Qwen3Config::parse(REDHAT_A16).unwrap();
    config.compressed_tensors = false;
    let text = Qwen3::new(config).fp4_refusal().unwrap();
    assert!(text.contains("weight-only"), "{text}");
}

/// A tiny compressed-tensors NVFP4 checkpoint on disk (its `config.json` and one
/// `model.safetensors`): one layer of hidden 256, intermediate 384, vocabulary 256, every
/// projection's `weight_global_scale` from [`LAYER0_GLOBALS`] (q, k, v share q's; up gate's),
/// `input_global_scale` 4,480 when `inputs`.
fn write_tiny(dir: &Path, base: &str, inputs: bool) -> Qwen3 {
    let mut config: Value = serde_json::from_str(base).unwrap();
    for (key, value) in [
        ("hidden_size", 256),
        ("intermediate_size", 384),
        ("num_attention_heads", 2),
        ("num_key_value_heads", 1),
        ("num_hidden_layers", 1),
        ("vocab_size", 256),
        ("max_position_embeddings", 64),
        ("max_window_layers", 1),
    ] {
        config[key] = json!(value);
    }
    config["layer_types"] = json!(["full_attention"]);
    std::fs::write(dir.join("config.json"), config.to_string()).unwrap();
    let family = Qwen3::new(Qwen3Config::parse(&config.to_string()).unwrap());
    let global = |name: &str| {
        let part = name
            .replace("k_proj", "q_proj")
            .replace("v_proj", "q_proj")
            .replace("up_proj", "gate_proj");
        LAYER0_GLOBALS
            .iter()
            .find(|(p, _)| part.contains(p))
            .map_or(2048.0, |(_, x)| *x)
    };
    let mut tensors: Vec<(String, safetensors::Dtype, Vec<usize>, Vec<u8>)> = Vec::new();
    for (name, shape) in torclm_qwen3::expected_tensors(family.config()) {
        let shape: Vec<usize> = shape.iter().map(|&s| s as usize).collect();
        if shape.len() == 2 && name.contains("_proj") {
            let (n, k) = (shape[0], shape[1]);
            let base = name.trim_end_matches("weight");
            let mut scalars = vec![("weight_global_scale", global(&name))];
            if inputs {
                scalars.push(("input_global_scale", 4480.0));
            }
            tensors.push((
                format!("{base}weight_packed"),
                safetensors::Dtype::U8,
                vec![n, k / 2],
                vec![0x21; n * k / 2],
            ));
            tensors.push((
                format!("{base}weight_scale"),
                safetensors::Dtype::F8_E4M3,
                vec![n, k / 16],
                vec![0x38; n * k / 16],
            ));
            for (scalar, value) in scalars {
                tensors.push((
                    format!("{base}{scalar}"),
                    safetensors::Dtype::F32,
                    vec![1],
                    value.to_le_bytes().to_vec(),
                ));
            }
        } else {
            let count: usize = shape.iter().product();
            tensors.push((name, safetensors::Dtype::BF16, shape, vec![0; 2 * count]));
        }
    }
    let views = tensors.iter().map(|(name, dtype, shape, bytes)| {
        (
            name.clone(),
            safetensors::tensor::TensorView::new(*dtype, shape.clone(), bytes).unwrap(),
        )
    });
    safetensors::serialize_to_file(views, None, &dir.join("model.safetensors")).unwrap();
    family
}

fn scalar(ckpt: &Checkpoint, name: &str) -> f32 {
    torclm_model::nvfp4::f32_scalar(name, &ckpt.read_tensor_bytes(name).unwrap()).unwrap()
}

#[test]
fn redhat_inverse_scale_is_inverted_once() {
    let dir = tempfile::tempdir().unwrap();
    let family = write_tiny(dir.path(), REDHAT, true);
    let ckpt = Checkpoint::open(dir.path()).unwrap();
    let loaded = family.loadable(&ckpt).unwrap();
    let layer = "model.layers.0.";
    for (part, stored) in LAYER0_GLOBALS {
        let name = format!("{layer}{part}.weight_scale_2");
        let want = 1.0f32 / stored;
        // Read from the file once, inverted once, whichever map it is read through and however
        // often: the value ModelOpt's convention expects, in NVIDIA's range.
        for got in [
            scalar(&ckpt, &name),
            scalar(&loaded, &name),
            scalar(&ckpt, &name),
        ] {
            assert_eq!(got.to_bits(), want.to_bits(), "{name}");
        }
        assert!((1e-5..1e-2).contains(&want), "{want:e}");
        // The planted fault: read as ModelOpt's without the inversion, the global scale is
        // 1e7 to 1e8 times too large, and every weight with it.
        let raw = &ckpt.tensors[&name];
        let mut plain = raw.clone();
        plain.inverted = false;
        let bytes = plain.read_bytes().unwrap();
        assert_eq!(f32::from_le_bytes(bytes[..4].try_into().unwrap()), stored);
        assert!(stored / want > 1e7);
    }
    let input = format!("{layer}mlp.down_proj.input_scale");
    assert_eq!(scalar(&ckpt, &input).to_bits(), (1.0f32 / 4480.0).to_bits());
    // The dequantization rule on the inverted value: code 0x1 (0.5) x scale 1 (0x38) x 1/x.
    let w = torclm_model::nvfp4::dequantize_reference(
        &[0x21; 8],
        &[0x38],
        scalar(&ckpt, &format!("{layer}mlp.down_proj.weight_scale_2")),
        1,
        16,
    )
    .unwrap();
    assert_eq!(
        w[0].to_bits(),
        torclm_kernels::Bf16::from_f32(0.5 * (1.0 / 3872.0f32)).to_bits()
    );
    // The scalars stay on the host: the loader would refuse to place an inverted one.
    assert!(
        loaded
            .host
            .contains(&format!("{layer}mlp.down_proj.weight_scale_2"))
    );
}

#[test]
fn redhat_fused_partners_need_one_global_scale() {
    // Fused partners are checked on the inverted values, as for ModelOpt: the tiny file's q, k
    // and v share one global scale and load; one that differs is refused naming the region.
    let dir = tempfile::tempdir().unwrap();
    let family = write_tiny(dir.path(), REDHAT, true);
    let path = dir.path().join("model.safetensors");
    let bytes = std::fs::read(&path).unwrap();
    let file = safetensors::SafeTensors::deserialize(&bytes).unwrap();
    let odd = 9000.0f32.to_le_bytes();
    let changed = "model.layers.0.self_attn.v_proj.weight_global_scale";
    let tensors: Vec<_> = file
        .tensors()
        .into_iter()
        .map(|(name, view)| {
            if name == changed {
                let v = safetensors::tensor::TensorView::new(view.dtype(), vec![1], &odd).unwrap();
                (name, v)
            } else {
                (name, view)
            }
        })
        .collect();
    safetensors::serialize_to_file(tensors, None, &path).unwrap();
    let text = family
        .loadable(&Checkpoint::open(dir.path()).unwrap())
        .unwrap_err()
        .to_string();
    assert!(
        text.contains("qkv_proj") && text.contains("v_proj"),
        "{text}"
    );
}

#[test]
fn redhat_a16_loads_without_input_scales() {
    let dir = tempfile::tempdir().unwrap();
    let family = write_tiny(dir.path(), REDHAT_A16, false);
    let ckpt = Checkpoint::open(dir.path()).unwrap();
    let loaded = family.loadable(&ckpt).unwrap();
    assert!(loaded.host.iter().all(|n| n.ends_with("weight_scale_2")));
    assert_eq!(loaded.host.len(), 7);
    // A weight-only configuration over a file that ships input scales anyway: the extra tensors
    // are refused, naming one, rather than silently ignored.
    let dir = tempfile::tempdir().unwrap();
    write_tiny(dir.path(), REDHAT, true);
    let text = family
        .check_weights(&Checkpoint::open(dir.path()).unwrap())
        .unwrap_err()
        .to_string();
    assert!(text.contains("input_scale"), "{text}");
}

#[test]
fn a_modelopt_folder_is_not_renamed() {
    // Without a compressed-tensors `config.json`, names are read as stored: a ModelOpt-named
    // tensor stays, and a stray `weight_global_scale` is not inverted.
    let dir = tempfile::tempdir().unwrap();
    write_tiny(dir.path(), REDHAT, false);
    std::fs::remove_file(dir.path().join("config.json")).unwrap();
    let ckpt = Checkpoint::open(dir.path()).unwrap();
    assert!(ckpt.tensors.keys().any(|n| n.ends_with(".weight_packed")));
    assert!(ckpt.tensors.values().all(|t| !t.inverted));
}
