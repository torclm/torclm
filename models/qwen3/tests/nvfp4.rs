//! NVFP4 checkpoints (0.6.0 N1): the configuration, the weight map, the fused regions and their
//! shared scalars, and the memory plan, on headers and on tiny files; no GPU.
//!
//! `fixtures/config-nvfp4-nvidia.json` is the `config.json` of `nvidia/Qwen3-8B-NVFP4` at
//! revision `ccd10a893cbca613259517c3efe08e151ddf2b8e`, copied unchanged (Apache License 2.0), and
//! `fixtures/nvfp4-nvidia-tensors.json` the name, dtype and shape of each of its 1,227 tensors,
//! from its safetensors headers at the same revision (read by HTTP range requests, no weights).

use std::path::{Path, PathBuf};

use serde_json::{Value, json};
use torclm_model::{Checkpoint, Dtype, Family, FusedWeight, ModelError, TensorInfo, WeightFormat};
use torclm_qwen3::weights::fused_scale_names;
use torclm_qwen3::{Qwen3, Qwen3Config, fused_names};

const NVFP4: &str = include_str!("fixtures/config-nvfp4-nvidia.json");
const NVFP4_TENSORS: &str = include_str!("fixtures/nvfp4-nvidia-tensors.json");

fn family(config: &str) -> Qwen3 {
    Qwen3::new(Qwen3Config::parse(config).unwrap())
}

/// `NVFP4` with the JSON pointer `pointer` (inside `quantization_config`) set to `value`.
fn quant_with(pointer: &str, value: Value) -> String {
    let mut config: Value = serde_json::from_str(NVFP4).unwrap();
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

/// A checkpoint (headers only, nothing on disk) from the header listing.
fn listed() -> Checkpoint {
    let entries: Vec<Value> = serde_json::from_str(NVFP4_TENSORS).unwrap();
    let mut tensors = std::collections::BTreeMap::new();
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
        };
        offset += bytes;
        tensors.insert(name, info);
    }
    Checkpoint {
        dir: PathBuf::from("."),
        tensors,
        fused: Vec::new(),
        host: Default::default(),
    }
}

#[test]
fn nvfp4_config_parses_nvidia_8b() {
    let config = Qwen3Config::parse(NVFP4).unwrap();
    assert_eq!(config.weight_format, WeightFormat::Nvfp4);
    assert!(config.kv_cache_scales);
    let bf16 = Qwen3Config::parse(include_str!("fixtures/config.json")).unwrap();
    assert_eq!(config.shape(), bf16.shape());
    let family = Qwen3::new(config);
    assert_eq!(
        family.weight_format().line(),
        "weights nvfp4 e2m1, 16-value e4m3 scales, per-tensor fp32 scale"
    );
    // No FP8 scale grid is uploaded: the block scales are in the arena.
    assert_eq!(family.bound_bytes(), 0);
    // The dequantized copy reads the projections as BF16, without the KV cache scales.
    let copy = family.dequantized().unwrap();
    assert_eq!(copy.weight_format(), WeightFormat::Bf16);
    assert!(copy.host_tensors().is_empty());
}

#[test]
fn group_size_must_be_16() {
    for part in ["weights", "input_activations"] {
        let (field, detail) = refused(&quant_with(
            &format!("/config_groups/group_0/{part}/group_size"),
            json!(32),
        ));
        assert_eq!(
            field,
            format!("quantization_config.config_groups.group_0.{part}.group_size")
        );
        assert!(detail.contains("32"), "{detail}");
    }
    // Dynamic scales, other widths and a missing activation scheme are refused too.
    for (pointer, value, field) in [
        (
            "/config_groups/group_0/weights/dynamic",
            json!(true),
            "weights.dynamic",
        ),
        (
            "/config_groups/group_0/weights/num_bits",
            json!(8),
            "weights.num_bits",
        ),
        (
            "/config_groups/group_0/input_activations",
            Value::Null,
            "input_activations",
        ),
    ] {
        let (got, _) = refused(&quant_with(pointer, value));
        assert_eq!(
            got,
            format!("quantization_config.config_groups.group_0.{field}")
        );
    }
}

#[test]
fn ignore_must_be_lm_head_only() {
    for ignore in [
        json!([]),
        json!(["lm_head", "model.layers.0.mlp.down_proj"]),
    ] {
        let (field, _) = refused(&quant_with("/ignore", ignore));
        assert_eq!(field, "quantization_config.ignore");
    }
}

#[test]
fn compressed_tensors_nvfp4_refused_with_format_named() {
    // The shape of Red Hat's configuration (compressed-tensors' NVFP4), refused until it is read.
    let mut config: Value = serde_json::from_str(NVFP4).unwrap();
    config["quantization_config"] = json!({
        "quant_method": "compressed-tensors",
        "format": "nvfp4-pack-quantized",
        "config_groups": {},
        "ignore": ["lm_head"]
    });
    let (field, detail) = refused(&config.to_string());
    assert_eq!(field, "quantization_config.format");
    assert!(detail.contains("nvfp4-pack-quantized"), "{detail}");
    config["quantization_config"]["format"] = json!("float-quantized");
    let (field, _) = refused(&config.to_string());
    assert_eq!(field, "quantization_config.quant_method");
}

#[test]
fn nvfp4_checkpoint_passes_the_weight_check() {
    let ckpt = listed();
    assert_eq!(ckpt.tensors.len(), 1227);
    let family = family(NVFP4);
    family.check_weights(&ckpt).unwrap();
    // The scalars are host tensors (global, input, KV cache scales), the block scales are not.
    let mut host = family.host_tensors();
    host.sort();
    let mut scalars: Vec<String> = ckpt
        .tensors
        .values()
        .filter(|t| t.dtype == Dtype::F32)
        .map(|t| t.name.clone())
        .collect();
    scalars.sort();
    assert_eq!(host, scalars);
    assert_eq!(host.len(), 36 * (7 + 7 + 2));
    let notes = family.weight_notes(&ckpt);
    assert_eq!(notes.len(), 1, "{notes:?}");
    assert!(notes[0].contains("--gemm-a fp4"), "{}", notes[0]);
}

#[test]
fn scale_grid_shape_checked() {
    let family = family(NVFP4);
    let q = "model.layers.5.self_attn.q_proj";
    let check = |edit: &dyn Fn(&mut Checkpoint)| {
        let mut ckpt = listed();
        edit(&mut ckpt);
        family.check_weights(&ckpt).unwrap_err()
    };
    // Block scales one group short of the row, or of the wrong dtype.
    let err = check(&|c| {
        c.tensors
            .get_mut(&format!("{q}.weight_scale"))
            .unwrap()
            .shape = vec![4096, 255]
    });
    assert!(
        matches!(err, ModelError::TensorShape { ref name, ref expected, .. }
        if *name == format!("{q}.weight_scale") && *expected == [4096, 256]),
        "{err}"
    );
    let err = check(&|c| {
        c.tensors
            .get_mut(&format!("{q}.weight_scale"))
            .unwrap()
            .dtype = Dtype::U8
    });
    assert!(
        matches!(
            err,
            ModelError::TensorDtype {
                expected: Dtype::F8E4M3,
                ..
            }
        ),
        "{err}"
    );
    // Packed values of the wrong shape (unpacked), and a missing global scale.
    let err =
        check(&|c| c.tensors.get_mut(&format!("{q}.weight")).unwrap().shape = vec![4096, 4096]);
    assert!(
        matches!(err, ModelError::TensorShape { ref expected, .. } if *expected == [4096, 2048])
    );
    let err = check(&|c| {
        c.tensors.remove(&format!("{q}.weight_scale_2"));
    });
    assert!(
        matches!(err, ModelError::MissingTensor { ref name } if name.ends_with("weight_scale_2"))
    );
}

#[test]
fn fused_regions_stack_values_and_scales() {
    let family = family(NVFP4);
    let loaded = family.loadable_headers(&listed());
    let (qkv, gate_up) = fused_names(0);
    let (qkv_s, gate_up_s) = fused_scale_names(0);
    let find =
        |name: &str| -> &FusedWeight { loaded.fused.iter().find(|f| f.name == name).unwrap() };
    let q = "model.layers.0.self_attn.";
    assert_eq!(
        find(&qkv).members,
        ["q_proj", "k_proj", "v_proj"].map(|p| format!("{q}{p}.weight"))
    );
    assert_eq!(
        find(&qkv_s).members,
        ["q_proj", "k_proj", "v_proj"].map(|p| format!("{q}{p}.weight_scale"))
    );
    assert_eq!(find(&gate_up).members.len(), 2);
    assert_eq!(
        find(&gate_up_s).members[1],
        "model.layers.0.mlp.up_proj.weight_scale"
    );
    assert_eq!(loaded.fused.len(), 36 * 4);
}

#[test]
fn memory_plan_counts_packed_bytes() {
    let family = family(NVFP4);
    let loaded = family.loadable_headers(&listed());
    let planned = family.planned_weight_bytes(&loaded);
    // Packed values, block scales and the BF16 tensors (embeddings, head, norms) as stored; the
    // FP32 scalars stay on the host.
    let stored: u64 = 3_472_883_712 + 434_110_464 + 2_489_935_872;
    assert!(planned >= stored, "{planned}");
    // At most one 256-byte padding per region.
    let regions = (loaded.tensors.len() - loaded.host.len()) as u64;
    assert!(planned <= stored + 256 * regions, "{planned}");
    assert_eq!(
        WeightFormat::Nvfp4.stored_bytes(6_945_767_424),
        3_472_883_712 + 434_110_464
    );
}

/// Tensor bytes and metadata of a tiny NVFP4 checkpoint: one layer of hidden 256 (two query
/// heads and one key/value head of 128), intermediate 384, vocabulary 256; every global scale
/// `global(name)` and every input scale `input(name)`.
fn write_tiny(dir: &Path, global: &dyn Fn(&str) -> f32, input: &dyn Fn(&str) -> f32) -> Qwen3 {
    write_tiny_with(dir, global, input, None)
}

/// [`write_tiny`], with the block scale byte `bad.1` planted at index 5 of the `weight_scale` of
/// the projection whose name contains `bad.0`.
fn write_tiny_with(
    dir: &Path,
    global: &dyn Fn(&str) -> f32,
    input: &dyn Fn(&str) -> f32,
    bad: Option<(&str, u8)>,
) -> Qwen3 {
    let mut config: Value = serde_json::from_str(NVFP4).unwrap();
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
    let family = Qwen3::new(Qwen3Config::parse(&config.to_string()).unwrap());
    let mut tensors: Vec<(String, safetensors::Dtype, Vec<usize>, Vec<u8>)> = Vec::new();
    for (name, shape) in torclm_qwen3::expected_tensors(family.config()) {
        let shape: Vec<usize> = shape.iter().map(|&s| s as usize).collect();
        if shape.len() == 2 && name.contains("_proj") {
            let (n, k) = (shape[0], shape[1]);
            let base = name.trim_end_matches("weight");
            tensors.push((
                name.clone(),
                safetensors::Dtype::U8,
                vec![n, k / 2],
                vec![0x21; n * k / 2],
            ));
            tensors.push((
                format!("{base}weight_scale"),
                safetensors::Dtype::F8_E4M3,
                vec![n, k / 16],
                {
                    let mut scales = vec![0x38; n * k / 16];
                    if let Some((_, byte)) = bad.filter(|(w, _)| name.contains(w)) {
                        scales[5] = byte;
                    }
                    scales
                },
            ));
            for (scalar, value) in [
                ("weight_scale_2", global(&name)),
                ("input_scale", input(&name)),
            ] {
                tensors.push((
                    format!("{base}{scalar}"),
                    safetensors::Dtype::F32,
                    vec![],
                    value.to_le_bytes().to_vec(),
                ));
            }
            for kv in ["k_scale", "v_scale"] {
                if base.ends_with(&format!("{}_proj.", &kv[..1])) {
                    tensors.push((
                        format!("{base}{kv}"),
                        safetensors::Dtype::F32,
                        vec![],
                        1f32.to_le_bytes().to_vec(),
                    ));
                }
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

#[test]
fn fused_partners_need_one_global_scale() {
    let dir = tempfile::tempdir().unwrap();
    // The tiny checkpoint as ModelOpt writes it loads.
    let good = write_tiny(dir.path(), &|_| 2e-4, &|_| 1e-3);
    let ckpt = Checkpoint::open(dir.path()).unwrap();
    good.loadable(&ckpt).unwrap();
    // v's global scale differs from q's and k's: refused naming the fused region, before any
    // allocation (the check reads four bytes a scalar from the file).
    let family = write_tiny(
        dir.path(),
        &|n| if n.contains("v_proj") { 3e-4 } else { 2e-4 },
        &|_| 1e-3,
    );
    let ckpt = Checkpoint::open(dir.path()).unwrap();
    let text = family.loadable(&ckpt).unwrap_err().to_string();
    let (qkv, _) = fused_names(0);
    assert!(
        text.contains(&qkv) && text.contains("weight_scale_2") && text.contains("v_proj"),
        "{text}"
    );
    // So does gate's against up's, and a zero global scale on o_proj.
    let family = write_tiny(
        dir.path(),
        &|n| if n.contains("up_proj") { 3e-4 } else { 2e-4 },
        &|_| 1e-3,
    );
    let text = family
        .loadable(&Checkpoint::open(dir.path()).unwrap())
        .unwrap_err()
        .to_string();
    assert!(text.contains("gate_up_proj"), "{text}");
    let family = write_tiny(
        dir.path(),
        &|n| if n.contains("o_proj") { 0.0 } else { 2e-4 },
        &|_| 1e-3,
    );
    let text = family
        .loadable(&Checkpoint::open(dir.path()).unwrap())
        .unwrap_err()
        .to_string();
    assert!(
        text.contains("o_proj") && text.contains("positive"),
        "{text}"
    );
}

#[test]
fn fused_partners_need_one_input_scale() {
    let dir = tempfile::tempdir().unwrap();
    let family = write_tiny(dir.path(), &|_| 2e-4, &|n| {
        if n.contains("k_proj") { 2e-3 } else { 1e-3 }
    });
    let text = family
        .loadable(&Checkpoint::open(dir.path()).unwrap())
        .unwrap_err()
        .to_string();
    assert!(
        text.contains("input_scale") && text.contains("k_proj"),
        "{text}"
    );
}

/// [`Family::loadable`] on headers only: the default checks and fused regions, without reading
/// the scalars (the listing has no files).
trait Headers {
    fn loadable_headers(&self, ckpt: &Checkpoint) -> Checkpoint;
}

impl Headers for Qwen3 {
    fn loadable_headers(&self, ckpt: &Checkpoint) -> Checkpoint {
        self.check_weights(ckpt).unwrap();
        ckpt.with_fused(self.fused_weights())
            .unwrap()
            .with_host(self.host_tensors())
            .unwrap()
    }
}

#[test]
fn nan_or_negative_block_scale_refused() {
    // On the load path: `Family::loadable` scans every block scale before anything is allocated
    // (the CPU reference's own refusal is tested in `torclm_model::nvfp4`).
    let dir = tempfile::tempdir().unwrap();
    for (which, byte) in [("down_proj", 0x7f), ("q_proj", 0xff), ("up_proj", 0xb8)] {
        let family = write_tiny_with(dir.path(), &|_| 2e-4, &|_| 1e-3, Some((which, byte)));
        let text = family
            .loadable(&Checkpoint::open(dir.path()).unwrap())
            .unwrap_err()
            .to_string();
        assert!(
            text.contains(&format!("{which}.weight_scale"))
                && text.contains(&format!("0x{byte:02x}")),
            "{text}"
        );
    }
    // -0 and zero scales load, as ModelOpt reads them.
    let family = write_tiny_with(dir.path(), &|_| 2e-4, &|_| 1e-3, Some(("o_proj", 0x80)));
    family
        .loadable(&Checkpoint::open(dir.path()).unwrap())
        .unwrap();
}

/// The cost of the load-time scan: 434,110,464 block-scale bytes (the 8B checkpoint's) scanned
/// on the CPU, printed (run with `--nocapture`); the file reads come on top.
#[test]
#[ignore = "a measurement: run with --release --ignored --nocapture"]
fn block_scale_scan_cost() {
    let bytes = vec![0x38u8; 434_110_464];
    let start = std::time::Instant::now();
    torclm_model::nvfp4::check_block_scales("all", &bytes).unwrap();
    println!(
        "scan of 434 MB of block scales: {:.3} s",
        start.elapsed().as_secs_f64()
    );
}

/// W4A4 multiplies by each region's `input_scale` (0.6.0 N6): an NVFP4 file without one is
/// refused before anything is allocated, naming the tensor, whatever `--gemm-a` asks (ModelOpt's
/// `quantization_config` declares static input scales, so `fp4` never meets a file without them).
#[test]
fn fp4_needs_the_input_scales() {
    let dir = tempfile::tempdir().unwrap();
    let family = write_tiny(dir.path(), &|_| 2e-4, &|_| 1e-3);
    let path = dir.path().join("model.safetensors");
    let bytes = std::fs::read(&path).unwrap();
    let file = safetensors::SafeTensors::deserialize(&bytes).unwrap();
    let missing = "model.layers.0.mlp.down_proj.input_scale";
    let kept: Vec<_> = file
        .tensors()
        .into_iter()
        .filter(|(name, _)| name != missing)
        .collect();
    assert_eq!(kept.len() + 1, file.len());
    safetensors::serialize_to_file(kept, None, &path).unwrap();
    let ckpt = Checkpoint::open(dir.path()).unwrap();
    let text = family.loadable(&ckpt).unwrap_err().to_string();
    assert!(text.contains(missing), "{text}");
}
