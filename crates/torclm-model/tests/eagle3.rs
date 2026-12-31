//! The EAGLE-3 drafter's file, layout and memory, on the CPU.
//!
//! `fixtures/eagle3/`: the `config.json` and the safetensors header (the JSON between the length
//! field and the data, 1,632 bytes) of `model.safetensors` of
//! `RedHatAI/Qwen3-8B-speculator.eagle3` at revision `1bd6def50bb39f63760358017b4ce070929a5fb7`
//! (Apache License 2.0), read by HTTP range requests; no weight is committed. Each test writes the
//! header into a sparse file of the real length (its data reads as zeros, so `d2t` maps every
//! draft id to itself), and the refusals edit the header or the configuration.

use std::path::Path;

use serde_json::{Map, Value};
use torclm_model::eagle3::{
    DraftWeights, Eagle3Checkpoint, Eagle3Layout, Embedding, PROJECTIONS, Pin, PinnedDrafter,
    aux_layers,
};
use torclm_model::plan::{count_drafter, serve_request};
use torclm_model::{
    Dtype, KvDtype, LayerState, ModelError, ModelShape, StateSpec, StepGeometry, TensorInfo,
};

/// The pin (as the Qwen3 family gives it).
const PINNED: PinnedDrafter = PinnedDrafter {
    id: "RedHatAI/Qwen3-8B-speculator.eagle3",
    revision: "1bd6def50bb39f63760358017b4ce070929a5fb7",
    sha256: "ca1fa9bba3eaa6a42848d6f7aede55ec0cc3a72e23381ee58afb8d594917a69a",
};

const HEADER: &str = include_str!("fixtures/eagle3/model.safetensors.header.json");
const CONFIG: &str = include_str!("fixtures/eagle3/config.json");

/// Qwen3-8B.
const QWEN3_8B: ModelShape = ModelShape {
    hidden: 4096,
    layers: 36,
    heads: 32,
    kv_heads: 8,
    head_dim: 128,
    intermediate: 12288,
    vocab: 151_936,
    max_positions: 40_960,
};

/// The file's tensors: 2,044,115,328 bytes; the embedding table 1,244,659,712; `t2d` 151,936.
const FILE_DATA: u64 = 2_044_115_328;
const EMBED_BYTES: u64 = 151_936 * 4096 * 2;
const T2D_BYTES: u64 = 151_936;

/// Writes `config` and a sparse `model.safetensors` with `header` into `dir`.
fn write_drafter(dir: &Path, header: &str, config: &str) {
    std::fs::write(dir.join("config.json"), config).unwrap();
    let parsed: Map<String, Value> = serde_json::from_str(header).unwrap();
    let end = parsed
        .values()
        .filter_map(|t| t.get("data_offsets")?.get(1)?.as_u64())
        .max()
        .unwrap_or(0);
    let mut bytes = (header.len() as u64).to_le_bytes().to_vec();
    bytes.extend_from_slice(header.as_bytes());
    let path = dir.join("model.safetensors");
    std::fs::write(&path, &bytes).unwrap();
    let file = std::fs::OpenOptions::new().write(true).open(&path).unwrap();
    file.set_len(bytes.len() as u64 + end).unwrap();
}

/// The fixture header with `edit` applied to its tensors (name → entry), offsets laid out again
/// back to back in the original order.
fn edited_header(edit: impl FnOnce(&mut Map<String, Value>)) -> String {
    let original: Map<String, Value> = serde_json::from_str(HEADER).unwrap();
    let mut order: Vec<(String, u64)> = original
        .iter()
        .filter_map(|(n, t)| Some((n.clone(), t.get("data_offsets")?.get(0)?.as_u64()?)))
        .collect();
    order.sort_by_key(|(_, begin)| *begin);
    let mut tensors = original.clone();
    edit(&mut tensors);
    let mut out = Map::new();
    out.insert("__metadata__".into(), original["__metadata__"].clone());
    let mut at = 0u64;
    let names = order
        .iter()
        .map(|(n, _)| n.clone())
        .chain(
            tensors
                .keys()
                .filter(|n| !original.contains_key(*n))
                .cloned(),
        )
        .collect::<Vec<_>>();
    for name in names {
        let Some(mut entry) = tensors.get(&name).cloned() else {
            continue;
        };
        let size = match entry["dtype"].as_str().unwrap() {
            "BF16" => 2,
            "I32" => 4,
            "I64" => 8,
            _ => 1,
        } * entry["shape"]
            .as_array()
            .unwrap()
            .iter()
            .map(|d| d.as_u64().unwrap())
            .product::<u64>();
        entry["data_offsets"] = serde_json::json!([at, at + size]);
        at += size;
        out.insert(name, entry);
    }
    serde_json::to_string(&out).unwrap()
}

fn embed(dtype: Dtype, shape: &[u64]) -> TensorInfo {
    TensorInfo {
        name: "model.embed_tokens.weight".into(),
        dtype,
        shape: shape.to_vec(),
        file: "target/model.safetensors".into(),
        offset: 0,
        bytes: 0,
        inverted: false,
    }
}

fn open(dir: &Path, target: &ModelShape) -> Result<Eagle3Checkpoint, ModelError> {
    Eagle3Checkpoint::open(
        dir,
        target,
        Some(&embed(Dtype::BF16, &[151_936, 4096])),
        Pin::Logged,
    )
}

fn refusal(result: Result<Eagle3Checkpoint, ModelError>) -> String {
    match result {
        Err(ModelError::Drafter(reason)) => reason,
        Err(other) => panic!("refused, but not as a drafter: {other}"),
        Ok(_) => panic!("accepted"),
    }
}

#[test]
fn eagle3_layout_parses_redhat() {
    let dir = tempfile::tempdir().unwrap();
    write_drafter(dir.path(), HEADER, CONFIG);
    let drafter = open(dir.path(), &QWEN3_8B).unwrap();
    let l = &drafter.layout;
    assert_eq!(l.fc, [4096, 12_288]);
    assert_eq!(l.qkv, [[4096, 8192], [1024, 8192], [1024, 8192]]);
    assert_eq!(l.o, [4096, 4096]);
    assert_eq!(l.mlp, [[12_288, 4096], [12_288, 4096], [4096, 12_288]]);
    assert_eq!(l.head, [32_000, 4096]);
    assert_eq!(l.d2t, 32_000);
    assert_eq!(l.embed, [151_936, 4096]);
    assert_eq!(
        (l.hidden_norm, l.input_layernorm, l.norm),
        (4096, 4096, 4096)
    );
    assert_eq!(l.aux_layers, [2, 18, 33]);
    assert_eq!(aux_layers(36), [2, 18, 33]);
    assert_eq!((l.heads, l.kv_heads, l.head_dim), (32, 8, 128));
    assert_eq!((l.rms_norm_eps, l.rope_theta), (1e-6, 1e6));
    // The file's tensors but `t2d` and (shared) the embedding table are loaded.
    assert_eq!(drafter.embedding, Embedding::Shared);
    assert_eq!(drafter.ckpt.tensors.len(), 14);
    assert!(!drafter.ckpt.tensors.contains_key("t2d"));
    assert_eq!(drafter.device_bytes(), FILE_DATA - EMBED_BYTES - T2D_BYTES);
    assert_eq!(drafter.device_bytes(), 799_303_680);
    assert_eq!(drafter.sha256.len(), 64);
}

#[test]
fn eagle3_refuses_pickle() {
    let dir = tempfile::tempdir().unwrap();
    std::fs::write(dir.path().join("config.json"), CONFIG).unwrap();
    std::fs::write(dir.path().join("pytorch_model.bin"), b"\x80\x02}q\x00.").unwrap();
    let reason = refusal(open(dir.path(), &QWEN3_8B));
    assert!(
        reason.contains("pytorch_model.bin is a pickle file"),
        "{reason}"
    );
}

#[test]
fn eagle3_refuses_wrong_sha() {
    // The pinned drafter's SHA-256 is checked before anything else is read.
    let dir = tempfile::tempdir().unwrap();
    std::fs::write(dir.path().join("model.safetensors"), b"not the drafter").unwrap();
    let reason = refusal(Eagle3Checkpoint::open(
        dir.path(),
        &QWEN3_8B,
        None,
        Pin::Pinned(PINNED),
    ));
    assert!(reason.contains(PINNED.sha256), "{reason}");
    assert!(
        reason.contains("1bd6def50bb39f63760358017b4ce070929a5fb7"),
        "{reason}"
    );
    // A folder the user gives is not pinned: its SHA-256 is only logged (then the file is read).
    let err = Eagle3Checkpoint::open(dir.path(), &QWEN3_8B, None, Pin::Logged).unwrap_err();
    assert!(!matches!(err, ModelError::Drafter(_)), "{err}");
}

#[test]
fn eagle3_refuses_wrong_hidden() {
    let dir = tempfile::tempdir().unwrap();
    write_drafter(dir.path(), HEADER, CONFIG);
    // A Qwen3-14B target (hidden 5,120).
    let qwen3_14b = ModelShape {
        hidden: 5120,
        layers: 40,
        heads: 40,
        intermediate: 17_408,
        ..QWEN3_8B
    };
    let reason = refusal(open(dir.path(), &qwen3_14b));
    assert!(
        reason.contains("hidden size of 4096; the target's is 5120"),
        "{reason}"
    );
    // A header whose `fc` reads two target rows instead of three.
    let header = edited_header(|t| t["fc.weight"]["shape"] = serde_json::json!([4096, 8192]));
    write_drafter(dir.path(), &header, CONFIG);
    let reason = refusal(open(dir.path(), &QWEN3_8B));
    assert!(
        reason.contains("tensor `fc.weight` is BF16 [4096, 8192]"),
        "{reason}"
    );
}

#[test]
fn eagle3_refuses_missing_d2t() {
    let dir = tempfile::tempdir().unwrap();
    let header = edited_header(|t| {
        t.remove("d2t");
    });
    write_drafter(dir.path(), &header, CONFIG);
    let reason = refusal(open(dir.path(), &QWEN3_8B));
    assert!(reason.contains("tensor `d2t` is missing"), "{reason}");
    // A `d2t` of the wrong type is refused too.
    let header = edited_header(|t| t["d2t"]["dtype"] = "I32".into());
    write_drafter(dir.path(), &header, CONFIG);
    let reason = refusal(open(dir.path(), &QWEN3_8B));
    assert!(reason.contains("tensor `d2t` is I32"), "{reason}");
}

#[test]
fn eagle3_refuses_vocab_mismatch() {
    let dir = tempfile::tempdir().unwrap();
    write_drafter(dir.path(), HEADER, CONFIG);
    let other = ModelShape {
        vocab: 128_256,
        ..QWEN3_8B
    };
    let reason = refusal(open(dir.path(), &other));
    assert!(
        reason.contains("vocabulary of 151936 tokens; the target's has 128256"),
        "{reason}"
    );
    // A draft head of another size than the configuration says.
    let header =
        edited_header(|t| t["lm_head.weight"]["shape"] = serde_json::json!([64_000, 4096]));
    write_drafter(dir.path(), &header, CONFIG);
    let reason = refusal(open(dir.path(), &QWEN3_8B));
    assert!(reason.contains("tensor `lm_head.weight`"), "{reason}");
    // An extra tensor is not silently ignored.
    let header = edited_header(|t| {
        t.insert(
            "layers.1.mlp.up_proj.weight".into(),
            serde_json::json!({"dtype": "BF16", "shape": [4]}),
        );
    });
    write_drafter(dir.path(), &header, CONFIG);
    let reason = refusal(open(dir.path(), &QWEN3_8B));
    assert!(
        reason.contains("`layers.1.mlp.up_proj.weight` is not part"),
        "{reason}"
    );
}

#[test]
fn eagle3_refuses_other_configurations() {
    let config = |edit: &dyn Fn(&mut Value)| {
        let mut c: Value = serde_json::from_str(CONFIG).unwrap();
        edit(&mut c);
        c.to_string()
    };
    let layout = |c: String| {
        Eagle3Layout::from_config(&c, &QWEN3_8B)
            .unwrap_err()
            .to_string()
    };
    assert!(layout(config(&|c| c["speculators_model_type"] = "mtp".into())).contains("eagle3"));
    assert!(
        layout(config(
            &|c| c["transformer_layer_config"]["num_hidden_layers"] = 2.into()
        ))
        .contains("num_hidden_layers")
    );
    assert!(
        layout(config(&|c| c["norm_before_residual"] = false.into()))
            .contains("norm_before_residual")
    );
    assert!(layout(config(&|c| c["target_hidden_size"] = 5120.into())).contains("5120"));
    assert!(layout("not json".into()).starts_with("eagle3 drafter: config.json"));
}

#[test]
fn eagle3_reads_its_own_aux_layers() {
    type At = fn(&mut Value) -> &mut Value;
    fn top(c: &mut Value) -> &mut Value {
        c
    }
    fn layer(c: &mut Value) -> &mut Value {
        &mut c["transformer_layer_config"]
    }
    fn eagle(c: &mut Value) -> &mut Value {
        c["eagle_config"] = serde_json::json!({});
        &mut c["eagle_config"]
    }
    let with = |at: At, ids: Value| {
        let mut c: Value = serde_json::from_str(CONFIG).unwrap();
        at(&mut c)["eagle_aux_hidden_state_layer_ids"] = ids;
        Eagle3Layout::from_config(&c.to_string(), &QWEN3_8B)
    };
    for at in [top as At, layer, eagle] {
        // The target's own (2, 18, 33) is accepted; any other list refused, naming the key.
        let ok = with(at, serde_json::json!([2, 18, 33])).unwrap();
        assert_eq!(ok.aux_layers, [2, 18, 33]);
        for other in [serde_json::json!([1, 17, 32]), serde_json::json!([2, 18])] {
            let e = with(at, other).unwrap_err().to_string();
            assert!(e.contains("eagle_aux_hidden_state_layer_ids"), "{e}");
        }
    }
}

#[test]
fn eagle3_embedding_shared_when_bf16() {
    let dir = tempfile::tempdir().unwrap();
    write_drafter(dir.path(), HEADER, CONFIG);
    let with = |target_embed: Option<&TensorInfo>| {
        Eagle3Checkpoint::open(dir.path(), &QWEN3_8B, target_embed, Pin::Logged).unwrap()
    };
    let shared = with(Some(&embed(Dtype::BF16, &[151_936, 4096])));
    assert_eq!(shared.embedding, Embedding::Shared);
    assert!(!shared.ckpt.tensors.contains_key("embed_tokens.weight"));
    // An FP8 table, another shape, or none: the drafter loads its own copy.
    for target_embed in [
        Some(embed(Dtype::F8E4M3, &[151_936, 4096])),
        Some(embed(Dtype::BF16, &[151_936, 2048])),
        None,
    ] {
        let own = with(target_embed.as_ref());
        assert_eq!(own.embedding, Embedding::Own);
        assert!(own.ckpt.tensors.contains_key("embed_tokens.weight"));
        assert_eq!(own.device_bytes(), shared.device_bytes() + EMBED_BYTES);
        assert_eq!(own.device_bytes(), 2_043_963_392);
    }
}

#[test]
fn memory_plan_counts_drafter() {
    let dir = tempfile::tempdir().unwrap();
    write_drafter(dir.path(), HEADER, CONFIG);
    let drafter = open(dir.path(), &QWEN3_8B).unwrap();
    let target_weights = 8_000_000_000;
    let steps = StepGeometry::rows(64, &QWEN3_8B);
    for kv in [KvDtype::Bf16, KvDtype::Fp8E4m3] {
        let spec = StateSpec {
            layers: vec![
                LayerState::FullAttentionKv {
                    kv_heads: 8,
                    head_dim: 128,
                    dtype: kv,
                };
                36
            ],
        };
        let (weights, with_draft) = count_drafter(target_weights, &spec, &drafter);
        // The drafter's weights without the shared embedding table.
        assert_eq!(weights, target_weights + 799_303_680);
        // One more layer set, BF16 whatever the pool's type: 37 layers, the last the drafter's.
        let bf16 = 2 * 8 * KvDtype::Bf16.row_bytes(128);
        assert_eq!(with_draft.layers.len(), 37);
        assert_eq!(with_draft.layers[36], drafter.layout.draft_layer());
        assert_eq!(with_draft.bytes_per_token(), spec.bytes_per_token() + bf16);
        let plain = serve_request(target_weights, &spec, &QWEN3_8B, 32_768, steps, 0);
        let both = serve_request(weights, &with_draft, &QWEN3_8B, 32_768, steps, 0);
        assert_eq!(both.weights - plain.weights, 799_303_680);
        // Every slot of the pool (32,768 and the two padding blocks) holds the draft layer too.
        assert_eq!(both.state - plain.state, (32_768 + 32) * bf16);
        assert_eq!(both.workspace, plain.workspace);
    }
}

#[test]
fn eagle3_refuses_index_beside_pinned_file() {
    // A valid file beside an index naming other shards: refused before hashing or reading, so
    // no weight outside the hashed file is ever loaded.
    let dir = tempfile::tempdir().unwrap();
    write_drafter(dir.path(), HEADER, CONFIG);
    std::fs::write(
        dir.path().join("model.safetensors.index.json"),
        r#"{"weight_map": {"fc.weight": "other.safetensors"}}"#,
    )
    .unwrap();
    for pin in [Pin::Pinned(PINNED), Pin::Logged] {
        let reason = refusal(Eagle3Checkpoint::open(dir.path(), &QWEN3_8B, None, pin));
        assert!(reason.contains("model.safetensors.index.json"), "{reason}");
    }
    // Without the index, every tensor comes from the one file.
    std::fs::remove_file(dir.path().join("model.safetensors.index.json")).unwrap();
    let drafter = open(dir.path(), &QWEN3_8B).unwrap();
    let file = dir.path().join("model.safetensors");
    assert!(drafter.ckpt.tensors.values().all(|t| t.file == file));
}

#[test]
fn eagle3_refuses_overflowing_head_sizes() {
    for key in ["num_attention_heads", "num_key_value_heads"] {
        let mut c: Value = serde_json::from_str(CONFIG).unwrap();
        c["transformer_layer_config"][key] = u64::MAX.into();
        let error = Eagle3Layout::from_config(&c.to_string(), &QWEN3_8B).unwrap_err();
        let text = error.to_string();
        assert!(matches!(error, ModelError::Drafter(_)), "{text}");
        assert!(text.contains(key) && text.contains("overflows"), "{text}");
    }
}

#[test]
fn memory_plan_fp8_drafter() {
    let dir = tempfile::tempdir().unwrap();
    write_drafter(dir.path(), HEADER, CONFIG);
    let bf16 = open(dir.path(), &QWEN3_8B).unwrap();
    assert_eq!(bf16.weights, DraftWeights::Bf16);
    let fp8 = bf16.clone().with_weights(DraftWeights::Fp8);
    // The nine projections: 399,507,456 weights, one byte each, and 24,384 blocks of 128 × 128,
    // one FP32 scale each; their BF16 values are not loaded.
    let shapes = fp8.fp8_shapes();
    assert_eq!(shapes.len(), 9);
    let values: u64 = shapes.iter().map(|&(_, n, k)| (n * k) as u64).sum();
    assert_eq!(values, 399_507_456);
    let arena = fp8.arena_checkpoint();
    assert_eq!(arena.tensors.len(), 5);
    for name in PROJECTIONS {
        assert!(!arena.tensors.contains_key(name), "{name}");
    }
    // Norms (4 × 4,096 BF16) and `d2t` (32,000 I64) are what the arena holds.
    assert_eq!(arena.device_bytes(), 288_768);
    assert_eq!(fp8.device_bytes(), 288_768 + 399_507_456 + 24_384 * 4);
    assert_eq!(fp8.device_bytes(), 399_893_760);
    // The plan counts it in place of the BF16 drafter's 799,303,680.
    let spec = StateSpec {
        layers: vec![
            LayerState::FullAttentionKv {
                kv_heads: 8,
                head_dim: 128,
                dtype: KvDtype::Bf16,
            };
            36
        ],
    };
    let (w_bf16, s_bf16) = count_drafter(8_000_000_000, &spec, &bf16);
    let (w_fp8, s_fp8) = count_drafter(8_000_000_000, &spec, &fp8);
    assert_eq!(w_bf16 - w_fp8, 799_303_680 - 399_893_760);
    assert_eq!(s_bf16, s_fp8);
}
