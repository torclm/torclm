//! `GET /v1/engine/describe` (0.9.0 W16): the description validates against its JSON Schema on
//! the fake model and on the start-up plan of each served checkpoint (with and without a
//! drafter), says what the start-up lines say, keeps one strong `ETag`, and sits behind the key.
//! The schema's future-proofing examples (MoE, hybrid attention, an embedder, a reranker) validate
//! too, and a planted fault in each kind of object fails.

mod common;

use std::path::PathBuf;

use axum::body::Body;
use axum::http::{Request, StatusCode, header};
use serde_json::Value;
use torclm_engine::launch::LaunchMode;
use torclm_engine::{DraftWeights, SpecConfig};
use torclm_model::{
    GemmInputChoice, ModelShape, PrecisionConfig, PrecisionRequest, WeightFormat, Yarn,
};
use torclm_server::{DescribeFacts, DeviceFacts, EngineDescription, MemoryFacts, router};

use common::{call, engine, fake, get, state};

fn spec_dir() -> PathBuf {
    PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("../../docs/spec/describe")
}

fn read_json(path: PathBuf) -> Value {
    let text = std::fs::read_to_string(&path).unwrap_or_else(|e| panic!("{}: {e}", path.display()));
    serde_json::from_str(&text).unwrap_or_else(|e| panic!("{}: {e}", path.display()))
}

fn validator() -> jsonschema::Validator {
    let schema = read_json(spec_dir().join("v1.schema.json"));
    jsonschema::draft202012::new(&schema).expect("the schema is a valid draft 2020-12 schema")
}

/// Panics with every error when `doc` does not validate.
fn assert_valid(validator: &jsonschema::Validator, doc: &Value, what: &str) {
    let errors: Vec<String> = validator
        .iter_errors(doc)
        .map(|e| format!("{} at {}", e, e.instance_path()))
        .collect();
    assert!(errors.is_empty(), "{what}: {errors:#?}\n{doc:#}");
}

/// The 8B's numbers (`config.json`).
const SHAPE_8B: ModelShape = ModelShape {
    hidden: 4096,
    layers: 36,
    heads: 32,
    kv_heads: 8,
    head_dim: 128,
    intermediate: 12288,
    vocab: 151936,
    max_positions: 40960,
};

/// The start-up facts of a checkpoint of `weights` under `request` (as `torclm serve` resolves
/// it), with `spec` if any.
fn facts(
    id: &str,
    weights: WeightFormat,
    request: PrecisionRequest,
    reproducible: bool,
    spec: Option<SpecConfig>,
) -> DescribeFacts {
    let precision = PrecisionConfig::resolve(request, weights).expect("the request resolves");
    let drafter = matches!(spec, Some(SpecConfig::Eagle3 { .. })).then_some(1_900_000_000);
    DescribeFacts {
        version: "0.9.0".to_string(),
        commit: Some("0123456789ab".to_string()),
        device: Some(DeviceFacts {
            name: "NVIDIA GB10".to_string(),
            compute_capability: (12, 1),
            memory_bytes: 128_526_278_656,
        }),
        model_id: id.to_string(),
        architecture: Some("qwen3".to_string()),
        shape: SHAPE_8B,
        context_max: 40960,
        weights,
        precision,
        reproducible,
        route: precision.route(reproducible, weights),
        yarn: None,
        launch: LaunchMode {
            graphs: true,
            pdl: true,
            overlap: false,
        },
        memory: MemoryFacts {
            weights: 9_000_000_000,
            kv_pool: 19_000_000_000,
            workspace: 900_000_000,
            graphs: 268_435_456,
            drafter,
            available: 110_000_000_000,
            reserve: 8_000_000_000,
            usable: 102_000_000_000,
        },
        kv_tokens: 254_192,
        kv_block_tokens: 16,
        step_rows: 2048,
        prompt_rows_alone: Some(4096),
        prefill_cap: 512,
        max_running: 8,
        prefix_cache: true,
        spec,
        weight_bytes_read: Some(9_400_000_000),
    }
}

fn gemm_a(choice: GemmInputChoice) -> PrecisionRequest {
    PrecisionRequest {
        gemm_a: choice,
        ..PrecisionRequest::default()
    }
}

/// The checkpoints 0.9.0 serves, in their default configuration and NVFP4's `fp4` opt-in.
fn checkpoints() -> Vec<(&'static str, WeightFormat, PrecisionRequest)> {
    vec![
        (
            "Qwen/Qwen3-8B",
            WeightFormat::Bf16,
            PrecisionRequest::default(),
        ),
        (
            "Qwen/Qwen3-8B-FP8",
            WeightFormat::Fp8Block128,
            PrecisionRequest::default(),
        ),
        (
            "nvidia/Qwen3-8B-FP8",
            WeightFormat::Fp8PerTensor,
            PrecisionRequest::default(),
        ),
        (
            "nvidia/Qwen3-8B-NVFP4",
            WeightFormat::Nvfp4,
            PrecisionRequest::default(),
        ),
        (
            "nvidia/Qwen3-8B-NVFP4",
            WeightFormat::Nvfp4,
            gemm_a(GemmInputChoice::Fp4),
        ),
    ]
}

fn specs() -> Vec<Option<SpecConfig>> {
    vec![
        None,
        Some(SpecConfig::Ngram {
            k: 4,
            min: 2,
            max: 4,
        }),
        Some(SpecConfig::Eagle3 {
            model: "drafter".to_string(),
            k: 3,
            draft_weights: DraftWeights::Fp8,
        }),
    ]
}

fn describe(facts: &DescribeFacts) -> Value {
    serde_json::to_value(EngineDescription::from_facts(facts)).unwrap()
}

/// The backbone's parts, by name.
fn part<'a>(doc: &'a Value, name: &str) -> &'a Value {
    doc["modules"][1]["layer_groups"][0]["parts"]
        .as_array()
        .unwrap()
        .iter()
        .find(|p| p["name"] == name)
        .unwrap_or_else(|| panic!("no part {name}"))
}

#[test]
fn describe_validates_against_schema() {
    let v = validator();
    for (id, weights, request) in checkpoints() {
        for spec in specs() {
            for reproducible in [false, true] {
                let doc = describe(&facts(id, weights, request, reproducible, spec.clone()));
                assert_valid(&v, &doc, &format!("{id} {request:?} {spec:?}"));
                let drafter = doc["modules"]
                    .as_array()
                    .unwrap()
                    .iter()
                    .find(|m| m["role"] == "drafter");
                assert_eq!(drafter.is_some(), spec.is_some());
            }
        }
    }
    // `--exact` and YaRN too.
    let exact = PrecisionRequest {
        exact: true,
        ..PrecisionRequest::default()
    };
    let mut f = facts(
        "Qwen/Qwen3-8B-FP8",
        WeightFormat::Fp8Block128,
        exact,
        false,
        None,
    );
    f.yarn = Some(Yarn {
        factor: 4.0,
        original_positions: 32768,
    });
    f.device = None;
    f.commit = None;
    assert_valid(&v, &describe(&f), "exact, YaRN, no device");
}

#[test]
fn describe_kernels_per_checkpoint() {
    let doc = |i: usize| {
        let (id, w, r) = checkpoints()[i];
        describe(&facts(id, w, r, false, None))
    };
    // BF16: GEMV decode rows, the fused GEMM-SwiGLU for prompts.
    let bf16 = doc(0);
    assert_eq!(part(&bf16, "qkv")["decode_kernel"], "gemv_reference");
    assert_eq!(part(&bf16, "qkv")["decode_rows_kernel"], "gemv_rows");
    assert_eq!(
        part(&bf16, "gate_up")["prompt_kernel"],
        "gemm_mma_large_swiglu"
    );
    assert_eq!(bf16["decode_step"]["route"], "gemv");
    // Qwen FP8: W8A8 prompts, tc decode rows, FP8 KV.
    let fp8 = doc(1);
    for name in ["qkv", "o", "gate_up", "down"] {
        assert_eq!(part(&fp8, name)["prompt_kernel"], "gemm_w8a8", "{name}");
        assert_eq!(part(&fp8, name)["activations"], "fp8", "{name}");
        assert_eq!(part(&fp8, name)["decode_kernel"], "gemv_tc_fp8", "{name}");
        assert_eq!(part(&fp8, name)["decode_activations"], "bf16", "{name}");
    }
    assert_eq!(
        fp8["modules"][1]["layer_groups"][0]["attention"]["kv_format"],
        "fp8"
    );
    assert_eq!(fp8["decode_step"]["route"], "tc (fp8)");
    // NVFP4: W4A16 by default, W4A4 prompts under `fp4`.
    let nvfp4 = doc(3);
    assert_eq!(part(&nvfp4, "down")["prompt_kernel"], "gemm_mma_nvfp4");
    assert_eq!(part(&nvfp4, "down")["decode_kernel"], "gemv_tc_nvfp4");
    let fp4 = doc(4);
    assert_eq!(part(&fp4, "down")["prompt_kernel"], "gemm_w4a4");
    assert_eq!(part(&fp4, "down")["activations"], "fp4");
    // The head: BF16 always.
    assert_eq!(fp8["modules"][2]["format"], "bf16");
    assert_eq!(fp8["modules"][2]["decode_kernel"], "gemv_reference");
    // The reproducible route: every row on the GEMM.
    let (id, w, r) = checkpoints()[1];
    let repro = describe(&facts(id, w, r, true, None));
    assert_eq!(part(&repro, "qkv")["decode_kernel"], "gemm_w8a8");
    assert_eq!(repro["decode_step"]["route"], "gemm");
}

#[test]
fn describe_matches_startup_line() {
    for (id, weights, request) in checkpoints() {
        for reproducible in [false, true] {
            let f = facts(id, weights, request, reproducible, None);
            let doc = describe(&f);
            let p = &doc["precision"];
            // `precision attention_p=… kv=… gemm_a=…`, as printed at start-up.
            let line = format!(
                "precision attention_p={} kv={} gemm_a={}",
                p["prompt_attention"].as_str().unwrap(),
                p["kv"].as_str().unwrap(),
                p["gemm_a"].as_str().unwrap()
            );
            assert_eq!(line, f.precision.line(), "{id}");
            // `decode rows: …`, as printed at start-up.
            let route = doc["decode_step"]["route"].as_str().unwrap();
            let decode_line = weights.decode_rows_line(f.route);
            if reproducible {
                assert_eq!(decode_line, "decode rows: gemm (reproducible)");
                assert_eq!(route, "gemm");
            } else {
                assert!(decode_line.ends_with(route), "{decode_line} vs {route}");
            }
            assert_eq!(doc["memory_plan"]["kv_tokens"], f.kv_tokens);
            assert_eq!(doc["scheduler"]["step_rows"], f.step_rows);
            assert_eq!(doc["scheduler"]["prompt_rows_alone"], 4096);
            assert_eq!(doc["model"]["context_max"], f.context_max);
        }
    }
}

fn described_app(key: Option<&str>) -> axum::Router {
    let (id, w, r) = checkpoints()[1];
    let description = EngineDescription::from_facts(&facts(id, w, r, false, None));
    let key = key.map(str::to_string);
    let app_state =
        state(engine(fake(64), 64), move |c| c.api_key = key).with_description(&description);
    router(app_state)
}

#[tokio::test]
async fn describe_etag_stable() {
    let app = described_app(None);
    let (status, headers, body) = call(&app, get("/v1/engine/describe")).await;
    assert_eq!(status, StatusCode::OK);
    assert_eq!(headers[header::CONTENT_TYPE], "application/json");
    let etag = headers[header::ETAG].clone();
    let text = etag.to_str().unwrap();
    assert!(
        text.starts_with('"') && text.ends_with('"') && !text.starts_with("W/"),
        "{text}"
    );
    let doc: Value = serde_json::from_slice(&body).unwrap();
    assert_valid(&validator(), &doc, "served");
    // The same bytes and tag on every call.
    let (_, again, body_again) = call(&app, get("/v1/engine/describe")).await;
    assert_eq!(again[header::ETAG], etag);
    assert_eq!(body_again, body);
    // A conditional request naming it: 304, no body.
    let conditional = Request::get("/v1/engine/describe")
        .header("host", "127.0.0.1:8000")
        .header(header::IF_NONE_MATCH, text)
        .body(Body::empty())
        .unwrap();
    let (status, headers, body) = call(&app, conditional).await;
    assert_eq!(status, StatusCode::NOT_MODIFIED);
    assert_eq!(headers[header::ETAG], etag);
    assert!(body.is_empty());
    // Another tag: the document.
    let other = Request::get("/v1/engine/describe")
        .header("host", "127.0.0.1:8000")
        .header(header::IF_NONE_MATCH, "\"other\"")
        .body(Body::empty())
        .unwrap();
    assert_eq!(call(&app, other).await.0, StatusCode::OK);
}

#[tokio::test]
async fn describe_behind_key() {
    let app = described_app(Some("describe-key"));
    let (status, _, _) = call(&app, get("/v1/engine/describe")).await;
    assert_eq!(status, StatusCode::UNAUTHORIZED);
    let keyed = Request::get("/v1/engine/describe")
        .header("host", "127.0.0.1:8000")
        .header(header::AUTHORIZATION, "Bearer describe-key")
        .body(Body::empty())
        .unwrap();
    assert_eq!(call(&app, keyed).await.0, StatusCode::OK);
}

#[tokio::test]
async fn describe_without_description_is_404() {
    let app = router(state(engine(fake(64), 64), |_| {}));
    assert_eq!(
        call(&app, get("/v1/engine/describe")).await.0,
        StatusCode::NOT_FOUND
    );
}

#[test]
fn describe_schema_examples_validate() {
    let v = validator();
    for name in ["moe", "hybrid-attention", "embedder", "reranker"] {
        let doc = read_json(spec_dir().join(format!("examples/{name}.json")));
        assert_valid(&v, &doc, name);
    }
    // The embedder has no head; the reranker's head scores its rows only.
    let embedder = read_json(spec_dir().join("examples/embedder.json"));
    assert!(
        !embedder["modules"]
            .as_array()
            .unwrap()
            .iter()
            .any(|m| m["role"] == "head")
    );
}

/// Planted faults: each breaks one rule of the schema and must fail.
#[test]
fn describe_planted_faults_fail() {
    let v = validator();
    let (id, w, r) = checkpoints()[1];
    let good = describe(&facts(id, w, r, false, None));
    type Plant = fn(&mut Value);
    let faults: Vec<(&str, Plant)> = vec![
        ("no schema_version", |d| {
            d.as_object_mut().unwrap().remove("schema_version");
        }),
        ("major 2", |d| d["schema_version"] = "2.0".into()),
        ("wrong type", |d| d["type"] = "other".into()),
        ("no tasks", |d| d["model"]["tasks"] = serde_json::json!([])),
        ("backbone without groups", |d| {
            d["modules"][1]
                .as_object_mut()
                .unwrap()
                .remove("layer_groups");
        }),
        ("part without kernel", |d| {
            d["modules"][1]["layer_groups"][0]["parts"][0]
                .as_object_mut()
                .unwrap()
                .remove("decode_kernel");
        }),
        ("moe without experts", |d| {
            d["modules"][1]["layer_groups"][0]["mlp"]["kind"] = "moe".into();
        }),
        ("eagle3 without k", |d| {
            d["modules"]
                .as_array_mut()
                .unwrap()
                .push(serde_json::json!({"role": "drafter", "kind": "eagle3"}));
        }),
        ("pooling without method", |d| {
            d["modules"]
                .as_array_mut()
                .unwrap()
                .push(serde_json::json!({"role": "pooling"}));
        }),
        ("negative bytes", |d| {
            d["memory_plan"]["kv_pool_bytes"] = (-1).into()
        }),
    ];
    for (what, plant) in faults {
        let mut doc = good.clone();
        plant(&mut doc);
        assert!(!v.is_valid(&doc), "planted fault passed: {what}");
    }
    // An unknown role or field is not a fault (readers ignore them).
    let mut doc = good.clone();
    doc["modules"]
        .as_array_mut()
        .unwrap()
        .push(serde_json::json!({"role": "vision-encoder", "layers": 24}));
    doc["future_field"] = "x".into();
    assert_valid(&v, &doc, "unknown role and field");
}

#[tokio::test]
async fn describe_if_none_match_weak_list_and_star() {
    let app = described_app(None);
    let (_, headers, _) = call(&app, get("/v1/engine/describe")).await;
    let tag = headers[header::ETAG].to_str().unwrap().to_string();
    let ask = |value: String| {
        Request::get("/v1/engine/describe")
            .header("host", "127.0.0.1:8000")
            .header(header::IF_NONE_MATCH, value)
            .body(Body::empty())
            .unwrap()
    };
    for value in [
        format!("W/{tag}"),
        format!("\"a\", {tag}"),
        format!("\"a\",W/{tag}"),
        "*".to_string(),
    ] {
        assert_eq!(
            call(&app, ask(value.clone())).await.0,
            StatusCode::NOT_MODIFIED,
            "{value}"
        );
    }
    for value in [
        "\"a\", W/\"b\"".to_string(),
        tag.trim_matches('"').to_string(),
    ] {
        assert_eq!(
            call(&app, ask(value.clone())).await.0,
            StatusCode::OK,
            "{value}"
        );
    }
}

/// 0.9.0 W2: `scheduler.prompt_rows_alone` is optional: present when known, valid against the
/// schema either way.
#[test]
fn scheduler_prompt_rows_alone_is_optional() {
    let (id, w, r) = checkpoints()[1];
    let validator = validator();
    let known = describe(&facts(id, w, r, false, None));
    assert_eq!(known["scheduler"]["prompt_rows_alone"], 4096);
    assert_valid(&validator, &known, "with prompt_rows_alone");
    let mut f = facts(id, w, r, false, None);
    f.prompt_rows_alone = None;
    let unknown = describe(&f);
    assert!(unknown["scheduler"].get("prompt_rows_alone").is_none());
    assert_valid(&validator, &unknown, "without prompt_rows_alone");
}
