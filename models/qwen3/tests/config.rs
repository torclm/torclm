//! The configuration: the checkpoint's own `config.json` parses to the numbers of the design
//! note, and every option this engine does not implement is refused, naming the field.
//!
//! `fixtures/config.json` is the `config.json` of `Qwen/Qwen3-8B` at revision
//! `b968826d9c46dd6066d109eabc6255188de91218`, copied unchanged. It is published by the Qwen team
//! under the Apache License 2.0, the licence of this repository.

use serde_json::{Value, json};
use torclm_model::ModelError;
use torclm_qwen3::Qwen3Config;

const FIXTURE: &str = include_str!("fixtures/config.json");

fn fixture() -> Value {
    serde_json::from_str(FIXTURE).unwrap()
}

/// The fixture with `field` set to `value`.
fn with(field: &str, value: Value) -> String {
    let mut config = fixture();
    config[field] = value;
    config.to_string()
}

/// The field a refusal names.
fn refused_field(json: &str) -> String {
    match Qwen3Config::parse(json) {
        Err(ModelError::Config { field, .. }) => field,
        other => panic!("expected a refusal naming a field, got {other:?}"),
    }
}

#[test]
fn parses_the_checkpoint_config() {
    let config = Qwen3Config::parse(FIXTURE).unwrap();
    assert_eq!(config.hidden_size, 4096);
    assert_eq!(config.num_hidden_layers, 36);
    assert_eq!(config.num_attention_heads, 32);
    assert_eq!(config.num_key_value_heads, 8);
    assert_eq!(config.head_dim, 128);
    assert_eq!(config.intermediate_size, 12288);
    assert_eq!(config.vocab_size, 151_936);
    assert_eq!(config.rms_norm_eps, 1e-6);
    assert_eq!(config.rope_theta, 1_000_000.0);
    assert_eq!(config.max_position_embeddings, 40_960);
    assert!(!config.tie_word_embeddings);

    let shape = config.shape();
    assert_eq!(
        (shape.hidden, shape.layers, shape.heads, shape.kv_heads),
        (4096, 36, 32, 8)
    );
    assert_eq!(
        (
            shape.head_dim,
            shape.intermediate,
            shape.vocab,
            shape.max_positions
        ),
        (128, 12288, 151_936, 40_960)
    );
}

#[test]
fn config_refuses_unimplemented_options() {
    let cases = [
        (
            with("rope_scaling", json!({"rope_type": "yarn", "factor": 4.0})),
            "rope_scaling",
        ),
        (
            with("use_sliding_window", json!(true)),
            "use_sliding_window",
        ),
        (
            with(
                "layer_types",
                json!(
                    std::iter::repeat_n("full_attention", 35)
                        .chain(["sliding_attention"])
                        .collect::<Vec<_>>()
                ),
            ),
            "layer_types",
        ),
        (
            with("tie_word_embeddings", json!("yes")),
            "tie_word_embeddings",
        ),
        (with("attention_bias", json!(true)), "attention_bias"),
        (with("torch_dtype", json!("float16")), "torch_dtype"),
        (with("dtype", json!("float16")), "dtype"),
        (with("hidden_act", json!("gelu")), "hidden_act"),
        (
            with("num_attention_heads", json!(30)),
            "num_attention_heads",
        ),
    ];
    for (json, field) in cases {
        assert_eq!(refused_field(&json), field, "{json}");
    }
}

#[test]
fn config_names_what_it_refuses() {
    let error = Qwen3Config::parse(&with("rope_scaling", json!({"rope_type": "yarn"})))
        .unwrap_err()
        .to_string();
    assert!(
        error.contains("rope_scaling") && error.contains("yarn"),
        "{error}"
    );
}

#[test]
fn config_accepts_what_changes_nothing() {
    // Every layer full attention, said explicitly; rope parameters in the newer layout.
    let mut config = fixture();
    config["layer_types"] = json!(vec!["full_attention"; 36]);
    config["rope_parameters"] = json!({"rope_type": "default", "rope_theta": 1_000_000.0});
    config["dtype"] = json!("bfloat16");
    assert!(Qwen3Config::parse(&config.to_string()).is_ok());
}

#[test]
fn config_caps_the_positions_it_serves() {
    let positions = |declared: u64| {
        Qwen3Config::parse(&with("max_position_embeddings", json!(declared))).unwrap()
    };
    // More than the engine serves (Qwen3-4B 2507 declares 262,144): capped, and said.
    let long = positions(262_144);
    assert_eq!(long.positions(), 40_960);
    assert_eq!(long.shape().max_positions, 40_960);
    assert_eq!(long.max_position_embeddings, 262_144);
    assert_eq!(
        long.positions_note().unwrap(),
        "positions: 40960 of the model's 262144"
    );
    // Exactly the cap (Qwen3-8B): unchanged, no note.
    let same = positions(40_960);
    assert_eq!(same.shape().max_positions, 40_960);
    assert!(same.positions_note().is_none());
    // Fewer: its own value.
    let short = positions(32_768);
    assert_eq!(short.shape().max_positions, 32_768);
    assert!(short.positions_note().is_none());
}

#[test]
fn config_reads_tied_embeddings() {
    // Absent means untied (the Qwen3 default); `true` ties the head to the embedding table.
    let mut config = fixture();
    config
        .as_object_mut()
        .unwrap()
        .remove("tie_word_embeddings");
    assert!(
        !Qwen3Config::parse(&config.to_string())
            .unwrap()
            .tie_word_embeddings
    );
    let tied = Qwen3Config::parse(&with("tie_word_embeddings", json!(true))).unwrap();
    assert!(tied.tie_word_embeddings);
}

#[test]
fn config_refuses_missing_and_malformed_numbers() {
    let mut config = fixture();
    config.as_object_mut().unwrap().remove("hidden_size");
    assert_eq!(refused_field(&config.to_string()), "hidden_size");
    assert_eq!(
        refused_field(&with("vocab_size", json!("many"))),
        "vocab_size"
    );
    assert_eq!(
        refused_field(&with("num_key_value_heads", json!(0))),
        "num_key_value_heads"
    );
    // The attention kernel serves heads of 128 values only.
    assert_eq!(refused_field(&with("head_dim", json!(64))), "head_dim");
    // A layer count that does not match the list of layer types.
    assert_eq!(
        refused_field(&with("layer_types", json!(vec!["full_attention"; 35]))),
        "layer_types"
    );
    // The newer layout's rope parameters, scaled.
    assert_eq!(
        refused_field(&with(
            "rope_parameters",
            json!({"rope_type": "yarn", "rope_theta": 1e6, "factor": 4.0})
        )),
        "rope_parameters"
    );
    // More positions than the engine supports (the RoPE table is built for all of them).
    // Two RoPE bases that disagree.
    assert_eq!(
        refused_field(&with(
            "rope_parameters",
            json!({"rope_type": "default", "rope_theta": 10_000.0})
        )),
        "rope_theta"
    );
    assert!(matches!(
        Qwen3Config::parse("not json"),
        Err(ModelError::Config { .. })
    ));
}
