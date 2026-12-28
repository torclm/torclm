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

/// vLLM's Qwen3 long-context recipe, as `--hf-overrides` gives it.
const RECIPE: &str = r#"{"max_position_embeddings":131072,"rope_parameters":{"rope_type":"yarn","factor":4.0,"original_max_position_embeddings":32768}}"#;

fn overrides(text: &str) -> torclm_model::HfOverrides {
    torclm_model::HfOverrides::parse(text).unwrap()
}

#[test]
fn yarn_comes_from_the_overrides_and_moves_the_positions() {
    let plain = Qwen3Config::parse(FIXTURE).unwrap();
    assert_eq!(plain.yarn(), None);
    assert_eq!(
        Qwen3Config::parse_with(FIXTURE, &torclm_model::HfOverrides::default()).unwrap(),
        plain,
        "no overrides: the configuration as it is"
    );
    let four = Qwen3Config::parse_with(FIXTURE, &overrides(RECIPE)).unwrap();
    let yarn = four.yarn().unwrap();
    assert_eq!((yarn.factor, yarn.original_positions), (4.0, 32_768));
    assert_eq!(four.positions(), 131_072);
    assert_eq!(four.shape().max_positions, 131_072);
    assert_eq!(
        four.max_position_embeddings, 40_960,
        "the checkpoint's own value"
    );
    assert!(
        four.positions_note()
            .unwrap()
            .contains("131072 with YaRN (factor 4")
    );
    // Factor 2 without max_position_embeddings: 32,768 x 2, not capped by the model's 40,960.
    let two = Qwen3Config::parse_with(
        FIXTURE,
        &overrides(r#"{"rope_scaling":{"rope_type":"yarn","factor":2.0,"original_max_position_embeddings":32768}}"#),
    )
    .unwrap();
    assert_eq!(two.positions(), 65_536);
    // A shorter overridden max_position_embeddings caps them.
    let capped = Qwen3Config::parse_with(
        FIXTURE,
        &overrides(r#"{"rope_parameters":{"rope_type":"yarn","factor":4.0,"original_max_position_embeddings":32768},"max_position_embeddings":100000}"#),
    )
    .unwrap();
    assert_eq!(capped.positions(), 100_000);
    // The YaRN table is the configuration's.
    let positions = [0usize, 1, 131_071];
    assert_eq!(
        four.rope_table(&positions),
        torclm_reference::ops::rope_table_with(128, 1e6, Some(&yarn), &positions)
    );
    assert_eq!(
        plain.rope_table(&positions),
        torclm_reference::ops::rope_table(128, 1e6, &positions)
    );
}

#[test]
fn the_overrides_rope_theta_must_be_the_models() {
    let same = r#"{"rope_parameters":{"rope_type":"yarn","factor":4.0,"original_max_position_embeddings":32768,"rope_theta":1000000}}"#;
    assert!(Qwen3Config::parse_with(FIXTURE, &overrides(same)).is_ok());
    let other = same.replace("1000000", "10000");
    match Qwen3Config::parse_with(FIXTURE, &overrides(&other)) {
        Err(ModelError::Config { field, detail }) => {
            assert!(field.contains("rope_theta"), "{field}");
            assert!(detail.contains("1000000"), "{detail}");
        }
        other => panic!("expected a refusal, got {other:?}"),
    }
}

#[test]
fn yarn_in_config_json_is_refused_with_the_way_to_turn_it_on() {
    let json = with(
        "rope_scaling",
        json!({"rope_type": "yarn", "factor": 4.0, "original_max_position_embeddings": 32768}),
    );
    match Qwen3Config::parse(&json) {
        Err(ModelError::Config { field, detail }) => {
            assert_eq!(field, "rope_scaling");
            assert!(detail.contains("--hf-overrides"), "{detail}");
        }
        other => panic!("expected a refusal, got {other:?}"),
    }
}

#[test]
fn a_longer_context_is_never_given_yarn_but_the_hint_says_how() {
    let plain = Qwen3Config::parse(FIXTURE).unwrap();
    assert_eq!(plain.context_hint(40_960), None, "served without YaRN");
    let hint = plain.context_hint(131_072).unwrap();
    assert!(
        hint.contains(r#"--hf-overrides '{"rope_parameters":{"rope_type":"yarn","factor":4.0,"original_max_position_embeddings":32768},"max_position_embeddings":131072}'"#),
        "{hint}"
    );
    // The hint parses as the overrides it names.
    let json = hint.split('\'').nth(1).unwrap();
    let served = Qwen3Config::parse_with(FIXTURE, &overrides(json)).unwrap();
    assert_eq!(served.positions(), 131_072);
    // The smallest whole factor that reaches the context.
    assert!(
        plain
            .context_hint(50_000)
            .unwrap()
            .contains(r#""factor":2.0"#)
    );
    // Past 131,072 no override helps; with YaRN on, none is proposed.
    assert_eq!(plain.context_hint(131_073), None);
    let four = Qwen3Config::parse_with(FIXTURE, &overrides(RECIPE)).unwrap();
    assert_eq!(four.context_hint(200_000), None);
}

#[test]
fn given_rope_frequencies_are_for_checks_and_checked() {
    let c = Qwen3Config::parse_with(FIXTURE, &overrides(RECIPE)).unwrap();
    assert_eq!(c.given_rope_pos_freqs(), None);
    let mut freqs = torclm_reference::ops::rope_pos_freqs(128, 1e6);
    assert_eq!(
        c.with_rope_pos_freqs(&freqs)
            .unwrap()
            .rope_table(&[0, 131_071]),
        c.rope_table(&[0, 131_071]),
        "our own frequencies: the same table"
    );
    freqs[37] = f32::from_bits(freqs[37].to_bits() - 1);
    let given = c.with_rope_pos_freqs(&freqs).unwrap();
    // One FP32 step of one frequency flips a few hundred BF16 values over 131,072 positions.
    let far: Vec<usize> = (0..131_072).collect();
    assert_ne!(given.rope_table(&far), c.rope_table(&far));
    assert!(c.with_rope_pos_freqs(&freqs[..63]).is_err());
}

#[test]
fn yarn_outside_what_the_checks_cover_is_refused() {
    let yarn = |original: u64, factor: f64| {
        overrides(&format!(
            r#"{{"rope_parameters":{{"rope_type":"yarn","factor":{factor},"original_max_position_embeddings":{original}}}}}"#
        ))
    };
    let refused =
        |json: &str, o: &torclm_model::HfOverrides, says: &str| match Qwen3Config::parse_with(
            json, o,
        ) {
            Err(ModelError::Config { field, detail }) => {
                assert!(
                    field.contains(says) || detail.contains(says),
                    "{field}: {detail}"
                );
            }
            other => panic!("expected a refusal naming {says}, got {other:?}"),
        };
    // Another original length: the table is checked from 32,768 only.
    refused(
        FIXTURE,
        &yarn(40_960, 4.0),
        "original_max_position_embeddings",
    );
    refused(FIXTURE, &yarn(8_192, 2.0), "32768");
    // A factor that serves no more than the positions served without YaRN.
    refused(FIXTURE, &yarn(32_768, 1.1), "no more than the 40960");
    refused(FIXTURE, &yarn(32_768, 1.25), "no more than the 40960");
    assert_eq!(
        Qwen3Config::parse_with(FIXTURE, &yarn(32_768, 1.5))
            .unwrap()
            .positions(),
        49_152
    );
    // A checkpoint pretrained otherwise (Qwen3-4B 2507: 262,144 positions, θ 5,000,000): no
    // YaRN, and no hint proposing it.
    let native = with("max_position_embeddings", json!(262_144));
    refused(&native, &yarn(32_768, 4.0), "natively");
    assert_eq!(
        Qwen3Config::parse(&native).unwrap().context_hint(100_000),
        None
    );
    let mut other_theta = fixture();
    other_theta["rope_theta"] = json!(5_000_000.0);
    let other_theta = other_theta.to_string();
    refused(&other_theta, &yarn(32_768, 4.0), "rope_theta");
    assert_eq!(
        Qwen3Config::parse(&other_theta)
            .unwrap()
            .context_hint(100_000),
        None
    );
}

/// `fixtures/config-fp8-qwen.json` is the `config.json` of `Qwen/Qwen3-8B-FP8` at revision
/// `220b46e3b2180893580a4454f21f22d3ebb187d3`, and `fixtures/config-fp8-nvidia.json` that of
/// `nvidia/Qwen3-8B-FP8` at revision `2cebc4c89e25abc17668c81b01dceaf3d8b914d5`, both copied
/// unchanged (Apache License 2.0).
const FP8_QWEN: &str = include_str!("fixtures/config-fp8-qwen.json");
const FP8_NVIDIA: &str = include_str!("fixtures/config-fp8-nvidia.json");

/// `config` with the JSON pointer `pointer` (inside `quantization_config`) set to `value`.
fn quant_with(config: &str, pointer: &str, value: Value) -> String {
    let mut config: Value = serde_json::from_str(config).unwrap();
    *config
        .pointer_mut(&format!("/quantization_config{pointer}"))
        .unwrap() = value;
    config.to_string()
}

#[test]
fn fp8_block_config_is_read() {
    use torclm_model::{Family, WeightFormat};
    let config = Qwen3Config::parse(FP8_QWEN).unwrap();
    assert_eq!(config.weight_format, WeightFormat::Fp8Block128);
    assert!(!config.kv_cache_scales);
    // The same model otherwise.
    let bf16 = Qwen3Config::parse(FIXTURE).unwrap();
    assert_eq!(config.shape(), bf16.shape());
    let family = torclm_qwen3::Qwen3::new(config);
    assert_eq!(family.weight_format(), WeightFormat::Fp8Block128);
    // The scale grids the family uploads at bind: 11,776 FP32 cells a layer.
    assert_eq!(family.bound_bytes(), 1_695_744);
    assert_eq!(36 * 11_776 * 4, 1_695_744);
}

#[test]
fn modelopt_fp8_config_is_read() {
    use torclm_model::{Family, WeightFormat};
    let config = Qwen3Config::parse(FP8_NVIDIA).unwrap();
    assert_eq!(config.weight_format, WeightFormat::Fp8PerTensor);
    assert!(config.kv_cache_scales);
    assert_eq!(
        torclm_qwen3::Qwen3::new(config).bound_bytes(),
        1_695_744,
        "the same grids, each scalar repeated"
    );
}

#[test]
fn bf16_config_has_no_quantization() {
    use torclm_model::{Family, WeightFormat};
    let config = Qwen3Config::parse(FIXTURE).unwrap();
    assert_eq!(config.weight_format, WeightFormat::Bf16);
    assert!(!config.kv_cache_scales);
    assert_eq!(torclm_qwen3::Qwen3::new(config).bound_bytes(), 0);
    assert!(Qwen3Config::parse(&with("quantization_config", Value::Null)).is_ok());
}

#[test]
fn unsupported_quantization_is_refused_by_field() {
    let cases = [
        (
            // compressed-tensors is read for its NVFP4 format only: another (here none) is named.
            quant_with(FP8_QWEN, "/quant_method", json!("compressed-tensors")),
            "quantization_config.format",
            "compressed-tensors scheme missing",
        ),
        (
            quant_with(FP8_QWEN, "/fmt", json!("e5m2")),
            "quantization_config.fmt",
            "e5m2",
        ),
        (
            quant_with(FP8_QWEN, "/weight_block_size", json!([64, 64])),
            "quantization_config.weight_block_size",
            "[64,64]",
        ),
        (
            quant_with(FP8_QWEN, "/weight_block_size", json!([1, 128])),
            "quantization_config.weight_block_size",
            "[1,128]",
        ),
        (
            quant_with(FP8_NVIDIA, "/quant_algo", json!("W4A8_AWQ")),
            "quantization_config.quant_algo",
            "W4A8_AWQ",
        ),
        (
            quant_with(
                FP8_NVIDIA,
                "/config_groups/group_0/weights/num_bits",
                json!(4),
            ),
            "quantization_config.config_groups.group_0.weights.num_bits",
            "4",
        ),
        (
            quant_with(
                FP8_NVIDIA,
                "/config_groups/group_0/weights/type",
                json!("int"),
            ),
            "quantization_config.config_groups.group_0.weights.type",
            "int",
        ),
        (
            quant_with(
                FP8_NVIDIA,
                "/config_groups/group_0/weights/dynamic",
                json!(true),
            ),
            "quantization_config.config_groups.group_0.weights.dynamic",
            "true",
        ),
        (
            quant_with(
                FP8_NVIDIA,
                "/config_groups/group_0/input_activations/dynamic",
                json!(true),
            ),
            "quantization_config.config_groups.group_0.input_activations.dynamic",
            "true",
        ),
        (
            quant_with(
                FP8_NVIDIA,
                "/ignore",
                json!(["lm_head", "model.layers.0.mlp.down_proj"]),
            ),
            "quantization_config.ignore",
            "model.layers.0.mlp.down_proj",
        ),
        (
            quant_with(FP8_NVIDIA, "/kv_cache_scheme/num_bits", json!(4)),
            "quantization_config.kv_cache_scheme.num_bits",
            "4",
        ),
    ];
    for (json, field, value) in cases {
        let error = Qwen3Config::parse(&json).unwrap_err();
        let text = error.to_string();
        assert!(
            matches!(&error, ModelError::Config { field: f, .. } if f == field),
            "{field}: {text}"
        );
        assert!(text.contains(field) && text.contains(value), "{text}");
    }
    // A key this engine does not read is refused by name; a null one changes nothing.
    let extra = quant_with(FP8_QWEN, "", {
        let mut q: Value =
            serde_json::from_str::<Value>(FP8_QWEN).unwrap()["quantization_config"].clone();
        q["modules_to_not_convert"] = json!(["model.layers.0.mlp.down_proj"]);
        q
    });
    assert_eq!(
        refused_field(&extra),
        "quantization_config.modules_to_not_convert"
    );
    // Any activation scheme is accepted: it only matters to a runtime that quantizes the
    // activations, which this one does not.
    for scheme in ["dynamic", "static"] {
        let config = quant_with(FP8_QWEN, "/activation_scheme", json!(scheme));
        assert!(Qwen3Config::parse(&config).is_ok(), "{scheme}");
    }
    // No KV cache scheme: no KV cache scales expected.
    let no_kv = quant_with(FP8_NVIDIA, "/kv_cache_scheme", Value::Null);
    assert!(!Qwen3Config::parse(&no_kv).unwrap().kv_cache_scales);
}

#[test]
fn fp8_needs_whole_blocks() {
    // Every projection is made of 128 x 128 blocks: a width that is not refuses the format.
    let mut odd: Value = serde_json::from_str(FP8_QWEN).unwrap();
    odd["intermediate_size"] = json!(12_352);
    assert_eq!(refused_field(&odd.to_string()), "intermediate_size");
    // The same width is served in BF16.
    assert!(Qwen3Config::parse(&with("intermediate_size", json!(12_352))).is_ok());
}

#[test]
fn the_8b_pins_its_eagle3_drafter() {
    use torclm_model::Family;
    use torclm_qwen3::{QWEN3_8B_EAGLE3, Qwen3};
    let eight = Qwen3::new(Qwen3Config::parse(FIXTURE).unwrap());
    assert_eq!(eight.eagle3_drafter(), Some(QWEN3_8B_EAGLE3));
    assert_eq!(QWEN3_8B_EAGLE3.id, "RedHatAI/Qwen3-8B-speculator.eagle3");
    assert_eq!(
        QWEN3_8B_EAGLE3.revision,
        "1bd6def50bb39f63760358017b4ce070929a5fb7"
    );
    assert_eq!(
        QWEN3_8B_EAGLE3.sha256,
        "ca1fa9bba3eaa6a42848d6f7aede55ec0cc3a72e23381ee58afb8d594917a69a"
    );
    assert_eq!(eight.embedding_tensor(), Some("model.embed_tokens.weight"));
    // Another size pins none.
    let other = Qwen3::new(Qwen3Config::parse(&with("num_hidden_layers", json!(40))).unwrap());
    assert_eq!(other.eagle3_drafter(), None);
}
