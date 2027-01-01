//! The registry picks a family from the `architectures` of `config.json`, and refuses what no
//! family handles, saying which ones it does.

use torclm_model::ModelError;

fn folder(config: &str) -> tempfile::TempDir {
    let dir = tempfile::tempdir().unwrap();
    std::fs::write(dir.path().join("config.json"), config).unwrap();
    dir
}

#[test]
fn families_open_refuses_unknown_architecture() {
    let dir = folder(r#"{"architectures": ["LlamaForCausalLM"]}"#);
    match torclm_families::open(dir.path()) {
        Err(ModelError::UnsupportedArchitecture { found, supported }) => {
            assert_eq!(found, ["LlamaForCausalLM"]);
            assert_eq!(supported, ["Qwen3ForCausalLM"]);
        }
        Err(other) => panic!("{other}"),
        Ok(_) => panic!("an unknown architecture was opened"),
    }
}

#[test]
fn families_open_reads_the_family_config() {
    let config = include_str!("../../qwen3/tests/fixtures/config.json");
    let family = torclm_families::open(folder(config).path()).unwrap();
    assert_eq!(family.shape().layers, 36);
    assert_eq!(family.state_spec().bytes_per_token(), 147_456);
    let fp8 = family.state_spec().with_kv(torclm_model::KvDtype::Fp8E4m3);
    assert_eq!(fp8.bytes_per_token(), 76_032);

    // Tied embeddings open: the head reads the embedding table.
    let tied = config.replace(
        "\"tie_word_embeddings\": false",
        "\"tie_word_embeddings\": true",
    );
    assert!(
        torclm_families::open(folder(&tied).path())
            .unwrap()
            .tied_embeddings()
    );
    // The family's own refusals come through the registry.
    let bad = config.replace(
        "\"tie_word_embeddings\": false",
        "\"tie_word_embeddings\": \"yes\"",
    );
    assert!(matches!(
        torclm_families::open(folder(&bad).path()),
        Err(ModelError::Config { field, .. }) if field == "tie_word_embeddings"
    ));
}

#[test]
fn families_open_refuses_a_config_without_architectures() {
    for config in [
        r#"{}"#,
        r#"{"architectures": "Qwen3ForCausalLM"}"#,
        "not json",
    ] {
        assert!(
            matches!(
                torclm_families::open(folder(config).path()),
                Err(ModelError::Config { .. })
            ),
            "{config}"
        );
    }
    let empty = tempfile::tempdir().unwrap();
    assert!(matches!(
        torclm_families::open(empty.path()),
        Err(ModelError::Load(_))
    ));
}

#[test]
fn families_open_with_overrides_turns_yarn_on() {
    let config = include_str!("../../qwen3/tests/fixtures/config.json");
    let dir = folder(config);
    let plain = torclm_families::open(dir.path()).unwrap();
    assert_eq!(plain.shape().max_positions, 40_960);
    assert!(plain.yarn().is_none());
    assert!(
        plain
            .context_hint(131_072)
            .unwrap()
            .contains("--hf-overrides")
    );
    let recipe = torclm_model::HfOverrides::parse(
        r#"{"max_position_embeddings":131072,"rope_parameters":{"rope_type":"yarn","factor":4.0,"original_max_position_embeddings":32768}}"#,
    )
    .unwrap();
    let yarn = torclm_families::open_with(dir.path(), &recipe).unwrap();
    assert_eq!(yarn.shape().max_positions, 131_072);
    assert_eq!(yarn.yarn().unwrap().factor, 4.0);
    assert!(yarn.position_note().unwrap().contains("YaRN"));
    assert_eq!(yarn.context_hint(200_000), None);
}

/// 0.9.0 W16 guard: the engine self-description (`torclm-server`'s `describe.rs`) still writes
/// `model.kind: "dense-decoder"`, `tasks: ["chat"]` and `mlp.kind: "swiglu"` as constants, true
/// of the dense decoder families registered today. A new family (MoE, hybrid attention, an
/// embedder or a reranker, 0.11.0) fails here until the description derives those fields from it.
#[test]
fn describe_constants_match_the_registered_families() {
    assert_eq!(
        torclm_families::supported(),
        vec!["Qwen3ForCausalLM".to_string()],
        "a family was added: derive model.kind, tasks and mlp.kind in the engine description \
         (crates/torclm-server/src/describe.rs) before updating this list"
    );
}
