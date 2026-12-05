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
