//! Reading the stop tokens of a model folder.

use std::fs;

use torclm_model::ModelError;
use torclm_model::generation::eos_ids;

#[test]
fn eos_ids_from_both_files() {
    let dir = tempfile::tempdir().unwrap();
    fs::write(
        dir.path().join("generation_config.json"),
        r#"{"eos_token_id": [151645, 151643]}"#,
    )
    .unwrap();
    fs::write(
        dir.path().join("config.json"),
        r#"{"eos_token_id": 151645}"#,
    )
    .unwrap();
    assert_eq!(eos_ids(dir.path()).unwrap(), vec![151_643, 151_645]);
}

#[test]
fn one_file_is_enough_and_none_is_refused() {
    let dir = tempfile::tempdir().unwrap();
    assert!(matches!(
        eos_ids(dir.path()),
        Err(ModelError::Generation { .. })
    ));
    fs::write(dir.path().join("config.json"), r#"{"eos_token_id": 7}"#).unwrap();
    assert_eq!(eos_ids(dir.path()).unwrap(), vec![7]);
}

#[test]
fn a_damaged_id_is_refused_naming_the_file() {
    let dir = tempfile::tempdir().unwrap();
    fs::write(
        dir.path().join("config.json"),
        r#"{"eos_token_id": "stop"}"#,
    )
    .unwrap();
    let error = eos_ids(dir.path()).unwrap_err().to_string();
    assert!(
        error.contains("config.json") && error.contains("not a token id"),
        "{error}"
    );
    fs::write(dir.path().join("config.json"), r#"{"eos_token_id": -1}"#).unwrap();
    assert!(eos_ids(dir.path()).is_err());
}

#[test]
fn sampling_defaults_from_the_checkpoint() {
    use torclm_model::generation::{SamplingDefaults, sampling_defaults};
    let dir = tempfile::tempdir().unwrap();
    // No file: nothing to default to.
    assert_eq!(sampling_defaults(dir.path()).unwrap(), None);
    fs::write(
        dir.path().join("generation_config.json"),
        r#"{"do_sample": true, "temperature": 0.6, "top_k": 20, "top_p": 0.95}"#,
    )
    .unwrap();
    assert_eq!(
        sampling_defaults(dir.path()).unwrap(),
        Some(SamplingDefaults {
            temperature: 0.6,
            top_k: 20,
            top_p: 0.95,
            presence_penalty: 0.0,
            frequency_penalty: 0.0,
        })
    );
    // do_sample absent or false: None.
    fs::write(
        dir.path().join("generation_config.json"),
        r#"{"temperature": 0.6, "top_k": 20}"#,
    )
    .unwrap();
    assert_eq!(sampling_defaults(dir.path()).unwrap(), None);
    fs::write(
        dir.path().join("generation_config.json"),
        r#"{"do_sample": false, "temperature": 0.6}"#,
    )
    .unwrap();
    assert_eq!(sampling_defaults(dir.path()).unwrap(), None);
    // A missing field takes its neutral value.
    fs::write(
        dir.path().join("generation_config.json"),
        r#"{"do_sample": true, "temperature": 0.7}"#,
    )
    .unwrap();
    assert_eq!(
        sampling_defaults(dir.path()).unwrap(),
        Some(SamplingDefaults {
            temperature: 0.7,
            top_k: 0,
            top_p: 1.0,
            presence_penalty: 0.0,
            frequency_penalty: 0.0,
        })
    );
}

#[test]
fn damaged_sampling_fields_are_refused_naming_the_file() {
    use torclm_model::generation::sampling_defaults;
    let dir = tempfile::tempdir().unwrap();
    fs::write(
        dir.path().join("generation_config.json"),
        r#"{"do_sample": true, "top_k": -3}"#,
    )
    .unwrap();
    let error = sampling_defaults(dir.path()).unwrap_err().to_string();
    assert!(
        error.contains("generation_config.json") && error.contains("top_k"),
        "{error}"
    );
    fs::write(
        dir.path().join("generation_config.json"),
        r#"{"do_sample": true, "temperature": "hot"}"#,
    )
    .unwrap();
    assert!(sampling_defaults(dir.path()).is_err());
    for bad in [
        r#""temperature": 3.0"#,
        r#""temperature": -1"#,
        r#""top_p": 0"#,
        r#""top_p": 1.5"#,
    ] {
        fs::write(
            dir.path().join("generation_config.json"),
            format!(r#"{{"do_sample": true, {bad}}}"#),
        )
        .unwrap();
        let error = sampling_defaults(dir.path()).unwrap_err().to_string();
        assert!(error.contains("generation_config.json"), "{error}");
    }
}
