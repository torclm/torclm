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
