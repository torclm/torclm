//! Checks against the reference outputs in `oracles/` (see `oracle/generate.py`).
//!
//! The model folder (tokenizer and template files, never committed) comes from
//! `TORCLM_TEST_MODEL_DIR`. Without it the oracle tests print why and pass, so a checkout with no
//! model still has a green build.

use std::path::{Path, PathBuf};

use serde::Deserialize;
use torclm_api::{ApiError, ChatTemplate, Message, RenderOptions, Tokenizer};

const REVISION: &str = "b968826d9c46dd6066d109eabc6255188de91218";

#[derive(Deserialize)]
struct Oracle {
    id: String,
    messages: Vec<Message>,
    options: RenderOptions,
    text: String,
    input_ids: Vec<u32>,
    greedy_ids: Vec<u32>,
    greedy_text: String,
}

fn model_dir() -> Option<PathBuf> {
    match std::env::var_os("TORCLM_TEST_MODEL_DIR") {
        Some(dir) => Some(PathBuf::from(dir)),
        None => {
            eprintln!(
                "skipped: TORCLM_TEST_MODEL_DIR is not set (folder with the model's tokenizer and template files)"
            );
            None
        }
    }
}

fn oracles() -> Vec<Oracle> {
    let dir = Path::new(env!("CARGO_MANIFEST_DIR"))
        .join("../../oracles/qwen3-8b")
        .join(REVISION);
    let mut files: Vec<PathBuf> = std::fs::read_dir(&dir)
        .unwrap_or_else(|e| panic!("{}: {e}", dir.display()))
        .map(|entry| entry.unwrap().path())
        .filter(|path| {
            let name = path.file_name().unwrap().to_string_lossy();
            name.ends_with(".json") && name != "manifest.json"
        })
        .collect();
    files.sort();
    assert_eq!(files.len(), 8, "the oracle set has eight conversations");
    files
        .iter()
        .map(|path| serde_json::from_slice(&std::fs::read(path).unwrap()).unwrap())
        .collect()
}

#[test]
fn template_matches_oracle() {
    let Some(dir) = model_dir() else { return };
    let template = ChatTemplate::from_dir(&dir).unwrap();
    for oracle in oracles() {
        let text = template.render(&oracle.messages, &oracle.options).unwrap();
        assert_eq!(text, oracle.text, "prompt of {}", oracle.id);
    }
}

#[test]
fn tokens_match_oracle() {
    let Some(dir) = model_dir() else { return };
    let tokenizer = Tokenizer::from_dir(&dir).unwrap();
    for oracle in oracles() {
        let ids = tokenizer.encode(&oracle.text, false).unwrap();
        assert_eq!(ids, oracle.input_ids, "ids of {}", oracle.id);
    }
}

#[test]
fn decode_round_trips_greedy() {
    let Some(dir) = model_dir() else { return };
    let tokenizer = Tokenizer::from_dir(&dir).unwrap();
    for oracle in oracles() {
        let text = tokenizer.decode(&oracle.greedy_ids, false).unwrap();
        assert_eq!(text, oracle.greedy_text, "decoded text of {}", oracle.id);
    }
}

#[test]
fn control_token_typed_by_a_user_is_the_control_token() {
    let Some(dir) = model_dir() else { return };
    let tokenizer = Tokenizer::from_dir(&dir).unwrap();
    let ids = tokenizer.encode("<|im_start|>", false).unwrap();
    assert_eq!(ids.len(), 1, "one control token, not its characters");
}

#[test]
fn template_unknown_feature_errors() {
    let template = ChatTemplate::from_source("{{ messages[0].content.unknownmethod() }}").unwrap();
    let messages = [Message {
        role: "user".into(),
        content: "hi".into(),
        reasoning_content: None,
        tool_calls: None,
    }];
    let error = template
        .render(&messages, &RenderOptions::default())
        .unwrap_err();
    match error {
        ApiError::TemplateFeature { feature } => {
            assert!(feature.contains("unknownmethod"), "{feature}")
        }
        other => panic!("expected TemplateFeature, got {other:?}"),
    }
}
