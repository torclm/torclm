//! The streaming decoder against the whole-text decode, on real model files.
//!
//! Needs `TORCLM_TEST_MODEL_DIR` (see `oracle.rs`); without it the tests print why and pass.

use std::path::{Path, PathBuf};
use std::sync::Arc;

use serde::Deserialize;
use torclm_api::Tokenizer;

const REVISION: &str = "b968826d9c46dd6066d109eabc6255188de91218";
/// `<|im_end|>` in Qwen3's vocabulary.
const IM_END: u32 = 151645;

#[derive(Deserialize)]
struct Oracle {
    greedy_ids: Vec<u32>,
}

fn tokenizer() -> Option<Arc<Tokenizer>> {
    let Some(dir) = std::env::var_os("TORCLM_TEST_MODEL_DIR") else {
        eprintln!("skipped: TORCLM_TEST_MODEL_DIR is not set");
        return None;
    };
    Some(Arc::new(Tokenizer::from_dir(&PathBuf::from(dir)).unwrap()))
}

fn oracle(name: &str) -> Oracle {
    let path = Path::new(env!("CARGO_MANIFEST_DIR"))
        .join("../../oracles/qwen3-8b")
        .join(REVISION)
        .join(name);
    serde_json::from_slice(&std::fs::read(path).unwrap()).unwrap()
}

#[test]
fn text_stream_equals_whole_decode() {
    let Some(tok) = tokenizer() else { return };
    for name in ["07-french-chinese.json", "08-code-emoji-literal.json"] {
        let ids = oracle(name).greedy_ids;
        let mut stream = tok.text_stream(true);
        let mut text = String::new();
        for &id in &ids {
            text += &stream.push(id).unwrap();
        }
        assert_eq!(text, tok.decode(&ids, true).unwrap(), "{name}");
    }
}

#[test]
fn text_stream_holds_split_characters() {
    let Some(tok) = tokenizer() else { return };
    // Emoji and Chinese text split over several byte-level tokens.
    let text = "Bonjour 你好 😀🚀 fin";
    let ids = tok.encode(text, false).unwrap();
    let mut stream = tok.text_stream(true);
    let mut out = String::new();
    for id in ids {
        let piece = stream.push(id).unwrap();
        assert!(!piece.contains('\u{FFFD}'), "piece {piece:?}");
        out += &piece;
    }
    assert_eq!(out, text);
    for name in ["07-french-chinese.json", "08-code-emoji-literal.json"] {
        let mut stream = tok.text_stream(true);
        for id in oracle(name).greedy_ids {
            assert!(!stream.push(id).unwrap().contains('\u{FFFD}'));
        }
    }
}

#[test]
fn eos_text_is_not_emitted() {
    let Some(tok) = tokenizer() else { return };
    let mut stream = tok.text_stream(true);
    let ids = tok.encode("Hello", false).unwrap();
    for id in ids {
        stream.push(id).unwrap();
    }
    assert_eq!(stream.push(IM_END).unwrap(), "");
}

/// The GPT-2 byte-to-character map of byte-level BPE vocabularies.
fn byte_char(byte: u8) -> char {
    let printable =
        |b: u32| (33..=126).contains(&b) || (161..=172).contains(&b) || (174..=255).contains(&b);
    if printable(byte.into()) {
        return char::from(byte);
    }
    let rank = (0..byte as u32).filter(|&b| !printable(b)).count() as u32;
    char::from_u32(256 + rank).unwrap()
}

#[test]
fn a_split_emoji_is_held_until_its_last_byte() {
    let Some(dir) = std::env::var_os("TORCLM_TEST_MODEL_DIR") else {
        eprintln!("skipped: TORCLM_TEST_MODEL_DIR is not set");
        return;
    };
    let raw = tokenizers::Tokenizer::from_file(PathBuf::from(&dir).join("tokenizer.json")).unwrap();
    let ids: Vec<u32> = "😀"
        .bytes()
        .map(|b| {
            raw.token_to_id(&byte_char(b).to_string())
                .expect("byte-level token")
        })
        .collect();
    assert_eq!(ids.len(), 4);
    let tok = tokenizer().unwrap();
    let mut stream = tok.text_stream(true);
    for &id in &ids[..3] {
        assert_eq!(stream.push(id).unwrap(), "");
    }
    assert_eq!(stream.push(ids[3]).unwrap(), "😀");

    // Cut after two bytes: nothing is ever shown for the incomplete character.
    let mut cut = tok.text_stream(true);
    for &id in &ids[..2] {
        assert_eq!(cut.push(id).unwrap(), "");
    }
}
