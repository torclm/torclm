//! The prompts of a chosen length the speed checks use (`sized_prompt`), on the real tokenizer and
//! template: `oracles/` `02-long-text`'s user message repeated and cut at a word.
//!
//! The model folder (tokenizer and template files, never committed) comes from
//! `TORCLM_TEST_MODEL_DIR`. Without it the test prints why and passes, as `tests/oracle.rs` does.

use std::path::{Path, PathBuf};

use serde::Deserialize;
use torclm_api::{ApiError, ChatTemplate, Message, RenderOptions, Tokenizer, sized_prompt};

const REVISION: &str = "b968826d9c46dd6066d109eabc6255188de91218";

#[derive(Deserialize)]
struct Oracle {
    messages: Vec<Message>,
    options: RenderOptions,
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

fn long_text() -> Oracle {
    let path = Path::new(env!("CARGO_MANIFEST_DIR"))
        .join("../../oracles/qwen3-8b")
        .join(REVISION)
        .join("02-long-text.json");
    serde_json::from_slice(&std::fs::read(&path).unwrap()).unwrap()
}

#[test]
fn prompt_4000_builder() {
    let Some(dir) = model_dir() else { return };
    let template = ChatTemplate::from_dir(&dir).unwrap();
    let tokenizer = Tokenizer::from_dir(&dir).unwrap();
    let oracle = long_text();
    let message = &oracle.messages[0];
    for range in [4000..=4050, 1000..=1050] {
        let prompt = sized_prompt(
            &template,
            &tokenizer,
            message,
            &oracle.options,
            range.clone(),
        )
        .unwrap();
        println!("{range:?}: {} tokens", prompt.ids.len());
        assert!(
            range.contains(&prompt.ids.len()),
            "{} ids",
            prompt.ids.len()
        );
        // The ids are the rendered conversation's.
        let one = Message {
            content: prompt.content.clone(),
            ..message.clone()
        };
        let text = template.render(&[one], &oracle.options).unwrap();
        assert_eq!(tokenizer.encode(&text, false).unwrap(), prompt.ids);
        // The original message repeated, cut after a whole word.
        let repeated = [message.content.as_str(); 8].join("\n\n");
        assert!(repeated.starts_with(&prompt.content));
        let next = repeated[prompt.content.len()..].chars().next();
        assert!(next.is_some_and(char::is_whitespace), "cut inside a word");
        assert!(!prompt.content.ends_with(char::is_whitespace));
    }
}

#[test]
fn sized_prompt_refuses_what_it_cannot_make() {
    let Some(dir) = model_dir() else { return };
    let template = ChatTemplate::from_dir(&dir).unwrap();
    let tokenizer = Tokenizer::from_dir(&dir).unwrap();
    let oracle = long_text();
    let blank = Message {
        content: " \n ".into(),
        ..oracle.messages[0].clone()
    };
    let refused = sized_prompt(&template, &tokenizer, &blank, &oracle.options, 100..=200);
    assert!(matches!(refused, Err(ApiError::PromptLength(_))));
    // No word adds zero tokens: an empty range is never met.
    let refused = sized_prompt(
        &template,
        &tokenizer,
        &oracle.messages[0],
        &oracle.options,
        std::ops::RangeInclusive::new(2000, 1999),
    );
    assert!(matches!(refused, Err(ApiError::PromptLength(_))));
}
