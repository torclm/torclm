//! `torclm tokenize <model-dir> --messages <file.json>`: the prompt a conversation becomes and
//! its token ids.

use std::path::Path;

use torclm_api::{ChatTemplate, Message, RenderOptions, Tokenizer};

use crate::error::CliError;

/// What the command was asked for besides the folder and the messages file.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct Options {
    /// End the prompt with the start of an assistant turn.
    pub generation_prompt: bool,
    /// The template's thinking switch; `None` leaves it unset.
    pub thinking: Option<bool>,
}

/// The messages in a JSON text: an array of messages, or an object with a `messages` array (the
/// other keys, such as an oracle's options, are ignored).
pub fn parse_messages(text: &str) -> Result<Vec<Message>, CliError> {
    let json: serde_json::Value = serde_json::from_str(text)
        .map_err(|e| CliError::failed(format!("the messages file is not JSON: {e}")))?;
    let messages = match json {
        serde_json::Value::Object(mut object) => object.remove("messages").ok_or_else(|| {
            CliError::failed("the messages file is an object without a `messages` array")
        })?,
        other => other,
    };
    serde_json::from_value(messages).map_err(|e| {
        CliError::failed(format!(
            "the messages must be a list of {{\"role\": ..., \"content\": ...}}: {e}"
        ))
    })
}

/// Runs the command.
pub fn run(dir: &Path, messages_file: &Path, options: Options) -> Result<(), CliError> {
    let text = std::fs::read_to_string(messages_file)
        .map_err(|e| CliError::failed(format!("{}: {e}", messages_file.display())))?;
    let messages = parse_messages(&text)?;
    let template = ChatTemplate::from_dir(dir)?;
    let tokenizer = Tokenizer::from_dir(dir)?;
    let prompt = template.render(
        &messages,
        &RenderOptions {
            add_generation_prompt: options.generation_prompt,
            enable_thinking: options.thinking,
            tools: None,
        },
    )?;
    // The prompt already carries its control tokens.
    let ids = tokenizer.encode(&prompt, false)?;
    println!("tokens: {}", ids.len());
    println!("ids: {ids:?}");
    println!("text:");
    println!("{prompt}");
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn messages_come_from_an_array_or_an_object() {
        let array = r#"[{"role":"user","content":"hi"}]"#;
        let object = r#"{"id":"x","messages":[{"role":"user","content":"hi"}],"options":{}}"#;
        assert_eq!(
            parse_messages(array).unwrap(),
            parse_messages(object).unwrap()
        );
        assert_eq!(parse_messages(array).unwrap()[0].content, "hi");
    }

    #[test]
    fn bad_messages_are_errors() {
        for bad in ["", "{", r#"{"id":1}"#, r#"[{"role":"user"}]"#, "3"] {
            assert_eq!(parse_messages(bad).unwrap_err().exit_code(), 1, "{bad}");
        }
    }
}
