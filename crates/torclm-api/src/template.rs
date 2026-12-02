//! The chat template: a conversation rendered to the prompt text, by the model's own Jinja
//! template.
//!
//! The template ships with the model (`chat_template.jinja`, or the `chat_template` entry of
//! `tokenizer_config.json`) and is the only authority on the prompt format, so it is executed,
//! not re-implemented. The engine is `minijinja`, set up like the reference implementation's
//! Jinja environment: `trim_blocks` and `lstrip_blocks` on, Python string methods
//! (`split`, `strip`, `startswith`, ...) through `minijinja-contrib`, a `tojson` filter that
//! writes what Python's `json.dumps` writes, and the `raise_exception` function.
//!
//! A template that needs anything else (an unknown method, filter, function or test) fails with
//! [`ApiError::TemplateFeature`] naming it. A prompt is never rendered with a feature silently
//! missing. An undefined variable is an error when printed, iterated or
//! indexed, and allowed only where the template tests it (`is defined`, or a plain `if`).
//!
//! # Control tokens in user text
//!
//! The template pastes message text into the prompt as is, and the tokenizer then recognises
//! control tokens anywhere in the prompt. A user who types the text of a control token (for
//! example the start-of-turn marker) therefore produces that token, in this engine and in the
//! reference implementation alike. This is a known property of the format, kept on purpose for
//! now so that the ids match the reference; whether the server escapes such text is decided
//! later.
//!
//! # `tojson` and numbers
//!
//! `tojson` writes `", "` and `": "` separators, keeps the key order, and leaves non-ASCII
//! characters as they are (`ensure_ascii=False`), as the reference does. Integers and ordinary
//! floats print the same as Python's; the exponent form of very large or small floats
//! (`1e+21` in Python, `1e21` here) is the one known difference.

use std::error::Error as _;
use std::path::Path;

use minijinja::syntax::SyntaxConfig;
use minijinja::value::{Serde, Value};
use minijinja::{Environment, ErrorKind, UndefinedBehavior};
use serde::{Deserialize, Serialize};
use serde_json::ser::{Formatter, Serializer};

use crate::error::ApiError;

/// One message of a conversation.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct Message {
    /// `system`, `user`, `assistant` or `tool`.
    pub role: String,
    /// The text of the message.
    pub content: String,
    /// The model's reasoning of an assistant turn, when kept apart from `content`.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub reasoning_content: Option<String>,
    /// The function calls of an assistant turn, as JSON.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub tool_calls: Option<serde_json::Value>,
}

/// What the caller asks of the template besides the messages.
#[derive(Debug, Clone, Default, PartialEq, Serialize, Deserialize)]
pub struct RenderOptions {
    /// End the prompt with the start of an assistant turn.
    pub add_generation_prompt: bool,
    /// The template's thinking switch. `None` leaves the variable undefined, as when the caller
    /// does not pass it.
    #[serde(default)]
    pub enable_thinking: Option<bool>,
    /// The function definitions the model may call, as JSON.
    #[serde(default)]
    pub tools: Option<serde_json::Value>,
}

/// A compiled chat template.
pub struct ChatTemplate {
    env: Environment<'static>,
}

const TEMPLATE_NAME: &str = "chat";

impl ChatTemplate {
    /// Loads the template of a model folder: `chat_template.jinja` when present, otherwise the
    /// `chat_template` string of `tokenizer_config.json`.
    pub fn from_dir(dir: &Path) -> Result<ChatTemplate, ApiError> {
        let jinja = dir.join("chat_template.jinja");
        if jinja.is_file() {
            let source = std::fs::read_to_string(&jinja).map_err(|source| ApiError::Io {
                path: jinja,
                source,
            })?;
            return ChatTemplate::from_source(&source);
        }
        let config = dir.join("tokenizer_config.json");
        let text = std::fs::read_to_string(&config).map_err(|source| ApiError::Io {
            path: config.clone(),
            source,
        })?;
        let json: serde_json::Value =
            serde_json::from_str(&text).map_err(|source| ApiError::Json {
                path: config.clone(),
                source,
            })?;
        match json.get("chat_template") {
            Some(serde_json::Value::String(source)) => ChatTemplate::from_source(source),
            Some(serde_json::Value::Array(_)) => Err(ApiError::TemplateFeature {
                feature: "several named chat templates".to_owned(),
            }),
            _ => Err(ApiError::MissingChatTemplate(dir.to_path_buf())),
        }
    }

    /// Compiles a template from its source text.
    pub fn from_source(source: &str) -> Result<ChatTemplate, ApiError> {
        let mut env = Environment::new();
        env.set_undefined_behavior(UndefinedBehavior::SemiStrict);
        env.set_syntax(
            SyntaxConfig::builder()
                .trim_blocks(true)
                .lstrip_blocks(true)
                .build()
                .map_err(map_error)?,
        );
        env.set_unknown_method_callback(minijinja_contrib::pycompat::unknown_method_callback);
        env.add_filter("tojson", tojson);
        env.add_function("raise_exception", raise_exception);
        env.add_template_owned(TEMPLATE_NAME, source.to_owned())
            .map_err(map_error)?;
        Ok(ChatTemplate { env })
    }

    /// Renders the prompt of a conversation.
    pub fn render(
        &self,
        messages: &[Message],
        options: &RenderOptions,
    ) -> Result<String, ApiError> {
        let mut context = serde_json::Map::new();
        context.insert("messages".into(), to_json(messages)?);
        context.insert(
            "add_generation_prompt".into(),
            options.add_generation_prompt.into(),
        );
        if let Some(enable_thinking) = options.enable_thinking {
            context.insert("enable_thinking".into(), enable_thinking.into());
        }
        // The reference always passes `tools` (as none when absent), and templates test it
        // with a bare `if tools`, which a strict environment refuses on an undefined name.
        context.insert(
            "tools".into(),
            options.tools.clone().unwrap_or(serde_json::Value::Null),
        );
        let template = self.env.get_template(TEMPLATE_NAME).map_err(map_error)?;
        template
            .render(Value::from(Serde(&context)))
            .map_err(map_error)
    }
}

fn to_json<T: Serialize + ?Sized>(value: &T) -> Result<serde_json::Value, ApiError> {
    serde_json::to_value(value).map_err(|e| ApiError::Template(e.to_string()))
}

/// The error a template raises with `raise_exception`, carried as the source of a Jinja error so
/// it can be told apart from a failure of the template itself.
#[derive(Debug)]
struct Raised(String);

impl std::fmt::Display for Raised {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str(&self.0)
    }
}

impl std::error::Error for Raised {}

fn raise_exception(message: String) -> Result<Value, minijinja::Error> {
    Err(
        minijinja::Error::new(ErrorKind::InvalidOperation, "raise_exception")
            .with_source(Raised(message)),
    )
}

/// Python's `json.dumps(value, ensure_ascii=False)` as the reference's `tojson` calls it.
fn tojson(value: Value) -> Result<String, minijinja::Error> {
    let mut out = Vec::new();
    let mut serializer = Serializer::with_formatter(&mut out, PythonFormatter);
    value
        .serialize(&mut serializer)
        .map_err(|e| minijinja::Error::new(ErrorKind::BadSerialization, e.to_string()))?;
    String::from_utf8(out)
        .map_err(|e| minijinja::Error::new(ErrorKind::BadSerialization, e.to_string()))
}

/// Compact JSON with Python's default separators: `", "` between items, `": "` after keys.
struct PythonFormatter;

impl Formatter for PythonFormatter {
    fn begin_array_value<W: ?Sized + std::io::Write>(
        &mut self,
        writer: &mut W,
        first: bool,
    ) -> std::io::Result<()> {
        if first {
            Ok(())
        } else {
            writer.write_all(b", ")
        }
    }

    fn begin_object_key<W: ?Sized + std::io::Write>(
        &mut self,
        writer: &mut W,
        first: bool,
    ) -> std::io::Result<()> {
        if first {
            Ok(())
        } else {
            writer.write_all(b", ")
        }
    }

    fn begin_object_value<W: ?Sized + std::io::Write>(
        &mut self,
        writer: &mut W,
    ) -> std::io::Result<()> {
        writer.write_all(b": ")
    }
}

/// Sorts a Jinja error into the engine's errors: unsupported features, the template's own
/// refusal, or a plain template failure.
fn map_error(error: minijinja::Error) -> ApiError {
    let mut source = error.source();
    while let Some(cause) = source {
        if let Some(Raised(message)) = cause.downcast_ref::<Raised>() {
            return ApiError::TemplateRaised(message.clone());
        }
        source = cause.source();
    }
    let detail = error.detail().unwrap_or_default();
    let named = |what: &str| ApiError::TemplateFeature {
        feature: format!("{what} {}", unsupported_name(detail)),
    };
    match error.kind() {
        ErrorKind::UnknownMethod => named("method"),
        ErrorKind::UnknownFilter => named("filter"),
        ErrorKind::UnknownFunction => named("function"),
        ErrorKind::UnknownTest => named("test"),
        _ => ApiError::Template(format!("{error:#}")),
    }
}

/// The name in an "unknown ..." error detail such as `string has no method named foo` or
/// `filter foo is unknown`; the whole detail when it has no recognisable shape.
fn unsupported_name(detail: &str) -> String {
    if let Some((_, name)) = detail.rsplit_once(" named ") {
        return name.trim().to_owned();
    }
    detail.to_owned()
}
