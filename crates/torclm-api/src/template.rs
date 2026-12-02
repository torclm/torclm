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
//! # `tojson`
//!
//! `tojson` is written to produce what Python's `json.dumps(value, ensure_ascii=False)` produces:
//! `", "` and `": "` separators, the key order of the input, non-ASCII characters left as they
//! are, floats as Python's `repr` writes them (`1e-07`, `1e+16`, `5e-324`), and `NaN`,
//! `Infinity` and `-Infinity` for the values JSON has no number for. Its `indent`, `sort_keys`
//! and other arguments are not supported and fail with [`ApiError::TemplateFeature`].
//!
//! # What is proven
//!
//! Byte-exactness is proven only on the oracle set (`oracles/`, eight conversations rendered by
//! the reference). For any other template the engine relies on `minijinja` behaving like Jinja2
//! and on `minijinja-contrib` for Python's string, list and dict methods. Where they differ the
//! failure is loud, never a changed prompt: an unknown method, filter, function, test or
//! statement is [`ApiError::TemplateFeature`], an undefined variable is an error, and
//! `tojson` refuses what it does not implement. A difference that produces text without an error
//! is possible in principle (for example a method both implement with different edge cases)
//! and is only ruled out for the oracle set.

use std::error::Error as _;
use std::path::Path;

use minijinja::syntax::SyntaxConfig;
use minijinja::value::{Kwargs, Rest, Serde, Value, ValueKind};
use minijinja::{Environment, ErrorKind, UndefinedBehavior};
use serde::{Deserialize, Serialize};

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
fn tojson(value: Value, extra: Rest<Value>, options: Kwargs) -> Result<String, minijinja::Error> {
    if !extra.is_empty() || options.args().next().is_some() {
        return Err(unsupported("tojson arguments"));
    }
    let mut out = String::new();
    write_json(&value, &mut out)?;
    Ok(out)
}

fn write_json(value: &Value, out: &mut String) -> Result<(), minijinja::Error> {
    match value.kind() {
        ValueKind::None => out.push_str("null"),
        ValueKind::Bool => out.push_str(if value.is_true() { "true" } else { "false" }),
        ValueKind::Number => out.push_str(&number_json(value)?),
        ValueKind::String => out.push_str(&string_json(value.as_str().unwrap_or_default())),
        ValueKind::Seq => {
            out.push('[');
            for (i, item) in value.try_iter()?.enumerate() {
                if i > 0 {
                    out.push_str(", ");
                }
                write_json(&item, out)?;
            }
            out.push(']');
        }
        ValueKind::Map => {
            out.push('{');
            for (i, key) in value.try_iter()?.enumerate() {
                if i > 0 {
                    out.push_str(", ");
                }
                let name = match key.as_str() {
                    Some(name) => name.to_owned(),
                    None if key.is_integer() => number_json(&key)?,
                    None => return Err(unsupported("tojson of a map with a non-text key")),
                };
                out.push_str(&string_json(&name));
                out.push_str(": ");
                write_json(&value.get_item(&key)?, out)?;
            }
            out.push('}');
        }
        other => return Err(unsupported(&format!("tojson of a {other} value"))),
    }
    Ok(())
}

fn string_json(text: &str) -> String {
    // serde_json escapes exactly what Python does with `ensure_ascii=False`.
    serde_json::to_string(text).unwrap_or_default()
}

fn number_json(value: &Value) -> Result<String, minijinja::Error> {
    // `as_i64` also accepts whole floats (1e16), so integers are told apart first.
    if value.is_integer() {
        if let Some(n) = value.as_i64() {
            return Ok(n.to_string());
        }
        if let Ok(n) = u64::try_from(value.clone()) {
            return Ok(n.to_string());
        }
        if let Ok(n) = i128::try_from(value.clone()) {
            return Ok(n.to_string());
        }
        return Err(unsupported("tojson of an integer beyond 128 bits"));
    }
    f64::try_from(value.clone())
        .map(python_float)
        .map_err(|_| unsupported("tojson of this number"))
}

/// A float as Python's `json.dumps` writes it: the shortest digits that round-trip, in fixed
/// notation when the decimal exponent is in `-4..16`, otherwise `d.ddde+XX` with at least two
/// exponent digits. `NaN` and the infinities use the words Python uses.
fn python_float(x: f64) -> String {
    if x.is_nan() {
        return "NaN".to_owned();
    }
    if x.is_infinite() {
        return if x > 0.0 { "Infinity" } else { "-Infinity" }.to_owned();
    }
    // Rust's `{:e}` gives the shortest round-trip digits, as `d.ddde<exp>`.
    let scientific = format!("{:e}", x.abs());
    let (mantissa, exponent) = scientific.split_once('e').unwrap_or((&scientific, "0"));
    let exponent: i32 = exponent.parse().unwrap_or(0);
    let digits: String = mantissa.chars().filter(|c| *c != '.').collect();
    let sign = if x.is_sign_negative() { "-" } else { "" };
    let body = if (-4..16).contains(&exponent) {
        if exponent >= 0 {
            let int_len = exponent as usize + 1;
            if digits.len() <= int_len {
                format!("{digits}{}.0", "0".repeat(int_len - digits.len()))
            } else {
                format!("{}.{}", &digits[..int_len], &digits[int_len..])
            }
        } else {
            format!("0.{}{digits}", "0".repeat((-exponent - 1) as usize))
        }
    } else {
        let (first, rest) = digits.split_at(1);
        let point = if rest.is_empty() {
            String::new()
        } else {
            format!(".{rest}")
        };
        let exponent_sign = if exponent < 0 { '-' } else { '+' };
        format!("{first}{point}e{exponent_sign}{:02}", exponent.abs())
    };
    format!("{sign}{body}")
}

/// What a template asked for that this engine does not implement, as a Jinja error.
#[derive(Debug)]
struct Unsupported(String);

impl std::fmt::Display for Unsupported {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str(&self.0)
    }
}

impl std::error::Error for Unsupported {}

fn unsupported(feature: &str) -> minijinja::Error {
    minijinja::Error::new(
        ErrorKind::InvalidOperation,
        format!("unsupported: {feature}"),
    )
    .with_source(Unsupported(feature.to_owned()))
}

/// Sorts a Jinja error into the engine's errors: unsupported features, the template's own
/// refusal, or a plain template failure.
fn map_error(error: minijinja::Error) -> ApiError {
    let mut source = error.source();
    while let Some(cause) = source {
        if let Some(Raised(message)) = cause.downcast_ref::<Raised>() {
            return ApiError::TemplateRaised(message.clone());
        }
        if let Some(Unsupported(feature)) = cause.downcast_ref::<Unsupported>() {
            return ApiError::TemplateFeature {
                feature: feature.clone(),
            };
        }
        source = cause.source();
    }
    let detail = error.detail().unwrap_or_default();
    let feature = match error.kind() {
        // "string has no method named zfill"
        ErrorKind::UnknownMethod => {
            detail
                .split_once(" has no method named ")
                .map(|(kind, name)| {
                    let kind = match kind {
                        "string" => "str",
                        "sequence" => "list",
                        "map" => "dict",
                        other => other,
                    };
                    format!("method {kind}.{name}")
                })
        }
        // "filter frobnicate is unknown", "test frobnicate is unknown", "foo is unknown"
        ErrorKind::UnknownFilter | ErrorKind::UnknownTest | ErrorKind::UnknownFunction => {
            let what = match error.kind() {
                ErrorKind::UnknownFilter => "filter",
                ErrorKind::UnknownTest => "test",
                _ => "function",
            };
            let name = detail.strip_suffix(" is unknown").unwrap_or(detail);
            let name = name.strip_prefix(what).map_or(name, str::trim_start);
            Some(format!("{what} {name}"))
        }
        // "unknown statement generation"
        ErrorKind::SyntaxError => detail
            .strip_prefix("unknown statement ")
            .map(|name| format!("statement {name}")),
        _ => None,
    };
    match feature {
        Some(feature) => ApiError::TemplateFeature { feature },
        None => ApiError::Template(format!("{error:#}")),
    }
}

#[cfg(test)]
mod tests {
    use super::python_float;

    /// Expected strings are Python's `json.dumps(value)`.
    #[test]
    fn floats_print_as_python_json_dumps() {
        let table: [(f64, &str); 21] = [
            (1e-7, "1e-07"),
            (1e-5, "1e-05"),
            (1e-4, "0.0001"),
            (1e15, "1000000000000000.0"),
            (1e16, "1e+16"),
            (1e21, "1e+21"),
            (1e22, "1e+22"),
            (1.5e300, "1.5e+300"),
            (5e-324, "5e-324"),
            (f64::MAX, "1.7976931348623157e+308"),
            (0.1, "0.1"),
            (1.0, "1.0"),
            (2.5, "2.5"),
            (12345.678, "12345.678"),
            (123456789012345680.0, "1.2345678901234568e+17"),
            (-0.0, "-0.0"),
            (0.0, "0.0"),
            (-2.5e-7, "-2.5e-07"),
            (f64::NAN, "NaN"),
            (f64::INFINITY, "Infinity"),
            (f64::NEG_INFINITY, "-Infinity"),
        ];
        for (value, expected) in table {
            assert_eq!(python_float(value), expected, "{value:?}");
        }
    }
}
