//! Checking a [`ChatRequest`]: what this engine honours passes, anything else is a 400 that
//! names the field and the numbers.

use serde_json::Value;
use torclm_cache::CacheSalt;

use super::{ApiErrorBody, ChatRequest, RequestMessage, StopField};
use crate::template::{Message, RenderOptions};

/// The sampling values of a request, as sent and range-checked. The types are those of the
/// engine's `SamplingRequest`, so the server converts without loss; a negative `seed` is any
/// 64-bit signed integer (OpenAI accepts them) and the server maps it with `as u64`, its bit
/// pattern.
#[derive(Debug, Clone, Copy, Default, PartialEq)]
pub struct SamplingFields {
    /// In `[0, 2]`.
    pub temperature: Option<f32>,
    /// -1 (off) or at least 0.
    pub top_k: Option<i64>,
    /// In `(0, 1]`.
    pub top_p: Option<f32>,
    /// In `[-2, 2]`.
    pub presence_penalty: Option<f32>,
    /// In `[-2, 2]`.
    pub frequency_penalty: Option<f32>,
    /// Any integer.
    pub seed: Option<i64>,
}

/// A request this engine can serve.
#[derive(Debug, Clone, PartialEq)]
pub struct ValidRequest {
    /// The model name the client sent, if any.
    pub model: Option<String>,
    /// The conversation, for the chat template.
    pub messages: Vec<Message>,
    /// How to render it: generation prompt on, `enable_thinking`, the tools.
    pub render: RenderOptions,
    /// The cap on generated tokens, if the client set one.
    pub max_tokens: Option<usize>,
    /// The stop strings (at most four, none empty).
    pub stops: Vec<String>,
    /// Stream the reply.
    pub stream: bool,
    /// Send a usage chunk at the end of a stream.
    pub include_usage: bool,
    /// The sampling values.
    pub sampling: SamplingFields,
    /// The prefix cache's salt, if the client sent one.
    pub cache_salt: Option<CacheSalt>,
}

const MAX_STOPS: usize = 4;
/// The longest stop string accepted, in bytes: the matcher holds back up to this much text.
const MAX_STOP_BYTES: usize = 256;

/// A client value as shown in an error message: at most 100 characters.
pub(super) fn show(value: impl std::fmt::Display) -> String {
    let text = value.to_string();
    match text.char_indices().nth(100) {
        Some((end, _)) => format!("{}…", &text[..end]),
        None => text,
    }
}

fn json_type(v: &Value) -> &'static str {
    match v {
        Value::Null => "null",
        Value::Bool(_) => "a boolean",
        Value::Number(_) => "a number",
        Value::String(_) => "a string",
        Value::Array(_) => "an array",
        Value::Object(_) => "an object",
    }
}

fn bad<T>(message: impl Into<String>, param: &str) -> Result<T, ApiErrorBody> {
    Err(ApiErrorBody::invalid_request(message, Some(param)))
}

/// Checks `req`; the error says which field is wrong and why.
pub fn validate(req: ChatRequest) -> Result<ValidRequest, ApiErrorBody> {
    if let Some(name) = req.unknown.keys().next() {
        return bad(
            format!(
                "unknown field `{}`: this server does not support it",
                show(name)
            ),
            &show(name),
        );
    }

    if req.messages.is_empty() {
        return bad("`messages` must hold at least one message", "messages");
    }
    let messages = req
        .messages
        .iter()
        .enumerate()
        .map(|(i, m)| message(i, m))
        .collect::<Result<Vec<_>, _>>()?;

    neutral(req.n.map(|n| n == 1), "n", "1", &req.n)?;
    neutral(req.logprobs.map(|l| !l), "logprobs", "false", &req.logprobs)?;
    neutral(
        req.top_logprobs.map(|t| t == 0),
        "top_logprobs",
        "0",
        &req.top_logprobs,
    )?;
    if let Some(bias) = &req.logit_bias
        && !bias.is_empty()
    {
        return bad(
            "`logit_bias` is not supported: only an empty object is accepted",
            "logit_bias",
        );
    }
    if let Some(format) = &req.response_format
        && format.get("type").and_then(Value::as_str) != Some("text")
    {
        return bad(
            format!(
                "`response_format` {} is not supported: only {{\"type\": \"text\"}} is accepted",
                show(format)
            ),
            "response_format",
        );
    }

    let sampling = SamplingFields {
        temperature: req.temperature,
        top_k: req.top_k,
        top_p: req.top_p,
        presence_penalty: req.presence_penalty.map(|p| p as f32),
        frequency_penalty: req.frequency_penalty.map(|p| p as f32),
        seed: req.seed,
    };
    for (name, value) in [
        ("presence_penalty", req.presence_penalty),
        ("frequency_penalty", req.frequency_penalty),
    ] {
        if let Some(p) = value
            && !(-2.0..=2.0).contains(&p)
        {
            return bad(
                format!("`{name}` must be in [-2, 2], got {}", show(p)),
                name,
            );
        }
    }
    if let Some(t) = sampling.temperature
        && !(0.0..=2.0).contains(&t)
    {
        return bad(
            format!("`temperature` must be in [0, 2], got {t}"),
            "temperature",
        );
    }
    if let Some(p) = sampling.top_p
        && !(p > 0.0 && p <= 1.0)
    {
        return bad(format!("`top_p` must be in (0, 1], got {p}"), "top_p");
    }
    if let Some(k) = sampling.top_k
        && k < -1
    {
        return bad(
            format!("`top_k` must be -1 or at least 0, got {k}"),
            "top_k",
        );
    }

    let (cap_name, cap) = match (req.max_completion_tokens, req.max_tokens) {
        (Some(n), _) => ("max_completion_tokens", Some(n)),
        (None, n) => ("max_tokens", n),
    };
    let max_tokens = match cap {
        None => None,
        Some(n) => match usize::try_from(n) {
            Ok(n) if n >= 1 => Some(n),
            _ => {
                return bad(
                    format!("`{cap_name}` must be at least 1, got {n}"),
                    cap_name,
                );
            }
        },
    };

    let stops = match req.stop {
        None => Vec::new(),
        Some(StopField::One(s)) => vec![s],
        Some(StopField::Many(v)) => v,
    };
    if stops.len() > MAX_STOPS {
        return bad(
            format!(
                "`stop` holds at most {MAX_STOPS} strings, got {}",
                stops.len()
            ),
            "stop",
        );
    }
    if let Some(long) = stops.iter().find(|s| s.len() > MAX_STOP_BYTES) {
        return bad(
            format!(
                "each `stop` string must be at most {MAX_STOP_BYTES} bytes, got one of {} bytes",
                long.len()
            ),
            "stop",
        );
    }
    if stops.iter().any(String::is_empty) {
        return bad("`stop` strings must not be empty", "stop");
    }

    let stream = req.stream.unwrap_or(false);
    let include_usage = match &req.stream_options {
        None => false,
        Some(_) if !stream => {
            return bad(
                "`stream_options` is only allowed when `stream` is true",
                "stream_options",
            );
        }
        Some(options) => options.include_usage.unwrap_or(false),
    };

    let tools = match req.tools {
        None => None,
        Some(Value::Array(a)) if a.is_empty() => None,
        Some(v @ Value::Array(_)) => Some(v),
        Some(_) => return bad("`tools` must be an array", "tools"),
    };
    match req.tool_choice.as_ref().map(|v| v.as_str()) {
        None | Some(Some("auto")) => {}
        Some(Some("none")) if tools.is_none() => {}
        Some(Some("none")) => {
            return bad(
                "`tool_choice` \"none\" with `tools` is not supported: leave `tools` out instead",
                "tool_choice",
            );
        }
        Some(_) => {
            return bad(
                format!(
                    "`tool_choice` {} is not supported: only \"auto\" and \"none\" are accepted",
                    show(req.tool_choice.as_ref().unwrap())
                ),
                "tool_choice",
            );
        }
    }

    let mut enable_thinking = None;
    for (key, value) in req.chat_template_kwargs.iter().flatten() {
        match (key.as_str(), value.as_bool()) {
            ("enable_thinking", Some(b)) => enable_thinking = Some(b),
            ("enable_thinking", None) => {
                return bad(
                    format!(
                        "`chat_template_kwargs.enable_thinking` must be a boolean, got {}",
                        show(value)
                    ),
                    "chat_template_kwargs.enable_thinking",
                );
            }
            _ => {
                return bad(
                    format!(
                        "`chat_template_kwargs.{}` is not supported: only `enable_thinking` is",
                        show(key)
                    ),
                    &format!("chat_template_kwargs.{}", show(key)),
                );
            }
        }
    }

    Ok(ValidRequest {
        model: req.model,
        messages,
        render: RenderOptions {
            add_generation_prompt: true,
            enable_thinking,
            tools,
        },
        max_tokens,
        stops,
        stream,
        include_usage,
        sampling,
        cache_salt: req.cache_salt,
    })
}

/// A field accepted at one value only: `ok` is `None` when absent, else whether it is neutral.
fn neutral(
    ok: Option<bool>,
    name: &str,
    neutral: &str,
    got: &Option<impl std::fmt::Display>,
) -> Result<(), ApiErrorBody> {
    match (ok, got) {
        (Some(false), Some(got)) => bad(
            format!(
                "`{name}` is not supported: only {neutral} is accepted, got {}",
                show(got)
            ),
            name,
        ),
        _ => Ok(()),
    }
}

fn message(index: usize, m: &RequestMessage) -> Result<Message, ApiErrorBody> {
    let at = format!("messages[{index}]");
    if !matches!(m.role.as_str(), "system" | "user" | "assistant" | "tool") {
        return bad(
            format!(
                "`{at}.role` must be system, user, assistant or tool, got {}",
                show(format!("{:?}", m.role))
            ),
            &format!("{at}.role"),
        );
    }
    let content = match &m.content {
        None | Some(Value::Null) => String::new(),
        Some(Value::String(s)) => s.clone(),
        Some(Value::Array(parts)) => {
            let mut texts = Vec::with_capacity(parts.len());
            for (j, part) in parts.iter().enumerate() {
                let param = format!("{at}.content[{j}]");
                match (
                    part.get("type").and_then(Value::as_str),
                    part.get("text").and_then(Value::as_str),
                ) {
                    (Some("text"), Some(text)) => texts.push(text),
                    (Some("text"), None) => {
                        return bad(
                            format!("`{param}` is a text part without a `text` string"),
                            &param,
                        );
                    }
                    (kind, _) => {
                        return bad(
                            format!(
                                "`{param}.type` {} is not supported: only \"text\" parts are accepted",
                                kind.map_or("is missing".to_string(), |k| show(format!("{k:?}")))
                            ),
                            &format!("{param}.type"),
                        );
                    }
                }
            }
            texts.join("\n")
        }
        Some(other) => {
            return bad(
                format!(
                    "`{at}.content` must be a string or an array of text parts, got {}",
                    json_type(other)
                ),
                &format!("{at}.content"),
            );
        }
    };
    Ok(Message {
        role: m.role.clone(),
        content,
        reasoning_content: m.reasoning_content.clone(),
        tool_calls: m.tool_calls.clone(),
    })
}
