//! The OpenAI Chat Completions wire types: the request, its validation, the responses and the
//! error body.
//!
//! Shapes follow OpenAI's published API reference (Chat Completions: create, the response object
//! and the streaming chunk object). A field this engine cannot honour is refused with a 400 that
//! names it, never silently ignored (design section 3.7); a few that cannot change the output are
//! accepted and ignored.

use std::collections::BTreeMap;

use serde::{Deserialize, Serialize};
use serde_json::Value;
use torclm_cache::CacheSalt;

mod response;
mod validate;

pub use response::{
    ChatCompletion, ChatCompletionChunk, Choice, ChunkChoice, Delta, FinishReason,
    PromptTokensDetails, ResponseMessage, ToolCall, ToolCallDelta, Usage, chat_completion_id,
};
pub use validate::{SamplingFields, ValidRequest, validate};

/// A Chat Completions request, as sent. Parse it with [`parse_request`], check it with
/// [`validate`].
#[derive(Debug, Clone, Default)]
pub struct ChatRequest {
    /// The model name; echoed in responses (the server serves one model).
    pub model: Option<String>,
    /// The conversation: `role` and `content` (a string, or an array of `text` parts).
    pub messages: Vec<RequestMessage>,
    /// Upper bound on generated tokens (older name).
    pub max_tokens: Option<i64>,
    /// Upper bound on generated tokens; wins over `max_tokens`.
    pub max_completion_tokens: Option<i64>,
    /// A string, or up to four.
    pub stop: Option<StopField>,
    /// Stream the reply as server-sent events.
    pub stream: Option<bool>,
    /// Options of a streamed reply.
    pub stream_options: Option<StreamOptions>,
    /// The key of the draws.
    pub seed: Option<i64>,
    /// Softmax temperature.
    pub temperature: Option<f32>,
    /// Nucleus mass.
    pub top_p: Option<f32>,
    /// Keep the best `k` logits (a vLLM extension).
    pub top_k: Option<i64>,
    /// Function definitions, passed to the chat template.
    pub tools: Option<Value>,
    /// `auto` and `none` only.
    pub tool_choice: Option<Value>,
    /// Template variables; only `enable_thinking` is understood.
    pub chat_template_kwargs: Option<BTreeMap<String, Value>>,
    /// Accepted at 1 only.
    pub n: Option<i64>,
    /// Accepted at `false` only.
    pub logprobs: Option<bool>,
    /// Accepted absent or 0.
    pub top_logprobs: Option<i64>,
    /// Accepted at `{"type": "text"}` only.
    pub response_format: Option<Value>,
    /// Accepted empty only.
    pub logit_bias: Option<BTreeMap<String, Value>>,
    /// Accepted at 0 only.
    pub presence_penalty: Option<f64>,
    /// Accepted at 0 only.
    pub frequency_penalty: Option<f64>,
    /// Accepted and ignored.
    pub user: Option<Value>,
    /// Accepted and ignored.
    pub metadata: Option<Value>,
    /// Accepted and ignored.
    pub store: Option<Value>,
    /// Accepted and ignored.
    pub parallel_tool_calls: Option<Value>,
    /// The prefix cache's salt (vLLM's field), checked as it is parsed; never echoed.
    pub cache_salt: Option<CacheSalt>,
    /// Every other field: refused by [`validate`], naming the first.
    pub unknown: BTreeMap<String, Value>,
}

/// One message of a request.
#[derive(Debug, Clone)]
pub struct RequestMessage {
    /// `system`, `user`, `assistant` or `tool`.
    pub role: String,
    /// A string, an array of `{"type": "text", "text"}` parts, or null (an assistant turn that
    /// only calls functions).
    pub content: Option<Value>,
    /// The model's reasoning of an assistant turn.
    pub reasoning_content: Option<String>,
    /// The function calls of an assistant turn.
    pub tool_calls: Option<Value>,
}

/// `stop`: one string or a list.
#[derive(Debug, Clone, Deserialize)]
#[serde(untagged)]
pub enum StopField {
    /// One stop string.
    One(String),
    /// Several.
    Many(Vec<String>),
}

/// `stream_options`.
#[derive(Debug, Clone, Default, Deserialize)]
pub struct StreamOptions {
    /// Send a final chunk with the token counts.
    #[serde(default)]
    pub include_usage: Option<bool>,
}

/// Parses a request body. A body that is not a JSON object, or a field of the wrong type, is a
/// 400 error body naming the field in `param` (`messages[2].role` for a nested one). Fields this
/// server does not know are kept in [`ChatRequest::unknown`] for [`validate`] to refuse.
pub fn parse_request(body: &[u8]) -> Result<ChatRequest, ApiErrorBody> {
    let StrictValue(value) = serde_json::from_slice(body).map_err(|e| {
        ApiErrorBody::invalid_request(format!("invalid request body: {}", validate::show(e)), None)
    })?;
    let Value::Object(mut map) = value else {
        return Err(ApiErrorBody::invalid_request(
            "invalid request body: expected a JSON object",
            None,
        ));
    };
    let mut req = ChatRequest {
        model: take(&mut map, "model")?,
        max_tokens: take(&mut map, "max_tokens")?,
        max_completion_tokens: take(&mut map, "max_completion_tokens")?,
        stop: take(&mut map, "stop")?,
        stream: take(&mut map, "stream")?,
        stream_options: take(&mut map, "stream_options")?,
        seed: take(&mut map, "seed")?,
        temperature: take(&mut map, "temperature")?,
        top_p: take(&mut map, "top_p")?,
        top_k: take(&mut map, "top_k")?,
        tools: take(&mut map, "tools")?,
        tool_choice: take(&mut map, "tool_choice")?,
        chat_template_kwargs: take(&mut map, "chat_template_kwargs")?,
        n: take(&mut map, "n")?,
        logprobs: take(&mut map, "logprobs")?,
        top_logprobs: take(&mut map, "top_logprobs")?,
        response_format: take(&mut map, "response_format")?,
        logit_bias: take(&mut map, "logit_bias")?,
        presence_penalty: take(&mut map, "presence_penalty")?,
        frequency_penalty: take(&mut map, "frequency_penalty")?,
        user: take(&mut map, "user")?,
        metadata: take(&mut map, "metadata")?,
        store: take(&mut map, "store")?,
        parallel_tool_calls: take(&mut map, "parallel_tool_calls")?,
        ..ChatRequest::default()
    };
    // Checked here, so the salt's text lives only in a type that never prints it.
    // A value of another type is refused without quoting it (serde's message would).
    match map.remove("cache_salt") {
        None | Some(Value::Null) => {}
        Some(Value::String(salt)) => {
            let salt = CacheSalt::new(salt)
                .map_err(|message| ApiErrorBody::invalid_request(message, Some("cache_salt")))?;
            req.cache_salt = Some(salt);
        }
        Some(_) => {
            return Err(ApiErrorBody::invalid_request(
                "`cache_salt` must be a non-empty string",
                Some("cache_salt"),
            ));
        }
    }
    if let Some(messages) = take::<Vec<Value>>(&mut map, "messages")? {
        for (i, message) in messages.into_iter().enumerate() {
            req.messages.push(request_message(i, message)?);
        }
    }
    req.unknown = map.into_iter().collect();
    Ok(req)
}

/// Takes `key` out of `map` as a `T`; absent and null are `None`; a wrong type names `param`.
fn take<T: serde::de::DeserializeOwned>(
    map: &mut serde_json::Map<String, Value>,
    key: &str,
) -> Result<Option<T>, ApiErrorBody> {
    field(map.remove(key), key)
}

fn field<T: serde::de::DeserializeOwned>(
    value: Option<Value>,
    param: &str,
) -> Result<Option<T>, ApiErrorBody> {
    match value {
        None | Some(Value::Null) => Ok(None),
        Some(v) => serde_json::from_value(v).map(Some).map_err(|e| {
            ApiErrorBody::invalid_request(
                format!("`{param}` has the wrong type: {}", validate::show(e)),
                Some(param),
            )
        }),
    }
}

fn request_message(index: usize, value: Value) -> Result<RequestMessage, ApiErrorBody> {
    let at = format!("messages[{index}]");
    let Value::Object(mut map) = value else {
        return Err(ApiErrorBody::invalid_request(
            format!("`{at}` must be an object"),
            Some(&at),
        ));
    };
    let role_param = format!("{at}.role");
    let Some(role) = field::<String>(map.remove("role"), &role_param)? else {
        return Err(ApiErrorBody::invalid_request(
            format!("`{role_param}` is required"),
            Some(&role_param),
        ));
    };
    Ok(RequestMessage {
        role,
        content: map.remove("content").filter(|v| !v.is_null()),
        reasoning_content: field(
            map.remove("reasoning_content"),
            &format!("{at}.reasoning_content"),
        )?,
        tool_calls: map.remove("tool_calls").filter(|v| !v.is_null()),
    })
}

/// The error body of every non-2xx response, in OpenAI's shape.
#[derive(Debug, Clone, PartialEq, Serialize)]
pub struct ApiErrorBody {
    /// The error.
    pub error: ApiErrorDetail,
    /// The HTTP status to send it with (not part of the body).
    #[serde(skip)]
    status: u16,
}

/// The inside of an [`ApiErrorBody`].
#[derive(Debug, Clone, PartialEq, Serialize)]
pub struct ApiErrorDetail {
    /// What was wrong, naming the field and the numbers.
    pub message: String,
    /// `invalid_request_error` or `server_error`.
    #[serde(rename = "type")]
    pub kind: String,
    /// The request field at fault.
    pub param: Option<String>,
    /// A machine-readable code, when there is one.
    pub code: Option<String>,
}

impl ApiErrorBody {
    fn new(
        status: u16,
        kind: &str,
        message: String,
        param: Option<&str>,
        code: Option<&str>,
    ) -> Self {
        ApiErrorBody {
            error: ApiErrorDetail {
                message,
                kind: kind.to_string(),
                param: param.map(str::to_string),
                code: code.map(str::to_string),
            },
            status,
        }
    }

    /// 400: the request is wrong; `param` names the field.
    pub fn invalid_request(message: impl Into<String>, param: Option<&str>) -> Self {
        Self::new(400, "invalid_request_error", message.into(), param, None)
    }

    /// 400, OpenAI's refusal of a prompt longer than the context (`context_length_exceeded`):
    /// clients such as OpenCode compact their conversation and retry only on this code or its
    /// phrasing, so the words are OpenAI's. `max` is the served context, `tokens` the prompt's.
    pub fn context_length_exceeded(max: usize, tokens: usize) -> Self {
        Self::new(
            400,
            "invalid_request_error",
            format!(
                "This model's maximum context length is {max} tokens. However, your messages \
                 resulted in {tokens} tokens. Please reduce the length of the messages."
            ),
            Some("messages"),
            Some("context_length_exceeded"),
        )
    }

    /// 401: no key, or the wrong one.
    pub fn invalid_api_key() -> Self {
        Self::new(
            401,
            "invalid_request_error",
            "Incorrect API key provided.".into(),
            None,
            Some("invalid_api_key"),
        )
    }

    /// 413: the body is larger than the server reads.
    pub fn request_too_large(limit_bytes: usize) -> Self {
        Self::new(
            413,
            "invalid_request_error",
            format!("the request body is larger than the limit of {limit_bytes} bytes"),
            None,
            Some("request_too_large"),
        )
    }

    /// 404: no model of this name is served (OpenAI's "retrieve model" refusal).
    pub fn model_not_found(model: &str) -> Self {
        Self::new(
            404,
            "invalid_request_error",
            format!("The model `{model}` does not exist."),
            Some("model"),
            Some("model_not_found"),
        )
    }

    /// 500: a failure of the server.
    pub fn server_error(message: impl Into<String>) -> Self {
        Self::new(500, "server_error", message.into(), None, None)
    }

    /// 503: the server cannot take the request now (for example, its queue is full).
    pub fn unavailable(message: impl Into<String>) -> Self {
        Self::new(
            503,
            "server_error",
            message.into(),
            None,
            Some("service_unavailable"),
        )
    }

    /// The HTTP status of this error.
    pub fn status(&self) -> u16 {
        self.status
    }
}

/// A JSON value that refuses an object with a repeated key, at any depth. `serde_json::Value`
/// keeps the last of two equal keys, so two parsers could read the same body differently.
struct StrictValue(Value);

impl<'de> Deserialize<'de> for StrictValue {
    fn deserialize<D: serde::Deserializer<'de>>(d: D) -> Result<Self, D::Error> {
        use serde::de::{Error, MapAccess, SeqAccess, Visitor};

        struct V;
        impl<'de> Visitor<'de> for V {
            type Value = Value;

            fn expecting(&self, f: &mut std::fmt::Formatter) -> std::fmt::Result {
                f.write_str("any JSON value")
            }
            fn visit_bool<E>(self, v: bool) -> Result<Value, E> {
                Ok(Value::Bool(v))
            }
            fn visit_i64<E>(self, v: i64) -> Result<Value, E> {
                Ok(v.into())
            }
            fn visit_u64<E>(self, v: u64) -> Result<Value, E> {
                Ok(v.into())
            }
            fn visit_f64<E: Error>(self, v: f64) -> Result<Value, E> {
                serde_json::Number::from_f64(v)
                    .map(Value::Number)
                    .ok_or_else(|| E::custom("number is not finite"))
            }
            fn visit_str<E>(self, v: &str) -> Result<Value, E> {
                Ok(Value::String(v.to_string()))
            }
            fn visit_string<E>(self, v: String) -> Result<Value, E> {
                Ok(Value::String(v))
            }
            fn visit_none<E>(self) -> Result<Value, E> {
                Ok(Value::Null)
            }
            fn visit_unit<E>(self) -> Result<Value, E> {
                Ok(Value::Null)
            }
            fn visit_seq<A: SeqAccess<'de>>(self, mut seq: A) -> Result<Value, A::Error> {
                let mut items = Vec::new();
                while let Some(StrictValue(v)) = seq.next_element()? {
                    items.push(v);
                }
                Ok(Value::Array(items))
            }
            fn visit_map<A: MapAccess<'de>>(self, mut access: A) -> Result<Value, A::Error> {
                let mut map = serde_json::Map::new();
                while let Some((key, StrictValue(v))) =
                    access.next_entry::<String, StrictValue>()?
                {
                    if map.contains_key(&key) {
                        return Err(A::Error::custom(format!(
                            "duplicate field `{}`",
                            validate::show(&key)
                        )));
                    }
                    map.insert(key, v);
                }
                Ok(Value::Object(map))
            }
        }
        d.deserialize_any(V).map(StrictValue)
    }
}
