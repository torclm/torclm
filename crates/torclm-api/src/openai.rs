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

mod validate;

pub use validate::{SamplingFields, ValidRequest, validate};

/// A Chat Completions request, as sent. Parse it with [`parse_request`], check it with
/// [`validate`].
#[derive(Debug, Clone, Default, Deserialize)]
pub struct ChatRequest {
    /// The model name; echoed in responses (the server serves one model).
    #[serde(default)]
    pub model: Option<String>,
    /// The conversation: `role` and `content` (a string, or an array of `text` parts).
    #[serde(default)]
    pub messages: Vec<RequestMessage>,
    /// Upper bound on generated tokens (older name).
    #[serde(default)]
    pub max_tokens: Option<i64>,
    /// Upper bound on generated tokens; wins over `max_tokens`.
    #[serde(default)]
    pub max_completion_tokens: Option<i64>,
    /// A string, or up to four.
    #[serde(default)]
    pub stop: Option<StopField>,
    /// Stream the reply as server-sent events.
    #[serde(default)]
    pub stream: Option<bool>,
    /// Options of a streamed reply.
    #[serde(default)]
    pub stream_options: Option<StreamOptions>,
    /// The key of the draws.
    #[serde(default)]
    pub seed: Option<i64>,
    /// Softmax temperature.
    #[serde(default)]
    pub temperature: Option<f32>,
    /// Nucleus mass.
    #[serde(default)]
    pub top_p: Option<f32>,
    /// Keep the best `k` logits (a vLLM extension).
    #[serde(default)]
    pub top_k: Option<i64>,
    /// Function definitions, passed to the chat template.
    #[serde(default)]
    pub tools: Option<Value>,
    /// `auto` and `none` only.
    #[serde(default)]
    pub tool_choice: Option<Value>,
    /// Template variables; only `enable_thinking` is understood.
    #[serde(default)]
    pub chat_template_kwargs: Option<BTreeMap<String, Value>>,
    /// Accepted at 1 only.
    #[serde(default)]
    pub n: Option<i64>,
    /// Accepted at `false` only.
    #[serde(default)]
    pub logprobs: Option<bool>,
    /// Accepted absent or 0.
    #[serde(default)]
    pub top_logprobs: Option<i64>,
    /// Accepted at `{"type": "text"}` only.
    #[serde(default)]
    pub response_format: Option<Value>,
    /// Accepted empty only.
    #[serde(default)]
    pub logit_bias: Option<BTreeMap<String, Value>>,
    /// Accepted at 0 only.
    #[serde(default)]
    pub presence_penalty: Option<f64>,
    /// Accepted at 0 only.
    #[serde(default)]
    pub frequency_penalty: Option<f64>,
    /// Accepted and ignored.
    #[serde(default)]
    pub user: Option<Value>,
    /// Accepted and ignored.
    #[serde(default)]
    pub metadata: Option<Value>,
    /// Accepted and ignored.
    #[serde(default)]
    pub store: Option<Value>,
    /// Accepted and ignored.
    #[serde(default)]
    pub parallel_tool_calls: Option<Value>,
    /// Every other field: refused by [`validate`], naming the first.
    #[serde(flatten)]
    pub unknown: BTreeMap<String, Value>,
}

/// One message of a request.
#[derive(Debug, Clone, Deserialize)]
pub struct RequestMessage {
    /// `system`, `user`, `assistant` or `tool`.
    pub role: String,
    /// A string, an array of `{"type": "text", "text"}` parts, or null (an assistant turn that
    /// only calls functions).
    #[serde(default)]
    pub content: Option<Value>,
    /// The model's reasoning of an assistant turn.
    #[serde(default)]
    pub reasoning_content: Option<String>,
    /// The function calls of an assistant turn.
    #[serde(default)]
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

/// Parses a request body; a body that is not the right JSON is a 400 error body.
pub fn parse_request(body: &[u8]) -> Result<ChatRequest, ApiErrorBody> {
    serde_json::from_slice(body)
        .map_err(|e| ApiErrorBody::invalid_request(format!("invalid request body: {e}"), None))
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

/// Why a reply ended.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize)]
#[serde(rename_all = "lowercase")]
pub enum FinishReason {
    /// The model's end-of-sequence token, or a stop string.
    Stop,
    /// `max_tokens`, or the context window.
    Length,
}

/// Token counts of a request.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize)]
pub struct Usage {
    /// Tokens of the prompt.
    pub prompt_tokens: usize,
    /// Tokens generated.
    pub completion_tokens: usize,
    /// Their sum.
    pub total_tokens: usize,
}

impl Usage {
    /// Counts for a prompt and a completion.
    pub fn new(prompt_tokens: usize, completion_tokens: usize) -> Usage {
        Usage {
            prompt_tokens,
            completion_tokens,
            total_tokens: prompt_tokens + completion_tokens,
        }
    }
}

/// `chatcmpl-` and 32 lowercase hex digits, from 128 random bits the caller draws.
pub fn chat_completion_id(random: u128) -> String {
    format!("chatcmpl-{random:032x}")
}

/// The assistant message of a non-streamed reply.
#[derive(Debug, Clone, PartialEq, Serialize)]
pub struct ResponseMessage {
    /// Always `assistant`.
    pub role: &'static str,
    /// The generated text.
    pub content: String,
}

/// The one choice of a non-streamed reply.
#[derive(Debug, Clone, PartialEq, Serialize)]
pub struct Choice {
    /// Always 0 (`n` is 1).
    pub index: u32,
    /// The reply.
    pub message: ResponseMessage,
    /// Why it ended.
    pub finish_reason: FinishReason,
    /// Always null.
    pub logprobs: Option<()>,
}

/// A non-streamed reply (`object: "chat.completion"`).
#[derive(Debug, Clone, PartialEq, Serialize)]
pub struct ChatCompletion {
    /// `chatcmpl-<32 hex>`, see [`chat_completion_id`].
    pub id: String,
    /// Always `chat.completion`.
    pub object: &'static str,
    /// Unix time of the request, in seconds.
    pub created: u64,
    /// The served model.
    pub model: String,
    /// One choice.
    pub choices: Vec<Choice>,
    /// Token counts.
    pub usage: Usage,
}

impl ChatCompletion {
    /// A reply with its one choice.
    pub fn new(
        id: String,
        created: u64,
        model: String,
        content: String,
        finish_reason: FinishReason,
        usage: Usage,
    ) -> ChatCompletion {
        ChatCompletion {
            id,
            object: "chat.completion",
            created,
            model,
            choices: vec![Choice {
                index: 0,
                message: ResponseMessage {
                    role: "assistant",
                    content,
                },
                finish_reason,
                logprobs: None,
            }],
            usage,
        }
    }
}

/// What a streamed chunk adds.
#[derive(Debug, Clone, Default, PartialEq, Serialize)]
pub struct Delta {
    /// `assistant`, in the first chunk only.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub role: Option<&'static str>,
    /// New text.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub content: Option<String>,
}

/// The one choice of a chunk.
#[derive(Debug, Clone, PartialEq, Serialize)]
pub struct ChunkChoice {
    /// Always 0.
    pub index: u32,
    /// What this chunk adds.
    pub delta: Delta,
    /// Null until the last chunk.
    pub finish_reason: Option<FinishReason>,
    /// Always null.
    pub logprobs: Option<()>,
}

/// One server-sent event of a streamed reply (`object: "chat.completion.chunk"`).
#[derive(Debug, Clone, PartialEq, Serialize)]
pub struct ChatCompletionChunk {
    /// The id shared by all chunks of the reply.
    pub id: String,
    /// Always `chat.completion.chunk`.
    pub object: &'static str,
    /// Unix time of the request, in seconds.
    pub created: u64,
    /// The served model.
    pub model: String,
    /// One choice, or none in the usage chunk.
    pub choices: Vec<ChunkChoice>,
    /// Token counts, in the usage chunk only.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub usage: Option<Usage>,
}

impl ChatCompletionChunk {
    fn with(
        id: &str,
        created: u64,
        model: &str,
        choice: Option<ChunkChoice>,
        usage: Option<Usage>,
    ) -> Self {
        ChatCompletionChunk {
            id: id.to_string(),
            object: "chat.completion.chunk",
            created,
            model: model.to_string(),
            choices: choice.into_iter().collect(),
            usage,
        }
    }

    fn choice(delta: Delta, finish_reason: Option<FinishReason>) -> ChunkChoice {
        ChunkChoice {
            index: 0,
            delta,
            finish_reason,
            logprobs: None,
        }
    }

    /// The first chunk: the role, empty content.
    pub fn first(id: &str, created: u64, model: &str) -> Self {
        let delta = Delta {
            role: Some("assistant"),
            content: Some(String::new()),
        };
        Self::with(id, created, model, Some(Self::choice(delta, None)), None)
    }

    /// A chunk of new text.
    pub fn content(id: &str, created: u64, model: &str, text: String) -> Self {
        let delta = Delta {
            role: None,
            content: Some(text),
        };
        Self::with(id, created, model, Some(Self::choice(delta, None)), None)
    }

    /// The last chunk of the reply: an empty delta and the finish reason.
    pub fn last(id: &str, created: u64, model: &str, finish_reason: FinishReason) -> Self {
        let choice = Self::choice(Delta::default(), Some(finish_reason));
        Self::with(id, created, model, Some(choice), None)
    }

    /// The chunk after the last one, when `include_usage` was asked: no choices, the counts.
    pub fn usage(id: &str, created: u64, model: &str, usage: Usage) -> Self {
        Self::with(id, created, model, None, Some(usage))
    }
}
