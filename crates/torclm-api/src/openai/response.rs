//! The responses: the finish reason, the usage, the whole reply and its streamed chunks.

use serde::Serialize;

use crate::reply_parser::FunctionCall;

/// Why a reply ended.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize)]
#[serde(rename_all = "lowercase")]
pub enum FinishReason {
    /// The model's end-of-sequence token, or a stop string.
    Stop,
    /// `max_tokens`, or the context window.
    Length,
    /// The reply holds at least one function call.
    #[serde(rename = "tool_calls")]
    ToolCalls,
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
    /// What the prompt's tokens were made of; always present, as OpenAI sends it.
    pub prompt_tokens_details: PromptTokensDetails,
}

/// The prompt tokens' breakdown (OpenAI's `usage.prompt_tokens_details`).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize)]
pub struct PromptTokensDetails {
    /// Prompt tokens found in the prefix cache, not computed again (0 with the cache off).
    pub cached_tokens: usize,
}

impl Usage {
    /// Counts for a prompt and a completion, `cached_tokens` of the prompt from the prefix cache.
    pub fn new(prompt_tokens: usize, completion_tokens: usize, cached_tokens: usize) -> Usage {
        Usage {
            prompt_tokens,
            completion_tokens,
            total_tokens: prompt_tokens + completion_tokens,
            prompt_tokens_details: PromptTokensDetails { cached_tokens },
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
    /// The generated text outside the reasoning and the function calls; null when the reply
    /// holds function calls and no other text.
    pub content: Option<String>,
    /// The model's reasoning (`<think>…</think>`), when it wrote any.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub reasoning_content: Option<String>,
    /// The function calls, in order; absent when there are none.
    #[serde(skip_serializing_if = "Vec::is_empty")]
    pub tool_calls: Vec<ToolCall>,
}

impl ResponseMessage {
    /// A message of plain text.
    pub fn text(content: String) -> ResponseMessage {
        ResponseMessage {
            role: "assistant",
            content: Some(content),
            reasoning_content: None,
            tool_calls: Vec::new(),
        }
    }

    /// A message from the parts of a structured reply. `reasoning` is kept only when not whitespace-only;
    /// `content` becomes null when it is only whitespace and there are function calls.
    pub fn structured(
        content: String,
        reasoning: String,
        tool_calls: Vec<ToolCall>,
    ) -> ResponseMessage {
        let content = if !tool_calls.is_empty() && content.trim().is_empty() {
            None
        } else {
            Some(content)
        };
        ResponseMessage {
            role: "assistant",
            content,
            reasoning_content: (!reasoning.trim().is_empty()).then_some(reasoning),
            tool_calls,
        }
    }
}

/// A function call of a reply (`type: "function"`).
#[derive(Debug, Clone, PartialEq, Serialize)]
pub struct ToolCall {
    /// `call_` and 24 random letters and digits.
    pub id: String,
    /// Always `function`.
    #[serde(rename = "type")]
    pub kind: &'static str,
    /// The call.
    pub function: FunctionCall,
}

impl ToolCall {
    /// A call with its id.
    pub fn new(id: String, function: FunctionCall) -> ToolCall {
        ToolCall {
            id,
            kind: "function",
            function,
        }
    }
}

/// A function call in a streamed chunk: a [`ToolCall`] and its place among the reply's calls.
#[derive(Debug, Clone, PartialEq, Serialize)]
pub struct ToolCallDelta {
    /// The call's position among the reply's calls, from 0.
    pub index: usize,
    /// The call.
    #[serde(flatten)]
    pub call: ToolCall,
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
        message: ResponseMessage,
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
                message,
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
    /// New reasoning text.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub reasoning_content: Option<String>,
    /// A whole function call (never sent in pieces).
    #[serde(skip_serializing_if = "Option::is_none")]
    pub tool_calls: Option<Vec<ToolCallDelta>>,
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
            ..Delta::default()
        };
        Self::with(id, created, model, Some(Self::choice(delta, None)), None)
    }

    /// A chunk of new text.
    pub fn content(id: &str, created: u64, model: &str, text: String) -> Self {
        let delta = Delta {
            content: Some(text),
            ..Delta::default()
        };
        Self::with(id, created, model, Some(Self::choice(delta, None)), None)
    }

    /// A chunk of new reasoning text.
    pub fn reasoning(id: &str, created: u64, model: &str, text: String) -> Self {
        let delta = Delta {
            reasoning_content: Some(text),
            ..Delta::default()
        };
        Self::with(id, created, model, Some(Self::choice(delta, None)), None)
    }

    /// A chunk with one whole function call, number `index` of the reply.
    pub fn tool_call(id: &str, created: u64, model: &str, index: usize, call: ToolCall) -> Self {
        let delta = Delta {
            tool_calls: Some(vec![ToolCallDelta { index, call }]),
            ..Delta::default()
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
