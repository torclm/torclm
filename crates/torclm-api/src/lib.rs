//! TorcLM serving API: the text side of a request.
//!
//! - [`Tokenizer`]: text to token ids and back.
//! - [`ChatTemplate`]: a conversation to the prompt text the model was trained on, by running
//!   the model's own Jinja template.
//!
//! - [`validate`] and the OpenAI types: a Chat Completions request to a checked [`ValidRequest`],
//!   and the response shapes.
//! - [`ReplyParser`]: the reply's text to reasoning, content and function calls.
//! - [`sized_prompt`]: a prompt of a chosen number of tokens, for measurements.
//! - [`TextStream`] and [`StopMatcher`]: generated ids to text that never shows a half character
//!   or a piece of a stop string.
//!
//! The tokenizer and template read the files of a model folder and are checked byte for byte against reference
//! outputs (`oracles/`) produced by the Hugging Face implementation.

mod error;
mod openai;
mod reply_parser;
mod sized_prompt;
mod stop;
mod template;
mod text_stream;
mod tokenizer;

pub use error::ApiError;
pub use openai::{
    ApiErrorBody, ApiErrorDetail, ChatCompletion, ChatCompletionChunk, ChatRequest, Choice,
    ChunkChoice, Delta, FinishReason, PromptTokensDetails, ResponseMessage, SamplingFields,
    ToolCall, ToolCallDelta, Usage, ValidRequest, chat_completion_id, parse_request, validate,
};
pub use reply_parser::{FunctionCall, Part, ReplyParser, prompt_opens_reasoning};
pub use sized_prompt::{SizedPrompt, sized_prompt};
pub use stop::{StopMatcher, StopOutcome};
pub use template::{ChatTemplate, Message, RenderOptions};
pub use text_stream::TextStream;
pub use tokenizer::Tokenizer;
pub use torclm_cache::CacheSalt;
