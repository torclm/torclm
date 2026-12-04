//! Errors of the serving API layer.

use std::path::PathBuf;

/// Everything the tokenizer and the chat template can fail with.
#[derive(Debug, thiserror::Error)]
pub enum ApiError {
    /// A model file could not be read.
    #[error("cannot read {path}: {source}")]
    Io {
        /// The file that could not be read.
        path: PathBuf,
        /// The underlying error.
        source: std::io::Error,
    },
    /// A model file is not the JSON it should be.
    #[error("{path} is not valid: {source}")]
    Json {
        /// The file that could not be parsed.
        path: PathBuf,
        /// The underlying error.
        source: serde_json::Error,
    },
    /// The tokenizer file could not be loaded, or a text could not be encoded or decoded.
    #[error("tokenizer: {0}")]
    Tokenizer(String),
    /// The model folder has no chat template (neither `chat_template.jinja` nor a
    /// `chat_template` entry in `tokenizer_config.json`).
    #[error("no chat template in {0}")]
    MissingChatTemplate(PathBuf),
    /// The template uses a Jinja or Python feature this engine does not implement. The prompt is
    /// never rendered with the feature silently ignored.
    #[error("the chat template uses a feature that is not supported: {feature}")]
    TemplateFeature {
        /// The unsupported feature, for example `method frobnicate`.
        feature: String,
    },
    /// The template itself called `raise_exception`: it refuses these messages.
    #[error("the chat template refused the conversation: {0}")]
    TemplateRaised(String),
    /// The template does not compile, or failed while rendering.
    #[error("chat template: {0}")]
    Template(String),
    /// A prompt of the asked length could not be made ([`sized_prompt`](crate::sized_prompt)).
    #[error("sized prompt: {0}")]
    PromptLength(String),
}
