//! What can go wrong in the loop, in its own terms.

use torclm_gpu::{GpuError, PlanError};
use torclm_model::{BatchError, ModelError};

use crate::ConfigError;

/// What can go wrong running a request.
#[derive(Debug, thiserror::Error)]
pub enum EngineError {
    /// A logit is NaN or infinite: a broken kernel or weight. Never resolved to a token.
    #[error("logit {index} is not finite{}", match position {
        Some(p) => format!(" at generated position {p}"),
        None => String::new(),
    })]
    NonFinite {
        /// The generated position whose logits these are (0 for the token after the prompt),
        /// when known.
        position: Option<usize>,
        /// The token index of the logit.
        index: usize,
    },
    /// The prompt (with, when scoring, the continuation fed after it) does not fit the context.
    #[error("{tokens} tokens do not fit a context of {context}")]
    PromptTooLong {
        /// Tokens the request needs positions for.
        tokens: usize,
        /// The context capacity.
        context: usize,
    },
    /// The prefix cache cannot be cleared now: requests wait or run, or hold blocks (named, with
    /// the numbers). Nothing was changed; clear once the engine is idle.
    #[error("the prefix cache cannot be cleared: {0}")]
    CacheBusy(String),
    /// Session options that cannot describe a run (named, with the numbers).
    #[error("session options: {0}")]
    Options(String),
    /// No prompt tokens: there is nothing to predict from.
    #[error("the prompt has no tokens")]
    EmptyPrompt,
    /// The arguments or a step's result do not have the expected shape (named).
    #[error("{0}")]
    Shape(String),
    /// A sampling setting outside its range.
    #[error("sampling `{field}` = {value} is out of range (allowed: {allowed})")]
    Sampling {
        /// The setting's name (`temperature`, `top_p`, `top_k`).
        field: &'static str,
        /// The allowed range, as text.
        allowed: &'static str,
        /// The refused value.
        value: String,
    },
    /// A batch refused before any launch (a token id outside the vocabulary, a position past the
    /// context).
    #[error(transparent)]
    Batch(#[from] BatchError),
    /// The model layer refused or failed.
    #[error(transparent)]
    Model(#[from] ModelError),
    /// The device failed.
    #[error(transparent)]
    Gpu(#[from] GpuError),
    /// The run does not fit in memory: refused before any allocation.
    #[error(transparent)]
    Plan(#[from] PlanError),
    /// Engine limits it cannot run with.
    #[error("engine limits: {0}")]
    Config(#[from] ConfigError),
    /// The engine stopped, or its thread could not start or ended badly (named).
    #[error("{0}")]
    Stopped(String),
}
