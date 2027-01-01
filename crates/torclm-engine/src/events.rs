//! What a request asks the engine for, what the engine sends back, and why it can refuse: the
//! types both sides of the engine thread share (design §3.1, §3.2, §3.6).

use std::time::Duration;

use torclm_cache::CacheSalt;

use crate::{Sampling, SpecStats};

/// What one request asks for, besides its prompt.
#[derive(Debug, Clone, PartialEq)]
pub struct RequestOptions {
    /// Stop after this many generated ids (`None`: only a stop id or the context stops it). The
    /// engine clamps it to the context; it never sizes anything from it.
    pub max_tokens: Option<usize>,
    /// Ids that end the reply (the end-of-sequence ids). The stop id itself is sent.
    pub stop_ids: Vec<u32>,
    /// Resolved sampling settings ([`Sampling::resolve`]); temperature 0 is the exact greedy path.
    pub sampling: Sampling,
    /// How many `(id, log-probability)` pairs to send with each token (0: none).
    pub top_logprobs: usize,
    /// Ids fed instead of chosen ones: the reply's id `i` is `forced[i]` while there is one,
    /// then the sampler chooses again. For teacher-forced scoring and the engine's checks.
    pub forced: Vec<u32>,
    /// Send each token's whole row of logits ([`Event::Token::logits`]), for the bitwise checks.
    pub capture_logits: bool,
    /// The prefix cache's salt (vLLM's `cache_salt`): the request shares blocks only with
    /// requests of the same salt (`None` shares with the unsalted ones).
    pub cache_salt: Option<CacheSalt>,
}

impl Default for RequestOptions {
    /// Greedy (temperature 0, seed 0), no limit but the context, no stop id, nothing extra sent:
    /// for checks and tests. A request from a client resolves its sampling with
    /// [`Sampling::resolve`] and the checkpoint's defaults; it never takes this `sampling`
    /// through `..Default::default()`.
    fn default() -> RequestOptions {
        RequestOptions {
            max_tokens: None,
            stop_ids: Vec::new(),
            sampling: Sampling {
                temperature: 0.0,
                top_k: 0,
                top_p: 1.0,
                presence_penalty: 0.0,
                frequency_penalty: 0.0,
                seed: 0,
            },
            top_logprobs: 0,
            forced: Vec::new(),
            capture_logits: false,
            cache_salt: None,
        }
    }
}

/// Why a reply ended.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum FinishReason {
    /// The model chose one of the request's stop ids (sent as the last token).
    Eos,
    /// `max_tokens` ids were generated.
    MaxTokens,
    /// The prompt and the reply fill the request's bound ([`Limits::bound`]: the context cap, or
    /// the KV pool when it is smaller): prompt + completion tokens = bound. Also the reason when
    /// `max_tokens` was absent or larger than what the bound leaves.
    ContextFull,
    /// The request was cancelled (by its client, or its receiver was dropped).
    Cancelled,
}

/// What the engine sends a request, in order: tokens, then one `Finished` or one `Error`, after
/// which the channel closes.
///
/// A stream that closes without a `Finished` or an `Error` means the engine thread ended
/// abnormally (a panic): the caller treats it as an error, never as a complete reply.
#[derive(Debug, Clone, PartialEq)]
pub enum Event {
    /// The next id of the reply.
    Token {
        /// The id.
        id: u32,
        /// The best `top_logprobs` `(id, log-probability)` pairs at this position, highest first
        /// (empty when none were asked for).
        top_logprobs: Vec<(u32, f64)>,
        /// The whole row of logits the id was chosen from, when `capture_logits` was asked.
        logits: Option<Vec<f32>>,
        /// On the reply's first token only: the prompt tokens the prefix cache held when the
        /// request was first admitted (0 for a miss, or with the cache off); `None` on every
        /// later token. A reply a stop string ends early still has its count.
        cached_tokens: Option<usize>,
        /// On the reply's first token only: the time from the request's submission to its first
        /// step (its wait in the queue, for the server's metrics); `None` on every later token.
        queued: Option<Duration>,
    },
    /// The reply is complete.
    Finished {
        /// Why.
        reason: FinishReason,
        /// Tokens of the prompt.
        prompt_tokens: usize,
        /// Ids generated (sent as `Token` events).
        completion_tokens: usize,
        /// Prompt tokens the prefix cache held when the request was first admitted, not computed
        /// again (0 for a miss, with the cache off, or a request never admitted). A request
        /// preempted and readmitted keeps its first admission's count.
        cached_tokens: usize,
        /// The request's speculative decoding counts, when it speculated (`None` with
        /// speculation off, or for a request that does not take drafts).
        spec: Option<SpecStats>,
    },
    /// The request failed (a device failure, a shutdown, a non-finite logit); nothing follows.
    Error(String),
}

/// Why a request is refused at submission. Checked on the caller's side from the [`Limits`], and
/// again by the engine.
#[derive(Debug, Clone, PartialEq, Eq, thiserror::Error)]
pub enum SubmitError {
    /// No prompt tokens: there is nothing to predict from.
    #[error("the prompt has no tokens")]
    EmptyPrompt,
    /// The prompt leaves no position for a generated token: it needs fewer than `context` tokens.
    #[error("a prompt of {tokens} tokens leaves no room in a context of {context} tokens")]
    TooLong {
        /// Tokens of the prompt.
        tokens: usize,
        /// The context cap of one request.
        context: usize,
    },
    /// The prompt leaves no position for a generated token in the whole KV pool, even alone.
    #[error("a prompt of {tokens} tokens can never fit the KV pool of {pool_tokens} tokens")]
    NeverFits {
        /// Tokens of the prompt.
        tokens: usize,
        /// Token slots of the pool the engine uses.
        pool_tokens: usize,
    },
    /// A malformed request the limits do not cover (an id outside the vocabulary, unresolved
    /// sampling settings, an id already in use), named with its numbers.
    #[error("{0}")]
    Invalid(String),
    /// The engine is shutting down: no new request.
    #[error("the engine is shutting down")]
    ShuttingDown,
    /// The engine failed (a device error): no new request.
    #[error("the engine failed")]
    Failed,
}

/// Whether the engine can take requests.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Health {
    /// Running.
    Ready,
    /// A device error ended the engine thread; every request was told.
    Failed,
}

/// The engine's limits, known once the model is loaded.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct Limits {
    /// Positions one request may use (the model's context cap).
    pub context: usize,
    /// Token slots of the KV pool the engine allocates from (its blocks × 16).
    pub pool_tokens: usize,
    /// Requests running at once.
    pub max_running: usize,
    /// Rows one step computes at most.
    pub step_rows: usize,
}

impl Limits {
    /// The tokens a request may hold, prompt and reply together: `min(context, pool_tokens)` (the
    /// usual `max_model_len` convention). A request alone always fits the pool.
    pub fn bound(&self) -> usize {
        self.context.min(self.pool_tokens)
    }

    /// Refuses a prompt of `tokens` tokens that is empty or leaves no position for a generated
    /// token in the context ([`SubmitError::TooLong`]) or the pool ([`SubmitError::NeverFits`]).
    pub fn check_prompt(&self, tokens: usize) -> Result<(), SubmitError> {
        if tokens == 0 {
            return Err(SubmitError::EmptyPrompt);
        }
        if tokens >= self.context {
            return Err(SubmitError::TooLong {
                tokens,
                context: self.context,
            });
        }
        if tokens >= self.pool_tokens {
            return Err(SubmitError::NeverFits {
                tokens,
                pool_tokens: self.pool_tokens,
            });
        }
        Ok(())
    }
}

/// Counts the engine thread keeps, for start-up prints and checks.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct EngineStats {
    /// Steps run.
    pub steps: u64,
    /// Rows computed, all steps together.
    pub rows: u64,
    /// The most rows one step computed.
    pub peak_rows: usize,
    /// Preemptions, all steps together.
    pub preemptions: u64,
    /// Blocks free after the last step: neither held nor cached.
    pub free_blocks: usize,
    /// Blocks cached and unreferenced after the last step (prefix cache on): findable by a
    /// later request, evictable. Idle, `free_blocks + cached_blocks == total_blocks`.
    pub cached_blocks: usize,
    /// Blocks held by at least one request after the last step (0 once idle, else a leak).
    pub referenced_blocks: usize,
    /// Prompt tokens taken from the prefix cache at admission, all requests together.
    pub cached_tokens: u64,
    /// Cached blocks evicted to make room, all steps together.
    pub evictions: u64,
    /// Blocks the engine allocates from.
    pub total_blocks: usize,
    /// Submissions that found the control channel full and waited for room.
    pub control_waits: u64,
    /// Cancels and shutdowns that found the control channel full and took the fallback.
    pub fallbacks: u64,
    /// Requests running after the last step (admitted, not finished).
    pub running: usize,
    /// Requests waiting after the last step (not admitted yet, or preempted).
    pub waiting: usize,
    /// Steps by the rows they computed: `step_row_counts[i]` counts the steps with at most
    /// [`STEP_ROW_BOUNDS`]`[i]` rows and more than the bound before it; the last slot, the steps
    /// above every bound. Read as a histogram (`torclm:iteration_tokens_total`).
    pub step_row_counts: [u64; STEP_ROW_BOUNDS.len() + 1],
}

/// The upper bounds of [`EngineStats::step_row_counts`]: vLLM's for `iteration_tokens_total`
/// (`vllm/v1/metrics/loggers.py`), so a dashboard made for vLLM reads ours.
pub const STEP_ROW_BOUNDS: [u64; 13] = [
    1, 8, 16, 32, 64, 128, 256, 512, 1024, 2048, 4096, 8192, 16384,
];

impl EngineStats {
    /// Counts one step of `rows` rows in [`EngineStats::step_row_counts`].
    pub fn count_step_rows(&mut self, rows: usize) {
        let rows = rows as u64;
        let slot = STEP_ROW_BOUNDS
            .iter()
            .position(|&bound| rows <= bound)
            .unwrap_or(STEP_ROW_BOUNDS.len());
        self.step_row_counts[slot] += 1;
    }
}
