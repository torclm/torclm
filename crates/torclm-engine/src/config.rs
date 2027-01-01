//! The engine's limits: how many requests run, how many rows a step computes, how long a prompt
//! chunk may be while others run.

use torclm_cache::BlockHash;
use torclm_model::MAX_LOGIT_ROWS;

use crate::spec::SpecConfig;

/// The engine's limits. The defaults are the approved ones (design §3.3); they are printed at
/// start-up and measured, not knobs to multiply.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct EngineConfig {
    /// Requests running at once (admitted, holding blocks); the others wait.
    pub max_running: usize,
    /// Rows one step computes at most, prompt and decode rows together.
    pub step_rows: usize,
    /// Rows of one prompt chunk at most while any other request runs (a request alone takes the
    /// whole budget).
    pub prefill_cap: usize,
    /// Messages the control channel to the engine thread holds before a sender waits.
    pub control_capacity: usize,
    /// Blocks the engine uses, when fewer than the pool (a check on a small pool); `None` uses
    /// the whole pool.
    ///
    /// # Contract
    ///
    /// The allocator then has fewer blocks than the context cap may need: the engine stops a
    /// request at `min(context cap, allocator blocks × 16)` tokens and refuses at submit a prompt
    /// past that bound, so a request alone always fits (see [`schedule`](crate::schedule)).
    pub block_limit: Option<u32>,
    /// The prefix cache: `Some(root)` turns it on, every block name chained from `root`
    /// ([`BlockHash::root`], naming the checkpoint, RoPE settings, dtype and mode the session
    /// runs with); `None` (the default) leaves it off, and the engine allocates exactly as
    /// without one.
    pub prefix_cache: Option<BlockHash>,
    /// Speculative decoding (`--speculative-config`, 0.7.0): `None` (the default) decodes one
    /// id a step. With n-gram drafts, a greedy request whose choice the device makes, running
    /// alone, verifies its drafts in one step; its reply is the plain decoder's, id for id.
    pub spec: Option<SpecConfig>,
    /// The live event stream (`--events`, 0.9.0): `Some(n)` keeps an event tap with a ring of `n`
    /// events ([`crate::tap`]); `None` (the default) has none, and the engine runs as without.
    pub events: Option<usize>,
}

impl Default for EngineConfig {
    fn default() -> EngineConfig {
        EngineConfig {
            max_running: 8,
            step_rows: 2048,
            prefill_cap: 512,
            control_capacity: 64,
            block_limit: None,
            prefix_cache: None,
            spec: None,
            events: None,
        }
    }
}

/// A limit the engine cannot run with.
#[derive(Debug, Clone, PartialEq, Eq, thiserror::Error)]
pub enum ConfigError {
    /// A limit that must be at least 1.
    #[error("{name} must be at least 1")]
    Zero {
        /// The limit.
        name: &'static str,
    },
    /// More running requests than a step can return logits for (each may want its row's logits
    /// in the same step).
    #[error("max_running is {max_running}; a step returns at most {max} logit rows")]
    TooManyRunning {
        /// The limit asked for.
        max_running: usize,
        /// [`MAX_LOGIT_ROWS`].
        max: usize,
    },
    /// A step budget smaller than the running requests: a decoding request could wait forever
    /// behind the others.
    #[error("step_rows ({step_rows}) must be at least max_running ({max_running})")]
    BudgetBelowRunning {
        /// The step budget.
        step_rows: usize,
        /// The running limit.
        max_running: usize,
    },
    /// A step budget other than the model's: the model's workspace holds `model_rows` rows, and
    /// one number sizes both ([`EngineCore::new`](crate::EngineCore::new) refuses it).
    #[error("step_rows ({step_rows}) differs from the model's step of {model_rows} rows")]
    StepRowsDiffer {
        /// The engine's step budget.
        step_rows: usize,
        /// The rows the model's step holds.
        model_rows: usize,
    },
    /// More running requests than the model's step holds tables for
    /// ([`Step::max_sequences`](crate::Step::max_sequences): the session's `max_running`, which
    /// sizes its step inputs); [`EngineCore::new`](crate::EngineCore::new) refuses it.
    #[error("max_running ({max_running}) is above the model's step of {model_sequences} requests")]
    RunningAboveModel {
        /// The engine's running limit.
        max_running: usize,
        /// The requests the model's step holds.
        model_sequences: usize,
    },
    /// A prefill chunk cap above the step budget: a chunk never gets more than the budget.
    #[error("prefill_cap ({prefill_cap}) is above step_rows ({step_rows})")]
    PrefillCapAboveBudget {
        /// The chunk cap.
        prefill_cap: usize,
        /// The step budget.
        step_rows: usize,
    },
}

impl EngineConfig {
    /// Refuses limits the scheduler cannot make progress with: a zero, more running requests than
    /// [`MAX_LOGIT_ROWS`], a prefill cap above the step budget, or a step budget below the running
    /// limit (so the first admitted
    /// request always gets a row, which is what keeps the queue moving).
    ///
    /// The engine calls it before the first [`schedule`](crate::schedule): the scheduler's
    /// liveness assumes it (`schedule` asserts it in debug builds).
    pub fn check(&self) -> Result<(), ConfigError> {
        let zero = [
            ("max_running", self.max_running),
            ("step_rows", self.step_rows),
            ("prefill_cap", self.prefill_cap),
            ("control_capacity", self.control_capacity),
            (
                "block_limit",
                self.block_limit.map_or(1, |blocks| blocks as usize),
            ),
        ];
        if let Some(&(name, _)) = zero.iter().find(|(_, value)| *value == 0) {
            return Err(ConfigError::Zero { name });
        }
        if self.max_running > MAX_LOGIT_ROWS {
            return Err(ConfigError::TooManyRunning {
                max_running: self.max_running,
                max: MAX_LOGIT_ROWS,
            });
        }
        if self.prefill_cap > self.step_rows {
            return Err(ConfigError::PrefillCapAboveBudget {
                prefill_cap: self.prefill_cap,
                step_rows: self.step_rows,
            });
        }
        if self.step_rows < self.max_running {
            return Err(ConfigError::BudgetBelowRunning {
                step_rows: self.step_rows,
                max_running: self.max_running,
            });
        }
        Ok(())
    }
}
