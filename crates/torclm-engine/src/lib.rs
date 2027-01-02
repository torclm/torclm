//! TorcLM's engine core: the loop that prefills a prompt and decodes greedily until a stop
//! ([`generate`]), teacher-forced scoring in the same shape ([`score`]), the greedy choice and
//! log-probabilities on the CPU ([`greedy`]), keyed sampling ([`sample`], [`philox`]), a loaded
//! model behind one [`Step`] interface ([`Session`]), and the scheduler that shares steps and KV
//! blocks between requests ([`schedule`], over a [`Queue`] of [`Seq`]s, turned into a step batch
//! by [`build_batch`]). [`EngineCore`] runs requests through them step by step (stops, cancels,
//! preemption, failure), and [`spawn`] runs it on the engine thread, the GPU's sole owner, behind
//! an [`EngineHandle`] the async side holds. [`bench`] measures its speed (`torclm bench` and the
//! GPU checks' speed receipts).
//!
//! The core names no model: a [`Session`] takes the [`Family`](torclm_model::Family) the
//! registry chose, and the loop only sees [`Step`], so the CPU tests drive it with a fake.
//! Text (chat template, tokenizer, streaming whole characters) is the caller's: the loop takes
//! and returns token ids.

pub mod bench;
mod config;
mod core;
mod error;
mod events;
mod generate;
pub mod greedy;
pub mod launch;
pub mod philox;
mod prefix;
mod request;
pub mod sample;
mod scheduler;
mod session;
pub mod spec;
pub mod tap;
#[cfg(feature = "testing")]
#[doc(hidden)]
pub mod testing;
mod thread;

pub use self::core::{EngineCore, PhaseTimes, StepReport};
pub use config::{ConfigError, EngineConfig, MAX_PROMPT_ROWS_ALONE};
pub use error::EngineError;
pub use events::{
    EngineStats, Event, FinishReason, Health, Limits, RequestOptions, STEP_ROW_BOUNDS, SubmitError,
};
pub use generate::{
    GenerateOptions, Generated, SCORED_TOP, Sampled, Step, StepChoices, StepOut, StepPhases,
    StopReason, generate, position_scores, score,
};
pub use prefix::{ROPE_AS_CONFIGURED, checkpoint_name, prefix_root, rope_settings};
pub use request::{Queue, Seq};
pub use sample::{Sampling, SamplingRequest, apply_penalties, fallback_seed, sample};
pub use scheduler::{Plan, PlanEntry, build_batch, schedule};
pub use session::{OpenEvent, PROBE_CHUNK_BYTES, Session, SessionOptions};
pub use spec::{DraftWeights, SpecConfig, SpecConfigError, SpecStats};
pub use thread::{EngineHandle, EngineInbox, spawn};
