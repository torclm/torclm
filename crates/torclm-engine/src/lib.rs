//! TorcLM's engine core for one request at a time: the loop that prefills a prompt and decodes
//! greedily until a stop ([`generate`]), teacher-forced scoring in the same shape ([`score`]),
//! the greedy choice and log-probabilities on the CPU ([`greedy`]), keyed sampling ([`sample`],
//! [`philox`]), and a loaded model behind one
//! [`Step`] interface ([`Session`]).
//!
//! The core names no model: a [`Session`] takes the [`Family`](torclm_model::Family) the
//! registry chose, and the loop only sees [`Step`], so the CPU tests drive it with a fake.
//! Text (chat template, tokenizer, streaming whole characters) is the caller's: the loop takes
//! and returns token ids.

mod error;
mod generate;
pub mod greedy;
pub mod philox;
pub mod sample;
mod session;

pub use error::EngineError;
pub use generate::{GenerateOptions, Generated, SCORED_TOP, Step, StopReason, generate, score};
pub use sample::{Sampling, SamplingRequest, fallback_seed, sample};
pub use session::{PROBE_CHUNK_BYTES, Session, SessionOptions};
