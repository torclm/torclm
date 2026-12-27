//! Speculative decoding (0.7.0, design §4.3-4.7): a drafter proposes the next few ids of a
//! request, one verify step computes `[last token, d1..dk]` as consecutive decode rows of that
//! request, and the drafts are kept while they equal the model's own greedy choices, plus the
//! model's next id. A greedy reply is the plain decoder's by construction (checked id for id).
//!
//! - [`config`]: `--speculative-config`, vLLM's keys ([`SpecConfig::parse_json`]).
//! - [`ngram`]: the prompt-lookup drafter ([`NgramDrafter`]).
//! - [`driver`]: what a verify step's ids give ([`accept_greedy`]), and the counts a request
//!   keeps ([`SpecStats`]).
//!
//! The engine core runs the verify step ([`crate::EngineCore`]): off unless configured, only for
//! greedy requests whose choice the device makes, one request at a time (a batch of verifying
//! requests comes later).

pub mod config;
pub mod driver;
pub mod ngram;

pub use config::{SpecConfig, SpecConfigError};
pub use driver::{SpecStats, accept_greedy, spec_budget};
pub use ngram::{Drafter, NgramDrafter};
