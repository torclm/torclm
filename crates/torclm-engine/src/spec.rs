//! Speculative decoding (0.7.0, design §4.3-4.7): a drafter proposes the next few ids of a
//! request, one verify step computes `[last token, d1..dk]` as consecutive decode rows of that
//! request, and the drafts are kept by the model's own choices, plus the model's next id. A
//! greedy reply keeps the drafts equal to its greedy ids, so it is the plain decoder's by
//! construction (checked id for id); a sampled reply goes through the rejection sampler
//! ([`reject`]), which keeps the plain sampler's distribution (and, for the n-gram drafter's
//! point-mass drafts, its very ids for the same seed).
//!
//! - [`config`]: `--speculative-config`, vLLM's keys ([`SpecConfig::parse_json`]).
//! - [`ngram`]: the prompt-lookup drafter ([`NgramDrafter`]).
//! - [`driver`]: what a greedy verify step's ids give ([`accept_greedy`]), the settings the
//!   rejection sampler covers ([`covers`]), the drafts a step allows ([`spec_budget`]), and the
//!   counts a request keeps ([`SpecStats`]).
//! - [`reject`]: the rejection sampler ([`accept`]).
//! - [`eagle3`]: the EAGLE-3 drafter's passes (0.7.0 V11): which rows catch up after a step, and
//!   the chained drafts ([`DraftPass`], run by [`Step::draft`](crate::Step::draft)).
//!
//! The engine core runs the verify steps ([`crate::EngineCore`]): off unless configured, for
//! every decoding request whose settings are covered, in batches (0.7.0 V7).

pub mod config;
pub mod driver;
pub mod eagle3;
pub mod ngram;
pub mod reject;

pub use config::{DraftWeights, SpecConfig, SpecConfigError};
pub use driver::{SpecStats, accept_greedy, covers, spec_budget};
pub use eagle3::{DraftLimits, DraftPass, DraftSource};
pub use ngram::{Drafter, NgramDrafter};
pub use reject::{Draft, Draws, accept, accept_each};
