//! Reading TorcLM's reference outputs ("oracles") and the rule that compares against them.
//!
//! The reference outputs come from Hugging Face `transformers` (see `oracle/` in the repository).
//! This crate has these parts:
//!
//! - [`files`]: the oracle folder as data ([`read_dir`], [`OracleFile`], [`Manifest`]);
//! - [`rule`]: the comparison rule ([`free_run`], [`teacher_forced`]); its doc comment is the
//!   rule, and `docs/checks.md` repeats it;
//! - [`tolerances`]: the tolerances, derived from the gap between two references and written
//!   down before TorcLM runs a forward pass ([`spread`], [`tolerances()`]);
//! - [`sensitivity`]: each prompt's sensitivity to the nudges (a RoPE frequency by one FP32 step,
//!   the kernel route), measured when the references are made, which the default mode's
//!   verdicts read;
//! - [`quality`]: a quantized checkpoint's top-1 agreement and KL against the BF16 model's
//!   reference, informative;
//! - [`rope_dump`]: the RoPE tables dumped from the reference implementation ([`RopeDump`]).
//!
//! Nothing here touches a GPU.

pub mod files;
pub mod quality;
pub mod rope_dump;
pub mod rule;
pub mod sensitivity;
pub mod tolerances;

pub use files::{
    Manifest, OracleError, OracleFile, PositionScores, TeacherForced, WEIGHTS_FP8_DEQUANTIZED,
    WEIGHTS_NVFP4_DEQUANTIZED, read_dir,
};
pub use quality::Quality;
pub use rope_dump::{RopeDump, RopeDumpTable};
pub use rule::{
    FreeRun, PLAUSIBLE_LOGPROB, TeacherForcedFailure, TeacherForcedReport, UNCERTAIN_GAP,
    corpus_nll, corpus_nll_diff, corpus_nll_standard_error, corpus_nll_standard_error_between,
    free_run, gap, teacher_forced, tied_set,
};
pub use sensitivity::{PromptSensitivity, Sensitivity};
pub use tolerances::{
    PromptSpread, Spread, Tolerances, prompt_spread, prompt_spread_between, read_tolerances_for,
    spread, spread_between, tolerances,
};
