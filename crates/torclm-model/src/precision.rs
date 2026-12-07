//! The precision configuration (design §5.8): one typed record of the lossy choices a model is
//! served with, each field with a recorded default. The active set is printed at start-up
//! (`precision attention_p=bf16`), marked on every bench line, and named in the prefix cache's
//! root, so blocks computed under one configuration are never served under another. `--exact`
//! ([`PrecisionConfig::exact`]) sets every field to its exact value.
//!
//! It is orthogonal to the reproducible mode, which chooses how projections are routed (bits
//! independent of the batch), not how precisely anything is computed.

use std::fmt;

use torclm_kernels::registry::Kernels;

pub use torclm_kernels::registry::AttentionP;

/// The lossy choices of a served model, one field each. The default is the configuration a
/// family is served with unless the operator asks for `--exact`.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub struct PrecisionConfig {
    /// The precision of prompt attention's weights `p`. Default [`AttentionP::Bf16`]: the
    /// tensor-core FlashAttention-2 kernel, the owner's call of 7 December 2026 (M4 design §9,
    /// question 1). A mode that loses some precision: by the owner's decision of 7 December it is
    /// held to its own references (made by `transformers` with the kernel's rounding,
    /// `oracle/bf16p_attention.py`) and tolerances derived from them by the usual method, where
    /// `--exact` keeps the references it always had; its gain and quality change are recorded in
    /// `docs/kernels.md` ("Tensor-core prompt attention"). Exact: [`AttentionP::F32`].
    pub attention_p: AttentionP,
}

impl PrecisionConfig {
    /// Every field at its exact value (`--exact`).
    pub const EXACT: PrecisionConfig = PrecisionConfig {
        attention_p: AttentionP::F32,
    };

    /// The configuration for a command line: [`PrecisionConfig::EXACT`] with `--exact`, the
    /// default otherwise.
    pub fn from_exact(exact: bool) -> PrecisionConfig {
        if exact {
            PrecisionConfig::EXACT
        } else {
            PrecisionConfig::default()
        }
    }

    /// True when every field is at its exact value.
    pub fn is_exact(&self) -> bool {
        *self == PrecisionConfig::EXACT
    }

    /// Makes `kernels` run this configuration.
    pub fn apply(&self, kernels: &mut Kernels) {
        kernels.attention_p = self.attention_p;
    }

    /// The configuration `kernels` runs.
    pub fn of(kernels: &Kernels) -> PrecisionConfig {
        PrecisionConfig {
            attention_p: kernels.attention_p,
        }
    }

    /// The start-up line: `precision attention_p=bf16`.
    pub fn line(&self) -> String {
        format!("precision {self}")
    }
}

/// Every field as `name=value`, space separated, in declaration order (`attention_p=bf16`): the
/// spelling of the start-up line, the bench receipts and the prefix cache's root.
impl fmt::Display for PrecisionConfig {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "attention_p={}", self.attention_p.as_str())
    }
}
