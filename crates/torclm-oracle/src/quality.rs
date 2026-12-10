//! A quantized checkpoint's own quality against the original BF16 model: informative, never a
//! gate (it measures the makers' quantization, not the engine).
//!
//! The candidate is a run of the quantized checkpoint (its dequantized BF16 copy) teacher-forced
//! from the BF16 model's reference, so both are scored on the same ids at every position. Two
//! figures, per prompt and over the corpus (every position of every prompt together):
//!
//! - **top-1 agreement**: the share of positions where the candidate's top-1 id is the
//!   reference's;
//! - **KL(BF16 ‖ candidate)**, the mean over positions of the divergence of the candidate's
//!   distribution from the reference's, over the reference's top-20 ids plus one bucket for the
//!   rest of the mass: with `p` the reference's probabilities of its top-20 and `q` the
//!   candidate's of the same ids, `Σ p ln(p / q) + p_rest ln(p_rest / q_rest)`,
//!   `p_rest = 1 − Σ p` and `q_rest = 1 − Σ q`. The rest masses are floored at [`REST_FLOOR`]:
//!   the log-probabilities are FP32 values, so a sum of twenty probabilities is good to about
//!   1e-7 and a smaller rest is rounding, not mass.

use serde::Serialize;

use crate::files::{OracleError, OracleFile};
use crate::tolerances::forced_from;

/// The smallest rest mass counted as such (see the module comment).
pub const REST_FLOOR: f64 = 1e-6;

/// Top-1 agreement and KL over some positions.
#[derive(Debug, Clone, Copy, PartialEq, Serialize)]
pub struct Figures {
    /// Positions measured.
    pub positions: usize,
    /// Share of positions with the reference's top-1 id as the candidate's top-1.
    pub top1_agreement: f64,
    /// Mean KL(reference ‖ candidate) over the positions, in nats.
    pub kl: f64,
}

/// One prompt's figures.
#[derive(Debug, Clone, PartialEq, Serialize)]
pub struct PromptQuality {
    /// The prompt id.
    pub prompt: String,
    /// Its figures.
    #[serde(flatten)]
    pub figures: Figures,
}

/// A candidate's quality against the BF16 reference.
#[derive(Debug, Clone, PartialEq, Serialize)]
pub struct Quality {
    /// Per prompt, in the reference's order.
    pub prompts: Vec<PromptQuality>,
    /// Over every position of every prompt.
    pub corpus: Figures,
}

/// KL(p ‖ q) over twenty log-probabilities and the rest bucket (see the module comment).
pub fn kl_top_k(reference: &[f64], candidate: &[f64]) -> f64 {
    let (mut kl, mut p_sum, mut q_sum) = (0.0_f64, 0.0_f64, 0.0_f64);
    for (&lp, &lq) in reference.iter().zip(candidate) {
        let p = lp.exp();
        kl += p * (lp - lq);
        p_sum += p;
        q_sum += lq.exp();
    }
    let p_rest = (1.0 - p_sum).max(REST_FLOOR);
    let q_rest = (1.0 - q_sum).max(REST_FLOOR);
    kl + p_rest * (p_rest / q_rest).ln()
}

/// Measures `candidate` (teacher-forced from `reference`) against `reference`, prompt by prompt
/// and over the corpus. The slices must hold the same prompts in the same order; a NaN figure is
/// refused.
pub fn measure(reference: &[OracleFile], candidate: &[OracleFile]) -> Result<Quality, OracleError> {
    if reference.len() != candidate.len() {
        return Err(OracleError::Inconsistent(format!(
            "{} reference files, {} candidate files",
            reference.len(),
            candidate.len()
        )));
    }
    let (mut prompts, mut all_agree, mut all_kl, mut all_n) = (Vec::new(), 0_usize, 0.0, 0_usize);
    for (r, c) in reference.iter().zip(candidate) {
        let tf = forced_from(r, c, "the candidate")?;
        let n = r.top_logprobs.len();
        if n == 0 {
            return Err(OracleError::Inconsistent(format!(
                "{}: no generated position",
                r.id
            )));
        }
        let (mut agree, mut kl) = (0_usize, 0.0_f64);
        for (top, scores) in r.top_logprobs.iter().zip(&tf.scores) {
            let own_top1 = scores.top.first().map(|e| e.0);
            if own_top1 == Some(top[0].0) {
                agree += 1;
            }
            let lp: Vec<f64> = top.iter().map(|e| e.1).collect();
            kl += kl_top_k(&lp, &scores.of_reference_top);
        }
        if kl.is_nan() {
            return Err(OracleError::Inconsistent(format!(
                "{}: the KL is NaN",
                r.id
            )));
        }
        prompts.push(PromptQuality {
            prompt: r.id.clone(),
            figures: Figures {
                positions: n,
                top1_agreement: agree as f64 / n as f64,
                kl: kl / n as f64,
            },
        });
        all_agree += agree;
        all_kl += kl;
        all_n += n;
    }
    if all_n == 0 {
        return Err(OracleError::Inconsistent("no prompt".to_string()));
    }
    Ok(Quality {
        prompts,
        corpus: Figures {
            positions: all_n,
            top1_agreement: all_agree as f64 / all_n as f64,
            kl: all_kl / all_n as f64,
        },
    })
}
