//! The comparison rule: how a candidate (a second reference now, TorcLM later) is judged against
//! a reference. The rule is fixed before the first TorcLM forward pass and never loosened: a
//! change is a new tolerances file that says why.
//!
//! Terms. At generated position `i` the reference has a top-20 list of `(id, log-probability)`,
//! best first. **gap(i)** is the reference's top-1 log-probability minus its top-2. A **near-tie**
//! is a position with gap(i) < δ; its **tied set** is the reference's top-20 ids whose
//! log-probability is within δ of the top-1 (strictly less than δ below it). Two ids that close
//! can swap under a change in rounding, and nothing after the swap is comparable.
//!
//! **Free run** ([`free_run`]): the candidate decodes on its own. Its ids must equal the
//! reference's exactly from position 0. At the first near-tie the candidate's id must be in the
//! tied set, and the comparison stops there (a pass): the texts diverge legitimately after it.
//!
//! **Teacher-forced** ([`teacher_forced`]): the candidate is fed the reference's greedy ids and
//! scored at every position. At each position `i`:
//! - (a) the same top-1 as the reference or, at a near-tie, a top-1 in the tied set;
//! - (b) the reference's top-1 is in the candidate's top-20, and the candidate's top-1 is in the
//!   reference's top-20;
//! - (c) |reference top-1 log-probability − the candidate's log-probability of that id| ≤ ε.
//!
//! Per prompt, over the positions:
//! - (d) the mean over positions and the **plausible** reference ids (top-20 ids with
//!   log-probability above −10) of |reference log-probability − candidate's log-probability of
//!   that id| ≤ ε̄_mean;
//! - (e) |NLL_ref − NLL_cand| ≤ ε̄_nll, NLL being the mean over positions of −log-probability of
//!   the reference's greedy id.
//!
//! A free run compares ids exactly, so a candidate that stops early or goes on is a difference
//! even when the ids it has match: [`FreeRun::LengthMismatch`] says so (a `Fail` carries one
//! candidate id and cannot).
//!
//! The tolerances δ, ε, ε̄_mean, ε̄_nll are twice the spread between two correct references (see
//! [`crate::tolerances`]). The top-k overlap idea is credited in `CREDITS.md`.

use crate::files::{OracleFile, PositionScores};
use crate::tolerances::Tolerances;

/// A position is uncertain when the reference's gap is below this many nats.
pub const UNCERTAIN_GAP: f64 = 1.0;

/// A reference top-20 id is plausible when its log-probability is above this.
pub const PLAUSIBLE_LOGPROB: f64 = -10.0;

/// gap(i): the reference's top-1 log-probability minus its top-2, at position `i`.
pub fn gap(reference: &OracleFile, i: usize) -> f64 {
    let top = &reference.top_logprobs[i];
    top[0].1 - top[1].1
}

/// The tied set at position `i`: the reference's top-20 ids within `delta` of its top-1, empty
/// unless the position is a near-tie.
pub fn tied_set(reference: &OracleFile, i: usize, delta: f64) -> Vec<u32> {
    if gap(reference, i) >= delta {
        return Vec::new();
    }
    let top = &reference.top_logprobs[i];
    top.iter()
        .filter(|(_, lp)| top[0].1 - lp < delta)
        .map(|&(id, _)| id)
        .collect()
}

/// The outcome of a free run.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum FreeRun {
    /// Every compared position matched.
    Pass {
        /// Positions compared exactly before the stop.
        compared: usize,
        /// The near-tie where the comparison stopped, if it did.
        near_tie_at: Option<usize>,
    },
    /// The candidate's id differs from the reference's at `position`.
    Fail {
        /// First position that differs.
        position: usize,
        /// The reference's id.
        expected: u32,
        /// The candidate's id.
        got: u32,
    },
    /// No near-tie ended the comparison and the candidate has another number of ids (a run that
    /// stops early or goes on is a difference, even if the ids it has match).
    LengthMismatch {
        /// The reference's number of ids.
        expected: usize,
        /// The candidate's.
        got: usize,
    },
}

/// Free-run comparison of the candidate's greedy ids with the reference's, under `delta`.
pub fn free_run(reference: &OracleFile, candidate: &[u32], delta: f64) -> FreeRun {
    for (i, &expected) in reference.greedy_ids.iter().enumerate() {
        let Some(&got) = candidate.get(i) else { break };
        let tied = tied_set(reference, i, delta);
        if !tied.is_empty() {
            return if tied.contains(&got) {
                FreeRun::Pass {
                    compared: i,
                    near_tie_at: Some(i),
                }
            } else {
                FreeRun::Fail {
                    position: i,
                    expected,
                    got,
                }
            };
        }
        if got != expected {
            return FreeRun::Fail {
                position: i,
                expected,
                got,
            };
        }
    }
    let expected = reference.greedy_ids.len();
    if candidate.len() == expected {
        FreeRun::Pass {
            compared: expected,
            near_tie_at: None,
        }
    } else {
        FreeRun::LengthMismatch {
            expected,
            got: candidate.len(),
        }
    }
}

/// What a passing teacher-forced comparison measured.
#[derive(Debug, Clone, PartialEq)]
pub struct TeacherForcedReport {
    /// Largest (c) difference over the positions.
    pub max_top1: f64,
    /// (d), the mean absolute difference over positions and the plausible reference ids.
    pub mean_abs: f64,
    /// (e), |NLL_ref − NLL_cand|.
    pub nll_diff: f64,
    /// The near-tie positions (where clause (a) was relaxed).
    pub near_ties: Vec<usize>,
}

/// The first clause a teacher-forced comparison broke.
#[derive(Debug, Clone, PartialEq, thiserror::Error)]
pub enum TeacherForcedFailure {
    /// The candidate scored a different number of positions, or a list of the wrong length.
    #[error("the candidate scored {got} positions (or lists), the reference has {expected}")]
    Shape {
        /// What the reference has.
        expected: usize,
        /// What the candidate gave.
        got: usize,
    },
    /// Clause (a): another top-1 outside the tied set.
    #[error("position {position}: top-1 is {got}, the reference's is {expected} (clause a)")]
    Top1 {
        /// The position.
        position: usize,
        /// The reference's top-1 id.
        expected: u32,
        /// The candidate's.
        got: u32,
    },
    /// Clause (b): an id missing from the other side's top-20.
    #[error("position {position}: {detail} (clause b)")]
    Membership {
        /// The position.
        position: usize,
        /// Which id is missing from which list.
        detail: String,
    },
    /// Clause (c): the top-1 log-probability is too far.
    #[error("position {position}: top-1 log-probability differs by {diff} > {epsilon} (clause c)")]
    Top1Logprob {
        /// The position.
        position: usize,
        /// The measured |difference|.
        diff: f64,
        /// ε.
        epsilon: f64,
    },
    /// Clause (d).
    #[error("mean |difference| over the reference's top-20 is {value} > {limit} (clause d)")]
    MeanAbs {
        /// Measured.
        value: f64,
        /// ε̄_mean.
        limit: f64,
    },
    /// Clause (e).
    #[error("NLL differs by {value} > {limit} (clause e)")]
    Nll {
        /// Measured.
        value: f64,
        /// ε̄_nll.
        limit: f64,
    },
}

/// Compares a teacher-forced candidate with the reference under `tol`: every position by clauses
/// (a) to (c), then the prompt by (d) and (e). Fails with the first clause broken.
pub fn teacher_forced(
    reference: &OracleFile,
    candidate: &[PositionScores],
    tol: &Tolerances,
) -> Result<TeacherForcedReport, TeacherForcedFailure> {
    let n = reference.top_logprobs.len();
    if candidate.len() != n {
        return Err(TeacherForcedFailure::Shape {
            expected: n,
            got: candidate.len(),
        });
    }
    let (mut max_top1, mut sum_abs, mut count) = (0.0_f64, 0.0_f64, 0_usize);
    let (mut nll_ref, mut nll_cand) = (0.0_f64, 0.0_f64);
    let mut near_ties = Vec::new();
    for (i, (c, top)) in candidate.iter().zip(&reference.top_logprobs).enumerate() {
        if c.of_reference_top.len() != top.len() || c.top.is_empty() {
            return Err(TeacherForcedFailure::Shape {
                expected: top.len(),
                got: c.of_reference_top.len(),
            });
        }
        let (ref_id, ref_lp) = top[0];
        let cand_id = c.top[0].0;
        let tied = tied_set(reference, i, tol.delta);
        if !tied.is_empty() {
            near_ties.push(i);
        }
        if cand_id != ref_id && !tied.contains(&cand_id) {
            return Err(TeacherForcedFailure::Top1 {
                position: i,
                expected: ref_id,
                got: cand_id,
            });
        }
        if !c.top.iter().any(|&(id, _)| id == ref_id) {
            return Err(TeacherForcedFailure::Membership {
                position: i,
                detail: format!("the reference's top-1 {ref_id} is not in the candidate's top-20"),
            });
        }
        if !top.iter().any(|&(id, _)| id == cand_id) {
            return Err(TeacherForcedFailure::Membership {
                position: i,
                detail: format!("the candidate's top-1 {cand_id} is not in the reference's top-20"),
            });
        }
        let diff = (ref_lp - c.of_reference_top[0]).abs();
        if diff > tol.epsilon {
            return Err(TeacherForcedFailure::Top1Logprob {
                position: i,
                diff,
                epsilon: tol.epsilon,
            });
        }
        max_top1 = max_top1.max(diff);
        for (&(_, r), &lp) in top.iter().zip(&c.of_reference_top) {
            if r > PLAUSIBLE_LOGPROB {
                sum_abs += (r - lp).abs();
                count += 1;
            }
        }
        // The reference's greedy id is its top-1 (equal log-probabilities when two tie).
        let greedy = reference.greedy_ids[i];
        let at = top.iter().position(|&(id, _)| id == greedy).unwrap_or(0);
        nll_ref -= top[at].1;
        nll_cand -= c.of_reference_top[at];
    }
    let mean_abs = if count == 0 {
        0.0
    } else {
        sum_abs / count as f64
    };
    let nll_diff = ((nll_ref - nll_cand) / n as f64).abs();
    if mean_abs > tol.epsilon_mean {
        return Err(TeacherForcedFailure::MeanAbs {
            value: mean_abs,
            limit: tol.epsilon_mean,
        });
    }
    if nll_diff > tol.epsilon_nll {
        return Err(TeacherForcedFailure::Nll {
            value: nll_diff,
            limit: tol.epsilon_nll,
        });
    }
    Ok(TeacherForcedReport {
        max_top1,
        mean_abs,
        nll_diff,
        near_ties,
    })
}
