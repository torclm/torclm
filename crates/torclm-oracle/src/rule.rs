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
//! reference's exactly from position 0, except at a near-tie: there the candidate may pick the
//! reference's own id (the comparison goes on) or another id of the tied set (the comparison stops
//! there, a pass: the texts diverge legitimately after it); an id outside the tied set fails.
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
//! Over the whole corpus (all positions of all prompts together):
//! - (f) |NLL_ref − NLL_cand| ≤ ε_nll_corpus ([`corpus_nll`]).
//!
//! A free run compares ids exactly, so a candidate that stops early or goes on is a difference
//! even when the ids it has match: [`FreeRun::LengthMismatch`] says so (a `Fail` carries one
//! candidate id and cannot).
//!
//! The tolerances δ, ε, ε̄_mean, ε̄_nll are twice the spread between two correct references;
//! ε_nll_corpus is twice the standard error of the two references' corpus NLL difference
//! ([`corpus_nll_standard_error`]; the owner's decision of 6 December 2026, "a corpus limit that
//! cannot shrink by cancellation"). See [`crate::tolerances`]. The top-k overlap idea is credited in `CREDITS.md`.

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
///
/// NaN-safe in the strict direction: a NaN gap is not `>= delta` and falls through, but the
/// filter's `<` is false for any NaN, so a NaN entry is left out of the set and a NaN top-1
/// leaves it empty. A NaN never brings an id into the set, so it cannot excuse a divergence.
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
        /// Positions compared (and equal) before the stop.
        compared: usize,
        /// The near-tie where the candidate took another tied id and the comparison stopped.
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

/// Free-run comparison of the candidate's greedy ids with the reference's, under `delta`: equal
/// ids go on, also at a near-tie; the first different id passes and stops the comparison if it is
/// in the tied set of a near-tie, and fails otherwise.
pub fn free_run(reference: &OracleFile, candidate: &[u32], delta: f64) -> FreeRun {
    for (i, &expected) in reference.greedy_ids.iter().enumerate() {
        let Some(&got) = candidate.get(i) else { break };
        if got == expected {
            continue; // equal, also at a near-tie: the comparison goes on
        }
        let excused = tied_set(reference, i, delta).contains(&got);
        return if excused {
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

/// True when `value` is at most `limit`; false when either is NaN, so a NaN never passes a clause.
fn within(value: f64, limit: f64) -> bool {
    value <= limit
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
    /// The candidate's scores do not have the reference's shape (`what` says which count).
    #[error("{what}: the reference has {expected}, the candidate {got}")]
    Shape {
        /// What was counted, for example `positions of 02-long-text`.
        what: String,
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
    /// No generated position to compare (a prompt, or the whole corpus): nothing to average.
    #[error("no generated position to compare")]
    NoPositions,
    /// Clause (f).
    #[error("corpus NLL differs by {value} > {limit} (clause f)")]
    NllCorpus {
        /// Measured.
        value: f64,
        /// ε_nll_corpus.
        limit: f64,
    },
}

/// Compares a teacher-forced candidate with the reference under `tol`: every position by clauses
/// (a) to (c), then the prompt by (d) and (e). Fails with the first clause broken. A reference
/// with no generated position is refused ([`TeacherForcedFailure::NoPositions`]), and every
/// limit is compared so that a NaN fails it.
pub fn teacher_forced(
    reference: &OracleFile,
    candidate: &[PositionScores],
    tol: &Tolerances,
) -> Result<TeacherForcedReport, TeacherForcedFailure> {
    let n = reference.top_logprobs.len();
    if n == 0 {
        return Err(TeacherForcedFailure::NoPositions);
    }
    if candidate.len() != n {
        return Err(TeacherForcedFailure::Shape {
            what: format!("positions scored in {}", reference.id),
            expected: n,
            got: candidate.len(),
        });
    }
    let (mut max_top1, mut sum_abs, mut count) = (0.0_f64, 0.0_f64, 0_usize);
    let (mut nll_ref, mut nll_cand) = (0.0_f64, 0.0_f64);
    let mut near_ties = Vec::new();
    for (i, (c, top)) in candidate.iter().zip(&reference.top_logprobs).enumerate() {
        if c.of_reference_top.len() != top.len() {
            return Err(TeacherForcedFailure::Shape {
                what: format!(
                    "{}, position {i}: log-probabilities of the reference's top-k",
                    reference.id
                ),
                expected: top.len(),
                got: c.of_reference_top.len(),
            });
        }
        if c.top.is_empty() {
            return Err(TeacherForcedFailure::Shape {
                what: format!("{}, position {i}: the candidate's own top-k", reference.id),
                expected: top.len(),
                got: 0,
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
        if !within(diff, tol.epsilon) {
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
    if !within(mean_abs, tol.epsilon_mean) {
        return Err(TeacherForcedFailure::MeanAbs {
            value: mean_abs,
            limit: tol.epsilon_mean,
        });
    }
    if !within(nll_diff, tol.epsilon_nll) {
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

/// |NLL_ref − NLL_cand| over every position of every prompt together (clause (f)): NLL is the
/// mean of −log-probability of the reference's greedy id. Each candidate must have scored every
/// position of its reference file, with `of_reference_top` as long as the reference's top-k (the
/// checks of [`teacher_forced`] and of `spread` guarantee it); positions are paired as given.
pub fn corpus_nll_diff(reference: &[OracleFile], candidate: &[&[PositionScores]]) -> f64 {
    let (mut nll_ref, mut nll_cand, mut n) = (0.0_f64, 0.0_f64, 0_usize);
    for (r, scores) in reference.iter().zip(candidate) {
        for (i, (top, c)) in r.top_logprobs.iter().zip(*scores).enumerate() {
            let at = top
                .iter()
                .position(|&(id, _)| id == r.greedy_ids[i])
                .unwrap_or(0);
            nll_ref -= top[at].1;
            nll_cand -= c.of_reference_top[at];
            n += 1;
        }
    }
    ((nll_ref - nll_cand) / n as f64).abs()
}

/// The standard error of the corpus NLL difference ([`corpus_nll_diff`]) between `reference` and
/// `candidate`, prompt by prompt: with `S_i` the sum over prompt `i`'s positions of
/// (−log-probability of the reference's greedy id, candidate minus reference) and `N` the
/// positions of all prompts, `sqrt(Σ S_i²) / N`. Clause (f)'s value is `|Σ S_i| / N`, a
/// token-weighted mean of the per-prompt differences; this is the standard error of that mean
/// with the prompts as the independent units and no centering (the expected difference between
/// two correct implementations is zero), so per-prompt differences of opposite signs add up here
/// instead of cancelling. With equal prompt lengths `n` over `k` prompts it is
/// `sqrt(Σ d_i² / k) / sqrt(k)`, `d_i` the per-prompt mean differences.
pub fn corpus_nll_standard_error(reference: &[OracleFile], candidate: &[&[PositionScores]]) -> f64 {
    let (mut squares, mut n) = (0.0_f64, 0_usize);
    for (r, scores) in reference.iter().zip(candidate) {
        let mut sum = 0.0_f64;
        for (i, (top, c)) in r.top_logprobs.iter().zip(*scores).enumerate() {
            let at = top
                .iter()
                .position(|&(id, _)| id == r.greedy_ids[i])
                .unwrap_or(0);
            sum += top[at].1 - c.of_reference_top[at];
            n += 1;
        }
        squares += sum * sum;
    }
    squares.sqrt() / n as f64
}

/// The standard error of the corpus NLL difference between two candidates scored against the
/// same `reference` (both teacher-forced from it), as [`corpus_nll_standard_error`] computes it
/// between the reference and one candidate: `S_i` is the sum over prompt `i`'s positions of
/// (−log-probability of the reference's greedy id, `b` minus `a`), and the value is
/// `sqrt(Σ S_i²) / N`. With three references (the first, and two teacher-forced from it), this
/// gives the pair of the two teacher-forced ones.
pub fn corpus_nll_standard_error_between(
    reference: &[OracleFile],
    a: &[&[PositionScores]],
    b: &[&[PositionScores]],
) -> f64 {
    let (mut squares, mut n) = (0.0_f64, 0_usize);
    for ((r, sa), sb) in reference.iter().zip(a).zip(b) {
        let mut sum = 0.0_f64;
        for (i, ((top, ca), cb)) in r.top_logprobs.iter().zip(*sa).zip(*sb).enumerate() {
            let at = top
                .iter()
                .position(|&(id, _)| id == r.greedy_ids[i])
                .unwrap_or(0);
            sum += ca.of_reference_top[at] - cb.of_reference_top[at];
            n += 1;
        }
        squares += sum * sum;
    }
    squares.sqrt() / n as f64
}

/// Clause (f): the corpus-level NLL difference must be within `tol.epsilon_nll_corpus`. Returns
/// the measured difference. Refused, naming what differs, when the candidate does not have the
/// reference's shape (prompts, positions per prompt, log-probabilities per position), and when
/// the corpus has no position at all (the mean would be 0/0).
pub fn corpus_nll(
    reference: &[OracleFile],
    candidate: &[&[PositionScores]],
    tol: &Tolerances,
) -> Result<f64, TeacherForcedFailure> {
    let shape = |what: String, expected: usize, got: usize| {
        Err(TeacherForcedFailure::Shape {
            what,
            expected,
            got,
        })
    };
    if reference.len() != candidate.len() {
        return shape("prompts".to_string(), reference.len(), candidate.len());
    }
    for (r, c) in reference.iter().zip(candidate) {
        if r.top_logprobs.len() != c.len() {
            return shape(
                format!("positions of {}", r.id),
                r.top_logprobs.len(),
                c.len(),
            );
        }
        for (i, (top, scores)) in r.top_logprobs.iter().zip(*c).enumerate() {
            if scores.of_reference_top.len() != top.len() {
                return shape(
                    format!(
                        "{}, position {i}: log-probabilities of the reference's top-k",
                        r.id
                    ),
                    top.len(),
                    scores.of_reference_top.len(),
                );
            }
        }
    }
    if reference.iter().all(|r| r.top_logprobs.is_empty()) {
        return Err(TeacherForcedFailure::NoPositions);
    }
    let value = corpus_nll_diff(reference, candidate);
    if !within(value, tol.epsilon_nll_corpus) {
        return Err(TeacherForcedFailure::NllCorpus {
            value,
            limit: tol.epsilon_nll_corpus,
        });
    }
    Ok(value)
}
