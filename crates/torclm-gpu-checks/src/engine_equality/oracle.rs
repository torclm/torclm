//! E1 and E2: answers under batching stay within M2's oracle rule.
//!
//! - **E1** (`e1_oracle_under_batching`), in the default mode and then the reproducible one: the
//!   8 oracle prompts in three arrival orders (all before the first step in file order; all
//!   reversed; one new request every 3 steps). Free runs (at most the manifest's 64 ids, its EOS
//!   ids) judged by the free-run clause; forced decodes (the reference's greedy ids fed, every
//!   row of logits captured and scored as `score` scores it) judged by clauses (a) to (e); clause
//!   (f) over the 8 prompts of each run. Every prompt, every order, both modes.
//! - **E2** (`e2_concurrent_equals_solo`), default mode: each prompt alone, then all 8 together;
//!   each concurrent run passes the free-run clause against its solo run.

use torclm_engine::{RequestOptions, position_scores};
use torclm_oracle::{
    FreeRun, OracleFile, PositionScores, Tolerances, corpus_nll, free_run, teacher_forced,
};

use crate::oracle_match::{PromptVerdict, judge_prompt};

use super::{Bench, Submission, against_solo, finished, no_cancel, verdict};

/// How requests arrive.
#[derive(Debug, Clone, Copy)]
enum Arrival {
    /// All before the first step, in file order.
    Listed,
    /// All before the first step, last file first.
    Reversed,
    /// In file order, one before every third step (0, 3, 6, ...).
    Staggered,
}

/// The step between two arrivals in [`Arrival::Staggered`].
const STAGGER: usize = 3;

impl Arrival {
    fn name(self) -> &'static str {
        match self {
            Arrival::Listed => "file order",
            Arrival::Reversed => "reversed",
            Arrival::Staggered => "one every 3 steps",
        }
    }

    /// `(prompt index, arrival step)` for `n` prompts, in submission order.
    fn arrivals(self, n: usize) -> Vec<(usize, usize)> {
        match self {
            Arrival::Listed => (0..n).map(|k| (k, 0)).collect(),
            Arrival::Reversed => (0..n).rev().map(|k| (k, 0)).collect(),
            Arrival::Staggered => (0..n).map(|k| (k, k * STAGGER)).collect(),
        }
    }
}

fn mode(reproducible: bool) -> &'static str {
    if reproducible {
        "reproducible"
    } else {
        "default"
    }
}

/// E1: every prompt passes M2's whole rule in every order and both modes.
pub(super) fn e1(b: &mut Bench<'_, '_>) -> Result<(), String> {
    let mut failures = Vec::new();
    for reproducible in [false, true] {
        for order in [Arrival::Listed, Arrival::Reversed, Arrival::Staggered] {
            if let Err(e) = e1_one(b, reproducible, order) {
                failures.push(format!("{}, {}: {e}", mode(reproducible), order.name()));
            }
        }
    }
    verdict(failures)
}

/// E1 in one mode and one order: a free run and a forced decode of the 8 prompts.
fn e1_one(b: &mut Bench<'_, '_>, reproducible: bool, order: Arrival) -> Result<(), String> {
    let references = b.references.clone();
    let arrivals = order.arrivals(references.len());
    let mut failures = Vec::new();

    // The free runs.
    let options = b.free_options(0, false);
    let submissions: Vec<Submission> = arrivals
        .iter()
        .map(|&(k, at)| Submission::at(references[k].input_ids.clone(), options.clone(), at))
        .collect();
    let free = b.run_engine(reproducible, b.config(), &submissions, &mut no_cancel)?;
    let mut near_ties = Vec::new();
    let mut free_ids: Vec<Option<Vec<u32>>> = vec![None; references.len()];
    let mut free_passed = 0;
    for (&(k, _), reply) in arrivals.iter().zip(&free.replies) {
        let r = &references[k];
        match finished(reply) {
            Ok(_) => {
                if let FreeRun::Pass { near_tie_at, .. } = free_run(r, &reply.ids, b.tol.delta) {
                    free_passed += 1;
                    if let Some(i) = near_tie_at {
                        near_ties.push(format!("{}@{i}", r.id));
                    }
                }
                free_ids[k] = Some(reply.ids.clone());
            }
            Err(e) => failures.push(format!("{} free run: {e}", r.id)),
        }
    }

    // The forced decodes, scored position by position from the captured rows.
    let submissions: Vec<Submission> = arrivals
        .iter()
        .map(|&(k, at)| {
            let r = &references[k];
            let options = RequestOptions {
                max_tokens: Some(r.greedy_ids.len()),
                forced: r.greedy_ids.clone(),
                capture_logits: true,
                ..RequestOptions::default()
            };
            Submission::at(r.input_ids.clone(), options, at)
        })
        .collect();
    let forced = b.run_engine(reproducible, b.config(), &submissions, &mut no_cancel)?;
    let mut scores: Vec<Vec<PositionScores>> = vec![Vec::new(); references.len()];
    for (&(k, _), reply) in arrivals.iter().zip(forced.replies) {
        let r = &references[k];
        match score_forced(r, &reply) {
            Ok(s) => scores[k] = s,
            Err(e) => failures.push(format!("{} forced: {e}", r.id)),
        }
    }
    let (mut max_top1, mut max_mean, mut max_nll) = (0.0_f64, 0.0_f64, 0.0_f64);
    for ((r, s), ids) in references.iter().zip(&scores).zip(&free_ids) {
        if !s.is_empty()
            && let Ok(report) = teacher_forced(r, s, &b.tol)
        {
            max_top1 = max_top1.max(report.max_top1);
            max_mean = max_mean.max(report.mean_abs);
            max_nll = max_nll.max(report.nll_diff);
        }
        // A run that did not finish is already a failure; the rest is judged per prompt.
        let sensitive = b
            .sensitivity
            .as_ref()
            .is_some_and(|x| x.is_sensitive(&r.id));
        let (broken, info) = judge_e1_prompt(r, ids.as_deref(), s, &b.tol, sensitive);
        failures.extend(broken);
        if let Some(info) = info {
            println!(
                "INFO e1_oracle_under_batching: {}, {}: {info}",
                mode(reproducible),
                order.name()
            );
        }
    }
    let corpus = if scores.iter().all(|s| !s.is_empty()) {
        let slices: Vec<&[PositionScores]> = scores.iter().map(Vec::as_slice).collect();
        match corpus_nll(&references, &slices, &b.tol) {
            Ok(value) => format!("{value:.6}"),
            Err(e) => {
                failures.push(format!("corpus: {e}"));
                format!("FAILED {e}")
            }
        }
    } else {
        "not computed".to_string()
    };
    println!(
        "INFO e1_oracle_under_batching: {}, {}: {} prompts; free runs {} of {} pass (near ties \
         {near_ties:?}); forced: max |Δtop1| {max_top1:.4} (ε {:.4}), worst mean {max_mean:.4} \
         (ε̄_mean {:.4}), worst NLL diff {max_nll:.5} (ε̄_nll {:.5}); corpus NLL diff {corpus} \
         (ε_nll_corpus {:.6}); steps {} + {}, preemptions {} + {}",
        mode(reproducible),
        order.name(),
        references.len(),
        free_passed,
        references.len(),
        b.tol.epsilon,
        b.tol.epsilon_mean,
        b.tol.epsilon_nll,
        b.tol.epsilon_nll_corpus,
        free.steps,
        forced.steps,
        free.preemptions,
        forced.preemptions,
    );
    verdict(failures)
}

/// One prompt of E1: its free-run ids (`None`: the run did not finish, already a failure) and
/// its forced scores (empty: likewise), judged as `oracle_match` judges them. Returns the
/// failures and, for a sensitive prompt over its limit but within twice it, the information
/// line. A prompt that is not sensitive keeps the messages E1 always gave.
pub(super) fn judge_e1_prompt(
    r: &OracleFile,
    free_ids: Option<&[u32]>,
    scores: &[PositionScores],
    tol: &Tolerances,
    sensitive: bool,
) -> (Vec<String>, Option<String>) {
    let old = || {
        let mut out = Vec::new();
        if let Some(ids) = free_ids {
            let free = free_run(r, ids, tol.delta);
            if !matches!(free, FreeRun::Pass { .. }) {
                out.push(format!("{} free run: {free:?}", r.id));
            }
        }
        if !scores.is_empty()
            && let Err(e) = teacher_forced(r, scores, tol)
        {
            out.push(format!("{} teacher-forced: {e}", r.id));
        }
        out
    };
    let (Some(ids), false) = (free_ids, scores.is_empty()) else {
        return (old(), None); // one of the two runs is missing: the other judged alone
    };
    match judge_prompt(r, ids, scores, tol, sensitive) {
        PromptVerdict::Pass => (Vec::new(), None),
        PromptVerdict::SensitiveOverLimit(detail) => (
            Vec::new(),
            Some(format!(
                "{} sensitive: OVER LIMIT, within twice its limit: {detail}",
                r.id
            )),
        ),
        PromptVerdict::Fail(detail) if sensitive => (vec![format!("{}: {detail}", r.id)], None),
        PromptVerdict::Fail(_) => (old(), None),
    }
}

/// A forced decode's scores: each captured row scored against the reference's top ids at its
/// position, after checking that the run fed the reference's ids.
fn score_forced(
    r: &torclm_oracle::OracleFile,
    reply: &super::Reply,
) -> Result<Vec<PositionScores>, String> {
    finished(reply)?;
    if reply.ids != r.greedy_ids || reply.logits.len() != r.greedy_ids.len() {
        return Err(format!(
            "{} ids and {} rows of logits for {} forced ids",
            reply.ids.len(),
            reply.logits.len(),
            r.greedy_ids.len()
        ));
    }
    reply
        .logits
        .iter()
        .zip(&r.top_logprobs)
        .enumerate()
        .map(|(i, (row, top))| {
            let ids: Vec<u32> = top.iter().map(|&(id, _)| id).collect();
            position_scores(row, &ids).map_err(|e| format!("position {i}: {e}"))
        })
        .collect()
}

/// E2: each prompt together with the others passes the free-run clause against its solo run.
pub(super) fn e2(b: &mut Bench<'_, '_>) -> Result<(), String> {
    let solo = b.solo_default()?;
    let references = b.references.clone();
    let options = b.free_options(super::TOP, false);
    let submissions: Vec<Submission> = references
        .iter()
        .map(|r| Submission::at(r.input_ids.clone(), options.clone(), 0))
        .collect();
    let together = b.run_engine(false, b.config(), &submissions, &mut no_cancel)?;
    let mut failures = Vec::new();
    let (mut near_ties, mut max_delta) = (Vec::new(), 0.0_f64);
    for ((r, s), reply) in references.iter().zip(&solo).zip(&together.replies) {
        match against_solo(r, s, reply, b.tol.delta) {
            Ok(a) => {
                max_delta = max_delta.max(a.max_delta);
                if let Some(i) = a.near_tie_at {
                    near_ties.push(format!("{}@{i}", r.id));
                }
            }
            Err(e) => failures.push(format!("{}: {e}", r.id)),
        }
    }
    println!(
        "INFO e2_concurrent_equals_solo: {} prompts solo, then together: {} of {} pass against \
         their solo runs (near ties {near_ties:?}); max |Δ| of the chosen id's log-probability \
         {max_delta:.4}; steps {}, preemptions {}",
        references.len(),
        references.len() - failures.len(),
        references.len(),
        together.steps,
        together.preemptions
    );
    verdict(failures)
}
