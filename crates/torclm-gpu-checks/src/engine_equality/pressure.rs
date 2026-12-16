//! E5, E6 and E7: more work than room, and clients that go away, in the default mode. Each
//! survivor is judged by E2's rule against its solo run (the free-run clause under δ).
//!
//! - **E5** (`e5_preemption`): E4's setup (the 8 prompts on at most 128 blocks) in the default mode: at
//!   least one preemption, and every request still answers as alone, within the rule.
//! - **E6** (`e6_cancellation`): two requests running at most; a waiting request is cancelled,
//!   `02-long-text` right after its first 512-row chunk, `03-three-turns` after 5 ids. Each
//!   cancelled request ends `Cancelled` with what it had; once idle every block is free, and the
//!   others answer as alone.
//! - **E7** (`e7_pressure`): 24 submissions at once (the 8 prompts three times), three times the
//!   running limit: none refused, all finish, each answers as alone.

use torclm_engine::{EngineConfig, Event, FinishReason, StepReport};
use torclm_kernels::paged::BLOCK_SIZE;
use torclm_oracle::OracleFile;

use super::{
    Bench, Outcome, RESUME_ORDER, Reply, Submission, against_solo, indices, no_cancel, verdict,
    victims,
};

/// E4's and E5's blocks at most: 2,048 tokens, what 0.3.0's generations were checked with.
pub(super) const PRESSURE_BLOCKS: u32 = 128;

/// Blocks under the modelled peak that E4 and E5 give the 8 prompts (0.3.0's generations model a
/// peak of 133 blocks, so they keep [`PRESSURE_BLOCKS`]).
const PRESSURE_MARGIN: usize = 5;

/// The blocks E4 and E5 run the 8 prompts on: the peak the solo runs' lengths model, less
/// [`PRESSURE_MARGIN`], and never more than [`PRESSURE_BLOCKS`]. The model: every request
/// starts at step 0 and holds `ceil((prompt + ids so far) / 16)` blocks until its last id. A
/// fixed 128 blocks assumed 0.3.0's generation lengths; an FP8 KV cache shortens some of them
/// (a block-scaled FP8 checkpoint: 393 ids against 404 to 408), so 128 blocks never filled and the
/// preemption under test never happened (0.4.0 K7). `lengths` is each prompt's (tokens, ids).
pub(super) fn pressure_blocks(lengths: &[(usize, usize)]) -> u32 {
    let longest = lengths.iter().map(|&(_, ids)| ids).max().unwrap_or(0);
    let peak = (0..=longest)
        .map(|step| {
            lengths
                .iter()
                .filter(|&&(_, ids)| step < ids)
                .map(|&(prompt, _)| (prompt + step).div_ceil(BLOCK_SIZE))
                .sum::<usize>()
        })
        .max()
        .unwrap_or(0);
    let blocks = peak
        .saturating_sub(PRESSURE_MARGIN)
        .min(PRESSURE_BLOCKS as usize);
    u32::try_from(blocks).unwrap_or(PRESSURE_BLOCKS)
}

/// The (prompt tokens, solo ids) of the prompts `keys`.
pub(super) fn lengths(b: &Bench<'_, '_>, solo: &[Reply], keys: &[usize]) -> Vec<(usize, usize)> {
    keys.iter()
        .map(|&k| (b.references[k].input_ids.len(), solo[k].ids.len()))
        .collect()
}

/// E6's running limit.
const E6_RUNNING: usize = 2;

/// The request E6 cancels mid-prefill, and the request it cancels after [`E6_IDS`] ids.
const E6_PREFILL: &str = "02-long-text";
const E6_DECODE: &str = "03-three-turns";

/// Ids E6's decoding request gets before it is cancelled.
const E6_IDS: usize = 5;

/// How many times E7 submits each prompt.
pub(super) const E7_COPIES: usize = 3;

/// The prompts `keys` (indices into the oracle files), all before the first step, as free runs
/// with their top-20.
pub(super) fn everyone(b: &Bench<'_, '_>, keys: &[usize]) -> Vec<Submission> {
    let options = b.free_options(super::TOP, false);
    keys.iter()
        .map(|&k| Submission::at(b.references[k].input_ids.clone(), options.clone(), 0))
        .collect()
}

/// The 8 prompts in file order, `copies` times over.
pub(super) fn file_order(b: &Bench<'_, '_>, copies: usize) -> Vec<usize> {
    (0..copies).flat_map(|_| 0..b.references.len()).collect()
}

/// What [`judge_all`] found.
struct Judged {
    failures: Vec<String>,
    near_ties: Vec<String>,
    max_delta: f64,
    /// Per submission, how far it was compared with its solo run (`None`: not judged, or failed).
    compared: Vec<Option<usize>>,
}

/// Judges every reply of `outcome` whose submission `keep` keeps against the solo run of its
/// prompt (submission `i` is prompt `keys[i]`).
fn judge_all(
    b: &Bench<'_, '_>,
    solo: &[Reply],
    outcome: &Outcome,
    keys: &[usize],
    keep: &dyn Fn(usize) -> bool,
) -> Judged {
    let mut judged = Judged {
        failures: Vec::new(),
        near_ties: Vec::new(),
        max_delta: 0.0,
        compared: vec![None; outcome.replies.len()],
    };
    for (i, reply) in outcome.replies.iter().enumerate().filter(|(i, _)| keep(*i)) {
        let (r, s): (&OracleFile, &Reply) = (&b.references[keys[i]], &solo[keys[i]]);
        match against_solo(r, s, reply, b.tol.delta) {
            Ok(a) => {
                judged.max_delta = judged.max_delta.max(a.max_delta);
                judged.compared[i] = Some(a.near_tie_at.unwrap_or(reply.ids.len()));
                if let Some(at) = a.near_tie_at {
                    judged.near_ties.push(format!("{}#{i}@{at}", r.id));
                }
            }
            Err(e) => judged.failures.push(format!("{}#{i}: {e}", r.id)),
        }
    }
    judged
}

/// E5: preempted requests still answer within the rule.
pub(super) fn e5(b: &mut Bench<'_, '_>) -> Result<(), String> {
    let solo = b.solo_default()?;
    let keys = victim_last(b, &solo, &indices(&b.references, &RESUME_ORDER)?)?;
    let submissions = everyone(b, &keys);
    let blocks = pressure_blocks(&lengths(b, &solo, &keys));
    let config = EngineConfig {
        block_limit: Some(blocks),
        ..b.config()
    };
    let outcome = b.run_engine(false, config, &submissions, &mut no_cancel)?;
    let judged = judge_all(b, &solo, &outcome, &keys, &|_| true);
    let mut failures = judged.failures;
    if outcome.preemptions == 0 {
        failures.push(format!("no preemption on {blocks} blocks"));
    }
    if outcome.preemptions > 0 && !resumed_judged(&outcome.victims, &judged.compared) {
        failures.push(format!(
            "no preempted request with a generated id was compared past its preemption ({:?}; \
             compared {:?})",
            victims(&b.references, &outcome, &keys),
            judged.compared
        ));
    }
    println!(
        "INFO e5_preemption: {} prompts on {blocks} blocks, default mode: {} preemptions \
         ({:?}), {} steps, {} prompt tokens from the prefix cache ({} admissions); near ties \
         {:?}; max |Δ| of the chosen id's log-probability {:.4}",
        submissions.len(),
        outcome.preemptions,
        victims(&b.references, &outcome, &keys),
        outcome.steps,
        outcome.hit_tokens(),
        outcome.hits.len(),
        judged.near_ties,
        judged.max_delta
    );
    verdict(failures)
}

/// E5's submission order: `keys` with the prompt compared furthest against its solo run moved
/// last, the last admitted being the first preempted, so that its resume is judged past the
/// preemption. The 8 prompts first run together without the block limit (default mode, as E2)
/// and each is judged against its solo run; ties keep the latest in `keys`. With 0.3.0's
/// configurations that is `05-thinking-on`, already last. On an FP8 KV cache with FP8
/// activations (block-scaled FP8 weights, 0.4.0 K7) that prompt meets a near tie at id 18
/// against its solo run in the batched runs, so its resume past id 52 was never judged.
fn victim_last(
    b: &mut Bench<'_, '_>,
    solo: &[Reply],
    keys: &[usize],
) -> Result<Vec<usize>, String> {
    let submissions = everyone(b, keys);
    let config = b.config();
    let outcome = b.run_engine(false, config, &submissions, &mut no_cancel)?;
    let judged = judge_all(b, solo, &outcome, keys, &|_| true);
    if !judged.failures.is_empty() {
        return Err(format!(
            "the selection run without the block limit: {}",
            judged.failures.join("; ")
        ));
    }
    let reach = |i: usize| judged.compared[i].unwrap_or(0);
    let mut best = keys.len().saturating_sub(1);
    for i in 0..keys.len() {
        if reach(i) >= reach(best) {
            best = i;
        }
    }
    let mut order = keys.to_vec();
    let victim = order.remove(best);
    order.push(victim);
    println!(
        "INFO e5_preemption: the victim, from a run of the {} prompts together without the block \
         limit ({} steps; compared with their solo runs to {:?}): {}, compared to {} ids",
        keys.len(),
        outcome.steps,
        judged.compared,
        b.references[victim].id,
        reach(best)
    );
    Ok(order)
}

/// Whether a victim that had at least one generated id when it was preempted was compared past
/// that point. A resumed request must be compared past the id where it was preempted, or the
/// check says nothing about the resume; and it must have had a generated id then, or the resume
/// recomputed no `Decode`-kind token (design §5.1), which is what E5 is there to exercise in the
/// default mode. `victims` holds `(submission, ids at preemption)`; `compared[i]` how far
/// submission `i` was compared with its solo run.
pub(super) fn resumed_judged(victims: &[(usize, usize)], compared: &[Option<usize>]) -> bool {
    victims
        .iter()
        .any(|&(i, ids)| ids >= 1 && compared.get(i).copied().flatten().is_some_and(|c| c > ids))
}

/// E6: cancelled requests end at once and give their blocks back; the others are unchanged.
pub(super) fn e6(b: &mut Bench<'_, '_>) -> Result<(), String> {
    let solo = b.solo_default()?;
    let at = indices(&b.references, &[E6_PREFILL, E6_DECODE])?;
    let (prefill, decode) = (at[0], at[1]);
    let keys = file_order(b, 1);
    let submissions = everyone(b, &keys);
    let n = submissions.len();
    // The waiting request: the last one, behind 7 others with 2 running.
    let waiting = n - 1;
    if prefill == 0 || prefill == waiting || decode == waiting {
        return Err("E6 needs another prompt before 02-long-text and the last one apart".into());
    }
    // Before 02 is admitted, the requests ahead of it take one step each to prefill (they are
    // short), so its first chunk is planned in the step that admits it, beside one other.
    let first_chunk = b.config().prefill_cap;
    let first_prompt = b.references[0].input_ids.len();
    let mut scenario: Vec<String> = Vec::new();
    let (mut cancelled_prefill, mut cancelled_waiting, mut cancelled_decode) =
        (false, false, false);
    let mut on_step = |report: &StepReport, replies: &[Reply], steps: usize| -> Vec<usize> {
        let mut cancel = Vec::new();
        if steps == 1 {
            // Step 1 admitted the first prompt whole and 02's first chunk.
            let expected = first_prompt + first_chunk;
            if prefill != 1 || report.rows != expected {
                scenario.push(format!(
                    "step 1 computed {} rows, not {expected} (the first prompt and 02's first \
                     chunk)",
                    report.rows
                ));
            }
            cancel.push(prefill);
            cancelled_prefill = true;
        }
        if steps == 2 {
            // `EngineCore` does not expose its queue, so "waiting" is shown by the scheduler's
            // rule and checked by its sign: with 2 running (`01` decoding, `03` admitted in step
            // 2 after `02`'s cancel) and 4 requests ahead of it, the last cannot have been
            // admitted, and an admitted request would have its first id after its first step.
            if !replies[waiting].ids.is_empty() {
                scenario.push("the last request was not waiting at step 2".to_string());
            }
            cancel.push(waiting);
            cancelled_waiting = true;
        }
        if !cancelled_decode && replies[decode].ids.len() >= E6_IDS {
            cancel.push(decode);
            cancelled_decode = true;
        }
        cancel
    };
    let config = EngineConfig {
        max_running: E6_RUNNING,
        ..b.config()
    };
    let outcome = b.run_engine(false, config, &submissions, &mut on_step)?;
    let mut failures = scenario;
    if !(cancelled_prefill && cancelled_waiting && cancelled_decode) {
        failures.push("not every cancel was made".to_string());
    }
    for (i, ids) in [(prefill, 0), (waiting, 0), (decode, E6_IDS)] {
        let reply = &outcome.replies[i];
        let ok = matches!(
            reply.end,
            Some(Event::Finished {
                reason: FinishReason::Cancelled,
                completion_tokens,
                ..
            }) if completion_tokens == ids && reply.ids.len() == ids
        );
        if !ok {
            failures.push(format!(
                "{}: cancelled after {ids} ids, ended with {:?} after {}",
                b.references[i].id,
                reply.end,
                reply.ids.len()
            ));
        }
    }
    let cancelled = [prefill, waiting, decode];
    let judged = judge_all(b, &solo, &outcome, &keys, &|i| !cancelled.contains(&i));
    let (near_ties, max_delta) = (judged.near_ties, judged.max_delta);
    failures.extend(judged.failures);
    println!(
        "INFO e6_cancellation: {n} prompts, {E6_RUNNING} running: cancelled {} waiting, {} after \
         its first {first_chunk}-row chunk, {} after {E6_IDS} ids; once idle {} free + {} \
         cached of {} blocks, none held; {} survivors, near ties {near_ties:?}, max |Δ| \
         {max_delta:.4}; {} steps",
        b.references[waiting].id,
        b.references[prefill].id,
        b.references[decode].id,
        outcome.free_blocks,
        outcome.cached_blocks,
        outcome.total_blocks,
        n - cancelled.len(),
        outcome.steps
    );
    verdict(failures)
}

/// E7: three times the running limit at once: all wait their turn and answer as alone.
pub(super) fn e7(b: &mut Bench<'_, '_>) -> Result<(), String> {
    let solo = b.solo_default()?;
    let keys = file_order(b, E7_COPIES);
    let submissions = everyone(b, &keys);
    let outcome = b.run_engine(false, b.config(), &submissions, &mut no_cancel)?;
    let refused = outcome
        .replies
        .iter()
        .filter(|r| r.refused.is_some())
        .count();
    let judged = judge_all(b, &solo, &outcome, &keys, &|_| true);
    let (mut failures, near_ties, max_delta) =
        (judged.failures, judged.near_ties, judged.max_delta);
    let passed = submissions.len() - failures.len();
    if refused > 0 {
        failures.insert(0, format!("{refused} refused"));
    }
    println!(
        "INFO e7_pressure: {} submissions ({} running at most): {refused} refused, {} pass \
         against their solo runs; near ties {near_ties:?}; max |Δ| {max_delta:.4}; {} steps, {} \
         preemptions, {} prompt tokens from the prefix cache ({} admissions)",
        submissions.len(),
        b.config().max_running,
        passed,
        outcome.steps,
        outcome.preemptions,
        outcome.hit_tokens(),
        outcome.hits.len()
    );
    verdict(failures)
}
