//! E3, E4 and E8: the bitwise checks. Each compares ids and every logit by its bits, and is
//! bitwise for a reason, never by luck:
//!
//! - **E3** (`e3_companion_invariance`), default mode: `01-one-line` between two companions,
//!   then between two other companions of the same lengths (the same prompts and forced ids, in
//!   reverse), arriving at the same steps, every request forced to the same number of ids. Both
//!   runs have the same step shapes, so every kernel gets the same rows in the same places, and
//!   `01`'s rows are computed from its own tokens only: its logits must be bit-identical.
//! - **E4** (`e4_reproducible_resume`), reproducible mode: the 8 prompts together on at most 128
//!   blocks (2,048 tokens; fewer when the solo runs' lengths need it, `pressure_blocks`: each fits
//!   alone, all do not), so requests are preempted and recomputed, then
//!   resumed; every id and logit must equal the solo runs' bit for bit. That is what the
//!   reproducible mode promises: every projection on the tensor-core GEMM (a row's bits do not
//!   depend on its neighbours), attention invariant to the chunk start and the batch position.
//! - **E8** (`e8_determinism`), default mode: E2's concurrent submission twice, on one core with
//!   the prefix cache cleared before each run (else the second run would hit the first's blocks
//!   and change its step shapes); the same inputs in the same steps must give the same bits (no
//!   race, no stale state between runs, nothing left by the clear).

use torclm_engine::{EngineConfig, RequestOptions};
use torclm_kernels::paged::BLOCK_SIZE;

use super::{
    Bench, RESUME_ORDER, Run, Submission, bitwise, finished, indices, no_cancel, verdict, victims,
};

/// The request E3 watches.
const WATCHED: &str = "01-one-line";

/// E3's companions; the first arrives with the watched request, the second two steps later.
const COMPANIONS: [&str; 2] = ["03-three-turns", "08-code-emoji-literal"];

/// The step at which E3's second companion arrives.
const LATE: usize = 2;

/// E3: the watched request's logits do not depend on what its companions hold.
pub(super) fn e3(b: &mut Bench<'_, '_>) -> Result<(), String> {
    let at = indices(&b.references, &[WATCHED, COMPANIONS[0], COMPANIONS[1]])?;
    let (watched, first, second) = (
        b.references[at[0]].clone(),
        b.references[at[1]].clone(),
        b.references[at[2]].clone(),
    );
    let n = watched.greedy_ids.len();
    let forced = |ids: &[u32]| -> Vec<u32> { ids.iter().copied().cycle().take(n).collect() };
    let options = |forced: Vec<u32>| RequestOptions {
        max_tokens: Some(n),
        forced,
        capture_logits: true,
        ..RequestOptions::default()
    };
    let reversed = |ids: &[u32]| -> Vec<u32> { ids.iter().rev().copied().collect() };
    // Before any run: the second companions must hold other tokens than the first.
    for r in [&first, &second] {
        if reversed(&r.input_ids) == r.input_ids {
            return Err(format!("{}'s prompt reads the same reversed", r.id));
        }
    }

    let mut runs = Vec::new();
    for permuted in [false, true] {
        let companion = |r: &torclm_oracle::OracleFile, at: usize| {
            let (prompt, ids) = if permuted {
                (reversed(&r.input_ids), reversed(&forced(&r.greedy_ids)))
            } else {
                (r.input_ids.clone(), forced(&r.greedy_ids))
            };
            Submission::at(prompt, options(ids), at)
        };
        // The first companion is submitted before the watched request, so the watched rows are
        // not at the top of the batch.
        let submissions = [
            companion(&first, 0),
            Submission::at(
                watched.input_ids.clone(),
                options(watched.greedy_ids.clone()),
                0,
            ),
            companion(&second, LATE),
        ];
        let outcome = b.run_engine(false, b.config(), &submissions, &mut no_cancel)?;
        for reply in &outcome.replies {
            finished(reply)?;
        }
        runs.push(outcome);
    }
    let (a, c) = (&runs[0].replies[1], &runs[1].replies[1]);
    let result = bitwise(a, c);
    println!(
        "INFO e3_companion_invariance: {WATCHED} ({} ids forced) with {} and {} (arriving at steps \
         0 and {LATE}), then with both reversed: {}; steps {} and {}",
        n,
        first.id,
        second.id,
        match &result {
            Ok(()) => format!(
                "{} rows of {} logits bit-identical",
                a.logits.len(),
                a.logits.first().map_or(0, Vec::len)
            ),
            Err(e) => format!("DIFFERENT: {e}"),
        },
        runs[0].steps,
        runs[1].steps
    );
    result
}

/// E4: in the reproducible mode, preempted and resumed requests answer as they do alone, bit
/// for bit.
pub(super) fn e4(b: &mut Bench<'_, '_>) -> Result<(), String> {
    let options = b.free_options(super::TOP, true);
    let solo = b.solo(true, &options)?;
    let keys = indices(&b.references, &RESUME_ORDER)?;
    let submissions: Vec<Submission> = keys
        .iter()
        .map(|&k| Submission::at(b.references[k].input_ids.clone(), options.clone(), 0))
        .collect();
    let blocks = super::pressure::pressure_blocks(&super::pressure::lengths(b, &solo, &keys));
    let config = EngineConfig {
        block_limit: Some(blocks),
        ..b.config()
    };
    let together = b.run_engine(true, config, &submissions, &mut no_cancel)?;
    let mut failures = Vec::new();
    if together.preemptions == 0 {
        failures.push(format!(
            "no preemption on {blocks} blocks: nothing was resumed"
        ));
    }
    // A victim with no id yet only recomputes its prompt; the resume of generated ids is what
    // this check is for.
    if together.preemptions > 0 && together.victims.iter().all(|&(_, ids)| ids == 0) {
        failures.push("every preempted request had no generated id yet".to_string());
    }
    let (mut rows, mut identical) = (0, 0);
    for (&k, reply) in keys.iter().zip(&together.replies) {
        let (r, s) = (&b.references[k], &solo[k]);
        match finished(reply).and_then(|_| bitwise(s, reply)) {
            Ok(()) => {
                rows += reply.logits.len();
                identical += 1;
            }
            Err(e) => failures.push(format!("{}: {e}", r.id)),
        }
    }
    println!(
        "INFO e4_reproducible_resume: {} prompts on {blocks} blocks ({} tokens), reproducible \
         mode: {} preemptions ({:?}), {} steps, {} prompt tokens from the prefix cache ({} \
         admissions); {identical} of {} bit-identical to their solo runs ({rows} rows of logits)",
        keys.len(),
        blocks as usize * BLOCK_SIZE,
        together.preemptions,
        victims(&b.references, &together, &keys),
        together.steps,
        together.hit_tokens(),
        together.hits.len(),
        keys.len()
    );
    verdict(failures)
}

/// E8: the same concurrent submission twice gives the same bits.
pub(super) fn e8(b: &mut Bench<'_, '_>) -> Result<(), String> {
    let references = b.references.clone();
    let options = b.free_options(super::TOP, true);
    let submissions: Vec<Submission> = references
        .iter()
        .map(|r| Submission::at(r.input_ids.clone(), options.clone(), 0))
        .collect();
    let run = Run {
        submissions,
        clear_before: true,
    };
    let mut runs = b.warm(false, b.config(), &[run.clone(), run])?.into_iter();
    let (Some(first), Some(second)) = (runs.next(), runs.next()) else {
        return Err("two runs made fewer outcomes".to_string());
    };
    if first.hit_tokens() + second.hit_tokens() > 0 {
        return Err(format!(
            "a run started from an empty cache hit {} and {} tokens",
            first.hit_tokens(),
            second.hit_tokens()
        ));
    }
    let mut failures = Vec::new();
    let mut rows = 0;
    for ((r, x), y) in references.iter().zip(&first.replies).zip(&second.replies) {
        match finished(x)
            .and_then(|_| finished(y))
            .and_then(|_| bitwise(x, y))
        {
            Ok(()) => rows += x.logits.len(),
            Err(e) => failures.push(format!("{}: {e}", r.id)),
        }
    }
    println!(
        "INFO e8_determinism: {} prompts together, twice: {} of {} bit-identical ({rows} rows of \
         logits); steps {} and {}, preemptions {} and {}",
        references.len(),
        references.len() - failures.len(),
        references.len(),
        first.steps,
        second.steps,
        first.preemptions,
        second.preemptions
    );
    verdict(failures)
}
