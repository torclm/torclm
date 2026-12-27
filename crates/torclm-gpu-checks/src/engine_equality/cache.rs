//! E9, E10 and E11: the prefix cache changes no answer and leaks no block.
//!
//! Each scenario runs on one core, in one mode, so a run finds what the runs before it left in
//! the cache. Every request is compared with its **cold** run: the same request alone on a new
//! core (an empty cache) of the same shape.
//!
//! - **(a) the same prompt twice**: `02-long-text` (1,143 tokens), then again: the second run
//!   takes 71 blocks (1,136 tokens) from the cache and computes the last 7 tokens.
//! - **(b) a shared prefix**: `04-tools` cut to its first 320 tokens, then `04-tools` whole (it
//!   takes those 20 blocks); `05-thinking-on`, then `06-thinking-off`, whose first 40 tokens are
//!   05's (2 blocks); then the cache cleared, and `04-tools` again, from an empty cache.
//! - **(c) a shared system prefix under pressure**: the first 512 tokens of `02-long-text` (32
//!   blocks) before each of six other prompts, 48 ids each and no stop id, so the schedule depends
//!   on the lengths only. The first arrives alone and publishes the prefix in its first step; the
//!   five others arrive at the next step and find it. On 56 blocks (896 tokens: each fits alone,
//!   not all together), requests are preempted and cached blocks evicted.
//!
//! - **E9** (`e9_warm_equals_cold`), reproducible mode: every warm run bit-identical to its cold
//!   run (ids and every logit). The reproducible mode makes a row's bits independent of its step
//!   companions and its chunk start, and only blocks computed as prompt rows are shared (ruling 1),
//!   so a warm request reads exactly the bits its cold run computes.
//! - **E10** (`e10_warm_under_the_rule`), default mode: the same scenarios, each warm run within
//!   E2's rule against its cold run (in the default mode a block's bits depend on the shape of the
//!   step that made it, ruling R26: closeness is the promise, as for batching).
//!
//! Both fail when a run meant to hit the cache hits nothing, when the run after the clear hits
//! anything, and when (c) preempts or evicts nothing.
//!
//! - **E11** (`e11_cache_accounting`), default mode: E7's 24 submissions with the cache on; once
//!   idle no block is held, free + cached = the pool, the pool's invariants hold (no block both
//!   free and named), blocks are left cached, and the run hit the cache.

use torclm_engine::{EngineConfig, RequestOptions};
use torclm_oracle::OracleFile;

use super::pressure::{E7_COPIES, everyone, file_order};
use super::{
    Bench, Outcome, Reply, Run, Submission, against_solo, bitwise, finished, indices, no_cancel,
    verdict,
};

/// (b)'s cut of `04-tools`: 20 full blocks.
const CUT_BLOCKS: usize = 20;

/// (c)'s shared system prefix: the first 32 blocks of `02-long-text`.
const SYSTEM_BLOCKS: usize = 32;

/// (c)'s pool: 56 blocks (896 tokens).
pub(super) const PRESSURE_BLOCKS: u32 = 56;

/// (c)'s ids per request.
pub(super) const PRESSURE_IDS: usize = 48;

/// The prompts after (c)'s shared prefix; the first arrives alone.
const AFTER_SYSTEM: [&str; 6] = [
    "01-one-line",
    "03-three-turns",
    "05-thinking-on",
    "06-thinking-off",
    "07-french-chinese",
    "08-code-emoji-literal",
];

/// Runs on one core, and what they must show.
#[derive(Debug, Clone)]
pub(super) struct Scenario {
    pub(super) name: &'static str,
    /// The core's blocks (`None`: the whole pool).
    pub(super) block_limit: Option<u32>,
    pub(super) runs: Vec<Run>,
    /// Runs that must take prompt tokens from the cache.
    pub(super) must_hit: Vec<usize>,
    /// Runs that must take none (after a clear).
    pub(super) must_miss: Vec<usize>,
    /// Whether the runs must preempt a request and evict a cached block.
    pub(super) pressure: bool,
}

fn run(submissions: Vec<Submission>, clear_before: bool) -> Run {
    Run {
        submissions,
        clear_before,
    }
}

fn prompt<'r>(references: &'r [OracleFile], id: &str) -> Result<&'r [u32], String> {
    let at = indices(references, &[id])?;
    Ok(&references[at[0]].input_ids)
}

/// (c)'s options: `ids` ids, no stop id, `top` pairs, the logits when `capture`.
pub(super) fn fixed(ids: usize, top: usize, capture: bool) -> RequestOptions {
    RequestOptions {
        max_tokens: Some(ids),
        top_logprobs: top,
        capture_logits: capture,
        ..RequestOptions::default()
    }
}

/// The scenarios (a), (b) and (c) of the module documentation over `references`: (a) and (b)
/// with `free` (free runs), (c) with `pressure`.
pub(super) fn scenarios(
    references: &[OracleFile],
    free: &RequestOptions,
    pressure: &RequestOptions,
) -> Result<Vec<Scenario>, String> {
    let one =
        |p: &[u32], options: &RequestOptions| vec![Submission::at(p.to_vec(), options.clone(), 0)];

    let long = prompt(references, "02-long-text")?;
    let same = Scenario {
        name: "(a) the same prompt twice",
        block_limit: None,
        runs: vec![run(one(long, free), false), run(one(long, free), false)],
        must_hit: vec![1],
        must_miss: vec![0],
        pressure: false,
    };

    let tools = prompt(references, "04-tools")?;
    let cut = CUT_BLOCKS * 16;
    if tools.len() <= cut + 16 {
        return Err(format!(
            "04-tools has {} tokens; (b) needs more than {}",
            tools.len(),
            cut + 16
        ));
    }
    let (on, off) = (
        prompt(references, "05-thinking-on")?,
        prompt(references, "06-thinking-off")?,
    );
    let shared = on.iter().zip(off).take_while(|(a, b)| a == b).count();
    if shared < 16 {
        return Err(format!(
            "05 and 06 share {shared} leading tokens; (b) needs a full block"
        ));
    }
    let prefix = Scenario {
        name: "(b) a shared prefix",
        block_limit: None,
        runs: vec![
            run(one(&tools[..cut], free), false),
            run(one(tools, free), false),
            run(one(on, free), false),
            run(one(off, free), false),
            run(one(tools, free), true),
        ],
        must_hit: vec![1, 3],
        must_miss: vec![0, 4],
        pressure: false,
    };

    let system = &long[..SYSTEM_BLOCKS * 16];
    let mut submissions = Vec::new();
    for (k, id) in AFTER_SYSTEM.iter().enumerate() {
        let p = [system, prompt(references, id)?].concat();
        // The first alone at step 0; the others once it has published the prefix.
        submissions.push(Submission::at(p, pressure.clone(), usize::from(k > 0)));
    }
    let system = Scenario {
        name: "(c) a shared system prefix under pressure",
        block_limit: Some(PRESSURE_BLOCKS),
        runs: vec![run(submissions, false)],
        must_hit: vec![0],
        must_miss: Vec::new(),
        pressure: true,
    };
    Ok(vec![same, prefix, system])
}

/// What one scenario's runs showed against what it must.
pub(super) fn requirements(scenario: &Scenario, warm: &[Outcome]) -> Vec<String> {
    let mut failures = Vec::new();
    let hits: Vec<usize> = warm.iter().map(Outcome::hit_tokens).collect();
    for &r in &scenario.must_hit {
        if hits.get(r).is_none_or(|&n| n == 0) {
            failures.push(format!("{}: run {r} hit nothing", scenario.name));
        }
    }
    for &r in &scenario.must_miss {
        if let Some(&n) = hits.get(r).filter(|&&n| n > 0) {
            failures.push(format!(
                "{}: run {r} started from an empty cache and hit {n} tokens",
                scenario.name
            ));
        }
    }
    let preemptions: usize = warm.iter().map(|o| o.preemptions).sum();
    let evictions: u64 = warm.iter().map(|o| o.evictions).sum();
    if scenario.pressure && (preemptions == 0 || evictions == 0) {
        failures.push(format!(
            "{}: {preemptions} preemptions and {evictions} evictions; the pool was meant to force \
             both",
            scenario.name
        ));
    }
    failures
}

/// E9: in the reproducible mode, warm runs are bit-identical to cold ones.
pub(super) fn e9(b: &mut Bench<'_, '_>) -> Result<(), String> {
    warm_against_cold(b, true)
}

/// E10: in the default mode, warm runs are within E2's rule against cold ones.
pub(super) fn e10(b: &mut Bench<'_, '_>) -> Result<(), String> {
    warm_against_cold(b, false)
}

/// A stand-in oracle file for a prompt no reference file holds (E10's judge reads its id and
/// prompt; the solo run gives the rest).
fn named(name: &str, prompt: &[u32]) -> OracleFile {
    OracleFile {
        id: name.to_string(),
        input_ids: prompt.to_vec(),
        greedy_ids: Vec::new(),
        top_logprobs: Vec::new(),
        teacher_forced: None,
    }
}

/// E9 (`reproducible`) or E10: every scenario's warm runs against the cold runs.
fn warm_against_cold(b: &mut Bench<'_, '_>, reproducible: bool) -> Result<(), String> {
    let (check, how) = if reproducible {
        ("e9_warm_equals_cold", "bit-identical to")
    } else {
        ("e10_warm_under_the_rule", "within the rule against")
    };
    // E9 compares every logit; E10 judges by the top pairs.
    let free = b.free_options(super::TOP, reproducible);
    let pressure = fixed(PRESSURE_IDS, super::TOP, reproducible);
    let mut failures = Vec::new();
    for scenario in scenarios(&b.references, &free, &pressure)? {
        let config = EngineConfig {
            block_limit: scenario.block_limit,
            ..b.config()
        };
        let warm = b.warm(reproducible, config.clone(), &scenario.runs)?;
        // Each distinct prompt's cold run, made once.
        let mut cold: Vec<(Vec<u32>, Reply)> = Vec::new();
        let (mut compared, mut agreed) = (0, 0);
        // E10's measures, as E2 prints them: where a near tie stopped a comparison
        // (`run.request@id`), and the largest |Δ| of the chosen id's log-probability.
        let (mut near_ties, mut max_delta) = (Vec::new(), 0.0_f64);
        for (r, (run, outcome)) in scenario.runs.iter().zip(&warm).enumerate() {
            for (i, (submission, reply)) in run.submissions.iter().zip(&outcome.replies).enumerate()
            {
                let solo = match cold.iter().find(|(p, _)| *p == submission.prompt) {
                    Some((_, solo)) => solo.clone(),
                    None => {
                        let one = [Submission::at(
                            submission.prompt.clone(),
                            submission.options.clone(),
                            0,
                        )];
                        let mut alone =
                            b.run_engine(reproducible, config.clone(), &one, &mut no_cancel)?;
                        let solo = alone.replies.remove(0);
                        finished(&solo).map_err(|e| {
                            format!("{} run {r} request {i}, cold: {e}", scenario.name)
                        })?;
                        cold.push((submission.prompt.clone(), solo.clone()));
                        solo
                    }
                };
                let judged = if reproducible {
                    finished(reply).and_then(|_| bitwise(&solo, reply))
                } else {
                    let reference = named(scenario.name, &submission.prompt);
                    against_solo(&reference, &solo, reply, b.tol.delta).map(|a| {
                        if let Some(at) = a.near_tie_at {
                            near_ties.push(format!("{r}.{i}@{at}"));
                        }
                        max_delta = max_delta.max(a.max_delta);
                    })
                };
                compared += 1;
                match judged {
                    Ok(()) => agreed += 1,
                    Err(e) => failures.push(format!("{} run {r} request {i}: {e}", scenario.name)),
                }
            }
        }
        failures.extend(requirements(&scenario, &warm));
        let hits: Vec<usize> = warm.iter().map(Outcome::hit_tokens).collect();
        let measures = if reproducible {
            String::new()
        } else {
            format!("; near ties {near_ties:?}; max |Δ| {max_delta:.4}")
        };
        println!(
            "INFO {check}: {}: prompt tokens from the cache per run {hits:?}; {} preemptions, {} \
             evictions; {agreed} of {compared} requests {how} their cold runs{measures}",
            scenario.name,
            warm.iter().map(|o| o.preemptions).sum::<usize>(),
            warm.iter().map(|o| o.evictions).sum::<u64>(),
        );
    }
    verdict(failures)
}

/// E11: E7's pressure run with the cache on leaves the pool whole.
pub(super) fn e11(b: &mut Bench<'_, '_>) -> Result<(), String> {
    let keys = file_order(b, E7_COPIES);
    let submissions = everyone(b, &keys);
    // `run_engine` refuses a pool that holds a block once idle, or whose free and cached blocks
    // are not the pool, or whose invariants broke.
    let outcome = b.run_engine(false, b.config(), &submissions, &mut no_cancel)?;
    let mut failures = Vec::new();
    let unfinished = outcome
        .replies
        .iter()
        .filter(|r| finished(r).is_err())
        .count();
    if unfinished > 0 {
        failures.push(format!("{unfinished} requests did not finish"));
    }
    if outcome.hits.is_empty() {
        failures.push("the run hit nothing: cached blocks went unaccounted".to_string());
    }
    if outcome.cached_blocks == 0 {
        failures.push("no block was left cached".to_string());
    }
    println!(
        "INFO e11_cache_accounting: {} submissions, default mode: {} prompt tokens from the cache \
         ({} admissions), {} evictions, {} preemptions; once idle {} blocks held, {} free + {} \
         cached of {}; the pool's invariants hold",
        submissions.len(),
        outcome.hit_tokens(),
        outcome.hits.len(),
        outcome.evictions,
        outcome.preemptions,
        outcome.referenced_blocks,
        outcome.free_blocks,
        outcome.cached_blocks,
        outcome.total_blocks
    );
    verdict(failures)
}
