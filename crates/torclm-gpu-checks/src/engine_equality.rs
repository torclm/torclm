//! The engine equality checks E1-E8 (owner's decision 1): batching, chunking, preemption and
//! cancellation do not change answers. By default every answer stays within M2's oracle rule, and
//! is bit for bit equal wherever that comes for free (the same step shapes: E3, E8); with the
//! reproducible mode (`Session::set_reproducible`, every projection on the tensor-core GEMM), a
//! request answers bit for bit the same alone, beside others, and preempted then resumed (E4).
//!
//! One session (a context of 4,096 tokens, a pool of 32,768, steps of 2,048 rows) serves every
//! check, both modes, at temperature 0. The checks drive [`EngineCore`] directly, step by step: a
//! request arrives at a chosen step, is cancelled after a chosen step, and its events are read
//! after each step. "Solo" is a request alone in the core. A run judged against a solo run
//! wraps the solo run as an [`OracleFile`] (its ids as `greedy_ids`, its top-20 as
//! `top_logprobs`) and applies the oracle rule's free-run clause with the committed δ
//! ([`against_solo`]). A bitwise check compares ids and every logit by its bits ([`bitwise`]).
//!
//! The checks: [`oracle`] (E1 the oracle rule under batching, E2 concurrent against solo),
//! [`isolation`] (E3 companions, E4 reproducible resume, E8 determinism, the bitwise ones),
//! [`pressure`] (E5 preemption, E6 cancellation, E7 more requests than run at once), [`cache`]
//! (E9 warm = cold bit for bit, E10 warm = cold under the rule, E11 the pool's accounting).
//!
//! The prefix cache is on in every run, as `torclm serve` runs by default, its chain root naming
//! the checkpoint and the run's mode. Each run starts from an empty cache: a run is a new core
//! (whose pool is empty), or a run on a kept core after [`EngineCore::clear_prefix_cache`] (E8,
//! E9, E10). Once idle, every run must hold no block: free + cached = the pool, its invariants
//! intact.

mod cache;
mod isolation;
mod judge;
mod oracle;
mod pressure;
mod rows;
mod runs;

use std::path::Path;
use std::time::{Duration, Instant};

use tokio::sync::mpsc::error::TryRecvError;
use tokio::sync::mpsc::{UnboundedReceiver, unbounded_channel};
use torclm_engine::bench::Borrowed;
use torclm_engine::{
    EngineConfig, EngineCore, EngineError, Event, FinishReason, ROPE_AS_CONFIGURED, RequestOptions,
    Session, SessionOptions, Step, StepReport, checkpoint_name, prefix_root,
};
use torclm_gpu::{DEFAULT_HOST_RESERVE_BYTES, Gpu, mem_available_bytes};
use torclm_model::RequestId;
use torclm_oracle::{Manifest, OracleFile, Tolerances, read_dir, read_tolerances_for};

use judge::{against_solo, bitwise};
use runs::{Run, idle_pool, warm_runs};

/// The context cap of a request (the checks' usual 4,096).
const CONTEXT: usize = 4096;

/// The KV pool: 32,768 token slots (2,048 blocks).
const KV_TOKENS: usize = 32_768;

/// Rows of one step: the engine's default budget.
const STEP_ROWS: usize = 2048;

/// The `(id, log-probability)` pairs a run judged against keeps per position: the references'.
const TOP: usize = 20;

/// Steps after which a run that is still busy is a livelock, not a slow run (the longest run,
/// E7's 24 requests, takes a few hundred).
const MAX_STEPS: usize = 20_000;

/// E4's and E5's submission order: the last admitted request is the first preempted, so the
/// last places hold prompts whose runs have no near tie against their solo runs (`02-long-text`
/// and `08-code-emoji-literal` have one, at ids 45 and 5), so that a resumed request is judged
/// past the id where it was preempted.
const RESUME_ORDER: [&str; 8] = [
    "01-one-line",
    "02-long-text",
    "08-code-emoji-literal",
    "03-three-turns",
    "04-tools",
    "06-thinking-off",
    "07-french-chinese",
    "05-thinking-on",
];

/// The checks, in the order they run.
const CHECKS: [(&str, Check); 12] = [
    ("e1_oracle_under_batching", oracle::e1),
    ("e2_concurrent_equals_solo", oracle::e2),
    ("e3_companion_invariance", isolation::e3),
    ("e4_reproducible_resume", isolation::e4),
    ("e5_preemption", pressure::e5),
    ("e6_cancellation", pressure::e6),
    ("e7_pressure", pressure::e7),
    ("e8_determinism", isolation::e8),
    ("e9_warm_equals_cold", cache::e9),
    ("e10_warm_under_the_rule", cache::e10),
    ("e11_cache_accounting", cache::e11),
    ("engine_batch_rows_equal_alone", rows::equal_alone),
];

/// One check over the shared session.
type Check = fn(&mut Bench<'_, '_>) -> Result<(), String>;

fn text(e: impl std::fmt::Display) -> String {
    e.to_string()
}

/// The checks' names (for `--only`).
pub fn names() -> impl Iterator<Item = &'static str> {
    CHECKS.iter().map(|(name, _)| *name)
}

/// Loads the model once and runs every check `selected` keeps, handing each result to `report`
/// as it ends (a load that fails fails every selected check).
pub fn run(
    gpu: &Gpu,
    model_dir: &Path,
    oracle_dir: &Path,
    tolerances: &Path,
    selected: &dyn Fn(&str) -> bool,
    report: &mut dyn FnMut(&str, Result<(), String>),
) {
    let wanted: Vec<(&str, Check)> = CHECKS
        .iter()
        .copied()
        .filter(|(name, _)| selected(name))
        .collect();
    if wanted.is_empty() {
        return;
    }
    let loaded = (|| {
        let (manifest, references) = read_dir(oracle_dir).map_err(text)?;
        let cross_precision =
            crate::oracle_match::references_match_precision(&manifest, oracle_dir)?;
        let cross_checkpoint = crate::oracle_match::references_match_checkpoint(
            &manifest,
            oracle_dir,
            model_dir,
            crate::cross_checkpoint_info(),
        )?;
        for line in cross_checkpoint.iter().chain(&cross_precision) {
            println!("INFO engine_equality: {line}");
        }
        let cross = crate::oracle_match::informative(&cross_checkpoint, &cross_precision);
        let tol =
            read_tolerances_for(tolerances, oracle_dir, &manifest, &references).map_err(text)?;
        // E1 judges each prompt as `oracle_match` does: in the default mode, a sensitive prompt
        // over its limit is information, over twice it a failure; `--exact` ignores the file.
        let sensitivity = crate::oracle_match::sensitivity_for(
            oracle_dir,
            &manifest,
            tolerances,
            &references,
            crate::precision().is_exact(),
        )?;
        let checkpoint = checkpoint_name(model_dir).map_err(text)?;
        let session = open_session(gpu, model_dir)?;
        Ok::<_, String>((
            manifest,
            references,
            tol,
            checkpoint,
            session,
            cross,
            sensitivity,
        ))
    })();
    let (manifest, references, tol, checkpoint, mut session, cross, sensitivity) = match loaded {
        Ok(loaded) => loaded,
        Err(e) => {
            for (name, _) in wanted {
                report(name, Err(format!("loading the model and the oracles: {e}")));
            }
            return;
        }
    };
    println!(
        "INFO engine_equality: {} prompts; context {CONTEXT}, pool {KV_TOKENS} tokens, step \
         {STEP_ROWS} rows, temperature 0, prefix cache on; δ {}",
        references.len(),
        tol.delta
    );
    let mut bench = Bench {
        session: &mut session,
        manifest,
        references,
        tol,
        checkpoint,
        sensitivity,
        solo_default: None,
    };
    for (name, check) in wanted {
        let result = check(&mut bench);
        // A cross-checkpoint or cross-precision run: only the checks that compare with the
        // references are information; the others block as always.
        if let Some(label) = cross
            .as_deref()
            .filter(|_| crate::oracle_match::AGAINST_REFERENCES.contains(&name))
        {
            println!(
                "{}",
                crate::oracle_match::informative_line(name, label, &result).0
            );
        } else {
            report(name, result);
        }
    }
}

/// How long the load waits for memory an earlier check freed to come back.
const MEMORY_WAIT: Duration = Duration::from_secs(120);

/// Opens the checks' session. An earlier check's session (`oracle_match`, `engine_smoke`) has
/// just been dropped, and cuda-core frees device buffers with `cuMemFreeAsync`: `MemAvailable`
/// rises only once the frees have run. So the context and the stream are synchronized first, and
/// a plan refused for memory is retried, re-reading `/proc/meminfo`, for up to [`MEMORY_WAIT`].
fn open_session<'g>(gpu: &'g Gpu, model_dir: &Path) -> Result<Session<'g>, String> {
    gpu.context().synchronize().map_err(text)?;
    gpu.stream().synchronize().map_err(text)?;
    let options = SessionOptions {
        context: CONTEXT,
        kv_tokens: KV_TOKENS,
        step_rows: STEP_ROWS,
        // Any engine the checks make over the session (up to the most a step returns logits for).
        max_running: torclm_model::MAX_LOGIT_ROWS,
        reserve: DEFAULT_HOST_RESERVE_BYTES,
        reproducible: false,
        precision: crate::precision(),
        launch: crate::launch_options(),
    };
    let started = Instant::now();
    let mut waits = 0;
    loop {
        let family = torclm_families::open(model_dir).map_err(text)?;
        match Session::open(gpu, model_dir, family, &options) {
            Ok(session) => {
                if waits > 0 {
                    println!(
                        "INFO engine_equality: loaded after {waits} waits for freed memory ({:.0} \
                         s in all)",
                        started.elapsed().as_secs_f64()
                    );
                }
                return Ok(session);
            }
            Err(EngineError::Plan(e)) if started.elapsed() < MEMORY_WAIT => {
                waits += 1;
                let available = mem_available_bytes().map_or(0, |b| b >> 20);
                println!(
                    "INFO engine_equality: waiting for memory ({e}; MemAvailable {available} MiB)"
                );
                std::thread::sleep(Duration::from_secs(5));
            }
            Err(e) => {
                return Err(format!(
                    "after {:.0} s (memory freed by earlier checks had up to {} s to come back): \
                     {e}",
                    started.elapsed().as_secs_f64(),
                    MEMORY_WAIT.as_secs()
                ));
            }
        }
    }
}

/// What every check shares: the session, the oracle files and tolerances, and the solo runs in
/// the default mode once made.
pub(crate) struct Bench<'s, 'g> {
    session: &'s mut Session<'g>,
    manifest: Manifest,
    references: Vec<OracleFile>,
    tol: Tolerances,
    /// What names the checkpoint in the prefix cache's root ([`checkpoint_name`]).
    checkpoint: String,
    /// The references' sensitivity file in the default mode (none under `--exact`).
    sensitivity: Option<torclm_oracle::Sensitivity>,
    solo_default: Option<Vec<Reply>>,
}

impl Bench<'_, '_> {
    /// The engine's limits with a step of [`STEP_ROWS`] rows, otherwise its defaults.
    fn config(&self) -> EngineConfig {
        EngineConfig {
            step_rows: STEP_ROWS,
            prompt_rows_alone: STEP_ROWS,
            ..EngineConfig::default()
        }
    }

    /// A free run as the references made it: at most the manifest's `new_tokens` ids, stopping at
    /// its EOS ids; `top` pairs per id, and the rows of logits when `capture`.
    fn free_options(&self, top: usize, capture: bool) -> RequestOptions {
        RequestOptions {
            max_tokens: Some(self.manifest.new_tokens),
            stop_ids: self.manifest.eos_token_ids.clone(),
            top_logprobs: top,
            capture_logits: capture,
            ..RequestOptions::default()
        }
    }

    /// Runs `submissions` through a new core over the session in the given mode, with the prefix
    /// cache on and empty, cancelling what `on_step` names after each step; refuses a run that
    /// leaves a block held once idle ([`idle_pool`]).
    fn run_engine(
        &mut self,
        reproducible: bool,
        config: EngineConfig,
        submissions: &[Submission],
        on_step: &mut OnStep<'_>,
    ) -> Result<Outcome, String> {
        self.session.set_reproducible(reproducible);
        let root = prefix_root(
            &self.checkpoint,
            self.session.weight_format(),
            ROPE_AS_CONFIGURED,
            self.session.precision(),
            reproducible,
        );
        let config = EngineConfig {
            prefix_cache: Some(root),
            ..config
        };
        let made = EngineCore::new(Borrowed::new(self.session), config).map_err(text);
        let outcome = made.and_then(|mut core| drive(&mut core, submissions, on_step));
        self.session.set_reproducible(false);
        let outcome = outcome?;
        idle_pool(&outcome)?;
        Ok(outcome)
    }

    /// Runs `runs` one after the other on one core over the session in the given mode, the
    /// prefix cache on (empty at first, and cleared before each run that asks), so a run finds
    /// what the runs before it left in the cache. Each run must end with no block held.
    fn warm(
        &mut self,
        reproducible: bool,
        config: EngineConfig,
        runs: &[Run],
    ) -> Result<Vec<Outcome>, String> {
        self.session.set_reproducible(reproducible);
        let root = prefix_root(
            &self.checkpoint,
            self.session.weight_format(),
            ROPE_AS_CONFIGURED,
            self.session.precision(),
            reproducible,
        );
        let config = EngineConfig {
            prefix_cache: Some(root),
            ..config
        };
        let made = EngineCore::new(Borrowed::new(self.session), config).map_err(text);
        let outcomes = made.and_then(|mut core| warm_runs(&mut core, runs));
        self.session.set_reproducible(false);
        outcomes
    }

    /// Each prompt alone in the core with `options`, in file order.
    fn solo(&mut self, reproducible: bool, options: &RequestOptions) -> Result<Vec<Reply>, String> {
        let references = self.references.clone();
        let config = self.config();
        let mut replies = Vec::with_capacity(references.len());
        for reference in &references {
            let one = [Submission::at(
                reference.input_ids.clone(),
                options.clone(),
                0,
            )];
            let mut outcome =
                self.run_engine(reproducible, config.clone(), &one, &mut no_cancel)?;
            let reply = outcome.replies.remove(0);
            finished(&reply).map_err(|e| format!("{} solo: {e}", reference.id))?;
            replies.push(reply);
        }
        Ok(replies)
    }

    /// The solo free runs in the default mode with their top-20 (made once, shared by E2, E5,
    /// E6 and E7).
    fn solo_default(&mut self) -> Result<Vec<Reply>, String> {
        if self.solo_default.is_none() {
            let options = self.free_options(TOP, false);
            self.solo_default = Some(self.solo(false, &options)?);
        }
        Ok(self.solo_default.clone().unwrap_or_default())
    }
}

/// A request a run submits: its prompt and options, before the step numbered `at_step` (0: before
/// the first step).
#[derive(Debug, Clone)]
pub(crate) struct Submission {
    prompt: Vec<u32>,
    options: RequestOptions,
    at_step: usize,
}

impl Submission {
    fn at(prompt: Vec<u32>, options: RequestOptions, at_step: usize) -> Submission {
        Submission {
            prompt,
            options,
            at_step,
        }
    }
}

/// What a request received.
#[derive(Debug, Clone, Default)]
pub(crate) struct Reply {
    ids: Vec<u32>,
    /// Per id, its top pairs (empty lists when none were asked for).
    top: Vec<Vec<(u32, f64)>>,
    /// Per id, its row of logits (when captured).
    logits: Vec<Vec<f32>>,
    /// The `Finished` or `Error` event.
    end: Option<Event>,
    /// Why the core refused it at submission.
    refused: Option<String>,
}

/// A finished run.
#[derive(Debug, Clone)]
pub(crate) struct Outcome {
    /// One per submission, in submission order.
    replies: Vec<Reply>,
    /// Steps that computed rows.
    steps: usize,
    /// Preemptions, all steps together.
    preemptions: usize,
    /// Each preemption: the submission preempted and the ids it had then (it resumes from them).
    victims: Vec<(usize, usize)>,
    /// Each admission with a prefix-cache hit: the submission and the prompt tokens hit.
    hits: Vec<(usize, usize)>,
    /// Cached blocks evicted during the run.
    evictions: u64,
    /// Once idle: blocks free, cached (findable, evictable), held, and in the pool.
    free_blocks: usize,
    cached_blocks: usize,
    referenced_blocks: usize,
    total_blocks: usize,
    /// The pool's invariants once idle ([`EngineCore::check_pool`]).
    pool: Result<(), String>,
}

/// Called after each step with the step's report, the replies so far and the steps run; returns
/// the submissions (by index) to cancel before the next step.
pub(crate) type OnStep<'a> = dyn FnMut(&StepReport, &[Reply], usize) -> Vec<usize> + 'a;

/// An [`OnStep`] that cancels nothing.
fn no_cancel(_: &StepReport, _: &[Reply], _: usize) -> Vec<usize> {
    Vec::new()
}

/// Submission `i`'s request id.
fn request(i: usize) -> RequestId {
    RequestId(i as u64)
}

/// Runs `submissions` through `core` until every one is submitted and the core is idle: before
/// each step, the submissions due are submitted (in order); after it, every event is read and
/// `on_step`'s cancels applied. A run still busy after [`MAX_STEPS`] steps is a livelock.
pub(crate) fn drive<S: Step>(
    core: &mut EngineCore<S>,
    submissions: &[Submission],
    on_step: &mut OnStep<'_>,
) -> Result<Outcome, String> {
    let n = submissions.len();
    let mut replies = vec![Reply::default(); n];
    // Kept until the end: dropping a receiver cancels its request.
    let mut receivers: Vec<Option<UnboundedReceiver<Event>>> = (0..n).map(|_| None).collect();
    let mut submitted = vec![false; n];
    let (mut clock, mut steps, mut preemptions) = (0, 0, 0);
    let (mut victims, mut hits) = (Vec::new(), Vec::new());
    let evictions = core.evictions();
    loop {
        for (i, s) in submissions.iter().enumerate() {
            if !submitted[i] && s.at_step <= clock {
                submitted[i] = true;
                let (tx, rx) = unbounded_channel();
                match core.submit(request(i), s.prompt.clone(), s.options.clone(), tx) {
                    Ok(()) => receivers[i] = Some(rx),
                    Err(e) => replies[i].refused = Some(e.to_string()),
                }
            }
        }
        drain(&mut receivers, &mut replies);
        if submitted.iter().all(|&s| s) && core.is_idle() {
            break;
        }
        if clock == MAX_STEPS {
            return Err(format!("still busy after {MAX_STEPS} steps (a livelock)"));
        }
        let report = core.step().map_err(|e| format!("step {clock}: {e}"))?;
        clock += 1;
        if report.rows > 0 {
            steps += 1;
        }
        preemptions += report.preempted.len();
        hits.extend(report.cached.iter().map(|&(id, n)| (id.0 as usize, n)));
        drain(&mut receivers, &mut replies);
        // A request preempted this step computed no row in it: its ids are those it had.
        for id in &report.preempted {
            let i = id.0 as usize;
            victims.push((i, replies.get(i).map_or(0, |r| r.ids.len())));
        }
        for i in on_step(&report, &replies, clock) {
            core.cancel(request(i));
        }
    }
    Ok(Outcome {
        replies,
        steps,
        preemptions,
        victims,
        hits,
        evictions: core.evictions() - evictions,
        free_blocks: core.free_blocks(),
        cached_blocks: core.cached_blocks(),
        referenced_blocks: core.referenced_blocks(),
        total_blocks: core.total_blocks(),
        pool: core.check_pool(),
    })
}

/// Reads every event waiting on every receiver into its reply.
fn drain(receivers: &mut [Option<UnboundedReceiver<Event>>], replies: &mut [Reply]) {
    for (rx, reply) in receivers.iter_mut().zip(replies) {
        let Some(rx) = rx else { continue };
        loop {
            match rx.try_recv() {
                Ok(Event::Token {
                    id,
                    top_logprobs,
                    logits,
                    ..
                }) => {
                    reply.ids.push(id);
                    reply.top.push(top_logprobs);
                    if let Some(row) = logits {
                        reply.logits.push(row);
                    }
                }
                Ok(end) => reply.end = Some(end),
                Err(TryRecvError::Empty | TryRecvError::Disconnected) => break,
            }
        }
    }
}

/// How `reply` ended, when it ended with `Finished` and as many ids as it says.
fn finished(reply: &Reply) -> Result<FinishReason, String> {
    if let Some(why) = &reply.refused {
        return Err(format!("refused: {why}"));
    }
    match &reply.end {
        Some(Event::Finished {
            reason,
            completion_tokens,
            ..
        }) if *completion_tokens == reply.ids.len() => Ok(*reason),
        other => Err(format!(
            "ended with {other:?} after {} ids",
            reply.ids.len()
        )),
    }
}

/// The preemptions of `outcome` in words: each victim (its prompt's id, submission `i` being
/// prompt `keys[i]`) and the ids it had then.
fn victims(references: &[OracleFile], outcome: &Outcome, keys: &[usize]) -> Vec<String> {
    outcome
        .victims
        .iter()
        .map(|&(i, ids)| format!("{} after {ids} ids", references[keys[i]].id))
        .collect()
}

/// The prompts of the oracle files whose ids are `wanted`, in that order, by index.
fn indices(references: &[OracleFile], wanted: &[&str]) -> Result<Vec<usize>, String> {
    wanted
        .iter()
        .map(|id| {
            references
                .iter()
                .position(|r| r.id == *id)
                .ok_or_else(|| format!("no oracle file {id}"))
        })
        .collect()
}

/// `failures` joined, or `Ok`.
fn verdict(failures: Vec<String>) -> Result<(), String> {
    if failures.is_empty() {
        Ok(())
    } else {
        Err(failures.join("; "))
    }
}

#[cfg(test)]
mod tests;
