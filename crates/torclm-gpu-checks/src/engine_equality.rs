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
//! [`pressure`] (E5 preemption, E6 cancellation, E7 more requests than run at once).

mod isolation;
mod oracle;
mod pressure;

use std::path::Path;

use tokio::sync::mpsc::error::TryRecvError;
use tokio::sync::mpsc::{UnboundedReceiver, unbounded_channel};
use torclm_engine::{
    EngineConfig, EngineCore, EngineError, Event, FinishReason, RequestOptions, Session,
    SessionOptions, Step, StepReport,
};
use torclm_gpu::{DEFAULT_HOST_RESERVE_BYTES, Gpu};
use torclm_model::{RequestId, StepBatch};
use torclm_oracle::{
    FreeRun, Manifest, OracleFile, Tolerances, free_run, read_dir, read_tolerances_for,
};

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

/// The checks, in the order they run.
const CHECKS: [(&str, Check); 8] = [
    ("e1_oracle_under_batching", oracle::e1),
    ("e2_concurrent_equals_solo", oracle::e2),
    ("e3_companion_invariance", isolation::e3),
    ("e4_reproducible_resume", isolation::e4),
    ("e5_preemption", pressure::e5),
    ("e6_cancellation", pressure::e6),
    ("e7_pressure", pressure::e7),
    ("e8_determinism", isolation::e8),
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
        let tol =
            read_tolerances_for(tolerances, oracle_dir, &manifest, &references).map_err(text)?;
        let family = torclm_families::open(model_dir).map_err(text)?;
        let options = SessionOptions {
            context: CONTEXT,
            kv_tokens: KV_TOKENS,
            step_rows: STEP_ROWS,
            reserve: DEFAULT_HOST_RESERVE_BYTES,
            reproducible: false,
        };
        let session = Session::open(gpu, model_dir, family, &options).map_err(text)?;
        Ok::<_, String>((manifest, references, tol, session))
    })();
    let (manifest, references, tol, mut session) = match loaded {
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
         {STEP_ROWS} rows, temperature 0; δ {}",
        references.len(),
        tol.delta
    );
    let mut bench = Bench {
        session: &mut session,
        manifest,
        references,
        tol,
        solo_default: None,
    };
    for (name, check) in wanted {
        report(name, check(&mut bench));
    }
}

/// A borrowed session behind [`Step`], so each run's core can be dropped and the session kept.
struct Borrowed<'s, 'g>(&'s mut Session<'g>);

impl Step for Borrowed<'_, '_> {
    fn step(&mut self, batch: &StepBatch) -> Result<Vec<Vec<f32>>, EngineError> {
        self.0.step(batch)
    }

    fn capacity(&self) -> usize {
        self.0.capacity()
    }

    fn max_rows(&self) -> usize {
        self.0.max_rows()
    }

    fn pool_blocks(&self) -> usize {
        self.0.pool_blocks()
    }

    fn vocab(&self) -> usize {
        self.0.vocab()
    }
}

/// What every check shares: the session, the oracle files and tolerances, and the solo runs in
/// the default mode once made.
pub(crate) struct Bench<'s, 'g> {
    session: &'s mut Session<'g>,
    manifest: Manifest,
    references: Vec<OracleFile>,
    tol: Tolerances,
    solo_default: Option<Vec<Reply>>,
}

impl Bench<'_, '_> {
    /// The engine's limits with a step of [`STEP_ROWS`] rows, otherwise its defaults.
    fn config(&self) -> EngineConfig {
        EngineConfig {
            step_rows: STEP_ROWS,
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

    /// Runs `submissions` through a new core over the session in the given mode, cancelling what
    /// `on_step` names after each step; refuses a run that leaves a block allocated once idle.
    fn run_engine(
        &mut self,
        reproducible: bool,
        config: EngineConfig,
        submissions: &[Submission],
        on_step: &mut OnStep<'_>,
    ) -> Result<Outcome, String> {
        self.session.set_reproducible(reproducible);
        let mut core = EngineCore::new(Borrowed(self.session), config).map_err(text)?;
        let outcome = drive(&mut core, submissions, on_step)?;
        drop(core);
        self.session.set_reproducible(false);
        if outcome.free_blocks != outcome.total_blocks {
            return Err(format!(
                "{} of {} blocks free once idle",
                outcome.free_blocks, outcome.total_blocks
            ));
        }
        Ok(outcome)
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
            let mut outcome = self.run_engine(reproducible, config, &one, &mut no_cancel)?;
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
    free_blocks: usize,
    total_blocks: usize,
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
        drain(&mut receivers, &mut replies);
        for i in on_step(&report, &replies, clock) {
            core.cancel(request(i));
        }
    }
    Ok(Outcome {
        replies,
        steps,
        preemptions,
        free_blocks: core.free_blocks(),
        total_blocks: core.total_blocks(),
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

/// `solo` (the request alone) as an oracle file: its ids as `greedy_ids`, its top pairs as
/// `top_logprobs`, so the oracle rule can judge another run of the same prompt against it.
fn as_oracle(reference: &OracleFile, solo: &Reply) -> OracleFile {
    OracleFile {
        id: reference.id.clone(),
        input_ids: reference.input_ids.clone(),
        greedy_ids: solo.ids.clone(),
        top_logprobs: solo.top.clone(),
        teacher_forced: None,
    }
}

/// How a run agreed with its solo run.
#[derive(Debug, Clone, Copy, PartialEq)]
struct Agreement {
    /// Where a near tie stopped the comparison.
    near_tie_at: Option<usize>,
    /// The largest |Δ| of the chosen id's log-probability over the ids both chose alike.
    max_delta: f64,
}

/// E2's rule: `candidate` finished and passes the free-run clause under `delta` against `solo`
/// (both ran with their top pairs).
fn against_solo(
    reference: &OracleFile,
    solo: &Reply,
    candidate: &Reply,
    delta: f64,
) -> Result<Agreement, String> {
    finished(candidate)?;
    if solo.top.len() != solo.ids.len() || solo.top.iter().any(|t| t.len() < 2) {
        return Err("the solo run has no top pairs to judge against".to_string());
    }
    let near_tie_at = match free_run(&as_oracle(reference, solo), &candidate.ids, delta) {
        FreeRun::Pass { near_tie_at, .. } => near_tie_at,
        FreeRun::Fail {
            position,
            expected,
            got,
        } => {
            return Err(format!(
                "id {position}: {got}, the solo run's {expected} (solo gap {:.4})",
                solo.top[position][0].1 - solo.top[position][1].1
            ));
        }
        FreeRun::LengthMismatch { expected, got } => {
            return Err(format!("{got} ids, the solo run has {expected}"));
        }
    };
    let alike = near_tie_at.unwrap_or(solo.ids.len());
    let max_delta = solo
        .top
        .iter()
        .zip(&candidate.top)
        .take(alike)
        .filter_map(|(s, c)| Some((s.first()?.1 - c.first()?.1).abs()))
        .fold(0.0, f64::max);
    Ok(Agreement {
        near_tie_at,
        max_delta,
    })
}

/// Whether `a` and `b` chose the same ids from bit-identical rows of logits; the first
/// difference otherwise (with its largest |Δ|).
fn bitwise(a: &Reply, b: &Reply) -> Result<(), String> {
    if a.logits.len() != a.ids.len() || b.logits.len() != b.ids.len() {
        return Err("a run did not capture its logits".to_string());
    }
    for (i, (x, y)) in a.logits.iter().zip(&b.logits).enumerate() {
        if x.len() != y.len() {
            return Err(format!("row {i}: {} logits against {}", x.len(), y.len()));
        }
        let differ = x
            .iter()
            .zip(y)
            .filter(|(p, q)| p.to_bits() != q.to_bits())
            .count();
        if differ > 0 {
            let max = x
                .iter()
                .zip(y)
                .map(|(p, q)| f64::from((p - q).abs()))
                .fold(0.0, f64::max);
            return Err(format!(
                "row {i}: {differ} logits differ in their bits (max |Δ| {max:.3e})"
            ));
        }
        if a.ids.get(i) != b.ids.get(i) {
            return Err(format!(
                "id {i}: {:?} against {:?} from identical logits",
                a.ids.get(i),
                b.ids.get(i)
            ));
        }
    }
    if a.ids.len() != b.ids.len() {
        return Err(format!("{} ids against {}", a.ids.len(), b.ids.len()));
    }
    Ok(())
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
