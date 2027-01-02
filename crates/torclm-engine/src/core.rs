//! The engine core: requests, the scheduler, the model step, the sampler and the stops, on one
//! thread and without channels of its own (design §3.2, §3.6). The engine thread drives it
//! ([`crate::spawn`]); the GPU checks drive it directly.
//!
//! One [`EngineCore::step`]: requests whose receiver is gone are cancelled, [`schedule`] plans the
//! rows, [`build_batch`] turns the plan into a step batch, the model runs it, and each logits row
//! gives its request the next id (forced, or sampled keyed by the id's position, so companions
//! and preemption change nothing). Then the stops: a stop id, `max_tokens`, or prompt + reply
//! filling the request's bound, `min(context cap, allocator blocks × 16)` tokens (the usual
//! `max_model_len` convention). A request that ends gives its blocks back at once.
//!
//! With the prefix cache on ([`EngineConfig::prefix_cache`]), each step's rows are first checked
//! to write only blocks their request alone holds and no name covers (else the engine fails
//! rather than overwrite a shared prefix), and once the step ran each request publishes the
//! blocks it completed as prompt rows.
//!
//! With speculation on ([`EngineConfig::spec`]), covered decoding requests draft up to k ids
//! ([`crate::spec::spec_budget`]; EAGLE-3 around the plan, [`crate::spec::eagle3`]), verified as
//! consecutive logit rows; a request emits the drafts the model agrees with and its next id,
//! stopping where the plain decoder stops ([`crate::spec`]).

use std::collections::HashMap;
use std::sync::Arc;

use std::time::Instant;
use tokio::sync::mpsc::UnboundedSender;

use torclm_cache::{BLOCK_SIZE, BlockAllocator};
use torclm_model::RequestId;

use crate::config::{ConfigError, EngineConfig};
use crate::events::{Event, FinishReason, Health, Limits, RequestOptions, SubmitError};
use crate::request::{Queue, Seq};
use crate::scheduler::{build_batch, schedule};
use crate::tap::{EndReason, EventTap};
use crate::thread::HealthCell;
use crate::{EngineError, Step};

mod counts;
mod next;
mod observe;
mod phases;
mod spec;
mod writes;

use counts::QueueClock;
use next::{Choice, next_id};
use observe::end_reason;
use phases::Lap;
pub use phases::PhaseTimes;
use spec::{Eagle3State, Speculation, verify};
use writes::check_writes;

/// What one step did.
#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub struct StepReport {
    /// Rows computed (0: nothing could run).
    pub rows: usize,
    /// Rows whose logits came back (one per request that chose its next id).
    pub logit_rows: usize,
    /// Requests preempted to make room, in order.
    pub preempted: Vec<RequestId>,
    /// Requests that ended this step, whatever the reason (a stop, a cancel, a gone receiver, a
    /// failure of their own), in the order they ended.
    pub finished: Vec<RequestId>,
    /// Requests admitted this step with a prefix-cache hit, and the prompt tokens hit.
    pub cached: Vec<(RequestId, usize)>,
}

/// The engine's own state of one request; its tokens and blocks are in the queue's [`Seq`].
struct Request {
    prompt_len: usize,
    options: RequestOptions,
    events: UnboundedSender<Event>,
    /// Ids generated so far (also kept here: the scheduler drops the `Seq` of a request that can
    /// never fit, and the engine still answers it).
    generated: usize,
    /// How many times each id was generated in this reply (kept only while a penalty is on).
    counts: HashMap<u32, u32>,
    /// Its drafter and counts, when it speculates.
    spec: Option<Speculation>,
    /// Its wait in the queue, sent with its first token.
    clock: QueueClock,
    /// When it entered the queue, when it was first scheduled, and its first token's time.
    admitted_at: Instant,
    started: bool,
    first_token_at: Option<Instant>,
}

/// How a request ends.
enum Ending {
    Finished(FinishReason),
    Failed(String),
    /// Its receiver is gone: nothing is sent.
    Gone,
}

/// The synchronous engine over a model `S` (the engine thread's, or a check's).
pub struct EngineCore<S: Step> {
    model: S,
    config: EngineConfig,
    alloc: BlockAllocator,
    queue: Queue,
    requests: HashMap<RequestId, Request>,
    limits: Limits,
    failed: bool,
    /// Set Failed before any request is told of a failure (the engine thread's).
    pub(crate) health: Option<Arc<HealthCell>>,
    /// The host phase times, when the bench asked for them.
    phases: Option<PhaseTimes>,
    /// The EAGLE-3 drafter's state, when the engine speculates with it.
    eagle: Option<Eagle3State>,
    /// The event tap ([`EngineConfig::events`]) and when it last sent `kv.blocks`.
    tap: Option<EventTap>,
    last_kv: Option<Instant>,
}

impl<S: Step> EngineCore<S> {
    /// An engine over `model` with the limits of `config` ([`EngineConfig::check`]), its
    /// allocator over `min(model.pool_blocks(), block_limit)` blocks. Refuses a step budget
    /// ([`EngineConfig::model_rows`]) other than the model's ([`ConfigError::StepRowsDiffer`]:
    /// the model's workspace holds that many rows, one source for both), and more running
    /// requests than the model's step holds ([`ConfigError::RunningAboveModel`]).
    pub fn new(model: S, config: EngineConfig) -> Result<EngineCore<S>, EngineError> {
        config.check()?;
        let eagle = Eagle3State::for_config(&config, model.draft_head())?;
        if config.model_rows() != model.max_rows() {
            return Err(ConfigError::StepRowsDiffer {
                step_rows: config.model_rows(),
                model_rows: model.max_rows(),
            }
            .into());
        }
        if config.max_running > model.max_sequences() {
            return Err(ConfigError::RunningAboveModel {
                max_running: config.max_running,
                model_sequences: model.max_sequences(),
            }
            .into());
        }
        let pool = u32::try_from(model.pool_blocks()).unwrap_or(u32::MAX);
        let blocks = config.block_limit.map_or(pool, |limit| limit.min(pool));
        if blocks == 0 {
            return Err(EngineError::Options("a KV pool of 0 blocks".to_string()));
        }
        let limits = Limits {
            context: model.capacity(),
            pool_tokens: blocks as usize * BLOCK_SIZE,
            max_running: config.max_running,
            step_rows: config.step_rows,
        };
        let harness = crate::tap::harness_readers();
        let events = config.events.or(harness.map(|_| crate::tap::HARNESS_RING));
        let tap = events.map(EventTap::new);
        let alloc = match config.prefix_cache {
            Some(root) => BlockAllocator::with_prefix_cache(blocks, root),
            None => BlockAllocator::new(blocks),
        };
        let mut core = EngineCore {
            model,
            config,
            alloc,
            queue: Queue::new(),
            requests: HashMap::new(),
            limits,
            failed: false,
            health: None,
            phases: None,
            eagle,
            tap,
            last_kv: None,
        };
        for _ in 0..harness.unwrap_or(0) {
            crate::tap::drain(core.subscribe_events().expect("the harness tap is on"));
        }
        Ok(core)
    }

    /// Switches the host phase times on (reset to zero) or off ([`PhaseTimes`]; the bench's
    /// only: off, no clock is read). The model records its own phases too, when it can.
    pub fn set_phase_timing(&mut self, on: bool) {
        self.phases = on.then(PhaseTimes::default);
        self.model.set_phase_timing(on);
    }

    /// The times summed over the steps since [`set_phase_timing`](EngineCore::set_phase_timing)
    /// switched them on; `None` when off.
    pub fn phase_times(&self) -> Option<PhaseTimes> {
        self.phases
    }

    /// The limits requests are checked against.
    pub fn limits(&self) -> Limits {
        self.limits
    }

    /// Adds a request behind the waiting ones; its events go to `events`. Refused with the
    /// numbers when the prompt is empty or leaves no position in the context or the pool
    /// ([`Limits::check_prompt`]), when an id (prompt or forced) is outside the vocabulary, the
    /// sampling settings are out of range, `id` is in use, or the engine failed. `max_tokens` 0
    /// finishes at once. `submitted` starts its queue clock ([`EngineCore::submit`]: now).
    pub fn submit_at(
        &mut self,
        id: RequestId,
        prompt: Vec<u32>,
        mut options: RequestOptions,
        events: UnboundedSender<Event>,
        submitted: std::time::Instant,
    ) -> Result<(), SubmitError> {
        if self.failed {
            return Err(SubmitError::Failed);
        }
        self.limits.check_prompt(prompt.len())?;
        if self.requests.contains_key(&id) {
            return Err(SubmitError::Invalid(format!(
                "request id {} is already in use",
                id.0
            )));
        }
        let vocab = self.model.vocab();
        for (what, ids) in [("prompt", &prompt), ("forced ids", &options.forced)] {
            if let Some(token) = ids.iter().find(|&&t| t as usize >= vocab) {
                return Err(SubmitError::Invalid(format!(
                    "token id {token} of the {what} is outside the vocabulary of {vocab}"
                )));
            }
        }
        let s = &options.sampling;
        if !(s.temperature.is_finite() && (0.0..=2.0).contains(&s.temperature)) {
            return Err(SubmitError::Invalid(format!(
                "sampling temperature {} is out of range (allowed: [0, 2])",
                s.temperature
            )));
        }
        if !(s.top_p > 0.0 && s.top_p <= 1.0) {
            return Err(SubmitError::Invalid(format!(
                "sampling top_p {} is out of range (allowed: (0, 1])",
                s.top_p
            )));
        }
        // A top-k at or past the vocabulary keeps every id: it is "off" (0), said once here
        // rather than left to the sampler's range test at every token.
        if options.sampling.top_k >= vocab {
            options.sampling.top_k = 0;
        }
        // A number, not a size: nothing is allocated from it. A caller that sends no limit, or
        // one past the bound, has the context stop the request first (`ContextFull`, not
        // `MaxTokens`); the server sends the exact limit, so it gets `MaxTokens` (both are
        // `length` in the API).
        options.max_tokens = options.max_tokens.map(|m| m.min(self.limits.bound()));
        let prompt_len = prompt.len();
        let mut request = Request {
            prompt_len,
            options,
            events,
            generated: 0,
            counts: HashMap::new(),
            spec: None,
            clock: QueueClock::new(submitted),
            admitted_at: submitted,
            started: false,
            first_token_at: None,
        };
        request.spec = Speculation::for_request(self.config.spec.as_ref(), &request);
        self.on_admitted(id, &request);
        if request.options.max_tokens == Some(0) {
            self.on_end(id, &request, EndReason::Length);
            let _ = request.events.send(Event::Finished {
                reason: FinishReason::MaxTokens,
                prompt_tokens: prompt_len,
                completion_tokens: 0,
                cached_tokens: 0,
                spec: None,
            });
            return Ok(());
        }
        let mut seq = Seq::new(id, prompt);
        seq.cache_salt = request.options.cache_salt.clone();
        seq.speculates = request.spec.is_some();
        self.queue.push_waiting(seq);
        self.requests.insert(id, request);
        Ok(())
    }

    /// Cancels request `id` (waiting, prefilling or decoding): its blocks are free at once and it
    /// gets `Finished { reason: Cancelled }`. An unknown id (already ended) is ignored.
    pub fn cancel(&mut self, id: RequestId) {
        if self.requests.contains_key(&id) {
            self.end(id, Ending::Finished(FinishReason::Cancelled));
        }
    }

    /// Runs one step (see the module documentation). A failure of the model step (or a batch the
    /// model returns in the wrong shape) fails the engine: every request gets [`Event::Error`],
    /// every block is free, later submissions are refused, and the error is returned.
    pub fn step(&mut self) -> Result<StepReport, EngineError> {
        if self.failed {
            return Err(EngineError::Stopped(
                "the engine failed; it runs no more steps".to_string(),
            ));
        }
        let mut report = StepReport::default();
        let mut lap = Lap::new(self.phases.is_some());
        let mut watch = self.watch();
        // Cancels before the plan, never between `schedule` and `build_batch`.
        let mut gone: Vec<RequestId> = self
            .requests
            .iter()
            .filter(|(_, r)| r.events.is_closed())
            .map(|(&id, _)| id)
            .collect();
        gone.sort_by_key(|id| id.0);
        for id in gone {
            self.end(id, Ending::Gone);
            report.finished.push(id);
        }

        // The EAGLE-3 catch-up over the last step's rows, before anything changes the tables.
        if let Err(e) = self.catch_up() {
            return Err(self.fail(e));
        }
        self.draft();
        let plan = schedule(&mut self.queue, &mut self.alloc, &self.config);
        self.stamp_queued(&plan);
        report.preempted.clone_from(&plan.preempted);
        self.release_preempted(&plan.preempted);
        report.cached.clone_from(&plan.cached);
        for &id in &plan.never_fits {
            // The scheduler released its blocks and dropped its `Seq`; only the reply is left.
            if let Some(request) = self.requests.remove(&id) {
                self.on_end(id, &request, EndReason::Error);
                let _ = request.events.send(Event::Error(format!(
                    "request {} can never fit the KV pool of {} tokens",
                    id.0, self.limits.pool_tokens
                )));
            }
            report.finished.push(id);
        }
        if plan.entries.is_empty() {
            if self.queue.is_empty() {
                return Ok(report);
            }
            // The scheduler's contract makes this impossible; never spin on it.
            let waiting: Vec<u64> = self.queue.waiting.iter().map(|s| s.id.0).collect();
            debug_assert!(false, "requests wait but nothing can run: {waiting:?}");
            let e = EngineError::Stopped(format!(
                "requests {waiting:?} wait but the scheduler planned nothing ({} of {} blocks \
                 free)",
                self.alloc.free_blocks(),
                self.alloc.total_blocks()
            ));
            return Err(self.fail(e));
        }

        self.on_plan(&plan);
        if let Err(e) = self.chain(&plan) {
            return Err(self.fail(e));
        }
        let batch = match build_batch(&self.queue, &plan) {
            Ok(batch) => batch,
            Err(e) => return Err(self.fail(e.into())),
        };
        self.record_rows(&plan);
        if let Err(e) = check_writes(&self.queue, &plan, &self.alloc) {
            return Err(self.fail(e));
        }
        report.rows = batch.rows().len();
        report.logit_rows = batch.logit_rows().len();
        let before_model = lap.lap();
        // A step whose every logit row is a greedy choice the host would make from the raw
        // logits (no sampling, penalty, log-probabilities or captured logits) takes the device's
        // choice and copies one id a row (0.7.0); any other copies the logits.
        let on_device = plan.entries.iter().filter(|e| e.wants_logits).all(|e| {
            self.requests
                .get(&e.id)
                .is_some_and(Request::greedy_on_device)
        });
        let rows = if on_device {
            match self.model.step_choices(&batch) {
                // A non-finite row fails only the request that owns it, as on the host path.
                Ok(out) => out
                    .choices
                    .into_iter()
                    .map(|c| c.map_or_else(Choice::NotFinite, Choice::Id))
                    .collect(),
                Err(e) => return Err(self.fail(e)),
            }
        } else {
            match self.model.step(&batch) {
                Ok(logits) => logits.into_iter().map(Choice::Logits).collect::<Vec<_>>(),
                Err(e) => return Err(self.fail(e)),
            }
        };
        let in_model = lap.lap();
        let vocab = self.model.vocab();
        let wrong = |c: &Choice| match c {
            Choice::Logits(row) => row.len() != vocab,
            Choice::Id(id) => *id as usize >= vocab,
            Choice::NotFinite(_) => false,
        };
        if rows.len() != report.logit_rows || rows.iter().any(wrong) {
            let e = EngineError::Shape(format!(
                "a step asked for {} rows of {vocab} logits returned {} rows",
                report.logit_rows,
                rows.len()
            ));
            return Err(self.fail(e));
        }

        let bound = self.limits.bound();
        let mut rows = rows.into_iter();
        let mut endings = Vec::new();
        for entry in &plan.entries {
            // The logit rows come in plan order: one per entry that wants logits, or a verify
            // entry's last token and drafts.
            let wanted = if entry.wants_logits {
                1 + entry.drafts
            } else {
                0
            };
            let mut taken: Vec<Choice> = rows.by_ref().take(wanted).collect();
            // `build_batch` found every entry running, and nothing ran since.
            let Some(seq) = self.queue.running.iter_mut().find(|s| s.id == entry.id) else {
                continue;
            };
            let mut request = self.requests.get_mut(&entry.id);
            let (before, context) = (
                request.as_ref().map_or(0, |r| r.generated),
                seq.tokens.len(),
            );
            if entry.drafts > 0 {
                let r = request.as_deref_mut();
                let ending = verify(seq, r, entry.start, taken, bound, &mut self.alloc);
                if let Some(ending) = ending {
                    endings.push((entry.id, ending));
                }
                first_token(request, before);
                self.on_entry(&mut watch, entry, context, before);
                continue;
            }
            seq.computed += entry.rows;
            publish(seq, &mut self.alloc);
            if let (Some(row), Some(request)) = (taken.pop(), request.as_deref_mut()) {
                if entry.start >= seq.prompt_len
                    && let Some(spec) = &mut request.spec
                {
                    spec.stats.record_step(0, 0);
                }
                if let Some(ending) = next_id(seq, request, row, bound) {
                    endings.push((entry.id, ending));
                }
            }
            first_token(request, before);
            self.on_entry(&mut watch, entry, context, before);
        }
        self.on_step(watch, self.model.last_replayed());
        for seq in &mut self.queue.running {
            seq.drafts.clear();
        }
        for (id, ending) in endings {
            self.end(id, ending);
            report.finished.push(id);
        }
        self.on_kv();
        let after_model = lap.lap();
        let inner = self
            .phases
            .is_some()
            .then(|| self.model.last_phases())
            .flatten();
        if let Some(phases) = &mut self.phases {
            phases.record(before_model, in_model, inner, after_model);
        }
        Ok(report)
    }

    /// Every request gets `Error("shutting down")`, every block is free.
    pub fn shutdown(&mut self) {
        self.end_all("shutting down");
    }

    /// Whether no request waits or runs.
    pub fn is_idle(&self) -> bool {
        self.queue.is_empty()
    }

    /// The pool's invariants ([`BlockAllocator::check`]): every block free, cached or held,
    /// never two of them, the index and the names agreeing; the first one broken, described.
    pub fn check_pool(&self) -> Result<(), String> {
        self.alloc.check()
    }

    /// Whether the prefix cache is on ([`EngineConfig::prefix_cache`]).
    pub fn prefix_cache(&self) -> bool {
        self.alloc.chain_root().is_some()
    }

    /// Empties the prefix cache: every cached block becomes free, and the pool is as a new
    /// core's. For the checks, so a run is not warmed by the one before; a server never needs it
    /// (its root is fixed for its life). Refused while any request waits or runs.
    ///
    /// The chain's root is fixed for the core's life. Nothing that changes a token's K and V
    /// (the session's mode, through [`model_mut`](EngineCore::model_mut)) may change while the
    /// core lives: the cache would serve blocks computed the other way. The checks switch modes
    /// between cores, each made with its mode's root.
    pub fn clear_prefix_cache(&mut self) -> Result<(), EngineError> {
        if !self.queue.is_empty() {
            return Err(EngineError::CacheBusy(format!(
                "{} requests wait or run",
                self.queue.waiting.len() + self.queue.running.len()
            )));
        }
        self.alloc
            .clear_prefix_cache()
            .map_err(|e| EngineError::CacheBusy(e.to_string()))
    }

    /// The model (a check reaches the session through it, between steps). With the prefix cache
    /// on, never change through it what the chain's root names (the reproducible mode): make a
    /// new core with the new root instead (see [`clear_prefix_cache`](EngineCore::clear_prefix_cache)).
    pub fn model_mut(&mut self) -> &mut S {
        &mut self.model
    }

    /// Takes request `id` out: from the queue with its blocks released, and from the requests,
    /// sending its last event.
    fn end(&mut self, id: RequestId, ending: Ending) {
        let mut cached_tokens = 0;
        if let Some(mut seq) = self.queue.remove(id) {
            cached_tokens = seq.cached_tokens.unwrap_or(0);
            if let Err(err) = seq.release(&mut self.alloc) {
                // A table holding a block the allocator does not count is a bug, as in
                // `schedule`.
                panic!(
                    "request {}'s table holds a block the allocator refuses: {err}",
                    id.0
                );
            }
        }
        let Some(request) = self.requests.remove(&id) else {
            return;
        };
        if let (Some(eagle), Some(slot)) = (&mut self.eagle, request.spec.as_ref()) {
            eagle.free.extend(slot.slot());
        }
        let reason = match &ending {
            Ending::Finished(reason) => end_reason(*reason),
            Ending::Failed(_) => EndReason::Error,
            Ending::Gone => EndReason::Cancelled,
        };
        self.on_end(id, &request, reason);
        let event = match ending {
            Ending::Finished(reason) => Event::Finished {
                reason,
                prompt_tokens: request.prompt_len,
                completion_tokens: request.generated,
                cached_tokens,
                spec: request.spec.as_ref().map(|s| s.stats.clone()),
            },
            Ending::Failed(message) => Event::Error(message),
            Ending::Gone => return,
        };
        let _ = request.events.send(event);
    }

    /// Ends every request with `Error(message)`.
    fn end_all(&mut self, message: &str) {
        let mut ids: Vec<RequestId> = self.requests.keys().copied().collect();
        ids.sort_by_key(|id| id.0);
        for id in ids {
            self.end(id, Ending::Failed(message.to_string()));
        }
    }

    /// Fails the engine with `e`: health first, then every request told; returns `e`.
    fn fail(&mut self, e: EngineError) -> EngineError {
        self.failed = true;
        if let Some(health) = &self.health {
            health.set(Health::Failed);
        }
        self.end_all(&format!("the engine failed: {e}"));
        e
    }
}

/// Publishes the blocks `seq` completed as prompt rows; a refusal is a bug.
fn publish(seq: &mut Seq, alloc: &mut BlockAllocator) {
    if let Err(err) = seq.publish(alloc) {
        // A table and the pool disagree: a bug, as for a refused release.
        panic!("request {}'s blocks cannot be published: {err}", seq.id.0);
    }
}

/// Stamps a request's first token when this step gave it (O(1), with or without a reader).
fn first_token(request: Option<&mut Request>, before: usize) {
    if let Some(r) = request.filter(|r| before == 0 && r.generated > 0) {
        r.first_token_at = Some(Instant::now());
    }
}
