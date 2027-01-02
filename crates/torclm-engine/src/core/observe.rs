//! The engine core's event points ([`crate::tap`]): each is a call the step makes anyway, and
//! each returns at once unless a reader is there ([`EventTap::on`]). The counts a snapshot
//! carries are kept whenever the tap exists.

use std::time::{Duration, Instant};

use torclm_cache::BlockAllocator;
use torclm_model::RequestId;

use super::spec::Speculation;
use super::{EngineCore, Request};
use crate::Step;
use crate::events::FinishReason;
use crate::request::Seq;
use crate::scheduler::{Plan, PlanEntry};
use crate::tap::{
    DecodeOut, EndReason, EngineEvent, EventTap, Inline, KvCounts, KvHeld, Phase, PromptChunk,
    SnapshotRequest, Subscription,
};

/// `kv.blocks` at most this often.
const KV_EVERY: Duration = Duration::from_millis(250);

/// A step's events, gathered while a reader is there.
pub(super) struct StepWatch {
    started: Instant,
    prompt: Inline<PromptChunk, { crate::tap::MAX_EVENT_REQS }>,
    prompt_rows: u32,
    decode: Inline<DecodeOut, { crate::tap::MAX_EVENT_REQS }>,
    decode_rows: u32,
}

fn micros(d: Duration) -> u64 {
    u64::try_from(d.as_micros()).unwrap_or(u64::MAX)
}

fn narrow(n: usize) -> u32 {
    u32::try_from(n).unwrap_or(u32::MAX)
}

impl<S: Step> EngineCore<S> {
    /// A new reader, as of now; `None` when the engine runs without events.
    ///
    /// With no reader, the engine keeps no per-request event state (only O(1) counts a step):
    /// the first reader's subscription rebuilds it here. A request that was ever admitted
    /// (`cached_tokens` is set at admission) counts as started, so it gets no second
    /// `request.started`.
    pub fn subscribe_events(&mut self) -> Option<Subscription> {
        self.tap.as_ref()?;
        if !self.tap.as_ref().is_some_and(EventTap::on) {
            for seq in self.queue.running.iter().chain(self.queue.waiting.iter()) {
                if let Some(r) = self.requests.get_mut(&seq.id) {
                    r.started = seq.cached_tokens.is_some();
                }
            }
        }
        let live: u64 = self.requests.values().map(|r| r.generated as u64).sum();
        let tap = self.tap.as_ref()?;
        let setting = |id: &RequestId| {
            self.requests
                .get(id)
                .and_then(|r| r.spec.as_ref().map(Speculation::setting))
        };
        let generated = |id: &RequestId| self.requests.get(id).map_or(0, |r| r.generated);
        let running = self.queue.running.iter().map(|s| SnapshotRequest {
            req: s.id,
            phase: if s.computed < s.prompt_len {
                Phase::Prefill
            } else {
                Phase::Decode
            },
            prompt_tokens: narrow(s.prompt_len),
            output_tokens: narrow(generated(&s.id)),
            spec: setting(&s.id),
        });
        let waiting = self.queue.waiting.iter().map(|s| SnapshotRequest {
            req: s.id,
            phase: Phase::Waiting,
            prompt_tokens: narrow(s.prompt_len),
            output_tokens: narrow(generated(&s.id)),
            spec: setting(&s.id),
        });
        let requests = running.chain(waiting).collect();
        let mut sub = tap.subscribe(requests, kv_counts(&self.queue.running, &self.alloc).0);
        // Tokens of the ended requests, counted at their end, and of the live ones.
        sub.snapshot.counters.output_tokens += live;
        Some(sub)
    }

    /// A step's watch, when a reader is there.
    pub(super) fn watch(&self) -> Option<StepWatch> {
        let blank_chunk = PromptChunk {
            req: RequestId(0),
            start: 0,
            rows: 0,
            context_tokens: 0,
        };
        let blank_out = DecodeOut {
            req: RequestId(0),
            tokens: 0,
        };
        self.tap.as_ref().filter(|t| t.on()).map(|_| StepWatch {
            started: Instant::now(),
            prompt: Inline::new(blank_chunk),
            prompt_rows: 0,
            decode: Inline::new(blank_out),
            decode_rows: 0,
        })
    }

    /// A request entered the queue.
    pub(super) fn on_admitted(&mut self, id: RequestId, request: &Request) {
        let Some(tap) = &mut self.tap else { return };
        tap.counters.requests_admitted += 1;
        tap.emit(EngineEvent::Admitted {
            req: id,
            input_tokens: narrow(request.prompt_len),
            spec: request.spec.as_ref().map(Speculation::setting),
        });
    }

    /// The plan's preemptions and first schedulings.
    pub(super) fn on_plan(&mut self, plan: &Plan) {
        let Some(tap) = &mut self.tap else { return };
        tap.counters.steps += 1;
        tap.counters.preemptions += plan.preempted.len() as u64;
        // With no reader, nothing per request (the first subscription rebuilds `started`).
        if !tap.on() {
            return;
        }
        for &req in &plan.preempted {
            tap.emit(EngineEvent::Preempted { req });
        }
        for entry in &plan.entries {
            let Some(request) = self.requests.get_mut(&entry.id) else {
                continue;
            };
            if request.started {
                continue;
            }
            request.started = true;
            let cached = plan
                .cached
                .iter()
                .find(|(id, _)| *id == entry.id)
                .map_or(0, |&(_, n)| n);
            tap.emit(EngineEvent::Started {
                req: entry.id,
                queue_us: micros(request.admitted_at.elapsed()),
                cached_tokens: narrow(cached),
            });
        }
    }

    /// One plan entry's outcome (called only while a reader is there; the core keeps
    /// `first_token_at` itself): `context` tokens and `before` ids generated before the step.
    /// An entry that computes the last token (and its drafts) is a decode entry; any other is a
    /// prefill chunk (of the prompt, or of the whole context after a preemption).
    pub(super) fn on_entry(
        &mut self,
        watch: &mut Option<StepWatch>,
        entry: &PlanEntry,
        context: usize,
        before: usize,
    ) {
        if watch.is_none() {
            return;
        }
        let Some(request) = self.requests.get_mut(&entry.id) else {
            return;
        };
        let now = request.generated;
        if before == 0
            && now > 0
            && let (Some(at), Some(tap)) = (request.first_token_at, &mut self.tap)
        {
            tap.emit(EngineEvent::FirstToken {
                req: entry.id,
                ttft_us: micros(at - request.admitted_at),
            });
        }
        let (Some(w), Some(tap)) = (watch.as_mut(), self.tap.as_mut()) else {
            return;
        };
        if entry.start + 1 < context {
            w.prompt_rows += narrow(entry.rows);
            w.prompt.push(PromptChunk {
                req: entry.id,
                start: narrow(entry.start),
                rows: narrow(entry.rows),
                context_tokens: narrow(context),
            });
            return;
        }
        w.decode_rows += narrow(entry.rows);
        w.decode.push(DecodeOut {
            req: entry.id,
            tokens: narrow(now.saturating_sub(before)),
        });
        if entry.drafts == 0 {
            return;
        }
        let Some(spec) = &request.spec else { return };
        let step = tap.counters.steps;
        let (proposed, accepted) = spec.stats.per_step.last().copied().unwrap_or((0, 0));
        tap.emit(EngineEvent::DraftProposed {
            req: entry.id,
            step,
            source: spec.setting().kind,
            tokens: u32::from(proposed),
        });
        tap.emit(EngineEvent::DraftVerified {
            req: entry.id,
            step,
            proposed: u32::from(proposed),
            accepted: u32::from(accepted),
            out_pos: narrow(before),
        });
    }

    /// The step's events, once its rows are accounted (before its requests' endings).
    pub(super) fn on_step(&mut self, watch: Option<StepWatch>, replayed: Option<bool>) {
        let (Some(w), Some(tap)) = (watch, self.tap.as_mut()) else {
            return;
        };
        let step = tap.counters.steps;
        let dur_us = micros(w.started.elapsed());
        let step_rows = w.prompt_rows + w.decode_rows;
        if !w.prompt.is_empty() {
            tap.emit(EngineEvent::PromptStep {
                step,
                dur_us,
                rows: w.prompt_rows,
                step_rows,
                reqs: w.prompt,
            });
        }
        if !w.decode.is_empty() {
            tap.emit(EngineEvent::DecodeStep {
                step,
                dur_us,
                rows: w.decode_rows,
                step_rows,
                replayed,
                reqs: w.decode,
            });
        }
    }

    /// `kv.blocks`, at most every [`KV_EVERY`] while a reader is there.
    pub(super) fn on_kv(&mut self) {
        if !self.tap.as_ref().is_some_and(EventTap::on) {
            return;
        }
        let now = Instant::now();
        if self.last_kv.is_some_and(|at| now - at < KV_EVERY) {
            return;
        }
        self.last_kv = Some(now);
        let (pool, reqs) = kv_counts(&self.queue.running, &self.alloc);
        if let Some(tap) = &mut self.tap {
            tap.emit(EngineEvent::KvBlocks { pool, reqs });
        }
    }

    /// A request ended (`request` is out of the engine's map).
    pub(super) fn on_end(&mut self, id: RequestId, request: &Request, reason: EndReason) {
        let Some(tap) = &mut self.tap else { return };
        tap.counters.requests_finished += 1;
        tap.counters.output_tokens += request.generated as u64;
        tap.emit(EngineEvent::Finished {
            req: id,
            reason,
            output_tokens: narrow(request.generated),
            duration_us: micros(request.admitted_at.elapsed()),
            ttft_us: request
                .first_token_at
                .map(|at| micros(at - request.admitted_at)),
            spec: request.spec.as_ref().map(|s| {
                let st = &s.stats;
                (narrow(st.drafted), narrow(st.accepted), narrow(st.steps))
            }),
        });
    }
}

/// The spec's reason of an engine ending.
pub(super) fn end_reason(reason: FinishReason) -> EndReason {
    match reason {
        FinishReason::Eos => EndReason::Stop,
        FinishReason::MaxTokens | FinishReason::ContextFull => EndReason::Length,
        FinishReason::Cancelled => EndReason::Cancelled,
    }
}

/// The pool's counts and each running request's blocks. A block `n` requests hold appears in
/// `n` tables with a count of `n`: summing `1 / n` over the appearances counts it once.
fn kv_counts(running: &[Seq], alloc: &BlockAllocator) -> (KvCounts, crate::tap::Reqs<KvHeld>) {
    let mut reqs = Inline::new(KvHeld {
        req: RequestId(0),
        blocks: 0,
        shared: 0,
    });
    let mut shared_total = 0.0_f64;
    for seq in running {
        let mut shared = 0;
        for &block in seq.table.blocks() {
            let n = alloc.ref_count(block);
            if n > 1 {
                shared += 1;
                shared_total += 1.0 / f64::from(n);
            }
        }
        reqs.push(KvHeld {
            req: seq.id,
            blocks: narrow(seq.table.blocks().len()),
            shared,
        });
    }
    let pool = KvCounts {
        total: alloc.total_blocks(),
        used: alloc.referenced_blocks(),
        shared: shared_total.round() as u32,
        free: alloc.free_blocks(),
        cached: alloc.cached_blocks(),
        block_tokens: torclm_cache::BLOCK_SIZE as u32,
    };
    (pool, reqs)
}
