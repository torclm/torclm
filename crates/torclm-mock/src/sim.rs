//! The simulated engine: requests arrive, wait for room in a KV pool of blocks, prefill in
//! chunks, decode (with drafts when the scenario speculates), get preempted when the pool is
//! full, and finish; each step emits the events a real engine emits, through the same types
//! ([`torclm_events::data`]). Draws are seeded: a scenario plays the same way each time, at the
//! pace of its step times.

use std::collections::VecDeque;
use std::time::{Duration, Instant};

use tokio::sync::broadcast;
use torclm_events::data::{
    Counters, DecodeTokens, DraftProposed, DraftVerified, EventData, KvBlocks, KvRequest,
    KvSummary, PromptChunk, RequestAdmitted, RequestFinished, RequestFirstToken, RequestPreempted,
    RequestStarted, Snapshot, SnapshotRequest, SpecCounts, SpecSetting, StepDecode, StepPrompt,
};
use torclm_events::sse::now_us;

use crate::scenario::Scenario;

const BLOCK: u32 = 16;
const KV_EVERY: Duration = Duration::from_millis(250);

/// One event in the ring.
#[derive(Debug, Clone)]
pub struct Item {
    /// The event.
    pub data: EventData,
    /// When, Unix microseconds.
    pub unix_us: u64,
}

struct Req {
    id: String,
    prompt: u32,
    target: u32,
    /// Positions whose K and V exist.
    computed: u32,
    /// The positions its current prefill covers (its context when it was last admitted).
    prefill_to: u32,
    generated: u32,
    admitted_at: Instant,
    started: bool,
    first_at: Option<Instant>,
    proposed: u64,
    accepted: u64,
    steps: u64,
}

impl Req {
    /// The tokens its prefill must cover (its prompt, and its output after a preemption).
    fn context(&self) -> u32 {
        self.prompt + self.generated
    }
    fn blocks(&self) -> u32 {
        self.computed.max(1).div_ceil(BLOCK)
    }
    fn prefilling(&self) -> bool {
        self.computed < self.prefill_to
    }
}

/// The counts the metrics page shows.
#[derive(Debug, Clone, Copy, Default)]
pub struct Totals {
    /// Prompt tokens of the admitted requests.
    pub prompt_tokens: u64,
    /// Finished requests by reason: stop, length.
    pub finished: [u64; 2],
}

/// The simulated engine.
pub struct Sim {
    s: Scenario,
    rng: u64,
    seq: u64,
    next_id: u64,
    waiting: VecDeque<Req>,
    running: Vec<Req>,
    counters: Counters,
    /// For the metrics page.
    pub totals: Totals,
    ring: broadcast::Sender<Item>,
    last_kv: Option<Instant>,
    next_arrival: Instant,
}

impl Sim {
    /// A simulated engine playing `s`.
    pub fn new(s: Scenario) -> Sim {
        let (ring, _) = broadcast::channel(s.engine.ring.max(1));
        Sim {
            rng: s.seed ^ 0x9e37_79b9_7f4a_7c15,
            s,
            seq: 0,
            next_id: 0,
            waiting: VecDeque::new(),
            running: Vec::new(),
            counters: Counters::default(),
            totals: Totals::default(),
            ring,
            last_kv: None,
            next_arrival: Instant::now(),
        }
    }

    /// SplitMix64.
    fn draw(&mut self) -> u64 {
        self.rng = self.rng.wrapping_add(0x9e37_79b9_7f4a_7c15);
        let mut z = self.rng;
        z = (z ^ (z >> 30)).wrapping_mul(0xbf58_476d_1ce4_e5b9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94d0_49bb_1331_11eb);
        z ^ (z >> 31)
    }
    fn uniform(&mut self) -> f64 {
        (self.draw() >> 11) as f64 / (1u64 << 53) as f64
    }
    fn between(&mut self, [lo, hi]: [u32; 2]) -> u32 {
        lo + (self.draw() % u64::from(hi.saturating_sub(lo) + 1)) as u32
    }

    fn emit(&mut self, f: impl FnOnce(u64) -> EventData) {
        self.seq += 1;
        let data = f(self.seq);
        let _ = self.ring.send(Item {
            data,
            unix_us: now_us(),
        });
    }

    fn spec(&self) -> Option<SpecSetting> {
        self.s.spec.as_ref().map(|sp| SpecSetting {
            kind: if sp.kind == "ngram" {
                "ngram"
            } else {
                "eagle3"
            },
            k: sp.k,
        })
    }

    fn kv(&self) -> KvSummary {
        let used: u32 = self.running.iter().map(Req::blocks).sum();
        KvSummary {
            total: u64::from(self.s.engine.kv_blocks),
            used: u64::from(used),
            shared: 0,
            free: u64::from(self.s.engine.kv_blocks.saturating_sub(used)),
            cached: 0,
            block_tokens: BLOCK,
        }
    }

    /// A reader's snapshot and its ring, from the event after it.
    pub fn subscribe(&self) -> (u64, u64, Snapshot, broadcast::Receiver<Item>) {
        let spec = self.spec();
        let row = |r: &Req, phase: &'static str| SnapshotRequest {
            req: r.id.clone(),
            phase,
            input_tokens: u64::from(r.prompt),
            output_tokens: u64::from(r.generated),
            spec,
        };
        let mut requests: Vec<_> = self
            .running
            .iter()
            .map(|r| row(r, if r.prefilling() { "prefill" } else { "decode" }))
            .collect();
        requests.extend(self.waiting.iter().map(|r| row(r, "waiting")));
        let snapshot = Snapshot {
            requests,
            kv: self.kv(),
            counters: self.counters,
        };
        (self.seq, now_us(), snapshot, self.ring.subscribe())
    }

    /// Running and waiting requests, and the pool's use (metrics).
    pub fn gauges(&self) -> (usize, usize, f64) {
        let kv = self.kv();
        let usage = kv.used as f64 / kv.total.max(1) as f64;
        (self.running.len(), self.waiting.len(), usage)
    }

    /// The counts since start.
    pub fn counters(&self) -> Counters {
        self.counters
    }

    /// Runs one step; how long it takes (the caller sleeps that long before the next).
    pub fn step(&mut self) -> Duration {
        let now = Instant::now();
        self.arrive(now);
        self.admit();
        if self.running.is_empty() {
            let idle = self.next_arrival.saturating_duration_since(now);
            self.kv_blocks(now);
            return idle.max(Duration::from_millis(1));
        }
        self.counters.steps += 1;
        let step = self.counters.steps;
        let e = self.s.engine.clone();
        let decoding: Vec<usize> = (0..self.running.len())
            .filter(|&i| !self.running[i].prefilling())
            .collect();
        let chunk = self.running.iter().position(Req::prefilling).map(|i| {
            let alone = self.running.len() == 1;
            let cap = if alone { e.step_rows } else { e.prefill_cap };
            let budget = cap.saturating_sub(decoding.len() as u32).max(1);
            let r = &self.running[i];
            (
                i,
                r.computed,
                budget.min(r.prefill_to - r.computed),
                r.prefill_to,
            )
        });
        for i in 0..self.running.len() {
            let scheduled = decoding.contains(&i) || chunk.is_some_and(|c| c.0 == i);
            if scheduled && !self.running[i].started {
                self.running[i].started = true;
                let (req, queue_ms) = {
                    let r = &self.running[i];
                    (r.id.clone(), r.admitted_at.elapsed().as_secs_f64() * 1e3)
                };
                self.emit(|seq| {
                    EventData::RequestStarted(RequestStarted {
                        seq,
                        req,
                        queue_ms,
                        cached_tokens: 0,
                    })
                });
            }
        }
        let jitter = 0.95 + 0.1 * self.uniform();
        let prompt_rows = chunk.map_or(0, |c| c.2);
        let mut rows = prompt_rows;
        let mut outs = Vec::new();
        for &i in &decoding {
            let (tokens, drafted) = self.decode(i, step);
            rows += 1 + drafted;
            outs.push(DecodeTokens {
                req: self.running[i].id.clone(),
                tokens,
            });
        }
        let base = if decoding.is_empty() {
            0
        } else {
            e.decode_step_us
        };
        let dur_us = ((base + u64::from(prompt_rows) * e.prefill_row_us) as f64 * jitter) as u64;
        if let Some((i, start, n, context)) = chunk {
            let id = self.running[i].id.clone();
            self.running[i].computed += n;
            if self.running[i].computed >= context {
                self.generate(i, 1);
            }
            self.emit(|seq| {
                EventData::StepPrompt(StepPrompt {
                    seq,
                    step,
                    dur_us,
                    rows: prompt_rows,
                    step_rows: rows,
                    reqs: vec![PromptChunk {
                        req: id,
                        start: u64::from(start),
                        rows: n,
                        context_tokens: u64::from(context),
                    }],
                })
            });
        }
        if !outs.is_empty() {
            let decode_rows = rows - prompt_rows;
            self.emit(|seq| {
                EventData::StepDecode(StepDecode {
                    seq,
                    step,
                    dur_us,
                    rows: decode_rows,
                    step_rows: rows,
                    graph: Some("replayed"),
                    reqs: outs,
                    weight_bytes_read: Some(9_400_000_000),
                })
            });
        }
        self.finish();
        self.kv_blocks(now);
        Duration::from_micros(dur_us.max(500))
    }

    /// Requests due by `now` enter the queue.
    fn arrive(&mut self, now: Instant) {
        while self.next_arrival <= now {
            self.next_arrival += Duration::from_millis(self.s.arrivals.every_ms.max(1));
            let prompt = self.between(self.s.arrivals.prompt_tokens);
            let target = self.between(self.s.arrivals.output_tokens).max(1);
            self.next_id += 1;
            let id = format!("mock-{}", self.next_id);
            let (model, spec) = (self.model(), self.spec());
            self.counters.requests_admitted += 1;
            self.totals.prompt_tokens += u64::from(prompt);
            let req = id.clone();
            self.emit(|seq| {
                EventData::RequestAdmitted(RequestAdmitted {
                    seq,
                    req,
                    model,
                    input_tokens: u64::from(prompt),
                    spec,
                })
            });
            self.waiting.push_back(Req {
                id,
                prompt,
                target,
                computed: 0,
                prefill_to: prompt,
                generated: 0,
                admitted_at: now,
                started: false,
                first_at: None,
                proposed: 0,
                accepted: 0,
                steps: 0,
            });
        }
    }

    fn model(&self) -> String {
        match self.s.describe.as_str() {
            "moe" => "example/moe-30b-a3b".to_string(),
            _ => "example/dense-8b-fp8".to_string(),
        }
    }

    /// Waiting requests start while there is room; a running one is preempted when the pool
    /// cannot hold the next step's growth.
    fn admit(&mut self) {
        let total = self.s.engine.kv_blocks;
        let growth = self.s.spec.as_ref().map_or(1, |s| s.k + 1);
        loop {
            let used: u32 = self.running.iter().map(Req::blocks).sum();
            let need: u32 = self
                .running
                .iter()
                .map(|r| (r.computed + growth).div_ceil(BLOCK) - r.blocks())
                .sum();
            if used + need <= total || self.running.len() <= 1 {
                break;
            }
            let Some(mut r) = self.running.pop() else {
                break;
            };
            r.computed = 0;
            self.counters.preemptions += 1;
            let req = r.id.clone();
            self.emit(|seq| {
                EventData::RequestPreempted(RequestPreempted {
                    seq,
                    req,
                    reason: "kv_blocks",
                })
            });
            self.waiting.push_front(r);
        }
        while self.running.len() < self.s.engine.max_running {
            let used: u32 = self.running.iter().map(Req::blocks).sum();
            let Some(first) = self.waiting.front() else {
                break;
            };
            if used + first.context().div_ceil(BLOCK) + 1 > total && !self.running.is_empty() {
                break;
            }
            if let Some(mut r) = self.waiting.pop_front() {
                r.prefill_to = r.context();
                self.running.push(r);
            }
        }
    }

    /// One decode step of request `i`: its tokens and its drafts.
    fn decode(&mut self, i: usize, step: u64) -> (u32, u32) {
        let left = self.running[i].target - self.running[i].generated;
        let Some(sp) = self.s.spec.clone() else {
            self.running[i].computed += 1;
            self.generate(i, 1);
            return (1, 0);
        };
        let k = sp.k.min(left.saturating_sub(1));
        let mut accepted = 0;
        while accepted < k && self.uniform() < sp.accept {
            accepted += 1;
        }
        let (req, out_pos) = (self.running[i].id.clone(), self.running[i].generated);
        let source = self.spec().map_or("eagle3", |s| s.kind);
        if k > 0 {
            let r = req.clone();
            self.emit(|seq| {
                EventData::DraftProposed(DraftProposed {
                    seq,
                    req: r,
                    step,
                    source,
                    tokens: k,
                })
            });
            self.emit(|seq| {
                EventData::DraftVerified(DraftVerified {
                    seq,
                    req,
                    step,
                    proposed: k,
                    accepted,
                    out_pos: u64::from(out_pos),
                })
            });
        }
        let r = &mut self.running[i];
        r.proposed += u64::from(k);
        r.accepted += u64::from(accepted);
        r.steps += 1;
        r.computed += accepted + 1;
        self.generate(i, accepted + 1);
        (accepted + 1, k)
    }

    /// Request `i` emits `n` tokens.
    fn generate(&mut self, i: usize, n: u32) {
        let r = &mut self.running[i];
        let first = r.generated == 0;
        r.generated += n;
        self.counters.output_tokens += u64::from(n);
        if first {
            let at = Instant::now();
            r.first_at = Some(at);
            let (req, ttft_ms) = (r.id.clone(), (at - r.admitted_at).as_secs_f64() * 1e3);
            self.emit(|seq| EventData::RequestFirstToken(RequestFirstToken { seq, req, ttft_ms }));
        }
    }

    /// Requests that reached their length end.
    fn finish(&mut self) {
        let mut i = 0;
        while i < self.running.len() {
            if self.running[i].generated < self.running[i].target {
                i += 1;
                continue;
            }
            let r = self.running.remove(i);
            let stop = self.uniform() < 0.8;
            self.totals.finished[usize::from(!stop)] += 1;
            self.counters.requests_finished += 1;
            let duration = r.admitted_at.elapsed();
            let decode_tok_s = r.first_at.filter(|_| r.generated >= 2).and_then(|at| {
                let s = at.elapsed().as_secs_f64();
                (s > 0.0).then(|| f64::from(r.generated - 1) / s)
            });
            let spec = self.s.spec.as_ref().map(|_| SpecCounts {
                proposed: r.proposed,
                accepted: r.accepted,
                steps: r.steps,
            });
            self.emit(|seq| {
                EventData::RequestFinished(RequestFinished {
                    seq,
                    req: r.id,
                    finish_reasons: vec![if stop { "stop" } else { "length" }],
                    output_tokens: u64::from(r.generated),
                    duration_ms: duration.as_secs_f64() * 1e3,
                    decode_tok_s,
                    spec,
                })
            });
        }
    }

    /// `kv.blocks`, at most every 250 ms.
    fn kv_blocks(&mut self, now: Instant) {
        if self.last_kv.is_some_and(|at| now - at < KV_EVERY) {
            return;
        }
        self.last_kv = Some(now);
        let pool = self.kv();
        let reqs = self
            .running
            .iter()
            .map(|r| KvRequest {
                req: r.id.clone(),
                blocks: r.blocks(),
                shared: 0,
            })
            .collect();
        self.emit(|seq| EventData::KvBlocks(KvBlocks { seq, pool, reqs }));
    }
}
