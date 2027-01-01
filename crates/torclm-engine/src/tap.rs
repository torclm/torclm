//! The engine's event tap (0.9.0 W17): what the engine did, step by step, for the live event
//! stream (`GET /v1/engine/events`, spec `docs/spec/events/`).
//!
//! The engine thread must never wait for a reader, nor pay for one that is not there:
//!
//! - An event is a small fixed-size `Copy` value ([`EngineEvent`]): requests by their engine
//!   number (the server maps it to the public id), per-request lists in fixed inline arrays
//!   ([`Inline`], sized to the most requests a step can hold). No text, no token id, no
//!   allocation, no serialization on the engine thread.
//! - With no reader, [`EventTap::on`] is one relaxed atomic load, a few counts are added, and
//!   nothing per request runs (not even a clock read, but a request's first token's).
//! - With readers, each event is one `tokio::sync::broadcast::Sender::send` into a ring of
//!   [`EngineConfig::events`](crate::EngineConfig::events) events: it never blocks and never
//!   fails for a slow reader (the ring overwrites its oldest event; that reader is told how many
//!   it lost, on its own side).
//!
//! A reader subscribes on the engine thread, between two steps ([`Subscription`]): the snapshot
//! it gets is the state as of the last event before its ring receiver starts, so a reader sees
//! every event after its snapshot, in order, or is told of a gap.

use std::sync::Arc;
use std::sync::atomic::{AtomicUsize, Ordering};
use std::time::{SystemTime, UNIX_EPOCH};

use tokio::sync::broadcast;
use torclm_model::{MAX_LOGIT_ROWS, RequestId};

/// The most requests one event lists: the most a step can hold (`max_running` is at most
/// [`MAX_LOGIT_ROWS`]), so a list is never cut.
pub const MAX_EVENT_REQS: usize = MAX_LOGIT_ROWS;

/// A fixed-capacity list inside an event (no allocation).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct Inline<T: Copy, const N: usize> {
    len: u16,
    items: [T; N],
}

impl<T: Copy, const N: usize> Inline<T, N> {
    /// An empty list; `blank` fills the unused places.
    pub fn new(blank: T) -> Self {
        Inline {
            len: 0,
            items: [blank; N],
        }
    }

    /// Appends `item`; past the capacity it is dropped (never reached: see [`MAX_EVENT_REQS`]).
    pub fn push(&mut self, item: T) {
        if let Some(slot) = self.items.get_mut(usize::from(self.len)) {
            *slot = item;
            self.len += 1;
        }
    }

    /// The items.
    pub fn as_slice(&self) -> &[T] {
        &self.items[..usize::from(self.len)]
    }

    /// Whether it holds nothing.
    pub fn is_empty(&self) -> bool {
        self.len == 0
    }
}

/// A request's list in an event.
pub type Reqs<T> = Inline<T, MAX_EVENT_REQS>;

/// A request's drafter.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum DrafterKind {
    /// N-gram lookup in the request's own tokens.
    Ngram,
    /// The model's EAGLE-3 head.
    Eagle3,
}

impl DrafterKind {
    /// The spec's name (`ngram`, `eagle3`).
    pub fn name(self) -> &'static str {
        match self {
            DrafterKind::Ngram => "ngram",
            DrafterKind::Eagle3 => "eagle3",
        }
    }
}

/// A request's speculative decoding setting.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct SpecSetting {
    /// The drafter.
    pub kind: DrafterKind,
    /// Tokens drafted a step at most.
    pub k: u16,
}

/// Why a request ended, in the spec's words.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum EndReason {
    /// A stop id (`stop`).
    Stop,
    /// `max_tokens` or the context (`length`).
    Length,
    /// Cancelled, or its client went away (`cancelled`).
    Cancelled,
    /// A failure (`error`).
    Error,
}

impl EndReason {
    /// The spec's name.
    pub fn name(self) -> &'static str {
        match self {
            EndReason::Stop => "stop",
            EndReason::Length => "length",
            EndReason::Cancelled => "cancelled",
            EndReason::Error => "error",
        }
    }
}

/// One request's prompt chunk in a step.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct PromptChunk {
    /// The request.
    pub req: RequestId,
    /// The chunk's first position.
    pub start: u32,
    /// Its rows.
    pub rows: u32,
    /// The tokens its prefill covers: its prompt, or after a preemption its prompt and its
    /// output so far, computed again (the chunk is the last when `start + rows` reaches it).
    pub context_tokens: u32,
}

/// One request's output in a decode step.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct DecodeOut {
    /// The request.
    pub req: RequestId,
    /// Tokens it emitted this step.
    pub tokens: u32,
}

/// One request's blocks.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct KvHeld {
    /// The request.
    pub req: RequestId,
    /// Blocks it holds.
    pub blocks: u32,
    /// Of them, blocks another request holds too.
    pub shared: u32,
}

/// The KV pool's blocks.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub struct KvCounts {
    /// Blocks of the pool.
    pub total: u32,
    /// Held by at least one request.
    pub used: u32,
    /// Held by more than one request.
    pub shared: u32,
    /// Neither held nor cached.
    pub free: u32,
    /// Held by no request, kept for the prefix cache.
    pub cached: u32,
    /// Tokens a block holds.
    pub block_tokens: u32,
}

/// What the engine did (the spec's engine event types; `hello` and `stream.gap` belong to a
/// connection, not to the engine).
#[allow(clippy::large_enum_variant)]
#[derive(Debug, Clone, Copy, PartialEq)]
pub enum EngineEvent {
    /// `request.admitted`.
    Admitted {
        /// The request.
        req: RequestId,
        /// Tokens of its prompt.
        input_tokens: u32,
        /// Its speculative decoding.
        spec: Option<SpecSetting>,
    },
    /// `request.started`.
    Started {
        /// The request.
        req: RequestId,
        /// From admission to its first scheduled step, microseconds.
        queue_us: u64,
        /// Prompt tokens the prefix cache held.
        cached_tokens: u32,
    },
    /// `request.first_token`.
    FirstToken {
        /// The request.
        req: RequestId,
        /// From admission to its first output token, microseconds.
        ttft_us: u64,
    },
    /// `request.preempted` (reason `kv_blocks`, the only one the engine has).
    Preempted {
        /// The request.
        req: RequestId,
    },
    /// `request.finished`.
    Finished {
        /// The request.
        req: RequestId,
        /// Why.
        reason: EndReason,
        /// Tokens generated.
        output_tokens: u32,
        /// From admission to the end, microseconds.
        duration_us: u64,
        /// From admission to its first token, when it had one, microseconds.
        ttft_us: Option<u64>,
        /// Its speculation counts: proposed, accepted, steps.
        spec: Option<(u32, u32, u32)>,
    },
    /// `step.prompt`.
    PromptStep {
        /// The step's number.
        step: u64,
        /// The step's wall time, microseconds.
        dur_us: u64,
        /// Prompt rows.
        rows: u32,
        /// All rows of the step.
        step_rows: u32,
        /// The chunks.
        reqs: Reqs<PromptChunk>,
    },
    /// `step.decode`.
    DecodeStep {
        /// The step's number.
        step: u64,
        /// The step's wall time, microseconds.
        dur_us: u64,
        /// Decode and verify rows.
        rows: u32,
        /// All rows of the step.
        step_rows: u32,
        /// Whether a captured graph was replayed, when the model says.
        replayed: Option<bool>,
        /// Each request's tokens.
        reqs: Reqs<DecodeOut>,
    },
    /// `draft.proposed`.
    DraftProposed {
        /// The request.
        req: RequestId,
        /// The step that verifies them.
        step: u64,
        /// The drafter.
        source: DrafterKind,
        /// Tokens proposed.
        tokens: u32,
    },
    /// `draft.verified`.
    DraftVerified {
        /// The request.
        req: RequestId,
        /// The step.
        step: u64,
        /// Tokens proposed.
        proposed: u32,
        /// Tokens accepted.
        accepted: u32,
        /// Index in the reply of the step's first token.
        out_pos: u32,
    },
    /// `kv.blocks`.
    KvBlocks {
        /// The pool.
        pool: KvCounts,
        /// Each running request's blocks.
        reqs: Reqs<KvHeld>,
    },
}

/// An event with its sequence number and time.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Stamped {
    /// One counter per engine, from 1.
    pub seq: u64,
    /// When, Unix microseconds.
    pub unix_us: u64,
    /// What.
    pub event: EngineEvent,
}

/// A request's phase in a snapshot.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Phase {
    /// In the queue, no block held.
    Waiting,
    /// Running, prompt not all computed.
    Prefill,
    /// Running, generating.
    Decode,
}

/// A request in a snapshot.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct SnapshotRequest {
    /// The request.
    pub req: RequestId,
    /// Its phase.
    pub phase: Phase,
    /// Tokens of its prompt.
    pub prompt_tokens: u32,
    /// Tokens generated so far.
    pub output_tokens: u32,
    /// Its speculative decoding.
    pub spec: Option<SpecSetting>,
}

/// Counts since the engine started (kept whenever the tap exists, readers or not).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub struct TapCounters {
    /// Requests admitted.
    pub requests_admitted: u64,
    /// Requests finished.
    pub requests_finished: u64,
    /// Steps run.
    pub steps: u64,
    /// Preemptions.
    pub preemptions: u64,
    /// Tokens generated.
    pub output_tokens: u64,
}

/// The engine's state when a reader subscribed.
#[derive(Debug, Clone, PartialEq)]
pub struct EngineSnapshot {
    /// The last event the snapshot includes (0: none yet).
    pub seq: u64,
    /// When, Unix microseconds.
    pub unix_us: u64,
    /// Running requests, then waiting ones, in queue order.
    pub requests: Vec<SnapshotRequest>,
    /// The pool.
    pub kv: KvCounts,
    /// Counts since start.
    pub counters: TapCounters,
}

/// Keeps a reader counted while it lives (the gate [`EventTap::on`] reads).
#[derive(Debug)]
pub struct ReaderGuard(Arc<AtomicUsize>);

impl Drop for ReaderGuard {
    fn drop(&mut self) {
        self.0.fetch_sub(1, Ordering::Relaxed);
    }
}

/// A reader's subscription: the snapshot, the ring from the event after it, and the guard that
/// keeps the engine emitting while the reader lives (hold it as long as the ring).
#[derive(Debug)]
pub struct Subscription {
    /// The state as of `snapshot.seq`.
    pub snapshot: EngineSnapshot,
    /// Every event after it.
    pub ring: broadcast::Receiver<Stamped>,
    /// Drop it with the ring.
    pub guard: ReaderGuard,
}

/// The engine's side of the event stream.
#[derive(Debug)]
pub struct EventTap {
    sender: broadcast::Sender<Stamped>,
    readers: Arc<AtomicUsize>,
    seq: u64,
    /// Counts since start.
    pub counters: TapCounters,
}

impl EventTap {
    /// A tap with a ring of `capacity` events (at least 1).
    pub fn new(capacity: usize) -> EventTap {
        let (sender, _) = broadcast::channel(capacity.max(1));
        EventTap {
            sender,
            readers: Arc::new(AtomicUsize::new(0)),
            seq: 0,
            counters: TapCounters::default(),
        }
    }

    /// Whether a reader is there: one relaxed load. Callers build events only when it is.
    #[inline]
    pub fn on(&self) -> bool {
        self.readers.load(Ordering::Relaxed) != 0
    }

    /// Sends `event` to the readers, if any: never blocks, never allocates.
    #[inline]
    pub fn emit(&mut self, event: EngineEvent) {
        if !self.on() {
            return;
        }
        self.seq += 1;
        // A send fails only with no receiver (the last reader left since `on`): nothing to do.
        let _ = self.sender.send(Stamped {
            seq: self.seq,
            unix_us: unix_us(),
            event,
        });
    }

    /// The last sequence number sent.
    pub fn seq(&self) -> u64 {
        self.seq
    }

    /// A new reader, as of now (call between steps, on the engine thread).
    pub fn subscribe(&self, requests: Vec<SnapshotRequest>, kv: KvCounts) -> Subscription {
        let ring = self.sender.subscribe();
        self.readers.fetch_add(1, Ordering::Relaxed);
        Subscription {
            snapshot: EngineSnapshot {
                seq: self.seq,
                unix_us: unix_us(),
                requests,
                kv,
                counters: self.counters,
            },
            ring,
            guard: ReaderGuard(Arc::clone(&self.readers)),
        }
    }
}

/// The ring of a tap the harness attaches ([`set_harness_readers`]), as `torclm serve` sizes it.
pub const HARNESS_RING: usize = 4096;

/// `usize::MAX`: no harness readers.
static HARNESS_READERS: AtomicUsize = AtomicUsize::new(usize::MAX);

/// For the measurement harness only (`torclm bench --events-readers`, the GPU checks'
/// `--events-readers`): every engine core made after this call keeps a tap of
/// [`HARNESS_RING`] events with `n` readers, each a thread that drains its ring until the core is
/// dropped (`n` = 0: the tap with no reader). `None` turns it off. A server never calls it.
#[doc(hidden)]
pub fn set_harness_readers(n: Option<usize>) {
    HARNESS_READERS.store(n.unwrap_or(usize::MAX), Ordering::Relaxed);
}

/// The harness readers asked for, if any.
pub(crate) fn harness_readers() -> Option<usize> {
    let n = HARNESS_READERS.load(Ordering::Relaxed);
    (n != usize::MAX).then_some(n)
}

/// A harness reader: drains `sub`'s ring on its own thread until the engine's tap is gone.
pub(crate) fn drain(sub: Subscription) {
    std::thread::spawn(move || {
        let Subscription {
            mut ring, guard, ..
        } = sub;
        while !matches!(
            ring.blocking_recv(),
            Err(broadcast::error::RecvError::Closed)
        ) {}
        drop(guard);
    });
}

/// Now, Unix microseconds.
pub fn unix_us() -> u64 {
    SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map_or(0, |d| u64::try_from(d.as_micros()).unwrap_or(u64::MAX))
}
