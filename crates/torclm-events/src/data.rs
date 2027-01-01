//! The `data` of each event type of spec version 1.0 (`docs/spec/events/README.md`, "Event
//! types"), as the producer writes it. Every object here has a closed schema in
//! `docs/spec/events/v1/`; a reader ignores fields it does not know, a producer adds one only in
//! a new minor version.
//!
//! Units are in the names: `_ms` milliseconds (a number, fractions allowed), `_us` whole
//! microseconds, `_tokens` tokens, `_s` per second. Where a field means what an OpenTelemetry
//! GenAI attribute means, it carries that attribute's name (`gen_ai.usage.input_tokens`).

use serde::Serialize;

/// An event's type and its data.
#[derive(Debug, Clone, PartialEq, Serialize)]
#[serde(untagged)]
pub enum EventData {
    /// `hello`: the first event of every connection.
    Hello(Box<Hello>),
    /// `request.admitted`: a request entered the engine's queue.
    RequestAdmitted(RequestAdmitted),
    /// `request.started`: a request's first prompt rows were scheduled.
    RequestStarted(RequestStarted),
    /// `request.first_token`: a request's first output token.
    RequestFirstToken(RequestFirstToken),
    /// `request.preempted`: a request gave its KV blocks back and waits again.
    RequestPreempted(RequestPreempted),
    /// `request.finished`: a request ended (whatever the reason).
    RequestFinished(RequestFinished),
    /// `step.prompt`: a step computed prompt rows.
    StepPrompt(StepPrompt),
    /// `step.decode`: a step computed decode or verify rows.
    StepDecode(StepDecode),
    /// `draft.proposed`: a drafter proposed tokens for a request.
    DraftProposed(DraftProposed),
    /// `draft.verified`: the target model checked a request's drafts.
    DraftVerified(DraftVerified),
    /// `kv.blocks`: the KV pool, coalesced.
    KvBlocks(KvBlocks),
    /// `stream.gap`: this reader did not receive some events.
    StreamGap(StreamGap),
}

/// Every event type of spec 1.0, in the spec's order.
pub const TYPES: [&str; 12] = [
    "hello",
    "request.admitted",
    "request.started",
    "request.first_token",
    "request.preempted",
    "request.finished",
    "step.prompt",
    "step.decode",
    "draft.proposed",
    "draft.verified",
    "kv.blocks",
    "stream.gap",
];

impl EventData {
    /// The event's type, as in [`TYPES`] (the SSE `event:` field and the CloudEvents type's
    /// suffix).
    pub fn kind(&self) -> &'static str {
        match self {
            EventData::Hello(_) => "hello",
            EventData::RequestAdmitted(_) => "request.admitted",
            EventData::RequestStarted(_) => "request.started",
            EventData::RequestFirstToken(_) => "request.first_token",
            EventData::RequestPreempted(_) => "request.preempted",
            EventData::RequestFinished(_) => "request.finished",
            EventData::StepPrompt(_) => "step.prompt",
            EventData::StepDecode(_) => "step.decode",
            EventData::DraftProposed(_) => "draft.proposed",
            EventData::DraftVerified(_) => "draft.verified",
            EventData::KvBlocks(_) => "kv.blocks",
            EventData::StreamGap(_) => "stream.gap",
        }
    }

    /// The event's sequence number (`data.seq`).
    pub fn seq(&self) -> u64 {
        match self {
            EventData::Hello(e) => e.seq,
            EventData::RequestAdmitted(e) => e.seq,
            EventData::RequestStarted(e) => e.seq,
            EventData::RequestFirstToken(e) => e.seq,
            EventData::RequestPreempted(e) => e.seq,
            EventData::RequestFinished(e) => e.seq,
            EventData::StepPrompt(e) => e.seq,
            EventData::StepDecode(e) => e.seq,
            EventData::DraftProposed(e) => e.seq,
            EventData::DraftVerified(e) => e.seq,
            EventData::KvBlocks(e) => e.seq,
            EventData::StreamGap(e) => e.seq,
        }
    }
}

/// `hello`'s data: what the connection was granted and the engine's state as of `seq`.
#[derive(Debug, Clone, PartialEq, Serialize)]
pub struct Hello {
    /// The last engine event the snapshot includes (0: none yet); live events follow from
    /// `seq + 1`.
    pub seq: u64,
    /// The spec version this connection speaks (`MAJOR.MINOR`).
    pub spec_version: String,
    /// The producer.
    pub server: Server,
    /// What the connection was granted.
    pub granted: Granted,
    /// The `ETag` of the producer's engine description (`GET /v1/engine/describe`), when it
    /// serves one.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub describe_etag: Option<String>,
    /// The engine's state as of `seq`.
    pub snapshot: Snapshot,
    /// On a resume (`Last-Event-ID` of this instance): the engine events sent between the
    /// reader's last id and `seq`, which the snapshot stands for.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub resumed: Option<Resumed>,
}

/// The events a resuming reader did not receive, before its `hello`.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize)]
pub struct Resumed {
    /// Events sent meanwhile.
    pub missed: u64,
    /// The first of them.
    pub from_seq: u64,
    /// The last: `hello.seq`.
    pub to_seq: u64,
}

/// The producer.
#[derive(Debug, Clone, PartialEq, Serialize)]
pub struct Server {
    /// The engine's name.
    pub name: String,
    /// Its release.
    pub version: String,
    /// The commit it was built from, when known.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub commit: Option<String>,
    /// The spec majors it serves.
    pub spec_majors: Vec<u32>,
}

/// What the connection was granted.
#[derive(Debug, Clone, PartialEq, Serialize)]
pub struct Granted {
    /// The event types this reader receives (`hello` and `stream.gap` always).
    pub types: Vec<String>,
    /// Events a second this reader receives at most.
    pub max_rate: u32,
    /// The families thinned above `max_rate` (the per-step ones); the others are never thinned.
    pub thinned: Vec<String>,
}

/// The engine's state in `hello`.
#[derive(Debug, Clone, PartialEq, Serialize)]
pub struct Snapshot {
    /// Requests waiting or running, in queue order: running first.
    pub requests: Vec<SnapshotRequest>,
    /// The KV pool.
    pub kv: KvSummary,
    /// Counts since the engine started.
    pub counters: Counters,
}

/// A request in the snapshot.
#[derive(Debug, Clone, PartialEq, Serialize)]
pub struct SnapshotRequest {
    /// The request's public id.
    pub req: String,
    /// `waiting`, `prefill` or `decode`.
    pub phase: &'static str,
    /// `gen_ai.usage.input_tokens`: tokens of its prompt.
    #[serde(rename = "gen_ai.usage.input_tokens")]
    pub input_tokens: u64,
    /// `gen_ai.usage.output_tokens`: tokens generated so far.
    #[serde(rename = "gen_ai.usage.output_tokens")]
    pub output_tokens: u64,
    /// Its speculative decoding, when it speculates.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub spec: Option<SpecSetting>,
}

/// The KV pool's blocks.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize)]
pub struct KvSummary {
    /// Blocks of the pool.
    pub total: u64,
    /// Blocks held by at least one request.
    pub used: u64,
    /// Blocks held by more than one request (a shared prefix).
    pub shared: u64,
    /// Blocks neither held nor cached.
    pub free: u64,
    /// Blocks held by no request but kept for the prefix cache (reusable, evictable).
    pub cached: u64,
    /// Tokens a block holds.
    pub block_tokens: u32,
}

/// Counts since the engine started.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Default)]
pub struct Counters {
    /// Requests admitted.
    pub requests_admitted: u64,
    /// Requests finished (any reason).
    pub requests_finished: u64,
    /// Steps run.
    pub steps: u64,
    /// Preemptions.
    pub preemptions: u64,
    /// Tokens generated.
    pub output_tokens: u64,
}

/// A request's speculative decoding setting.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize)]
pub struct SpecSetting {
    /// The drafter (`ngram`, `eagle3`; open: `mtp`, `draft-model`, …).
    pub kind: &'static str,
    /// Tokens drafted a step at most.
    pub k: u32,
}

/// `request.admitted`.
#[derive(Debug, Clone, PartialEq, Serialize)]
pub struct RequestAdmitted {
    /// Sequence number.
    pub seq: u64,
    /// The request's public id.
    pub req: String,
    /// The model the request names.
    #[serde(rename = "gen_ai.request.model")]
    pub model: String,
    /// Tokens of its prompt.
    #[serde(rename = "gen_ai.usage.input_tokens")]
    pub input_tokens: u64,
    /// Its speculative decoding, when it speculates.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub spec: Option<SpecSetting>,
}

/// `request.started`.
#[derive(Debug, Clone, PartialEq, Serialize)]
pub struct RequestStarted {
    /// Sequence number.
    pub seq: u64,
    /// The request's public id.
    pub req: String,
    /// Time from admission to its first scheduled step.
    pub queue_ms: f64,
    /// Prompt tokens the prefix cache held, not computed again.
    pub cached_tokens: u64,
}

/// `request.first_token`.
#[derive(Debug, Clone, PartialEq, Serialize)]
pub struct RequestFirstToken {
    /// Sequence number.
    pub seq: u64,
    /// The request's public id.
    pub req: String,
    /// Time from admission to its first output token.
    pub ttft_ms: f64,
}

/// `request.preempted`.
#[derive(Debug, Clone, PartialEq, Serialize)]
pub struct RequestPreempted {
    /// Sequence number.
    pub seq: u64,
    /// The request's public id.
    pub req: String,
    /// Why (`kv_blocks`: its blocks were taken back for others; open).
    pub reason: &'static str,
}

/// `request.finished`.
#[derive(Debug, Clone, PartialEq, Serialize)]
pub struct RequestFinished {
    /// Sequence number.
    pub seq: u64,
    /// The request's public id.
    pub req: String,
    /// Why it ended, one value: `stop`, `length`, `cancelled` or `error`.
    #[serde(rename = "gen_ai.response.finish_reasons")]
    pub finish_reasons: Vec<&'static str>,
    /// Tokens generated.
    #[serde(rename = "gen_ai.usage.output_tokens")]
    pub output_tokens: u64,
    /// Time from admission to the end.
    pub duration_ms: f64,
    /// Output tokens after the first over the time after the first (absent below two tokens).
    #[serde(skip_serializing_if = "Option::is_none")]
    pub decode_tok_s: Option<f64>,
    /// Its speculative decoding counts, when it speculated.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub spec: Option<SpecCounts>,
}

/// A request's speculative decoding counts.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize)]
pub struct SpecCounts {
    /// Draft tokens proposed.
    pub proposed: u64,
    /// Draft tokens accepted.
    pub accepted: u64,
    /// Decode steps it ran.
    pub steps: u64,
}

/// `step.prompt`.
#[derive(Debug, Clone, PartialEq, Serialize)]
pub struct StepPrompt {
    /// Sequence number.
    pub seq: u64,
    /// The step's number (a step with prompt and decode rows has both events, same number).
    pub step: u64,
    /// The step's wall time, prompt and decode rows together.
    pub dur_us: u64,
    /// Prompt rows of the step.
    pub rows: u32,
    /// All rows of the step.
    pub step_rows: u32,
    /// Each request's chunk.
    pub reqs: Vec<PromptChunk>,
}

/// One request's prompt chunk in a step.
#[derive(Debug, Clone, PartialEq, Serialize)]
pub struct PromptChunk {
    /// The request's public id.
    pub req: String,
    /// The chunk's first prompt position.
    pub start: u64,
    /// Its rows.
    pub rows: u32,
    /// The tokens its prefill covers: its prompt, or after a preemption its prompt and its output
    /// so far, computed again (the chunk is the last when `start + rows` reaches it).
    pub context_tokens: u64,
}

/// `step.decode`.
#[derive(Debug, Clone, PartialEq, Serialize)]
pub struct StepDecode {
    /// Sequence number.
    pub seq: u64,
    /// The step's number.
    pub step: u64,
    /// The step's wall time, prompt and decode rows together.
    pub dur_us: u64,
    /// Decode and verify rows of the step.
    pub rows: u32,
    /// All rows of the step.
    pub step_rows: u32,
    /// `replayed` (a captured graph) or `eager`, when the producer knows.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub graph: Option<&'static str>,
    /// Each request's tokens out of the step.
    pub reqs: Vec<DecodeTokens>,
    /// Weight bytes one decode step reads, when the producer knows.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub weight_bytes_read: Option<u64>,
}

/// One request's output in a decode step.
#[derive(Debug, Clone, PartialEq, Serialize)]
pub struct DecodeTokens {
    /// The request's public id.
    pub req: String,
    /// Tokens it emitted this step (more than one when drafts were accepted).
    pub tokens: u32,
}

/// `draft.proposed`.
#[derive(Debug, Clone, PartialEq, Serialize)]
pub struct DraftProposed {
    /// Sequence number.
    pub seq: u64,
    /// The request's public id.
    pub req: String,
    /// The step that verifies them.
    pub step: u64,
    /// The drafter (`ngram`, `eagle3`; open).
    pub source: &'static str,
    /// Tokens proposed.
    pub tokens: u32,
}

/// `draft.verified`.
#[derive(Debug, Clone, PartialEq, Serialize)]
pub struct DraftVerified {
    /// Sequence number.
    pub seq: u64,
    /// The request's public id.
    pub req: String,
    /// The step that verified them.
    pub step: u64,
    /// Tokens proposed.
    pub proposed: u32,
    /// Tokens accepted (the step emits them and one more of the target's own).
    pub accepted: u32,
    /// Index in the reply of the first token this step emitted.
    pub out_pos: u64,
}

/// `kv.blocks`.
#[derive(Debug, Clone, PartialEq, Serialize)]
pub struct KvBlocks {
    /// Sequence number.
    pub seq: u64,
    /// The pool.
    #[serde(flatten)]
    pub pool: KvSummary,
    /// Each running request's blocks.
    pub reqs: Vec<KvRequest>,
}

/// One request's blocks.
#[derive(Debug, Clone, PartialEq, Serialize)]
pub struct KvRequest {
    /// The request's public id.
    pub req: String,
    /// Blocks it holds.
    pub blocks: u32,
    /// Of them, blocks another request holds too.
    pub shared: u32,
}

/// `stream.gap`.
#[derive(Debug, Clone, PartialEq, Serialize)]
pub struct StreamGap {
    /// The last missed sequence number (`to_seq`).
    pub seq: u64,
    /// Events not received, of every type (the reader's filter aside).
    pub missed: u64,
    /// The first missed sequence number.
    pub from_seq: u64,
    /// The last missed sequence number.
    pub to_seq: u64,
    /// `lagged` (the reader fell behind) or `rate` (thinned above `max_rate`).
    pub reason: &'static str,
}
