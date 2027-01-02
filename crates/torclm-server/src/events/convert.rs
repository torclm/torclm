//! The engine's events ([`torclm_engine::tap`]) in the spec's words ([`torclm_events::data`]):
//! public ids for engine numbers, milliseconds for microseconds, the served model's name, and
//! what the description knows (the weight bytes a decode step reads).

use std::sync::Arc;

use torclm_engine::tap::{EngineEvent, EngineSnapshot, KvCounts, Phase, SpecSetting, Stamped};
use torclm_events::data::{
    Counters, DecodeTokens, DraftProposed, DraftVerified, EventData, KvBlocks, KvRequest,
    KvSummary, PromptChunk, RequestAdmitted, RequestFinished, RequestFirstToken, RequestPreempted,
    RequestStarted, Snapshot, SnapshotRequest, SpecCounts, StepDecode, StepPrompt,
};
use torclm_model::RequestId;

use super::Names;

/// What a reader's conversion needs besides the event.
pub(crate) struct Context {
    pub(crate) names: Arc<Names>,
    pub(crate) model: String,
    pub(crate) weight_bytes_read: Option<u64>,
}

fn ms(us: u64) -> f64 {
    us as f64 / 1000.0
}

fn spec(s: SpecSetting) -> torclm_events::data::SpecSetting {
    torclm_events::data::SpecSetting {
        kind: s.kind.name(),
        k: u32::from(s.k),
    }
}

fn kv(k: KvCounts) -> KvSummary {
    KvSummary {
        total: u64::from(k.total),
        used: u64::from(k.used),
        shared: u64::from(k.shared),
        free: u64::from(k.free),
        cached: u64::from(k.cached),
        block_tokens: k.block_tokens,
    }
}

impl Context {
    fn req(&self, id: RequestId) -> String {
        self.names.get(id).to_string()
    }

    /// The spec's data of one engine event.
    pub(crate) fn data(&self, s: &Stamped) -> EventData {
        let seq = s.seq;
        match s.event {
            EngineEvent::Admitted {
                req,
                input_tokens,
                spec: setting,
            } => EventData::RequestAdmitted(RequestAdmitted {
                seq,
                req: self.req(req),
                model: self.model.clone(),
                input_tokens: u64::from(input_tokens),
                spec: setting.map(spec),
            }),
            EngineEvent::Started {
                req,
                queue_us,
                cached_tokens,
            } => EventData::RequestStarted(RequestStarted {
                seq,
                req: self.req(req),
                queue_ms: ms(queue_us),
                cached_tokens: u64::from(cached_tokens),
            }),
            EngineEvent::FirstToken { req, ttft_us } => {
                EventData::RequestFirstToken(RequestFirstToken {
                    seq,
                    req: self.req(req),
                    ttft_ms: ms(ttft_us),
                })
            }
            EngineEvent::Preempted { req } => EventData::RequestPreempted(RequestPreempted {
                seq,
                req: self.req(req),
                reason: "kv_blocks",
            }),
            EngineEvent::Finished {
                req,
                reason,
                output_tokens,
                duration_us,
                ttft_us,
                spec: counts,
            } => {
                // Tokens after the first over the time after the first.
                let decode_tok_s = ttft_us
                    .filter(|&t| output_tokens >= 2 && duration_us > t)
                    .map(|t| f64::from(output_tokens - 1) / ((duration_us - t) as f64 / 1e6));
                EventData::RequestFinished(RequestFinished {
                    seq,
                    req: self.req(req),
                    finish_reasons: vec![reason.name()],
                    output_tokens: u64::from(output_tokens),
                    duration_ms: ms(duration_us),
                    decode_tok_s,
                    spec: counts.map(|(proposed, accepted, steps)| SpecCounts {
                        proposed: u64::from(proposed),
                        accepted: u64::from(accepted),
                        steps: u64::from(steps),
                    }),
                })
            }
            EngineEvent::PromptStep {
                step,
                dur_us,
                rows,
                step_rows,
                reqs,
            } => EventData::StepPrompt(StepPrompt {
                seq,
                step,
                dur_us,
                rows,
                step_rows,
                reqs: reqs
                    .as_slice()
                    .iter()
                    .map(|c| PromptChunk {
                        req: self.req(c.req),
                        start: u64::from(c.start),
                        rows: c.rows,
                        context_tokens: u64::from(c.context_tokens),
                    })
                    .collect(),
            }),
            EngineEvent::DecodeStep {
                step,
                dur_us,
                rows,
                step_rows,
                replayed,
                reqs,
            } => EventData::StepDecode(StepDecode {
                seq,
                step,
                dur_us,
                rows,
                step_rows,
                graph: replayed.map(|r| if r { "replayed" } else { "eager" }),
                reqs: reqs
                    .as_slice()
                    .iter()
                    .map(|d| DecodeTokens {
                        req: self.req(d.req),
                        tokens: d.tokens,
                    })
                    .collect(),
                weight_bytes_read: self.weight_bytes_read,
            }),
            EngineEvent::DraftProposed {
                req,
                step,
                source,
                tokens,
            } => EventData::DraftProposed(DraftProposed {
                seq,
                req: self.req(req),
                step,
                source: source.name(),
                tokens,
            }),
            EngineEvent::DraftVerified {
                req,
                step,
                proposed,
                accepted,
                out_pos,
            } => EventData::DraftVerified(DraftVerified {
                seq,
                req: self.req(req),
                step,
                proposed,
                accepted,
                out_pos: u64::from(out_pos),
            }),
            EngineEvent::KvBlocks { pool, reqs } => EventData::KvBlocks(KvBlocks {
                seq,
                pool: kv(pool),
                reqs: reqs
                    .as_slice()
                    .iter()
                    .map(|r| KvRequest {
                        req: self.req(r.req),
                        blocks: r.blocks,
                        shared: r.shared,
                    })
                    .collect(),
            }),
        }
    }
}

/// `hello`'s snapshot.
pub(crate) fn snapshot(s: &EngineSnapshot, names: &Names) -> Snapshot {
    Snapshot {
        requests: s
            .requests
            .iter()
            .map(|r| SnapshotRequest {
                req: names.get(r.req).to_string(),
                phase: match r.phase {
                    Phase::Waiting => "waiting",
                    Phase::Prefill => "prefill",
                    Phase::Decode => "decode",
                },
                input_tokens: u64::from(r.prompt_tokens),
                output_tokens: u64::from(r.output_tokens),
                spec: r.spec.map(spec),
            })
            .collect(),
        kv: kv(s.kv),
        counters: Counters {
            requests_admitted: s.counters.requests_admitted,
            requests_finished: s.counters.requests_finished,
            steps: s.counters.steps,
            preemptions: s.counters.preemptions,
            output_tokens: s.counters.output_tokens,
        },
    }
}
