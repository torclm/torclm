//! The server's telemetry: one recording point ([`Telemetry`]) that the request log feeds when a
//! request's tokens arrive and when it ends, and `GET /metrics`, which encodes it.
//!
//! Only counts and timings are recorded, never a request's text: the recording methods take
//! numbers, durations and a closed set of reasons ([`FinishedReason`]). The engine's own counts
//! (running, waiting, KV cache use, preemptions, rows a step) are read at each scrape from
//! [`torclm_engine::EngineHandle::stats`]; the engine thread records nothing for the metrics.
//!
//! With OTLP on ([`otlp`]), the same recording points also feed the OpenTelemetry instruments.

pub mod otlp;
mod prometheus;

use std::sync::{Arc, OnceLock};
use std::time::Duration;

use opentelemetry::KeyValue;

use axum::http::HeaderMap;
use axum::http::header::ACCEPT;
use prometheus_client::metrics::counter::Counter;
use prometheus_client::metrics::gauge::Gauge;
use prometheus_client::registry::Registry;
use torclm_engine::{EngineHandle, SpecStats};

pub use prometheus::{BuildInfo, FinishedReason, OPENMETRICS_TEXT, PROMETHEUS_TEXT};
use prometheus::{Families, FinishLabel};

/// The server's metrics: the registry `/metrics` encodes and the families the server records
/// into. Shared by every request ([`crate::AppState`] holds it in an `Arc`).
#[derive(Debug)]
pub struct Telemetry {
    registry: Registry,
    families: Families,
    /// The OTLP exporter, once started ([`Telemetry::set_otlp`]).
    otlp: OnceLock<Arc<otlp::Otlp>>,
}

/// What a request's end records: its counts, why it ended, and its phases' times.
#[derive(Debug, Clone, Default, PartialEq)]
pub(crate) struct RequestEnd {
    /// Why it ended (`None`: the server never answered it, not counted as a success).
    pub reason: Option<FinishedReason>,
    /// Tokens of its prompt.
    pub prompt_tokens: usize,
    /// Tokens generated.
    pub completion_tokens: usize,
    /// Prompt tokens the prefix cache held, once the engine said.
    pub cached_tokens: Option<usize>,
    /// From its arrival to its end.
    pub e2e: Duration,
    /// From its arrival to its first token, when one came.
    pub ttft: Option<Duration>,
    /// Its wait in the engine's queue (submission to first step), once the engine said.
    pub queued: Option<Duration>,
    /// From its first step to its first token, when one came.
    pub prefill: Option<Duration>,
    /// From its first token to its last, when one came.
    pub decode: Option<Duration>,
    /// Speculative decoding's counts, for a request that speculated.
    pub spec: Option<SpecStats>,
}

impl Telemetry {
    /// The metrics of a server over `engine`; `build` is stated by `torclm_build_info`, and
    /// `max_model_len` bounds the token-count histograms (as vLLM's).
    pub fn new(engine: EngineHandle, build: BuildInfo, max_model_len: usize) -> Telemetry {
        let (registry, families) = prometheus::registry(engine, build, max_model_len);
        Telemetry {
            registry,
            families,
            otlp: OnceLock::new(),
        }
    }

    /// Records into `otlp`'s instruments too, from now on (once; a second call is ignored).
    pub fn set_otlp(&self, otlp: Arc<otlp::Otlp>) {
        let _ = self.otlp.set(otlp);
    }

    /// The OTLP exporter, when on.
    pub fn otlp(&self) -> Option<&Arc<otlp::Otlp>> {
        self.otlp.get()
    }

    fn instruments(&self) -> Option<&otlp::Instruments> {
        self.otlp.get().and_then(|o| o.instruments.as_ref())
    }

    /// The exposition, and its `Content-Type`: OpenMetrics text when the request's `Accept`
    /// prefers it, else the Prometheus text format (0.0.4).
    pub fn encode(&self, headers: &HeaderMap) -> (String, &'static str) {
        let mut out = String::new();
        if prefers_openmetrics(headers) {
            // Writing to a `String` cannot fail; our collector returns only the writer's errors.
            let _ = prometheus_client::encoding::text::encode(&mut out, &self.registry);
            (out, OPENMETRICS_TEXT)
        } else {
            let _ = prometheus_client::encoding::prometheus_text::encode(&mut out, &self.registry);
            (out, PROMETHEUS_TEXT)
        }
    }

    /// `n` new tokens of a reply arrived, `gap` after the reply's previous ones (`None` for the
    /// first).
    pub(crate) fn tokens(&self, n: usize, gap: Option<Duration>) {
        self.families.generation_tokens.inc_by(n as u64);
        if let Some(gap) = gap {
            self.families.inter_token_latency.observe(gap.as_secs_f64());
        }
        if let Some(i) = self.instruments() {
            i.tokens.add(n as u64, &i.output);
        }
    }

    /// A request the engine accepted ended.
    pub(crate) fn request_ended(&self, end: &RequestEnd) {
        let f = &self.families;
        // The engine says what the cache held once it admitted the request: before that, its
        // prompt was neither looked up nor processed (a request aborted while it waited).
        if let Some(cached) = end.cached_tokens {
            f.prompt_tokens.inc_by(end.prompt_tokens as u64);
            f.prefix_cache_queries.inc_by(end.prompt_tokens as u64);
            f.prefix_cache_hits.inc_by(cached as u64);
        }
        if let Some(reason) = end.reason {
            f.request_success
                .get_or_create(&FinishLabel {
                    finished_reason: reason,
                })
                .inc();
        }
        if let Some(spec) = &end.spec {
            f.spec_draft_tokens.inc_by(spec.drafted as u64);
            f.spec_accepted_tokens.inc_by(spec.accepted as u64);
        }
        f.request_prompt_tokens.observe(end.prompt_tokens as f64);
        f.request_generation_tokens
            .observe(end.completion_tokens as f64);
        f.e2e_request_latency.observe(end.e2e.as_secs_f64());
        if let Some(ttft) = end.ttft {
            f.time_to_first_token.observe(ttft.as_secs_f64());
        }
        if let Some(queued) = end.queued {
            f.request_queue_time.observe(queued.as_secs_f64());
        }
        if let Some(prefill) = end.prefill {
            f.request_prefill_time.observe(prefill.as_secs_f64());
        }
        if let Some(decode) = end.decode {
            f.request_decode_time.observe(decode.as_secs_f64());
        }
        if let (Some(prefill), Some(decode)) = (end.prefill, end.decode) {
            f.request_inference_time
                .observe((prefill + decode).as_secs_f64());
        }
        if let Some(i) = self.instruments() {
            record_otel(i, end);
        }
    }

    /// Readers of the engine event stream (set by the event stream, 0 until it exists).
    pub fn events_readers(&self) -> &Gauge {
        &self.families.events_readers
    }

    /// Engine events lagging readers missed.
    pub fn events_dropped(&self) -> &Counter {
        &self.families.events_dropped
    }

    /// OpenTelemetry spans dropped for a full export queue.
    pub fn otlp_dropped(&self) -> &Counter {
        &self.families.otlp_dropped
    }
}

/// A request's end in the OpenTelemetry GenAI server metrics: the duration of every request
/// (`error.type` when it did not succeed), the time to first token and per output token of the
/// successful ones, and the prompt tokens of a request the engine admitted (as the Prometheus
/// counter).
fn record_otel(i: &otlp::Instruments, end: &RequestEnd) {
    if end.cached_tokens.is_some() {
        i.tokens.add(end.prompt_tokens as u64, &i.input);
    }
    let success = matches!(
        end.reason,
        Some(FinishedReason::Stop | FinishedReason::Length | FinishedReason::ToolCalls)
    );
    if success {
        i.request_duration.record(end.e2e.as_secs_f64(), &i.base);
        if let Some(ttft) = end.ttft {
            i.ttft.record(ttft.as_secs_f64(), &i.base);
        }
        if let Some(decode) = end.decode.filter(|_| end.completion_tokens > 1) {
            let per = decode.as_secs_f64() / (end.completion_tokens - 1) as f64;
            i.tpot.record(per, &i.base);
        }
    } else {
        let word = end.reason.map_or("_OTHER", FinishedReason::word);
        let mut attributes = i.base.clone();
        attributes.push(KeyValue::new(
            opentelemetry_semantic_conventions::attribute::ERROR_TYPE,
            word,
        ));
        i.request_duration
            .record(end.e2e.as_secs_f64(), &attributes);
    }
}

/// Whether `Accept` prefers OpenMetrics text to the Prometheus text format: its `q` is above 0
/// and at least that of `text/plain` (or of `*/*` when `text/plain` is not named). Prometheus
/// sends both with weights; a client that names neither gets the Prometheus text format.
///
/// Written here (a few lines) rather than taken from a crate: the server's dependencies have no
/// content negotiation, and only these two media types are chosen between.
fn prefers_openmetrics(headers: &HeaderMap) -> bool {
    let (mut openmetrics, mut text, mut any) = (0.0f32, None, 0.0f32);
    for value in headers.get_all(ACCEPT) {
        let Ok(value) = value.to_str() else { continue };
        for range in value.split(',') {
            let mut parts = range.split(';');
            let media = parts.next().unwrap_or("").trim().to_ascii_lowercase();
            let q = parts
                .filter_map(|p| p.trim().strip_prefix("q="))
                .find_map(|q| q.trim().parse::<f32>().ok())
                .unwrap_or(1.0);
            match media.as_str() {
                "application/openmetrics-text" => openmetrics = openmetrics.max(q),
                "text/plain" => text = Some(text.unwrap_or(0.0f32).max(q)),
                "*/*" => any = any.max(q),
                _ => {}
            }
        }
    }
    openmetrics > 0.0 && openmetrics >= text.unwrap_or(any)
}

#[cfg(test)]
mod tests {
    use axum::http::HeaderValue;

    use super::*;

    fn accept(value: &str) -> HeaderMap {
        let mut headers = HeaderMap::new();
        headers.insert(ACCEPT, HeaderValue::from_str(value).unwrap());
        headers
    }

    #[test]
    fn accept_picks_openmetrics_only_when_preferred() {
        assert!(!prefers_openmetrics(&HeaderMap::new()));
        assert!(!prefers_openmetrics(&accept("text/plain")));
        assert!(!prefers_openmetrics(&accept("*/*")));
        assert!(prefers_openmetrics(&accept("application/openmetrics-text")));
        // Prometheus 3's scrape header.
        assert!(prefers_openmetrics(&accept(
            "application/openmetrics-text;version=1.0.0;escaping=allow-utf-8;q=0.5,\
             application/openmetrics-text;version=0.0.1;q=0.4,\
             text/plain;version=1.0.0;escaping=allow-utf-8;q=0.3,\
             text/plain;version=0.0.4;q=0.2,*/*;q=0.1"
        )));
        assert!(!prefers_openmetrics(&accept(
            "application/openmetrics-text;q=0.2,text/plain;q=0.9"
        )));
        assert!(!prefers_openmetrics(&accept(
            "application/openmetrics-text;q=0"
        )));
    }
}
