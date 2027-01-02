//! The Prometheus families behind `GET /metrics`, with `prometheus-client` (the Prometheus
//! project's Rust client): the registry, the names, the bucket bounds, and the collector that
//! reads the engine's counts at each scrape.
//!
//! Names are vLLM's (`vllm/v1/metrics/loggers.py`) with `torclm_` in place of `vllm:` where the
//! meaning is shared, so a dashboard made for vLLM ports by a rename; the bucket bounds are vLLM's for
//! those names. Our own names (`spec_*`, `events_*`, `otlp_*`, `build_info`) keep the prefix.
//!
//! Every label is a Rust type with a closed set of values ([`FinishedReason`]), except the one
//! `build_info` series, whose values are the operator's (the version, the commit, the served
//! name, the precision): no label can carry a request's text.

use std::fmt::Write as _;

use prometheus_client::collector::Collector;
use prometheus_client::encoding::{
    DescriptorEncoder, EncodeLabelSet, EncodeLabelValue, LabelValueEncoder, NoLabelSet,
};
use prometheus_client::metrics::MetricType;
use prometheus_client::metrics::counter::Counter;
use prometheus_client::metrics::family::Family;
use prometheus_client::metrics::gauge::Gauge;
use prometheus_client::metrics::histogram::Histogram;
use prometheus_client::registry::Registry;
use torclm_engine::{EngineHandle, STEP_ROW_BOUNDS};

/// `Content-Type` of the Prometheus text format, version 0.0.4 (the default answer).
pub const PROMETHEUS_TEXT: &str = prometheus_client::encoding::prometheus_text::CONTENT_TYPE;

/// `Content-Type` of the OpenMetrics 1.0 text format (when the scraper asks for it).
pub const OPENMETRICS_TEXT: &str = "application/openmetrics-text; version=1.0.0; charset=utf-8";

/// vLLM's bounds for `time_to_first_token_seconds`.
const TTFT_BOUNDS: [f64; 22] = [
    0.001, 0.005, 0.01, 0.02, 0.04, 0.06, 0.08, 0.1, 0.25, 0.5, 0.75, 1.0, 2.5, 5.0, 7.5, 10.0,
    20.0, 40.0, 80.0, 160.0, 640.0, 2560.0,
];

/// vLLM's bounds for `inter_token_latency_seconds`.
const ITL_BOUNDS: [f64; 19] = [
    0.01, 0.025, 0.05, 0.075, 0.1, 0.15, 0.2, 0.3, 0.4, 0.5, 0.75, 1.0, 2.5, 5.0, 7.5, 10.0, 20.0,
    40.0, 80.0,
];

/// vLLM's bounds for the request latencies (`e2e_request_latency_seconds`, queue, prefill,
/// decode, inference).
const LATENCY_BOUNDS: [f64; 21] = [
    0.3, 0.5, 0.8, 1.0, 1.5, 2.0, 2.5, 5.0, 10.0, 15.0, 20.0, 30.0, 40.0, 50.0, 60.0, 120.0, 240.0,
    480.0, 960.0, 1920.0, 7680.0,
];

/// vLLM's 1-2-5 bounds up to `max` (`build_1_2_5_buckets`), for the token-count histograms.
fn bounds_1_2_5(max: usize) -> Vec<f64> {
    let mut bounds = Vec::new();
    let mut power = 1usize;
    loop {
        for m in [1, 2, 5] {
            let Some(value) = power.checked_mul(m).filter(|&v| v <= max) else {
                return bounds;
            };
            bounds.push(value as f64);
        }
        power = match power.checked_mul(10) {
            Some(p) => p,
            None => return bounds,
        };
    }
}

/// Why a request ended, as the `finished_reason` label says it (vLLM's words, and
/// `tool_calls` as OpenAI's `finish_reason`).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum FinishedReason {
    /// A stop id or a stop string.
    Stop,
    /// `max_tokens`, or the context.
    Length,
    /// The reply holds function calls.
    ToolCalls,
    /// The engine or the text side failed.
    Error,
    /// The client went away, or the request was cancelled.
    Abort,
}

impl FinishedReason {
    /// Every value, in the order the exposition lists them.
    pub const ALL: [FinishedReason; 5] = [
        FinishedReason::Stop,
        FinishedReason::Length,
        FinishedReason::ToolCalls,
        FinishedReason::Error,
        FinishedReason::Abort,
    ];

    /// The label's value.
    pub fn word(self) -> &'static str {
        match self {
            FinishedReason::Stop => "stop",
            FinishedReason::Length => "length",
            FinishedReason::ToolCalls => "tool_calls",
            FinishedReason::Error => "error",
            FinishedReason::Abort => "abort",
        }
    }

    /// The reason of a request log line's `finish` word (`stop`, `length`, `tool_calls`,
    /// `cancelled`, `error`).
    pub fn of_log_word(word: &str) -> FinishedReason {
        match word {
            "stop" => FinishedReason::Stop,
            "length" => FinishedReason::Length,
            "tool_calls" => FinishedReason::ToolCalls,
            "cancelled" => FinishedReason::Abort,
            _ => FinishedReason::Error,
        }
    }
}

impl EncodeLabelValue for FinishedReason {
    fn encode(&self, encoder: &mut LabelValueEncoder) -> Result<(), std::fmt::Error> {
        encoder.write_str(self.word())
    }
}

/// The `request_success` label set.
#[derive(Debug, Clone, PartialEq, Eq, Hash, EncodeLabelSet)]
pub struct FinishLabel {
    /// Why the request ended.
    pub finished_reason: FinishedReason,
}

/// What `torclm_build_info` says: the operator's values, fixed at start-up.
#[derive(Debug, Clone, PartialEq, Eq, Hash, EncodeLabelSet)]
pub struct BuildInfo {
    /// The release (`0.9.0`).
    pub version: String,
    /// The commit built from, or `unknown`.
    pub commit: String,
    /// The served model name.
    pub model: String,
    /// The precision served (`attention_p=bf16 kv=fp8 gemm_a=fp8`), or `unknown`.
    pub precision: String,
}

/// The families the server records into (the engine's are read by [`EngineCollector`]).
#[derive(Debug, Clone)]
pub(crate) struct Families {
    pub prompt_tokens: Counter,
    pub generation_tokens: Counter,
    pub prefix_cache_queries: Counter,
    pub prefix_cache_hits: Counter,
    pub request_success: Family<FinishLabel, Counter>,
    pub spec_draft_tokens: Counter,
    pub spec_accepted_tokens: Counter,
    pub time_to_first_token: Histogram,
    pub inter_token_latency: Histogram,
    pub e2e_request_latency: Histogram,
    pub request_queue_time: Histogram,
    pub request_prefill_time: Histogram,
    pub request_decode_time: Histogram,
    pub request_inference_time: Histogram,
    pub request_prompt_tokens: Histogram,
    pub request_generation_tokens: Histogram,
    pub events_readers: Gauge,
    pub events_dropped: Counter,
    pub otlp_dropped: Counter,
}

/// A registry with every family, and the families' handles. `max_model_len` bounds the
/// token-count histograms, as vLLM's.
pub(crate) fn registry(
    engine: EngineHandle,
    build: BuildInfo,
    max_model_len: usize,
) -> (Registry, Families) {
    let token_bounds = bounds_1_2_5(max_model_len);
    let f = Families {
        prompt_tokens: Counter::default(),
        generation_tokens: Counter::default(),
        prefix_cache_queries: Counter::default(),
        prefix_cache_hits: Counter::default(),
        request_success: Family::default(),
        spec_draft_tokens: Counter::default(),
        spec_accepted_tokens: Counter::default(),
        time_to_first_token: Histogram::new(TTFT_BOUNDS),
        inter_token_latency: Histogram::new(ITL_BOUNDS),
        e2e_request_latency: Histogram::new(LATENCY_BOUNDS),
        request_queue_time: Histogram::new(LATENCY_BOUNDS),
        request_prefill_time: Histogram::new(LATENCY_BOUNDS),
        request_decode_time: Histogram::new(LATENCY_BOUNDS),
        request_inference_time: Histogram::new(LATENCY_BOUNDS),
        request_prompt_tokens: Histogram::new(token_bounds.clone()),
        request_generation_tokens: Histogram::new(token_bounds),
        events_readers: Gauge::default(),
        events_dropped: Counter::default(),
        otlp_dropped: Counter::default(),
    };
    // Every reason at 0 from the start, so a rate over a reason that never happened is 0, not
    // absent (vLLM does the same).
    for reason in FinishedReason::ALL {
        let _ = f.request_success.get_or_create(&FinishLabel {
            finished_reason: reason,
        });
    }
    let mut r = Registry::default();
    r.register_collector(Box::new(EngineCollector { engine, build }));
    let counters: [(&str, &str, &Counter); 8] = [
        (
            "torclm_prompt_tokens",
            "Prefill tokens processed",
            &f.prompt_tokens,
        ),
        (
            "torclm_generation_tokens",
            "Generation tokens processed",
            &f.generation_tokens,
        ),
        (
            "torclm_prefix_cache_queries",
            "Prefix cache queries, in terms of number of queried tokens",
            &f.prefix_cache_queries,
        ),
        (
            "torclm_prefix_cache_hits",
            "Prefix cache hits, in terms of number of cached tokens",
            &f.prefix_cache_hits,
        ),
        (
            "torclm_spec_draft_tokens",
            "Draft tokens proposed by speculative decoding",
            &f.spec_draft_tokens,
        ),
        (
            "torclm_spec_accepted_tokens",
            "Draft tokens accepted by speculative decoding",
            &f.spec_accepted_tokens,
        ),
        (
            "torclm_events_dropped",
            "Engine events a lagging reader missed",
            &f.events_dropped,
        ),
        (
            "torclm_otlp_dropped",
            "OpenTelemetry spans dropped: export queue full, or not taken by the collector",
            &f.otlp_dropped,
        ),
    ];
    for (name, help, counter) in counters {
        r.register(name, help, counter.clone());
    }
    r.register(
        "torclm_request_success",
        "Count of successfully processed requests",
        f.request_success.clone(),
    );
    let histograms: [(&str, &str, &Histogram); 9] = [
        (
            "torclm_time_to_first_token_seconds",
            "Histogram of time to first token in seconds",
            &f.time_to_first_token,
        ),
        (
            "torclm_inter_token_latency_seconds",
            "Histogram of inter-token latency in seconds",
            &f.inter_token_latency,
        ),
        (
            "torclm_e2e_request_latency_seconds",
            "Histogram of e2e request latency in seconds",
            &f.e2e_request_latency,
        ),
        (
            "torclm_request_queue_time_seconds",
            "Histogram of time spent in WAITING phase for request",
            &f.request_queue_time,
        ),
        (
            "torclm_request_prefill_time_seconds",
            "Histogram of time spent in PREFILL phase for request",
            &f.request_prefill_time,
        ),
        (
            "torclm_request_decode_time_seconds",
            "Histogram of time spent in DECODE phase for request",
            &f.request_decode_time,
        ),
        (
            "torclm_request_inference_time_seconds",
            "Histogram of time spent in RUNNING phase for request",
            &f.request_inference_time,
        ),
        (
            "torclm_request_prompt_tokens",
            "Number of prefill tokens processed",
            &f.request_prompt_tokens,
        ),
        (
            "torclm_request_generation_tokens",
            "Number of generation tokens processed",
            &f.request_generation_tokens,
        ),
    ];
    for (name, help, histogram) in histograms {
        r.register(name, help, histogram.clone());
    }
    r.register(
        "torclm_events_readers",
        "Readers of the engine event stream",
        f.events_readers.clone(),
    );
    (r, f)
}

/// Reads the engine's counts at each scrape ([`EngineHandle::stats`], a copy under a lock the
/// engine thread holds for a few stores a step), and states the build. Nothing runs on the
/// engine thread for it.
struct EngineCollector {
    engine: EngineHandle,
    build: BuildInfo,
}

impl std::fmt::Debug for EngineCollector {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("EngineCollector").finish_non_exhaustive()
    }
}

impl Collector for EngineCollector {
    fn encode(&self, mut encoder: DescriptorEncoder) -> Result<(), std::fmt::Error> {
        let stats = self.engine.stats();
        let gauge = |encoder: &mut DescriptorEncoder, name: &str, help: &str, value: f64| {
            encoder
                .encode_descriptor(name, help, None, MetricType::Gauge)?
                .encode_gauge(&value)
        };
        gauge(
            &mut encoder,
            "torclm_num_requests_running",
            "Number of requests in model execution batches",
            stats.running as f64,
        )?;
        gauge(
            &mut encoder,
            "torclm_num_requests_waiting",
            "Number of requests waiting to be processed",
            stats.waiting as f64,
        )?;
        let usage = if stats.total_blocks == 0 {
            0.0
        } else {
            stats.referenced_blocks as f64 / stats.total_blocks as f64
        };
        gauge(
            &mut encoder,
            "torclm_kv_cache_usage_perc",
            "KV-cache usage. 1 means 100 percent usage",
            usage,
        )?;
        encoder
            .encode_descriptor(
                "torclm_num_preemptions",
                "Cumulative number of preemption from the engine",
                None,
                MetricType::Counter,
            )?
            .encode_counter::<NoLabelSet, _, u64>(&stats.preemptions, None)?;
        let buckets: Vec<(f64, u64)> = STEP_ROW_BOUNDS
            .iter()
            .map(|&b| b as f64)
            .chain(std::iter::once(f64::INFINITY))
            .zip(stats.step_row_counts)
            .collect();
        encoder
            .encode_descriptor(
                "torclm_iteration_tokens",
                "Histogram of number of tokens per engine_step",
                None,
                MetricType::Histogram,
            )?
            .encode_histogram::<NoLabelSet>(stats.rows as f64, stats.steps, &buckets, None)?;
        let mut info = encoder.encode_descriptor(
            "torclm_build_info",
            "The engine's release, commit, served model and precision (value 1)",
            None,
            MetricType::Gauge,
        )?;
        info.encode_family(&self.build)?.encode_gauge(&1i64)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn the_1_2_5_bounds_are_vllms() {
        assert_eq!(
            bounds_1_2_5(100),
            vec![1.0, 2.0, 5.0, 10.0, 20.0, 50.0, 100.0]
        );
        assert_eq!(bounds_1_2_5(0), Vec::<f64>::new());
        assert_eq!(bounds_1_2_5(40_960).last(), Some(&20_000.0));
    }

    #[test]
    fn log_words_map_to_vllms_reasons() {
        assert_eq!(
            FinishedReason::of_log_word("cancelled"),
            FinishedReason::Abort
        );
        assert_eq!(
            FinishedReason::of_log_word("tool_calls"),
            FinishedReason::ToolCalls
        );
        assert_eq!(
            FinishedReason::of_log_word("length"),
            FinishedReason::Length
        );
        assert_eq!(
            FinishedReason::of_log_word("anything"),
            FinishedReason::Error
        );
    }
}
