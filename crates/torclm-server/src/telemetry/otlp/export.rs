//! The OTel instruments, and the bounded span queue that drops and counts.

use std::sync::Arc;
use std::sync::atomic::{AtomicUsize, Ordering};
use std::time::Duration;

use opentelemetry::metrics::{Counter as OtelCounter, Histogram, Meter};
use opentelemetry::{Context, KeyValue};
use opentelemetry_sdk::Resource;
use opentelemetry_sdk::error::OTelSdkResult;
use opentelemetry_sdk::trace::{SpanData, SpanExporter, SpanProcessor};
use prometheus_client::metrics::counter::Counter;
use torclm_engine::EngineHandle;

use super::{OPERATION, PROVIDER, genai};

/// The bucket bounds the conventions advise for `gen_ai.server.request.duration`.
const REQUEST_DURATION_BOUNDS: [f64; 14] = [
    0.01, 0.02, 0.04, 0.08, 0.16, 0.32, 0.64, 1.28, 2.56, 5.12, 10.24, 20.48, 40.96, 81.92,
];
/// ... for `gen_ai.server.time_per_output_token`.
const TPOT_BOUNDS: [f64; 13] = [
    0.01, 0.025, 0.05, 0.075, 0.1, 0.15, 0.2, 0.3, 0.4, 0.5, 0.75, 1.0, 2.5,
];
/// ... for `gen_ai.server.time_to_first_token`.
const TTFT_BOUNDS: [f64; 16] = [
    0.001, 0.005, 0.01, 0.02, 0.04, 0.06, 0.08, 0.1, 0.25, 0.5, 0.75, 1.0, 2.5, 5.0, 7.5, 10.0,
];

/// The OTel instruments `Telemetry` records into beside the Prometheus families.
pub(crate) struct Instruments {
    pub request_duration: Histogram<f64>,
    pub ttft: Histogram<f64>,
    pub tpot: Histogram<f64>,
    pub tokens: OtelCounter<u64>,
    /// `gen_ai.operation.name`, `gen_ai.provider.name`, `gen_ai.request.model`.
    pub base: Vec<KeyValue>,
    pub input: Vec<KeyValue>,
    pub output: Vec<KeyValue>,
}

impl Instruments {
    pub(super) fn new(meter: &Meter, model: &str, engine: EngineHandle) -> Instruments {
        let base = vec![
            KeyValue::new(genai::OPERATION_NAME, OPERATION),
            KeyValue::new(genai::PROVIDER_NAME, PROVIDER),
            KeyValue::new(genai::REQUEST_MODEL, model.to_string()),
        ];
        let with = |kind: &'static str| {
            let mut attributes = base.clone();
            attributes.push(KeyValue::new(genai::TOKEN_TYPE, kind));
            attributes
        };
        // The engine's gauges, read at each export (a copy under a short lock; nothing runs on
        // the engine thread).
        let gauge = |name: &'static str,
                     description: &'static str,
                     unit: &'static str,
                     read: fn(&torclm_engine::EngineStats) -> f64| {
            let engine = engine.clone();
            meter
                .f64_observable_gauge(name)
                .with_description(description)
                .with_unit(unit)
                .with_callback(move |observer| observer.observe(read(&engine.stats()), &[]))
                .build()
        };
        // Kept alive by the meter provider's registry.
        let _ = gauge(
            "torclm.requests.running",
            "Requests in the engine's batches",
            "{request}",
            |s| s.running as f64,
        );
        let _ = gauge(
            "torclm.requests.waiting",
            "Requests waiting for the engine",
            "{request}",
            |s| s.waiting as f64,
        );
        let _ = gauge(
            "torclm.kv_cache.usage",
            "KV cache blocks in use, 1 is all",
            "1",
            |s| {
                if s.total_blocks == 0 {
                    0.0
                } else {
                    s.referenced_blocks as f64 / s.total_blocks as f64
                }
            },
        );
        Instruments {
            request_duration: meter
                .f64_histogram(genai::SERVER_REQUEST_DURATION)
                .with_description("Generative AI server request duration such as time-to-last byte or last output token.")
                .with_unit("s")
                .with_boundaries(REQUEST_DURATION_BOUNDS.to_vec())
                .build(),
            ttft: meter
                .f64_histogram(genai::SERVER_TIME_TO_FIRST_TOKEN)
                .with_description("Time to generate first token for successful responses.")
                .with_unit("s")
                .with_boundaries(TTFT_BOUNDS.to_vec())
                .build(),
            tpot: meter
                .f64_histogram(genai::SERVER_TIME_PER_OUTPUT_TOKEN)
                .with_description("Time per output token generated after the first token for successful responses.")
                .with_unit("s")
                .with_boundaries(TPOT_BOUNDS.to_vec())
                .build(),
            tokens: meter
                .u64_counter("torclm.tokens")
                .with_description("Tokens processed, by gen_ai.token.type (input: prompt tokens of admitted requests; output: generated tokens)")
                .with_unit("{token}")
                .build(),
            input: with("input"),
            output: with("output"),
            base,
        }
    }
}

/// The span processor in front of the SDK's batch processor: it holds at most `cap` spans
/// (queued, batched or being exported) and drops and counts the rest, so a stalled collector
/// costs dropped spans, never memory or a request's time.
#[derive(Debug)]
pub(super) struct Bounded<P> {
    pub(super) inner: P,
    pub(super) pending: Arc<AtomicUsize>,
    pub(super) cap: usize,
    pub(super) dropped: Counter,
}

impl<P: SpanProcessor> SpanProcessor for Bounded<P> {
    fn on_start(&self, span: &mut opentelemetry_sdk::trace::Span, cx: &Context) {
        self.inner.on_start(span, cx);
    }

    fn on_end(&self, span: SpanData) {
        if !span.span_context.is_sampled() {
            return;
        }
        // Past the cap: dropped and counted. (Should the SDK's own `try_send` fail, the span
        // would be neither settled nor counted; it cannot while serving, the SDK's channel
        // having 64 places beyond the cap, and the trait does not return the result.)
        if self.pending.fetch_add(1, Ordering::AcqRel) >= self.cap {
            self.pending.fetch_sub(1, Ordering::AcqRel);
            self.dropped.inc();
            return;
        }
        self.inner.on_end(span);
    }

    fn force_flush(&self) -> OTelSdkResult {
        self.inner.force_flush()
    }

    fn shutdown_with_timeout(&self, timeout: Duration) -> OTelSdkResult {
        self.inner.shutdown_with_timeout(timeout)
    }

    fn set_resource(&mut self, resource: &Resource) {
        self.inner.set_resource(resource);
    }
}

/// The OTLP span exporter, settling [`Bounded`]'s count after each export: the spans leave the
/// queue, and count as dropped unless the collector took them (an export cut by its timeout
/// counts too: its future is dropped).
#[derive(Debug)]
pub(super) struct Counted<E> {
    pub(super) inner: E,
    pub(super) pending: Arc<AtomicUsize>,
    pub(super) dropped: Counter,
}

/// Settles an export's spans when it ends or is dropped.
struct Settle {
    n: usize,
    exported: bool,
    pending: Arc<AtomicUsize>,
    dropped: Counter,
}

impl Drop for Settle {
    fn drop(&mut self) {
        self.pending.fetch_sub(self.n, Ordering::AcqRel);
        if !self.exported {
            self.dropped.inc_by(self.n as u64);
        }
    }
}

impl<E: SpanExporter> SpanExporter for Counted<E> {
    async fn export(&self, batch: Vec<SpanData>) -> OTelSdkResult {
        let mut settle = Settle {
            n: batch.len(),
            exported: false,
            pending: self.pending.clone(),
            dropped: self.dropped.clone(),
        };
        let result = self.inner.export(batch).await;
        settle.exported = result.is_ok();
        result
    }

    fn shutdown_with_timeout(&self, timeout: Duration) -> OTelSdkResult {
        self.inner.shutdown_with_timeout(timeout)
    }

    fn force_flush(&self) -> OTelSdkResult {
        self.inner.force_flush()
    }

    fn set_resource(&mut self, resource: &Resource) {
        self.inner.set_resource(resource);
    }
}
