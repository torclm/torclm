//! OTLP export of traces and metrics (design `2027-01-01-0.9.0-observability-and-console` §4),
//! with the OpenTelemetry project's own crates: OTLP over HTTP/protobuf with the hyper client,
//! the batch span processor and the periodic metric reader on the server's tokio runtime, the
//! W3C Trace Context propagator.
//!
//! Off unless an endpoint is set (`--otlp-endpoint`, or the standard
//! `OTEL_EXPORTER_OTLP_ENDPOINT` and per-signal variables); `OTEL_SDK_DISABLED=true` wins.
//! Headers (`OTEL_EXPORTER_OTLP_HEADERS` and the per-signal variables) are never logged: only
//! their count. Names follow the OpenTelemetry GenAI semantic conventions
//! ([`GENAI_SEMCONV`]); a request's text is exported only with `--otlp-content` (the common
//! `OTEL_INSTRUMENTATION_GENAI_CAPTURE_MESSAGE_CONTENT` is ignored, with a warning).
//!
//! Exporting never slows a request: a span's end hands it to a bounded queue ([`Tuning::queue`]
//! spans, held until exported); when the queue is full the span is dropped and counted
//! (`torclm_otlp_dropped_total`), and so are the spans of a batch the collector did not take
//! (refused, unreachable, or past the export timeout). The engine thread never touches any of it.

use std::collections::HashMap;
use std::fmt;
use std::sync::Arc;
use std::sync::atomic::AtomicUsize;
use std::time::{Duration, SystemTime};

use axum::http::{HeaderMap, Uri};
use opentelemetry::metrics::MeterProvider as _;
use opentelemetry::propagation::TextMapPropagator;
use opentelemetry::trace::{SpanKind, Tracer as _, TracerProvider as _};
use opentelemetry::{InstrumentationScope, KeyValue};
use opentelemetry_otlp::{Protocol, WithExportConfig, WithHttpConfig};
use opentelemetry_sdk::Resource;
use opentelemetry_sdk::metrics::SdkMeterProvider;
use opentelemetry_sdk::metrics::periodic_reader_with_async_runtime::PeriodicReader;
use opentelemetry_sdk::propagation::TraceContextPropagator;
use opentelemetry_sdk::runtime::Tokio;
use opentelemetry_sdk::trace::span_processor_with_async_runtime::BatchSpanProcessor;
use opentelemetry_sdk::trace::{BatchConfigBuilder, SdkTracer, SdkTracerProvider};
use opentelemetry_semantic_conventions::attribute::{SERVER_ADDRESS, SERVER_PORT};
use prometheus_client::metrics::counter::Counter;
use torclm_engine::EngineHandle;

mod export;
mod span;
#[cfg(test)]
mod tests;
mod tls;

pub(crate) use export::Instruments;
use export::{Bounded, Counted};
use span::{Headers, Output};
pub(crate) use span::{RequestParams, RequestSpan, SpanEnd, input_messages};

/// The GenAI semantic conventions followed: the OpenTelemetry project's
/// `open-telemetry/semantic-conventions-genai` at v0.1.0 (commit `d0e74ba6c48b`). The GenAI
/// names left the main conventions (and are deprecated in `opentelemetry-semantic-conventions`
/// 0.33, which ships semconv 1.42.0) for that repository, so they are spelled here; a test
/// checks each against the crate's constant.
pub const GENAI_SEMCONV: &str = "semantic-conventions-genai v0.1.0";

/// The GenAI attribute and metric names (semantic-conventions-genai v0.1.0).
pub mod genai {
    /// `gen_ai.operation.name`.
    pub const OPERATION_NAME: &str = "gen_ai.operation.name";
    /// `gen_ai.provider.name`.
    pub const PROVIDER_NAME: &str = "gen_ai.provider.name";
    /// `gen_ai.request.model`.
    pub const REQUEST_MODEL: &str = "gen_ai.request.model";
    /// `gen_ai.request.max_tokens`.
    pub const REQUEST_MAX_TOKENS: &str = "gen_ai.request.max_tokens";
    /// `gen_ai.request.temperature`.
    pub const REQUEST_TEMPERATURE: &str = "gen_ai.request.temperature";
    /// `gen_ai.request.top_p`.
    pub const REQUEST_TOP_P: &str = "gen_ai.request.top_p";
    /// `gen_ai.request.top_k`.
    pub const REQUEST_TOP_K: &str = "gen_ai.request.top_k";
    /// `gen_ai.request.seed`.
    pub const REQUEST_SEED: &str = "gen_ai.request.seed";
    /// `gen_ai.request.stream`.
    pub const REQUEST_STREAM: &str = "gen_ai.request.stream";
    /// `gen_ai.response.id`.
    pub const RESPONSE_ID: &str = "gen_ai.response.id";
    /// `gen_ai.response.model`.
    pub const RESPONSE_MODEL: &str = "gen_ai.response.model";
    /// `gen_ai.response.finish_reasons`.
    pub const RESPONSE_FINISH_REASONS: &str = "gen_ai.response.finish_reasons";
    /// `gen_ai.usage.input_tokens`.
    pub const USAGE_INPUT_TOKENS: &str = "gen_ai.usage.input_tokens";
    /// `gen_ai.usage.output_tokens`.
    pub const USAGE_OUTPUT_TOKENS: &str = "gen_ai.usage.output_tokens";
    /// `gen_ai.usage.cache_read.input_tokens`.
    pub const USAGE_CACHE_READ_INPUT_TOKENS: &str = "gen_ai.usage.cache_read.input_tokens";
    /// `gen_ai.input.messages`.
    pub const INPUT_MESSAGES: &str = "gen_ai.input.messages";
    /// `gen_ai.output.messages`.
    pub const OUTPUT_MESSAGES: &str = "gen_ai.output.messages";
    /// `gen_ai.token.type`.
    pub const TOKEN_TYPE: &str = "gen_ai.token.type";
    /// The metric `gen_ai.server.request.duration`.
    pub const SERVER_REQUEST_DURATION: &str = "gen_ai.server.request.duration";
    /// The metric `gen_ai.server.time_to_first_token`.
    pub const SERVER_TIME_TO_FIRST_TOKEN: &str = "gen_ai.server.time_to_first_token";
    /// The metric `gen_ai.server.time_per_output_token`.
    pub const SERVER_TIME_PER_OUTPUT_TOKEN: &str = "gen_ai.server.time_per_output_token";
}

/// `gen_ai.operation.name` of every request: OpenAI's Chat Completions.
const OPERATION: &str = "chat";
/// `gen_ai.provider.name`: the engine serves its own model.
const PROVIDER: &str = "torclm";

/// What the command line says about OTLP.
#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub struct OtlpOptions {
    /// `--otlp-endpoint`: the collector's base URL (`/v1/traces` and `/v1/metrics` are added),
    /// as `OTEL_EXPORTER_OTLP_ENDPOINT`, which it overrides.
    pub endpoint: Option<String>,
    /// `--otlp-content`: export the prompt's and the reply's text.
    pub content: bool,
}

/// OTLP, resolved from the options and the environment: where each signal goes, with which
/// headers. Never shows a header's value ([`fmt::Debug`] counts them).
#[derive(Clone, PartialEq, Eq)]
pub struct OtlpSettings {
    /// Where spans go (`…/v1/traces`), `None`: no traces.
    pub traces: Option<Uri>,
    /// Where metrics go (`…/v1/metrics`), `None`: no metrics.
    pub metrics: Option<Uri>,
    traces_headers: HashMap<String, String>,
    metrics_headers: HashMap<String, String>,
    /// A CA file (PEM) the collector's certificate must chain to, per signal
    /// (`OTEL_EXPORTER_OTLP_CERTIFICATE`); `None`: the platform's roots.
    traces_ca: Option<std::path::PathBuf>,
    metrics_ca: Option<std::path::PathBuf>,
    /// Export prompt and reply text (`--otlp-content` only).
    pub content: bool,
    /// `OTEL_INSTRUMENTATION_GENAI_CAPTURE_MESSAGE_CONTENT` was set, and is ignored.
    capture_env_ignored: bool,
    /// `service.name` (`OTEL_SERVICE_NAME`, or `torclm`).
    pub service_name: String,
}

impl fmt::Debug for OtlpSettings {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("OtlpSettings")
            .field("traces", &self.traces.as_ref().map(shown))
            .field("metrics", &self.metrics.as_ref().map(shown))
            .field("traces_headers", &self.traces_headers.len())
            .field("metrics_headers", &self.metrics_headers.len())
            .field("content", &self.content)
            .field("service_name", &self.service_name)
            .finish()
    }
}

/// Why OTLP could not start.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct OtlpError(pub String);

impl fmt::Display for OtlpError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(&self.0)
    }
}

impl std::error::Error for OtlpError {}

/// The variables read (the OpenTelemetry SDK's standard names).
const SDK_DISABLED: &str = "OTEL_SDK_DISABLED";
const ENDPOINT: &str = "OTEL_EXPORTER_OTLP_ENDPOINT";
const TRACES_ENDPOINT: &str = "OTEL_EXPORTER_OTLP_TRACES_ENDPOINT";
const METRICS_ENDPOINT: &str = "OTEL_EXPORTER_OTLP_METRICS_ENDPOINT";
const HEADERS: &str = "OTEL_EXPORTER_OTLP_HEADERS";
const TRACES_HEADERS: &str = "OTEL_EXPORTER_OTLP_TRACES_HEADERS";
const METRICS_HEADERS: &str = "OTEL_EXPORTER_OTLP_METRICS_HEADERS";
const CERTIFICATE: &str = "OTEL_EXPORTER_OTLP_CERTIFICATE";
const TRACES_CERTIFICATE: &str = "OTEL_EXPORTER_OTLP_TRACES_CERTIFICATE";
const METRICS_CERTIFICATE: &str = "OTEL_EXPORTER_OTLP_METRICS_CERTIFICATE";
const SERVICE_NAME: &str = "OTEL_SERVICE_NAME";
/// The variable GenAI instrumentations commonly read to capture message content.
const CAPTURE_CONTENT: &str = "OTEL_INSTRUMENTATION_GENAI_CAPTURE_MESSAGE_CONTENT";

impl OtlpSettings {
    /// OTLP's settings from `options` and the environment `env` reads (`OTEL_*` variables in
    /// `torclm serve`); `Ok(None)`: off (no endpoint, or `OTEL_SDK_DISABLED=true`). An endpoint
    /// must be an `http://` or `https://` URL without credentials (a key goes in
    /// `OTEL_EXPORTER_OTLP_HEADERS`). Text is exported only with `--otlp-content`.
    pub fn resolve(
        options: &OtlpOptions,
        env: impl Fn(&str) -> Option<String>,
    ) -> Result<Option<OtlpSettings>, OtlpError> {
        let var = |name: &str| {
            env(name)
                .map(|v| v.trim().to_string())
                .filter(|v| !v.is_empty())
        };
        if var(SDK_DISABLED).is_some_and(|v| v.eq_ignore_ascii_case("true")) {
            return Ok(None);
        }
        let base = options.endpoint.clone().or_else(|| var(ENDPOINT));
        let signal = |specific: &str, path: &str| -> Result<Option<Uri>, OtlpError> {
            // The flag wins; else the signal's own variable (used as is), else the base one.
            let url = match (&options.endpoint, var(specific), &base) {
                (Some(flag), _, _) => Some(join(flag, path)),
                (None, Some(own), _) => Some(own),
                (None, None, Some(base)) => Some(join(base, path)),
                (None, None, None) => None,
            };
            url.map(|url| http_uri(&url)).transpose()
        };
        let traces = signal(TRACES_ENDPOINT, "/v1/traces")?;
        let metrics = signal(METRICS_ENDPOINT, "/v1/metrics")?;
        if traces.is_none() && metrics.is_none() {
            return Ok(None);
        }
        let headers = |specific: &str| {
            var(specific)
                .or_else(|| var(HEADERS))
                .map(|list| parse_headers(&list))
                .unwrap_or_default()
        };
        Ok(Some(OtlpSettings {
            traces,
            metrics,
            traces_headers: headers(TRACES_HEADERS),
            metrics_headers: headers(METRICS_HEADERS),
            traces_ca: var(TRACES_CERTIFICATE)
                .or_else(|| var(CERTIFICATE))
                .map(Into::into),
            metrics_ca: var(METRICS_CERTIFICATE)
                .or_else(|| var(CERTIFICATE))
                .map(Into::into),
            // The owner's rule: no prompt or reply text unless asked on the command line; the
            // common variable is ignored, and said so.
            content: options.content,
            capture_env_ignored: var(CAPTURE_CONTENT).is_some(),
            service_name: var(SERVICE_NAME).unwrap_or_else(|| "torclm".to_string()),
        }))
    }

    /// The start-up warnings: an environment setting that is ignored.
    pub fn warnings(&self) -> Vec<String> {
        let mut warnings = Vec::new();
        if self.capture_env_ignored {
            warnings.push(format!(
                "{CAPTURE_CONTENT} is ignored: prompt and reply text is exported only with \
                 --otlp-content"
            ));
        }
        warnings
    }

    /// The start-up line: where each signal goes (scheme, host and port only), how many headers
    /// are sent (never their values), and whether text is exported.
    pub fn line(&self) -> String {
        let to = |uri: &Option<Uri>| uri.as_ref().map_or("off".to_string(), shown);
        let headers = self.traces_headers.len().max(self.metrics_headers.len());
        format!(
            "OTLP: traces {}, metrics {} (HTTP/protobuf, {headers} header{} set, GenAI \
             conventions {GENAI_SEMCONV}); prompt and reply text {}",
            to(&self.traces),
            to(&self.metrics),
            if headers == 1 { "" } else { "s" },
            if self.content {
                "EXPORTED (--otlp-content)"
            } else {
                "not exported"
            },
        )
    }
}

/// `base` with `path` after it, as the OTLP exporter specification builds a signal's URL from
/// `OTEL_EXPORTER_OTLP_ENDPOINT`.
fn join(base: &str, path: &str) -> String {
    format!("{}{path}", base.trim_end_matches('/'))
}

fn http_uri(url: &str) -> Result<Uri, OtlpError> {
    let refused = |why: &str| {
        // The URL is the operator's, but may hold credentials: named by its scheme only.
        OtlpError(format!("the OTLP endpoint is refused: {why}"))
    };
    let uri: Uri = url.parse().map_err(|_| refused("not a URL"))?;
    match uri.scheme_str() {
        _ if uri.authority().is_some_and(|a| a.as_str().contains('@')) => Err(refused(
            "it holds credentials (user:password@); send a key in OTEL_EXPORTER_OTLP_HEADERS",
        )),
        _ if uri.query().is_some() => Err(refused(
            "it holds a query string; send a key in OTEL_EXPORTER_OTLP_HEADERS",
        )),
        Some("http" | "https") if uri.host().is_some() => Ok(uri),
        _ => Err(refused("it must be an http:// or https:// URL with a host")),
    }
}

/// A URL as shown: scheme, host and port (no user, path or query).
fn shown(uri: &Uri) -> String {
    let scheme = uri.scheme_str().unwrap_or("http");
    let host = uri.host().unwrap_or("?");
    match uri.port_u16() {
        Some(port) => format!("{scheme}://{host}:{port}"),
        None => format!("{scheme}://{host}"),
    }
}

/// `key=value` pairs separated by commas (the OTLP exporter's header list); values are
/// percent-decoded by the exporter.
fn parse_headers(list: &str) -> HashMap<String, String> {
    list.split(',')
        .filter_map(|pair| {
            let (key, value) = pair.split_once('=')?;
            let key = key.trim();
            (!key.is_empty()).then(|| (key.to_string(), value.trim().to_string()))
        })
        .collect()
}

/// The exporter's bounds.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct Tuning {
    /// Spans held at most (queued, batched or being exported); beyond, a span is dropped.
    pub queue: usize,
    /// Spans an export sends at most.
    pub batch: usize,
    /// The wait between span exports.
    pub delay: Duration,
    /// An export's time limit (spans and metrics).
    pub timeout: Duration,
    /// The wait between metric exports.
    pub metrics_interval: Duration,
}

impl Default for Tuning {
    /// The design's: 2,048 spans, 512 a batch, every 5 s, 10 s a try; metrics every 60 s (the
    /// OpenTelemetry default).
    fn default() -> Tuning {
        Tuning {
            queue: 2048,
            batch: 512,
            delay: Duration::from_secs(5),
            timeout: Duration::from_secs(10),
            metrics_interval: Duration::from_secs(60),
        }
    }
}

/// Facts of the served engine the spans carry.
#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub struct OtlpFacts {
    /// The served model name.
    pub model: String,
    /// The listening address and port (`server.address`, `server.port`).
    pub address: String,
    /// The port.
    pub port: u16,
    /// The precision served (`torclm.precision`).
    pub precision: String,
    /// Speculative decoding's method and `k` (`torclm.spec.kind`, `torclm.spec.k`).
    pub spec: Option<(&'static str, usize)>,
}

/// The running exporter: the tracer, the meter provider, and what the spans say.
pub struct Otlp {
    tracer: Option<SdkTracer>,
    tracer_provider: Option<SdkTracerProvider>,
    meter_provider: Option<SdkMeterProvider>,
    pub(crate) instruments: Option<Instruments>,
    propagator: TraceContextPropagator,
    content: bool,
    facts: OtlpFacts,
    /// Spans held by the span queue, and the drop counter (for the shutdown deadline).
    pending: Arc<AtomicUsize>,
    /// Where it sends, as shown (scheme, host and port of the traces URL, else the metrics').
    shown: String,
    dropped: Counter,
}

impl fmt::Debug for Otlp {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("Otlp")
            .field("traces", &self.tracer.is_some())
            .field("metrics", &self.meter_provider.is_some())
            .field("content", &self.content)
            .finish_non_exhaustive()
    }
}

impl Otlp {
    /// Starts the exporters on the current tokio runtime (call from inside it). `dropped`
    /// counts the spans dropped; `engine` is read by the gauges at each metric export.
    pub fn start(
        settings: &OtlpSettings,
        tuning: Tuning,
        facts: OtlpFacts,
        dropped: Counter,
        engine: EngineHandle,
    ) -> Result<Otlp, OtlpError> {
        let failed = |what: &str, e: &dyn fmt::Display| OtlpError(format!("{what}: {e}"));
        let mut resource = Resource::builder();
        resource = resource
            .with_service_name(settings.service_name.clone())
            .with_attribute(KeyValue::new("service.version", env!("CARGO_PKG_VERSION")));
        let resource = resource.build();
        let scope = InstrumentationScope::builder("torclm")
            .with_version(env!("CARGO_PKG_VERSION"))
            .build();

        let pending = Arc::new(AtomicUsize::new(0));
        let (tracer, tracer_provider) = match &settings.traces {
            Some(url) => {
                let exporter = opentelemetry_otlp::SpanExporter::builder()
                    .with_http()
                    .with_protocol(Protocol::HttpBinary)
                    .with_endpoint(url.to_string())
                    .with_timeout(tuning.timeout)
                    .with_headers(settings.traces_headers.clone())
                    .with_http_client(tls::client(
                        url,
                        settings.traces_ca.as_deref(),
                        tuning.timeout,
                    )?)
                    .build()
                    .map_err(|e| failed("starting the OTLP span exporter", &e))?;
                let exporter = Counted {
                    inner: exporter,
                    pending: pending.clone(),
                    dropped: dropped.clone(),
                };
                let config = BatchConfigBuilder::default()
                    // Our bound acts first ([`Bounded`]); the SDK's queue has room for its own
                    // flush and shutdown messages beyond it.
                    .with_max_queue_size(tuning.queue + 64)
                    .with_max_export_batch_size(tuning.batch.min(tuning.queue).max(1))
                    .with_scheduled_delay(tuning.delay)
                    .with_max_export_timeout(tuning.timeout)
                    .build();
                let processor = BatchSpanProcessor::builder(exporter, Tokio)
                    .with_batch_config(config)
                    .build();
                let provider = SdkTracerProvider::builder()
                    .with_span_processor(Bounded {
                        inner: processor,
                        pending: pending.clone(),
                        cap: tuning.queue,
                        dropped: dropped.clone(),
                    })
                    .with_resource(resource.clone())
                    .build();
                (
                    Some(provider.tracer_with_scope(scope.clone())),
                    Some(provider),
                )
            }
            None => (None, None),
        };

        let (meter_provider, instruments) = match &settings.metrics {
            Some(url) => {
                let exporter = opentelemetry_otlp::MetricExporter::builder()
                    .with_http()
                    .with_protocol(Protocol::HttpBinary)
                    .with_endpoint(url.to_string())
                    .with_timeout(tuning.timeout)
                    .with_headers(settings.metrics_headers.clone())
                    .with_http_client(tls::client(
                        url,
                        settings.metrics_ca.as_deref(),
                        tuning.timeout,
                    )?)
                    .build()
                    .map_err(|e| failed("starting the OTLP metric exporter", &e))?;
                let reader = PeriodicReader::builder(exporter, Tokio)
                    .with_interval(tuning.metrics_interval)
                    .with_timeout(tuning.timeout)
                    .build();
                let provider = SdkMeterProvider::builder()
                    .with_reader(reader)
                    .with_resource(resource)
                    .build();
                let meter = provider.meter_with_scope(scope);
                let instruments = Instruments::new(&meter, &facts.model, engine);
                (Some(provider), Some(instruments))
            }
            None => (None, None),
        };

        Ok(Otlp {
            tracer,
            tracer_provider,
            meter_provider,
            instruments,
            propagator: TraceContextPropagator::new(),
            content: settings.content,
            facts,
            pending,
            dropped,
            shown: settings
                .traces
                .as_ref()
                .or(settings.metrics.as_ref())
                .map(shown)
                .unwrap_or_default(),
        })
    }

    /// Where the export goes, as shown: scheme, host and port only (never a path or header).
    pub fn endpoint(&self) -> &str {
        &self.shown
    }

    /// Whether prompt and reply text is exported.
    pub fn content(&self) -> bool {
        self.content
    }

    /// The span of a request that arrived at `start`, its parent taken from the request's
    /// `traceparent`/`tracestate` (W3C Trace Context), else a new trace. `None` without traces.
    pub(crate) fn request_span(
        &self,
        headers: &HeaderMap,
        start: SystemTime,
    ) -> Option<RequestSpan> {
        let tracer = self.tracer.as_ref()?;
        let propagated = headers.contains_key("traceparent");
        let parent = self.propagator.extract(&Headers(headers));
        let span = tracer
            .span_builder(format!("{OPERATION} {}", self.facts.model))
            .with_kind(SpanKind::Server)
            .with_start_time(start)
            .with_attributes(self.base_attributes())
            .start_with_context(tracer, &parent);
        Some(RequestSpan {
            span,
            propagated,
            content: self.content,
            output: Output::default(),
            facts: self.facts.clone(),
        })
    }

    fn base_attributes(&self) -> Vec<KeyValue> {
        let f = &self.facts;
        let mut attributes = vec![
            KeyValue::new(genai::OPERATION_NAME, OPERATION),
            KeyValue::new(genai::PROVIDER_NAME, PROVIDER),
            KeyValue::new(genai::REQUEST_MODEL, f.model.clone()),
            KeyValue::new(SERVER_ADDRESS, f.address.clone()),
            KeyValue::new(SERVER_PORT, i64::from(f.port)),
            KeyValue::new("torclm.precision", f.precision.clone()),
        ];
        if let Some((kind, k)) = f.spec {
            attributes.push(KeyValue::new("torclm.spec.kind", kind));
            attributes.push(KeyValue::new("torclm.spec.k", k as i64));
        }
        attributes
    }

    /// Exports what is queued now (blocks: call from a blocking thread).
    pub fn flush_blocking(&self) {
        if let Some(p) = &self.tracer_provider {
            let _ = p.force_flush();
        }
        if let Some(p) = &self.meter_provider {
            let _ = p.force_flush();
        }
    }

    /// Exports what is queued and stops, giving up after `deadline` (the SDK's own shutdown
    /// does not bound the time a stalled collector takes); the spans still held then are
    /// counted as dropped and returned. Call inside the runtime.
    pub async fn shutdown(self: &Arc<Self>, deadline: Duration) -> usize {
        let otlp = self.clone();
        let stopping = tokio::task::spawn_blocking(move || otlp.shutdown_blocking());
        if tokio::time::timeout(deadline, stopping).await.is_ok() {
            return 0;
        }
        let abandoned = self.pending.load(std::sync::atomic::Ordering::Acquire);
        self.dropped.inc_by(abandoned as u64);
        tracing::warn!(
            "OTLP: shutdown deadline ({} s) passed; {abandoned} span(s) abandoned",
            deadline.as_secs_f64()
        );
        abandoned
    }

    /// Exports what is queued, then stops (blocks, unbounded with a stalled collector: prefer
    /// [`Otlp::shutdown`]; call from a blocking thread, before the runtime stops).
    pub fn shutdown_blocking(&self) {
        if let Some(p) = &self.tracer_provider {
            let _ = p.shutdown();
        }
        if let Some(p) = &self.meter_provider {
            let _ = p.shutdown();
        }
    }
}
