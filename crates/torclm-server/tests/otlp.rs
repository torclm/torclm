//! OTLP export against an in-process collector (HTTP/protobuf decoded): span names and GenAI
//! attributes, the parent from `traceparent`, no text unless asked, drops counted when the
//! collector stalls, and the OTel metrics agreeing with `/metrics`.

mod common;

use std::sync::Arc;
use std::sync::atomic::Ordering;
use std::time::{Duration, Instant};

use axum::Router;
use axum::body::Body;
use axum::http::Request;
use common::collector::{Collector, attr_int, attr_str, histogram_count, sum_with};
use common::*;
use serde_json::{Value, json};
use torclm_server::{Otlp, OtlpFacts, OtlpOptions, OtlpSettings, Tuning, router};

const MARKER: &str = "PLANTEDPROMPTMARKER";

/// Quick exports for the tests; metrics only when flushed.
fn tuning() -> Tuning {
    Tuning {
        queue: 2048,
        batch: 512,
        delay: Duration::from_millis(50),
        timeout: Duration::from_millis(500),
        metrics_interval: Duration::from_secs(3600),
    }
}

fn settings(addr: std::net::SocketAddr, content: bool) -> OtlpSettings {
    let options = OtlpOptions {
        endpoint: Some(format!("http://{addr}")),
        content,
    };
    OtlpSettings::resolve(&options, |_| None).unwrap().unwrap()
}

fn facts() -> OtlpFacts {
    OtlpFacts {
        model: SERVED.to_string(),
        address: "127.0.0.1".to_string(),
        port: 8000,
        precision: "attention_p=bf16".to_string(),
        spec: None,
    }
}

/// The app exporting to a fresh collector.
async fn traced(content: bool, tuning: Tuning) -> (Router, Arc<Otlp>, Collector) {
    let (collector, addr) = Collector::start().await;
    let (state, otlp) = state(engine(fake(256), 64), |_| {})
        .with_otlp(&settings(addr, content), tuning, facts())
        .unwrap();
    (router(state), otlp, collector)
}

async fn flush(otlp: &Arc<Otlp>) {
    let otlp = otlp.clone();
    tokio::task::spawn_blocking(move || otlp.flush_blocking())
        .await
        .unwrap();
}

async fn shutdown(otlp: &Arc<Otlp>) {
    let otlp = otlp.clone();
    tokio::task::spawn_blocking(move || otlp.shutdown_blocking())
        .await
        .unwrap();
}

fn chat(body: Value) -> Value {
    let mut body = body;
    body["model"] = json!(SERVED);
    body
}

fn with_traceparent(body: &Value, traceparent: &str) -> Request<Body> {
    let mut request = post(body);
    request
        .headers_mut()
        .insert("traceparent", traceparent.parse().unwrap());
    request
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn otlp_span_names_and_genai_attributes() {
    let (app, otlp, collector) = traced(false, tuning()).await;
    let body = chat(json!({
        "messages": [user("hello")],
        "max_tokens": 5, "temperature": 0.5, "top_p": 0.9, "top_k": 7, "seed": 42,
    }));
    let (status, reply) = call_json(&app, post(&body)).await;
    assert_eq!(status, 200, "{reply}");
    flush(&otlp).await;
    let spans = collector.spans();
    assert_eq!(spans.len(), 1);
    let span = &spans[0];
    assert_eq!(span.name, format!("chat {SERVED}"));
    // SPAN_KIND_SERVER.
    assert_eq!(span.kind, 2);
    let a = &span.attributes;
    assert_eq!(
        attr_str(a, "gen_ai.operation.name").as_deref(),
        Some("chat")
    );
    assert_eq!(
        attr_str(a, "gen_ai.provider.name").as_deref(),
        Some("torclm")
    );
    assert_eq!(attr_str(a, "gen_ai.request.model").as_deref(), Some(SERVED));
    assert_eq!(
        attr_str(a, "gen_ai.response.model").as_deref(),
        Some(SERVED)
    );
    assert_eq!(
        attr_str(a, "gen_ai.response.id").as_deref(),
        reply["id"].as_str()
    );
    assert_eq!(attr_int(a, "gen_ai.request.max_tokens"), Some(5));
    assert_eq!(attr_int(a, "gen_ai.request.seed"), Some(42));
    assert_eq!(
        attr_int(a, "gen_ai.usage.input_tokens"),
        reply["usage"]["prompt_tokens"].as_i64()
    );
    assert_eq!(
        attr_int(a, "gen_ai.usage.output_tokens"),
        reply["usage"]["completion_tokens"].as_i64()
    );
    assert!(attr_int(a, "torclm.cached_tokens").is_some());
    assert!(a.iter().any(|kv| kv.key == "torclm.queue_ms"));
    assert_eq!(
        attr_str(a, "torclm.precision").as_deref(),
        Some("attention_p=bf16")
    );
    assert_eq!(attr_str(a, "server.address").as_deref(), Some("127.0.0.1"));
    assert_eq!(attr_int(a, "server.port"), Some(8000));
    for key in [
        "gen_ai.request.temperature",
        "gen_ai.request.top_p",
        "gen_ai.request.top_k",
        "gen_ai.response.finish_reasons",
    ] {
        assert!(a.iter().any(|kv| kv.key == key), "{key} missing");
    }
    assert!(span.events.iter().any(|e| e.name == "first_token"));
    {
        let r = collector.received.lock().unwrap();
        let resource = r.traces[0].resource_spans[0].resource.as_ref().unwrap();
        assert_eq!(
            attr_str(&resource.attributes, "service.name").as_deref(),
            Some("torclm")
        );
        let scope = r.traces[0].resource_spans[0].scope_spans[0]
            .scope
            .as_ref()
            .unwrap();
        assert_eq!(scope.name, "torclm");
    }
    shutdown(&otlp).await;
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn otlp_parent_from_traceparent() {
    let (app, otlp, collector) = traced(false, tuning()).await;
    let trace = "4bf92f3577b34da6a3ce929d0e0e4736";
    let parent = "00f067aa0ba902b7";
    let body = chat(json!({"messages": [user("hi")], "max_tokens": 3}));
    let (status, headers, _) = call(
        &app,
        with_traceparent(&body, &format!("00-{trace}-{parent}-01")),
    )
    .await;
    assert_eq!(status, 200);
    // Streamed too: the header goes out with the 200.
    let streamed = chat(json!({"messages": [user("hi")], "max_tokens": 3, "stream": true}));
    let (_, stream_headers, _) = call(
        &app,
        with_traceparent(&streamed, &format!("00-{trace}-{parent}-01")),
    )
    .await;
    // Without one, a new trace, and no header back.
    let (_, plain_headers, _) = call(&app, post(&body)).await;
    assert!(plain_headers.get("traceparent").is_none());
    flush(&otlp).await;
    let spans = collector.spans();
    assert_eq!(spans.len(), 3);
    for (span, headers) in [(&spans[0], &headers), (&spans[1], &stream_headers)] {
        assert_eq!(hex(&span.trace_id), trace);
        assert_eq!(hex(&span.parent_span_id), parent);
        let back = headers["traceparent"].to_str().unwrap();
        assert_eq!(back, format!("00-{trace}-{}-01", hex(&span.span_id)));
    }
    assert_ne!(hex(&spans[2].trace_id), trace);
    assert!(spans[2].parent_span_id.is_empty());
    shutdown(&otlp).await;
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn otlp_not_sampled_parent_exports_nothing() {
    let (app, otlp, collector) = traced(false, tuning()).await;
    let body = chat(json!({"messages": [user("hi")], "max_tokens": 3}));
    let traceparent = "00-4bf92f3577b34da6a3ce929d0e0e4736-00f067aa0ba902b7-00";
    let (status, _, _) = call(&app, with_traceparent(&body, traceparent)).await;
    assert_eq!(status, 200);
    flush(&otlp).await;
    assert!(collector.spans().is_empty());
    shutdown(&otlp).await;
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn otlp_off_without_settings_sends_no_traceparent() {
    let app = app(engine(fake(256), 64));
    let body = chat(json!({"messages": [user("hi")], "max_tokens": 3}));
    let traceparent = "00-4bf92f3577b34da6a3ce929d0e0e4736-00f067aa0ba902b7-01";
    let (status, headers, _) = call(&app, with_traceparent(&body, traceparent)).await;
    assert_eq!(status, 200);
    assert!(headers.get("traceparent").is_none());
}

fn hex(bytes: &[u8]) -> String {
    bytes.iter().map(|b| format!("{b:02x}")).collect()
}

/// One JSON and one streamed request whose prompt holds [`MARKER`], then everything exported.
async fn marked_run(content: bool) -> Collector {
    let (app, otlp, collector) = traced(content, tuning()).await;
    for stream in [false, true] {
        let body = chat(json!({
            "messages": [{"role": "system", "content": "be brief"}, user(MARKER)],
            "max_tokens": 4, "stream": stream,
        }));
        let (status, _, _) = call(&app, post(&body)).await;
        assert_eq!(status, 200);
    }
    flush(&otlp).await;
    shutdown(&otlp).await;
    assert_eq!(collector.spans().len(), 2);
    collector
}

/// Whether an export carries a request's text: the marker anywhere in a body, or a content
/// attribute on a span.
fn carries_content(collector: &Collector) -> bool {
    collector.any_body_contains(MARKER)
        || collector.spans().iter().any(|s| {
            s.attributes
                .iter()
                .any(|kv| kv.key == "gen_ai.input.messages" || kv.key == "gen_ai.output.messages")
        })
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn otlp_no_content_by_default() {
    let collector = marked_run(false).await;
    assert!(!carries_content(&collector));
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn otlp_planted_content_without_opt_in() {
    // The check above must see text when there is some: with content on it FAILs.
    let collector = marked_run(true).await;
    assert!(carries_content(&collector));
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn otlp_content_with_opt_in() {
    let collector = marked_run(true).await;
    for span in collector.spans() {
        let input = attr_str(&span.attributes, "gen_ai.input.messages").expect("input messages");
        let input: Value = serde_json::from_str(&input).unwrap();
        assert_eq!(input[0]["role"], "system");
        assert_eq!(input[1]["role"], "user");
        assert_eq!(input[1]["parts"][0]["type"], "text");
        assert_eq!(input[1]["parts"][0]["content"], MARKER);
        let output = attr_str(&span.attributes, "gen_ai.output.messages").expect("output messages");
        let output: Value = serde_json::from_str(&output).unwrap();
        assert_eq!(output[0]["role"], "assistant");
        assert_eq!(output[0]["finish_reason"], "length");
    }
}

#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn otlp_drops_counted_when_collector_stalls() {
    let tuning = Tuning {
        queue: 4,
        batch: 2,
        delay: Duration::from_millis(20),
        timeout: Duration::from_millis(200),
        metrics_interval: Duration::from_secs(3600),
    };
    let (app, otlp, collector) = traced(false, tuning).await;
    collector.stall.store(true, Ordering::SeqCst);
    let body = chat(json!({"messages": [user("hi")], "max_tokens": 2}));
    const N: usize = 12;
    for _ in 0..N {
        let started = Instant::now();
        let (status, _, _) = call(&app, post(&body)).await;
        assert_eq!(status, 200);
        // A request never waits on the exporter (its timeout is 200 ms).
        assert!(started.elapsed() < Duration::from_secs(2));
    }
    shutdown(&otlp).await;
    let (_, _, text) = call(&app, get("/metrics")).await;
    let text = String::from_utf8(text.to_vec()).unwrap();
    let dropped: f64 = text
        .lines()
        .find_map(|l| l.strip_prefix("torclm_otlp_dropped_total "))
        .expect("the counter")
        .parse()
        .unwrap();
    // Nothing reached the stalled collector: every span is counted as dropped, either for a
    // full queue or for an export cut by its timeout.
    assert!(collector.spans().is_empty());
    assert_eq!(dropped as usize, N, "{text}");
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn otlp_metrics_match_prometheus_counts() {
    let (app, otlp, collector) = traced(false, tuning()).await;
    for (n, stream) in [(3, false), (5, true), (4, false)] {
        let body = chat(json!({"messages": [user("count me")], "max_tokens": n, "stream": stream}));
        let (status, _, _) = call(&app, post(&body)).await;
        assert_eq!(status, 200);
    }
    flush(&otlp).await;
    let (_, _, text) = call(&app, get("/metrics")).await;
    let text = String::from_utf8(text.to_vec()).unwrap();
    let prom = |series: &str| -> f64 {
        text.lines()
            .find_map(|l| l.strip_prefix(series).and_then(|v| v.strip_prefix(' ')))
            .unwrap_or_else(|| panic!("{series} missing"))
            .parse()
            .unwrap()
    };
    let metrics = collector.latest_metrics();
    assert_eq!(
        histogram_count(&metrics, "gen_ai.server.request.duration") as f64,
        prom("torclm_e2e_request_latency_seconds_count")
    );
    assert_eq!(
        histogram_count(&metrics, "gen_ai.server.time_to_first_token") as f64,
        prom("torclm_time_to_first_token_seconds_count")
    );
    assert_eq!(
        sum_with(&metrics, "torclm.tokens", "gen_ai.token.type", "input") as f64,
        prom("torclm_prompt_tokens_total")
    );
    assert_eq!(
        sum_with(&metrics, "torclm.tokens", "gen_ai.token.type", "output") as f64,
        prom("torclm_generation_tokens_total")
    );
    assert_eq!(prom("torclm_generation_tokens_total"), 12.0);
    assert!(histogram_count(&metrics, "gen_ai.server.time_per_output_token") > 0);
    for gauge in [
        "torclm.requests.running",
        "torclm.requests.waiting",
        "torclm.kv_cache.usage",
    ] {
        assert!(metrics.iter().any(|m| m.name == gauge), "{gauge} missing");
    }
    shutdown(&otlp).await;
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn otlp_https_with_custom_ca() {
    let (collector, addr, ca_pem) = Collector::start_tls().await;
    let ca = std::env::temp_dir().join(format!("torclm-otlp-ca-{}.pem", std::process::id()));
    std::fs::write(&ca, ca_pem).unwrap();
    let endpoint = format!("https://127.0.0.1:{}", addr.port());
    let resolve = |with_ca: bool| {
        let options = OtlpOptions {
            endpoint: Some(endpoint.clone()),
            content: false,
        };
        let ca = ca.to_string_lossy().into_owned();
        OtlpSettings::resolve(&options, move |name| {
            (with_ca && name == "OTEL_EXPORTER_OTLP_CERTIFICATE").then(|| ca.clone())
        })
        .unwrap()
        .unwrap()
    };
    // Trusting the CA: spans and metrics arrive over TLS.
    let (served, otlp) = state(engine(fake(256), 64), |_| {})
        .with_otlp(&resolve(true), tuning(), facts())
        .unwrap();
    let app = router(served);
    let body = chat(json!({"messages": [user("hi")], "max_tokens": 3}));
    assert_eq!(call(&app, post(&body)).await.0, 200);
    flush(&otlp).await;
    assert_eq!(collector.spans().len(), 1);
    assert!(!collector.latest_metrics().is_empty());
    shutdown(&otlp).await;
    // Without it (the platform's roots), the collector's certificate is refused: the span is
    // dropped and counted, the request unaffected.
    let (served, otlp) = state(engine(fake(256), 64), |_| {})
        .with_otlp(&resolve(false), tuning(), facts())
        .unwrap();
    let app = router(served);
    assert_eq!(call(&app, post(&body)).await.0, 200);
    shutdown(&otlp).await;
    let (_, _, text) = call(&app, get("/metrics")).await;
    let text = String::from_utf8(text.to_vec()).unwrap();
    assert!(
        text.lines().any(|l| l == "torclm_otlp_dropped_total 1"),
        "{text}"
    );
    assert_eq!(collector.spans().len(), 1);
    let _ = std::fs::remove_file(&ca);
}

#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn otlp_shutdown_within_deadline_when_collector_stalls() {
    // Export timeout 10 s (the default): the SDK's own shutdown would wait on it, batch after
    // batch; the deadline stops waiting after 1 s and counts what is left.
    let tuning = Tuning {
        delay: Duration::from_secs(3600),
        ..Tuning::default()
    };
    let (app, otlp, collector) = traced(false, tuning).await;
    collector.stall.store(true, Ordering::SeqCst);
    let body = chat(json!({"messages": [user("hi")], "max_tokens": 2}));
    for _ in 0..3 {
        assert_eq!(call(&app, post(&body)).await.0, 200);
    }
    let started = Instant::now();
    let abandoned = otlp.shutdown(Duration::from_secs(1)).await;
    assert!(
        started.elapsed() < Duration::from_secs(3),
        "{:?}",
        started.elapsed()
    );
    assert_eq!(abandoned, 3);
    let (_, _, text) = call(&app, get("/metrics")).await;
    let text = String::from_utf8(text.to_vec()).unwrap();
    assert!(
        text.lines().any(|l| l == "torclm_otlp_dropped_total 3"),
        "{text}"
    );
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn otlp_oversized_response_is_an_export_error() {
    let (app, otlp, collector) = traced(false, tuning()).await;
    // 64 MiB streamed back for each export: read up to 64 KiB, then the export fails.
    collector
        .huge
        .store(64 << 20, std::sync::atomic::Ordering::SeqCst);
    let body = chat(json!({"messages": [user("hi")], "max_tokens": 2}));
    assert_eq!(call(&app, post(&body)).await.0, 200);
    flush(&otlp).await;
    // The collector took the span (the SDK retries, so maybe more than once), but its answer
    // was refused: counted as not exported.
    let taken = collector.spans().len();
    assert!(taken >= 1);
    let (_, _, text) = call(&app, get("/metrics")).await;
    let text = String::from_utf8(text.to_vec()).unwrap();
    assert!(
        text.lines().any(|l| l == "torclm_otlp_dropped_total 1"),
        "{text}"
    );
    // A small answer is fine again.
    collector.huge.store(0, std::sync::atomic::Ordering::SeqCst);
    assert_eq!(call(&app, post(&body)).await.0, 200);
    flush(&otlp).await;
    let (_, _, text) = call(&app, get("/metrics")).await;
    let text = String::from_utf8(text.to_vec()).unwrap();
    assert!(
        text.lines().any(|l| l == "torclm_otlp_dropped_total 1"),
        "{text}"
    );
    assert_eq!(collector.spans().len(), taken + 1);
    shutdown(&otlp).await;
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn otlp_status_in_the_console_snapshot() {
    let (collector, addr) = Collector::start().await;
    let (served, otlp) = state(engine(fake(256), 64), |c| {
        c.console = Some(torclm_server::ConsoleSettings {
            port: None,
            key: None,
        });
    })
    .with_otlp(&settings(addr, false), tuning(), facts())
    .unwrap();
    let app = router(served);
    let (status, snap) = call_json(&app, get("/console/api/metrics-snapshot")).await;
    assert_eq!(status, 200, "{snap}");
    assert_eq!(snap["otlp"]["enabled"], true);
    // Scheme, host and port only.
    assert_eq!(snap["otlp"]["endpoint"], format!("http://{addr}"));
    assert_eq!(snap["otlp"]["dropped_total"], 0);
    drop(collector);
    shutdown(&otlp).await;
}
