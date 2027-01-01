//! `GET /metrics` against the paged fake: the names and types pinned, the counters of a scripted
//! run, open without the key but behind the `Host` check, OpenMetrics by `Accept`, and labels
//! that carry no text of a request's.
//!
//! With `TORCLM_METRICS_SAMPLE_DIR` set, the scripted run also writes its exposition there
//! (`metrics.prom`, `metrics.om`), for `promtool check metrics` in CI.

mod common;

use std::collections::BTreeMap;

use axum::Router;
use axum::body::Body;
use axum::http::{Request, StatusCode};
use common::*;
use serde_json::{Value, json};
use torclm_engine::EngineHandle;
use torclm_server::router;

/// Every family `/metrics` exposes, with its type, as the Prometheus text format names it (a
/// counter with its `_total`): the 0.10.0 design §5 list (vLLM's names with `torclm:`, and vLLM's
/// `e2e_request_latency_seconds`), our own, and the three of the 0.9.0 observability addendum.
const FAMILIES: [(&str, &str); 25] = [
    ("torclm:build_info", "gauge"),
    ("torclm:e2e_request_latency_seconds", "histogram"),
    ("torclm:events_dropped_total", "counter"),
    ("torclm:events_readers", "gauge"),
    ("torclm:generation_tokens_total", "counter"),
    ("torclm:inter_token_latency_seconds", "histogram"),
    ("torclm:iteration_tokens_total", "histogram"),
    ("torclm:kv_cache_usage_perc", "gauge"),
    ("torclm:num_preemptions_total", "counter"),
    ("torclm:num_requests_running", "gauge"),
    ("torclm:num_requests_waiting", "gauge"),
    ("torclm:otlp_dropped_total", "counter"),
    ("torclm:prefix_cache_hits_total", "counter"),
    ("torclm:prefix_cache_queries_total", "counter"),
    ("torclm:prompt_tokens_total", "counter"),
    ("torclm:request_decode_time_seconds", "histogram"),
    ("torclm:request_generation_tokens", "histogram"),
    ("torclm:request_inference_time_seconds", "histogram"),
    ("torclm:request_prefill_time_seconds", "histogram"),
    ("torclm:request_prompt_tokens", "histogram"),
    ("torclm:request_queue_time_seconds", "histogram"),
    ("torclm:request_success_total", "counter"),
    ("torclm:spec_accepted_tokens_total", "counter"),
    ("torclm:spec_draft_tokens_total", "counter"),
    ("torclm:time_to_first_token_seconds", "histogram"),
];

/// The 0.10.0 and 0.11.0 routes' metrics: not in 0.9.0.
const LATER: [&str; 3] = [
    "torclm:structured_requests",
    "torclm:grammar_compile_seconds",
    "torclm:requests_total",
];

fn scrape_request(accept: Option<&str>, host: &str) -> Request<Body> {
    let mut request = Request::get("/metrics").header("host", host);
    if let Some(accept) = accept {
        request = request.header("accept", accept);
    }
    request.body(Body::empty()).unwrap()
}

/// The exposition in the Prometheus text format.
async fn scrape(app: &Router) -> String {
    let (status, headers, body) = call(app, scrape_request(None, "127.0.0.1:8000")).await;
    assert_eq!(status, StatusCode::OK);
    assert_eq!(
        headers["content-type"],
        "text/plain; version=0.0.4; charset=utf-8"
    );
    String::from_utf8(body.to_vec()).unwrap()
}

/// `# TYPE` lines: family name to type.
fn types(text: &str) -> BTreeMap<String, String> {
    text.lines()
        .filter_map(|l| l.strip_prefix("# TYPE "))
        .map(|l| {
            let (name, kind) = l.split_once(' ').unwrap();
            (name.to_string(), kind.to_string())
        })
        .collect()
}

/// Samples: `name{labels}` (as written) to value.
fn samples(text: &str) -> BTreeMap<String, f64> {
    text.lines()
        .filter(|l| !l.starts_with('#') && !l.is_empty())
        .map(|l| {
            let (series, value) = l.rsplit_once(' ').unwrap();
            (series.to_string(), value.parse().unwrap())
        })
        .collect()
}

fn value(text: &str, series: &str) -> f64 {
    *samples(text)
        .get(series)
        .unwrap_or_else(|| panic!("no series {series} in:\n{text}"))
}

/// Label names and values of a series (`name{a="x",b="y"}`).
fn labels(series: &str) -> Vec<(String, String)> {
    let Some((_, rest)) = series.split_once('{') else {
        return Vec::new();
    };
    rest.trim_end_matches('}')
        .split("\",")
        .filter(|p| !p.is_empty())
        .map(|p| {
            let (k, v) = p.split_once('=').unwrap();
            (k.to_string(), v.trim_matches('"').to_string())
        })
        .collect()
}

/// Waits until the engine says it is idle (its counts are published after the last step).
async fn idle(engine: &EngineHandle) {
    assert!(
        within(PATIENCE, || {
            let s = engine.stats();
            s.running == 0 && s.waiting == 0 && all_free(engine)
        })
        .await
    );
}

#[tokio::test]
async fn metrics_names_and_types_pinned() {
    let app = app(engine(fake(256), 64));
    let got = types(&scrape(&app).await);
    let want: BTreeMap<String, String> = FAMILIES
        .iter()
        .map(|(n, k)| (n.to_string(), k.to_string()))
        .collect();
    assert_eq!(got, want);
    for later in LATER {
        assert!(
            !got.keys().any(|name| name.starts_with(later)),
            "{later} comes with a later release"
        );
    }
}

#[tokio::test]
async fn metrics_counters_match_scripted_run() {
    let engine = engine(fake(256), 64);
    let app = router(state(engine.clone(), |_| {}));
    let before = scrape(&app).await;
    for reason in ["stop", "length", "tool_calls", "error", "abort"] {
        let series = format!("torclm:request_success_total{{finished_reason=\"{reason}\"}}");
        assert_eq!(value(&before, &series), 0.0);
    }

    // Three replies that end on `max_tokens` (one streamed; the third repeats the first's
    // prompt, a prefix-cache hit when it spans a block), and one refusal, which counts nowhere.
    let runs = [
        ("hello a b c d e f g h i j k l m n o p q r s t", 5, false),
        ("hello c", 6, true),
        ("hello a b c d e f g h i j k l m n o p q r s t", 5, false),
    ];
    let (mut prompt_total, mut generated, mut cached) = (0usize, 0usize, 0usize);
    for (content, max_tokens, stream) in runs {
        let body = json!({"messages": [user(content)], "max_tokens": max_tokens,
            "temperature": 0, "stream": stream, "stream_options": {"include_usage": true}});
        let body = if stream {
            body
        } else {
            let mut b = body;
            b.as_object_mut().unwrap().remove("stream_options");
            b
        };
        let (status, _, raw) = call(&app, post(&body)).await;
        assert_eq!(status, StatusCode::OK);
        let usage: Value = if stream {
            let data = sse_data(&raw);
            serde_json::from_str(&data[data.len() - 2]).unwrap()
        } else {
            serde_json::from_slice(&raw).unwrap()
        };
        let usage = &usage["usage"];
        prompt_total += usage["prompt_tokens"].as_u64().unwrap() as usize;
        generated += usage["completion_tokens"].as_u64().unwrap() as usize;
        cached += usage["prompt_tokens_details"]["cached_tokens"]
            .as_u64()
            .unwrap() as usize;
    }
    let (status, _, _) = call(&app, post(&json!({"messages": [user("x")], "n": 2}))).await;
    assert_eq!(status, StatusCode::BAD_REQUEST);
    idle(&engine).await;
    assert_eq!(generated, 16);
    assert!(cached > 0, "the repeated prompt hits the prefix cache");

    let text = scrape(&app).await;
    let v = |series: &str| value(&text, series);
    assert_eq!(v("torclm:prompt_tokens_total"), prompt_total as f64);
    assert_eq!(v("torclm:generation_tokens_total"), generated as f64);
    assert_eq!(v("torclm:prefix_cache_queries_total"), prompt_total as f64);
    assert_eq!(v("torclm:prefix_cache_hits_total"), cached as f64);
    assert_eq!(
        v("torclm:request_success_total{finished_reason=\"length\"}"),
        3.0
    );
    for reason in ["stop", "tool_calls", "error", "abort"] {
        let series = format!("torclm:request_success_total{{finished_reason=\"{reason}\"}}");
        assert_eq!(v(&series), 0.0, "{reason}");
    }
    for family in [
        "time_to_first_token_seconds",
        "e2e_request_latency_seconds",
        "request_queue_time_seconds",
        "request_prefill_time_seconds",
        "request_decode_time_seconds",
        "request_inference_time_seconds",
        "request_prompt_tokens",
        "request_generation_tokens",
    ] {
        assert_eq!(v(&format!("torclm:{family}_count")), 3.0, "{family}");
    }
    assert_eq!(v("torclm:request_prompt_tokens_sum"), prompt_total as f64);
    assert_eq!(v("torclm:request_generation_tokens_sum"), generated as f64);
    // One gap a token after each reply's first.
    assert_eq!(
        v("torclm:inter_token_latency_seconds_count"),
        (generated - 3) as f64
    );
    assert_eq!(v("torclm:num_requests_running"), 0.0);
    assert_eq!(v("torclm:num_requests_waiting"), 0.0);
    assert_eq!(v("torclm:kv_cache_usage_perc"), 0.0);
    assert_eq!(v("torclm:num_preemptions_total"), 0.0);
    // The engine's steps and rows, as `EngineStats` counts them.
    let stats = engine.stats();
    assert_eq!(v("torclm:iteration_tokens_total_count"), stats.steps as f64);
    assert_eq!(v("torclm:iteration_tokens_total_sum"), stats.rows as f64);
    assert_eq!(
        v("torclm:iteration_tokens_total_bucket{le=\"+Inf\"}"),
        stats.steps as f64
    );
    assert_eq!(v("torclm:spec_draft_tokens_total"), 0.0);
    assert_eq!(v("torclm:events_readers"), 0.0);

    if let Some(dir) = std::env::var_os("TORCLM_METRICS_SAMPLE_DIR") {
        let dir = std::path::PathBuf::from(dir);
        std::fs::create_dir_all(&dir).unwrap();
        std::fs::write(dir.join("metrics.prom"), &text).unwrap();
        let (_, _, om) = call(
            &app,
            scrape_request(Some("application/openmetrics-text"), "127.0.0.1:8000"),
        )
        .await;
        std::fs::write(dir.join("metrics.om"), &om).unwrap();
    }
}

#[tokio::test]
async fn metrics_gauges_follow_the_engine_while_a_reply_runs() {
    let engine = engine(fake(256), 64);
    let app = router(state(engine.clone(), |_| {}));
    let body = json!({"messages": [user("hello")], "max_tokens": 200, "temperature": 0,
        "stream": true});
    let response = tower::ServiceExt::oneshot(app.clone(), post(&body))
        .await
        .unwrap();
    assert_eq!(response.status(), StatusCode::OK);
    assert!(within(PATIENCE, || engine.stats().running == 1).await);
    let text = scrape(&app).await;
    let stats = engine.stats();
    assert_eq!(value(&text, "torclm:num_requests_running"), 1.0);
    let usage = value(&text, "torclm:kv_cache_usage_perc");
    assert!(usage > 0.0 && usage <= 1.0, "{usage}");
    assert!(stats.referenced_blocks > 0);
    // The client goes away: the request is aborted and counted so.
    drop(response);
    idle(&engine).await;
    let text = scrape(&app).await;
    assert_eq!(
        value(
            &text,
            "torclm:request_success_total{finished_reason=\"abort\"}"
        ),
        1.0
    );
    assert_eq!(value(&text, "torclm:num_requests_running"), 0.0);
}

#[tokio::test]
async fn metrics_open_without_key() {
    let app = router(state(engine(fake(256), 64), |c| {
        c.api_key = Some("sk-test-key".to_string());
    }));
    let (status, _, _) = call(&app, scrape_request(None, "localhost:8000")).await;
    assert_eq!(status, StatusCode::OK, "open without the key");
    let (status, _, _) = call(&app, get("/v1/models")).await;
    assert_eq!(status, StatusCode::UNAUTHORIZED, "the API still needs it");
    let (status, _, _) = call(&app, scrape_request(None, "attacker.example")).await;
    assert_eq!(status, StatusCode::FORBIDDEN, "behind the Host check");
}

#[tokio::test]
async fn metrics_accept_openmetrics() {
    let app = app(engine(fake(256), 64));
    let (status, headers, body) = call(
        &app,
        scrape_request(
            Some("application/openmetrics-text;version=1.0.0;q=0.5,text/plain;version=0.0.4;q=0.4"),
            "127.0.0.1:8000",
        ),
    )
    .await;
    assert_eq!(status, StatusCode::OK);
    assert_eq!(
        headers["content-type"],
        "application/openmetrics-text; version=1.0.0; charset=utf-8"
    );
    let text = String::from_utf8(body.to_vec()).unwrap();
    assert!(text.ends_with("# EOF\n"));
    // OpenMetrics names a counter's family without `_total`, its sample with it.
    assert!(text.contains("# TYPE torclm:generation_tokens counter\n"));
    assert!(text.contains("\ntorclm:generation_tokens_total 0\n"));
    let plain = scrape(&app).await;
    assert!(!plain.contains("# EOF"));
}

#[tokio::test]
async fn metrics_labels_typed_no_string_labels() {
    let engine = engine(fake(256), 64);
    let app = router(state(engine.clone(), |_| {}));
    // A request whose text, model and stop string a label could leak if one carried text.
    let body = json!({"model": "SECRETMODEL", "messages": [user("hello SECRETWORD")],
        "max_tokens": 4, "temperature": 0, "stop": ["SECRETSTOP"]});
    let (status, _) = call_json(&app, post(&body)).await;
    assert_eq!(status, StatusCode::OK);
    idle(&engine).await;
    for text in [
        scrape(&app).await,
        String::from_utf8(
            call(
                &app,
                scrape_request(Some("application/openmetrics-text"), "127.0.0.1:8000"),
            )
            .await
            .2
            .to_vec(),
        )
        .unwrap(),
    ] {
        assert!(!text.contains("SECRET"), "{text}");
        for series in samples(&text).keys() {
            let name = series.split('{').next().unwrap();
            for (key, value) in labels(series) {
                if name == "torclm:build_info" {
                    assert!(["version", "commit", "model", "precision"].contains(&key.as_str()));
                    continue;
                }
                match key.as_str() {
                    "le" => assert!(value == "+Inf" || value.parse::<f64>().is_ok(), "{series}"),
                    "finished_reason" => assert!(
                        ["stop", "length", "tool_calls", "error", "abort"]
                            .contains(&value.as_str()),
                        "{series}"
                    ),
                    _ => panic!("a label outside the typed sets: {series}"),
                }
            }
        }
        // The one string-valued series: the operator's values, not a request's.
        assert!(text.contains(&format!(
            "torclm:build_info{{version=\"{}\",commit=\"unknown\",model=\"{SERVED}\",precision=\"unknown\"}} 1",
            env!("CARGO_PKG_VERSION")
        )));
    }
}
