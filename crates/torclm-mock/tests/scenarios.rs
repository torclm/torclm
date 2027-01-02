//! The mock engine's scenarios: every event each emits conforms to the spec (JSON Schemas,
//! envelope, order, sequence accounting), its description validates against the describe
//! schema, its metrics page is Prometheus text, and the slow-reader scenario gives a paused reader
//! `stream.gap` with the exact count.

#[path = "../../torclm-events/conformance/checker.rs"]
#[allow(dead_code)]
mod conformance;

use std::path::PathBuf;
use std::time::Duration;

use axum::Router;
use axum::body::Body;
use axum::http::{Request, StatusCode};
use conformance::{Checker, SseFrame, parse_sse};
use http_body_util::BodyExt;
use serde_json::Value;
use torclm_mock::{Mock, Scenario};
use tower::ServiceExt;

fn docs() -> PathBuf {
    PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("../../docs/spec")
}

fn get(path: &str) -> Request<Body> {
    Request::get(path).body(Body::empty()).unwrap()
}

/// Reads an event stream for `total`, pausing `pause` (not reading) after `hello`.
async fn record(app: &Router, total: Duration, pause: Duration) -> Vec<SseFrame> {
    let response = app.clone().oneshot(get("/v1/engine/events")).await.unwrap();
    assert_eq!(response.status(), StatusCode::OK);
    let mut body = response.into_body();
    let mut text = String::new();
    let first = body.frame().await.unwrap().unwrap().into_data().unwrap();
    text.push_str(std::str::from_utf8(&first).unwrap());
    tokio::time::sleep(pause).await;
    let deadline = tokio::time::Instant::now() + total;
    while let Ok(Some(Ok(frame))) = tokio::time::timeout_at(deadline, body.frame()).await {
        if let Ok(bytes) = frame.into_data() {
            text.push_str(std::str::from_utf8(&bytes).unwrap());
        }
    }
    // Only whole events: cut after the last blank line.
    let end = text.rfind("\n\n").map_or(0, |i| i + 2);
    parse_sse(&text[..end])
}

async fn play(name: &str, total: Duration, pause: Duration) -> (Router, Vec<SseFrame>) {
    let mock = Mock::new(Scenario::load(name).unwrap()).unwrap();
    let _engine = mock.run();
    let app = mock.router();
    let frames = record(&app, total, pause).await;
    (app, frames)
}

fn count(frames: &[SseFrame], event: &str) -> usize {
    frames.iter().filter(|f| f.event == event).count()
}

#[tokio::test]
async fn every_scenario_conforms() {
    let checker = Checker::load(&docs().join("events/v1")).unwrap();
    for name in Scenario::names() {
        let (_, frames) = play(name, Duration::from_millis(1500), Duration::ZERO).await;
        let errors = checker.check_stream(&frames, true);
        assert!(errors.is_empty(), "{name}: {errors:#?}");
        assert!(
            count(&frames, "request.admitted") > 0,
            "{name}: requests arrive"
        );
        assert!(count(&frames, "kv.blocks") > 0, "{name}: kv.blocks");
        match name {
            "eagle3" => assert!(count(&frames, "draft.verified") > 0, "drafts"),
            "busy" => {
                // The queue builds up: some requests wait in the snapshot of a later reader.
                assert!(count(&frames, "step.prompt") > 0);
            }
            _ => {}
        }
    }
}

#[tokio::test]
async fn busy_has_a_queue() {
    let mock = Mock::new(Scenario::load("busy").unwrap()).unwrap();
    let _engine = mock.run();
    tokio::time::sleep(Duration::from_millis(1500)).await;
    let frames = record(&mock.router(), Duration::from_millis(50), Duration::ZERO).await;
    let requests = frames[0].data["data"]["snapshot"]["requests"]
        .as_array()
        .unwrap()
        .clone();
    assert!(
        requests.iter().any(|r| r["phase"] == "waiting"),
        "{requests:#?}"
    );
}

#[tokio::test]
async fn slow_reader_gets_gap_exact_count() {
    let checker = Checker::load(&docs().join("events/v1")).unwrap();
    let (_, frames) = play(
        "slow-reader",
        Duration::from_millis(300),
        Duration::from_millis(1200),
    )
    .await;
    // `check_stream` holds the exact accounting: every number received or inside a gap, once.
    let errors = checker.check_stream(&frames, true);
    assert!(errors.is_empty(), "{errors:#?}");
    let lagged = frames
        .iter()
        .filter(|f| f.event == "stream.gap" && f.data["data"]["reason"] == "lagged")
        .count();
    assert!(lagged > 0, "a paused reader lags");
}

#[tokio::test]
async fn descriptions_validate_and_metrics_are_prometheus_text() {
    let text = std::fs::read_to_string(docs().join("describe/v1.schema.json")).unwrap();
    let schema: Value = serde_json::from_str(&text).unwrap();
    let validator = jsonschema::draft202012::new(&schema).unwrap();
    for name in Scenario::names() {
        let mock = Mock::new(Scenario::load(name).unwrap()).unwrap();
        let app = mock.router();
        let response = app
            .clone()
            .oneshot(get("/v1/engine/describe"))
            .await
            .unwrap();
        assert_eq!(response.status(), StatusCode::OK);
        let etag = response.headers()["etag"].clone();
        let body = response.into_body().collect().await.unwrap().to_bytes();
        let doc: Value = serde_json::from_slice(&body).unwrap();
        let errors: Vec<String> = validator.iter_errors(&doc).map(|e| e.to_string()).collect();
        assert!(errors.is_empty(), "{name}: {errors:#?}");
        let again = Request::get("/v1/engine/describe")
            .header("if-none-match", etag)
            .body(Body::empty())
            .unwrap();
        let response = app.clone().oneshot(again).await.unwrap();
        assert_eq!(response.status(), StatusCode::NOT_MODIFIED);

        let response = app.clone().oneshot(get("/metrics")).await.unwrap();
        let body = response.into_body().collect().await.unwrap().to_bytes();
        let text = std::str::from_utf8(&body).unwrap();
        for line in text.lines().filter(|l| !l.starts_with('#')) {
            let (series, value) = line.rsplit_once(' ').unwrap();
            assert!(series.starts_with("torclm_"), "{line}");
            assert!(value.parse::<f64>().is_ok(), "{line}");
        }
        assert!(text.contains("# TYPE torclm_events_dropped_total counter"));
    }
    assert!(
        Scenario::load("moe").unwrap().description().unwrap()["modules"][1]["layer_groups"][0]["mlp"]
            ["kind"]
            == "moe"
    );
}
