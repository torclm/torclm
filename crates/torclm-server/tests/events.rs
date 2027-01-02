//! `GET /v1/engine/events` (0.9.0 W17) over the paged fake: every event a scripted run emits
//! (greedy and sampled, n-gram and EAGLE-3 speculation on a fake draft head) validates against
//! the spec's JSON Schemas, envelope and data, in order per request; a reader that never reads
//! gets `stream.gap` with the exact count; the schemas' closed objects refuse planted text; the
//! route is off unless asked for, behind the key, capped in readers, and negotiates its version,
//! types and rate.

mod common;

#[path = "../../torclm-events/conformance/checker.rs"]
#[allow(dead_code)]
mod conformance;

use std::collections::HashMap;
use std::path::PathBuf;
use std::time::Duration;

use axum::Router;
use axum::body::Body;
use axum::http::{Request, StatusCode};
use http_body_util::BodyExt;
use serde_json::{Value, json};
use torclm_engine::spec::{DraftLimits, DraftPass};
use torclm_engine::testing::PagedFake;
use torclm_engine::{
    DraftWeights, EngineConfig, EngineError, EngineHandle, SpecConfig, Step, spawn,
};
use torclm_model::StepBatch;
use torclm_server::router;
use tower::ServiceExt;

use common::{call, call_json, fake, post, state, user};

/// An engine over `model` with its tap (a ring of `ring` events) and `spec`.
fn engine_with<S: Step + Send + 'static>(
    model: S,
    ring: usize,
    spec: Option<SpecConfig>,
) -> EngineHandle {
    let config = EngineConfig {
        events: Some(ring),
        spec,
        ..common::config(64)
    };
    spawn(config, move |inbox| inbox.run(model)).expect("the engine starts")
}

fn app_with(engine: EngineHandle, readers: usize, key: Option<&str>) -> Router {
    router(state(engine, |c| {
        c.events_max_readers = Some(readers);
        c.api_key = key.map(str::to_string);
    }))
}

fn events_request(query: &str) -> Request<Body> {
    Request::get(format!("/v1/engine/events{query}"))
        .header("host", "127.0.0.1:8000")
        .body(Body::empty())
        .unwrap()
}

/// One SSE event.
#[derive(Debug, Clone)]
struct Frame {
    event: String,
    id: String,
    data: Value,
}

/// An open event stream.
struct Stream {
    body: Body,
    buffer: String,
}

impl Stream {
    async fn open(app: &Router, request: Request<Body>) -> Stream {
        let response = app.clone().oneshot(request).await.unwrap();
        assert_eq!(response.status(), StatusCode::OK);
        let kind = response.headers()["content-type"]
            .to_str()
            .unwrap()
            .to_string();
        assert!(kind.starts_with("text/event-stream"), "{kind}");
        Stream {
            body: response.into_body(),
            buffer: String::new(),
        }
    }

    /// The frames that arrive until nothing comes for `quiet`.
    async fn read(&mut self, quiet: Duration) -> Vec<Frame> {
        let mut out = Vec::new();
        while let Ok(Some(Ok(frame))) = tokio::time::timeout(quiet, self.body.frame()).await {
            if let Ok(bytes) = frame.into_data() {
                self.buffer.push_str(std::str::from_utf8(&bytes).unwrap());
            }
            while let Some(end) = self.buffer.find("\n\n") {
                let block: String = self.buffer.drain(..end + 2).collect();
                let (mut event, mut id, mut data) = (String::new(), String::new(), String::new());
                for line in block.lines() {
                    if let Some(v) = line.strip_prefix("event: ") {
                        event = v.to_string();
                    } else if let Some(v) = line.strip_prefix("id: ") {
                        id = v.to_string();
                    } else if let Some(v) = line.strip_prefix("data: ") {
                        data.push_str(v);
                    }
                }
                if !data.is_empty() {
                    let data = serde_json::from_str(&data).expect("data is JSON");
                    out.push(Frame { event, id, data });
                }
            }
        }
        out
    }
}

fn spec_dir() -> PathBuf {
    PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("../../docs/spec/events/v1")
}

/// The schemas: the envelope's, and each type's by short type.
struct Schemas {
    envelope: jsonschema::Validator,
    types: HashMap<String, jsonschema::Validator>,
}

impl Schemas {
    fn load() -> Schemas {
        let read = |name: &str| -> Value {
            let text = std::fs::read_to_string(spec_dir().join(name)).unwrap();
            serde_json::from_str(&text).unwrap()
        };
        let compile = |v: &Value| jsonschema::draft202012::new(v).expect("a valid schema");
        let types = torclm_events::data::TYPES
            .iter()
            .map(|t| (t.to_string(), compile(&read(&format!("{t}.schema.json")))))
            .collect();
        Schemas {
            envelope: compile(&read("cloudevent.schema.json")),
            types,
        }
    }

    fn errors(&self, frame: &Frame) -> Vec<String> {
        let mut errors: Vec<String> = self
            .envelope
            .iter_errors(&frame.data)
            .map(|e| format!("envelope: {e} at {}", e.instance_path()))
            .collect();
        let kind = frame.data["type"].as_str().unwrap_or_default();
        let short = kind.strip_prefix("dev.torclm.engine.").unwrap_or(kind);
        assert_eq!(short, frame.event, "SSE event is the short type");
        let schema_url = frame.data["dataschema"].as_str().unwrap_or_default();
        assert!(schema_url.ends_with(&format!("/v1/{short}.schema.json")));
        match self.types.get(short) {
            Some(v) => errors.extend(
                v.iter_errors(&frame.data["data"])
                    .map(|e| format!("{short}: {e} at {}", e.instance_path())),
            ),
            None => errors.push(format!("no schema for {short}")),
        }
        errors
    }

    fn assert_valid(&self, frames: &[Frame]) {
        for f in frames {
            let errors = self.errors(f);
            assert!(errors.is_empty(), "{errors:#?}\n{:#}", f.data);
        }
    }
}

async fn chat(app: &Router, body: Value) -> (StatusCode, Value) {
    call_json(app, post(&body)).await
}

/// The paged fake with an EAGLE-3 draft head that always drafts id 0.
struct FakeEagle(PagedFake);

impl Step for FakeEagle {
    fn step(&mut self, batch: &StepBatch) -> Result<Vec<Vec<f32>>, EngineError> {
        self.0.step(batch)
    }
    fn capacity(&self) -> usize {
        self.0.capacity()
    }
    fn max_rows(&self) -> usize {
        self.0.max_rows()
    }
    fn pool_blocks(&self) -> usize {
        self.0.pool_blocks()
    }
    fn vocab(&self) -> usize {
        self.0.vocab()
    }
    fn draft_head(&self) -> Option<DraftLimits> {
        Some(DraftLimits { rows: 64, slots: 8 })
    }
    fn draft(&mut self, pass: &DraftPass) -> Result<Vec<Option<u32>>, EngineError> {
        Ok(vec![Some(0); pass.outs.len()])
    }
}

/// Runs a greedy and a sampled request with a reader open; returns the frames and the replies'
/// ids.
async fn scripted(engine: EngineHandle) -> (Vec<Frame>, Vec<String>) {
    let app = app_with(engine, 2, None);
    let mut stream = Stream::open(&app, events_request("")).await;
    let mut ids = Vec::new();
    for body in [
        json!({"model": "m", "messages": [user("hello there")], "max_tokens": 24, "temperature": 0}),
        json!({"model": "m", "messages": [user("a sampled one")], "max_tokens": 24,
               "temperature": 0.8, "seed": 5}),
    ] {
        let (status, reply) = chat(&app, body).await;
        assert_eq!(status, StatusCode::OK, "{reply}");
        ids.push(reply["id"].as_str().unwrap().to_string());
    }
    (stream.read(Duration::from_millis(400)).await, ids)
}

/// Per request: admitted, started, first token, finished, in that order, once each; the public
/// id the reply's.
fn assert_request_order(frames: &[Frame], ids: &[String]) {
    for id in ids {
        let kinds: Vec<&str> = frames
            .iter()
            .filter(|f| f.event.starts_with("request.") && f.data["data"]["req"] == id.as_str())
            .map(|f| f.event.as_str())
            .collect();
        assert_eq!(
            kinds,
            [
                "request.admitted",
                "request.started",
                "request.first_token",
                "request.finished"
            ],
            "{id}"
        );
    }
}

#[tokio::test]
async fn events_validate_against_schemas() {
    let schemas = Schemas::load();
    let runs = [
        ("plain", engine_with(fake(256), 4096, None)),
        (
            "ngram",
            engine_with(
                fake(256),
                4096,
                Some(SpecConfig::Ngram {
                    k: 3,
                    min: 2,
                    max: 4,
                }),
            ),
        ),
        (
            "eagle3",
            engine_with(
                FakeEagle(fake(256)),
                4096,
                Some(SpecConfig::Eagle3 {
                    model: "fake".to_string(),
                    k: 3,
                    draft_weights: DraftWeights::default(),
                }),
            ),
        ),
    ];
    for (name, engine) in runs {
        let (frames, ids) = scripted(engine).await;
        assert_eq!(frames[0].event, "hello", "{name}");
        schemas.assert_valid(&frames);
        assert_request_order(&frames, &ids);
        // Engine events' numbers follow hello's, contiguous (no reader filter, no loss).
        let first = frames[0].data["data"]["seq"].as_u64().unwrap();
        for (i, f) in frames[1..].iter().enumerate() {
            assert_eq!(
                f.data["data"]["seq"].as_u64(),
                Some(first + 1 + i as u64),
                "{name}"
            );
            let ce_id = f.data["id"].as_str().unwrap();
            assert!(
                f.id.ends_with(&format!(":{ce_id}")),
                "SSE id {} names {ce_id}",
                f.id
            );
        }
        if name != "plain" {
            let verified = frames
                .iter()
                .filter(|f| f.event == "draft.verified")
                .count();
            assert!(verified > 0, "{name}: drafts verified");
            let source = frames
                .iter()
                .find(|f| f.event == "draft.proposed")
                .map(|f| f.data["data"]["source"].clone());
            assert_eq!(source, Some(json!(name)));
        }
        // No text of the conversation, in any event.
        let all: String = frames.iter().map(|f| f.data.to_string()).collect();
        assert!(!all.contains("hello there") && !all.contains("sampled one"));
    }
}

/// Review Focus 6: a reader that stops reading loses events on its own side only, and is told
/// exactly how many: every engine number is either received or inside a gap, once.
#[tokio::test]
async fn events_slow_reader_gets_gap_exact_count() {
    let engine = engine_with(fake(512), 16, None);
    let app = app_with(engine.clone(), 2, None);
    let mut slow = Stream::open(&app, events_request("")).await;
    // Far more events than the ring (16) and the reader's buffer (256) hold.
    for i in 0..12 {
        let body = json!({"model": "m", "messages": [user(&format!("q{i}"))], "max_tokens": 40,
                          "temperature": 0});
        assert_eq!(chat(&app, body).await.0, StatusCode::OK);
    }
    let frames = slow.read(Duration::from_millis(400)).await;
    Schemas::load().assert_valid(&frames);
    let mut next = frames[0].data["data"]["seq"].as_u64().unwrap() + 1;
    let mut missed = 0;
    for f in &frames[1..] {
        let d = &f.data["data"];
        if f.event == "stream.gap" {
            assert_eq!(d["reason"], "lagged");
            assert_eq!(d["from_seq"].as_u64(), Some(next));
            let to = d["to_seq"].as_u64().unwrap();
            assert_eq!(d["missed"].as_u64(), Some(to + 1 - next));
            missed += to + 1 - next;
            next = to + 1;
        } else {
            assert_eq!(
                d["seq"].as_u64(),
                Some(next),
                "received in order after any gap"
            );
            next += 1;
        }
    }
    assert!(missed > 0, "the slow reader lost events");
    // A new reader's snapshot starts where the engine is: nothing was held back.
    let stats_seq = next - 1;
    let mut fresh = Stream::open(&app, events_request("")).await;
    let hello = &fresh.read(Duration::from_millis(100)).await[0];
    assert_eq!(hello.data["data"]["seq"].as_u64(), Some(stats_seq));
    assert_eq!(
        hello.data["data"]["snapshot"]["counters"]["requests_finished"],
        12
    );
}

/// Review Focus 7: the schemas' objects are closed, so a planted text field fails.
#[test]
fn events_schema_closed_objects_reject_text() {
    let schemas = Schemas::load();
    let admitted = json!({"seq": 1, "req": "chatcmpl-1", "gen_ai.request.model": "m",
                          "gen_ai.usage.input_tokens": 3});
    assert!(schemas.types["request.admitted"].is_valid(&admitted));
    for (kind, planted) in [
        ("request.admitted", json!({"gen_ai.prompt": "secret"})),
        ("request.finished", json!({"gen_ai.completion": "secret"})),
        ("step.decode", json!({"token_ids": [1, 2]})),
    ] {
        let mut doc = match kind {
            "request.admitted" => admitted.clone(),
            "request.finished" => json!({"seq": 2, "req": "r", "gen_ai.response.finish_reasons":
                ["stop"], "gen_ai.usage.output_tokens": 1, "duration_ms": 1.0}),
            _ => json!({"seq": 3, "step": 1, "dur_us": 5, "rows": 1, "step_rows": 1, "reqs": []}),
        };
        assert!(schemas.types[kind].is_valid(&doc), "{kind} unplanted");
        doc.as_object_mut()
            .unwrap()
            .extend(planted.as_object().unwrap().clone());
        assert!(
            !schemas.types[kind].is_valid(&doc),
            "{kind} with planted text"
        );
    }
    // A request's list items are closed too.
    let planted = json!({"seq": 3, "step": 1, "dur_us": 5, "rows": 1, "step_rows": 1,
                         "reqs": [{"req": "r", "tokens": 1, "text": "secret"}]});
    assert!(!schemas.types["step.decode"].is_valid(&planted));
}

#[tokio::test]
async fn events_off_unless_flag() {
    // The server flag alone: the engine has no tap.
    let app = app_with(common::engine(fake(256), 64), 2, None);
    assert_eq!(
        call(&app, events_request("")).await.0,
        StatusCode::NOT_FOUND
    );
    // The engine's tap alone: the server does not serve it.
    let app = router(state(engine_with(fake(256), 64, None), |_| {}));
    assert_eq!(
        call(&app, events_request("")).await.0,
        StatusCode::NOT_FOUND
    );
}

#[tokio::test]
async fn events_behind_key() {
    let app = app_with(engine_with(fake(256), 64, None), 2, Some("k-1"));
    assert_eq!(
        call(&app, events_request("")).await.0,
        StatusCode::UNAUTHORIZED
    );
    let request = Request::get("/v1/engine/events")
        .header("host", "127.0.0.1:8000")
        .header("authorization", "Bearer k-1")
        .body(Body::empty())
        .unwrap();
    let mut stream = Stream::open(&app, request).await;
    assert_eq!(
        stream.read(Duration::from_millis(100)).await[0].event,
        "hello"
    );
}

#[tokio::test]
async fn events_readers_cap_503() {
    let app = app_with(engine_with(fake(256), 64, None), 1, None);
    let first = Stream::open(&app, events_request("")).await;
    let (status, headers, _) = call(&app, events_request("")).await;
    assert_eq!(status, StatusCode::SERVICE_UNAVAILABLE);
    assert!(headers.contains_key("retry-after"));
    // The place is freed once the first reader leaves.
    drop(first);
    let mut freed = false;
    for _ in 0..100 {
        let response = app.clone().oneshot(events_request("")).await.unwrap();
        if response.status() == StatusCode::OK {
            freed = true;
            break;
        }
        tokio::time::sleep(Duration::from_millis(10)).await;
    }
    assert!(freed, "a reader's place comes back when it leaves");
}

#[tokio::test]
async fn events_version_negotiation_406() {
    let app = app_with(engine_with(fake(256), 64, None), 2, None);
    let request = Request::get("/v1/engine/events")
        .header("host", "127.0.0.1:8000")
        .header("accept", "text/event-stream; version=2")
        .body(Body::empty())
        .unwrap();
    let (status, body) = call_json(&app, request).await;
    assert_eq!(status, StatusCode::NOT_ACCEPTABLE);
    assert_eq!(body["spec_majors"], json!([1]));
    let request = Request::get("/v1/engine/events?v=1")
        .header("host", "127.0.0.1:8000")
        .header("accept", "text/event-stream; version=1")
        .body(Body::empty())
        .unwrap();
    let mut stream = Stream::open(&app, request).await;
    let hello = &stream.read(Duration::from_millis(100)).await[0];
    assert_eq!(hello.data["data"]["spec_version"], "1.0");
    assert_eq!(hello.data["data"]["server"]["spec_majors"], json!([1]));
}

#[tokio::test]
async fn events_handshake_grants_types_and_rate() {
    let app = app_with(engine_with(fake(256), 4096, None), 2, None);
    let mut stream = Stream::open(&app, events_request("?types=request&max_rate=1000000")).await;
    let body = json!({"model": "m", "messages": [user("hi")], "max_tokens": 8, "temperature": 0});
    assert_eq!(chat(&app, body).await.0, StatusCode::OK);
    let frames = stream.read(Duration::from_millis(300)).await;
    let granted = &frames[0].data["data"]["granted"];
    assert_eq!(
        granted["types"],
        json!([
            "hello",
            "request.admitted",
            "request.started",
            "request.first_token",
            "request.preempted",
            "request.finished",
            "stream.gap"
        ])
    );
    assert_eq!(granted["max_rate"], torclm_events::DEFAULT_MAX_RATE);
    assert!(frames[1..].iter().all(|f| f.event.starts_with("request.")));
    assert_eq!(frames.len(), 5, "hello and the request's four events");

    // A rate of 1 event a second thins the per-step events and says how many.
    let mut thin = Stream::open(&app, events_request("?types=step&max_rate=1")).await;
    let body = json!({"model": "m", "messages": [user("hi")], "max_tokens": 30, "temperature": 0});
    assert_eq!(chat(&app, body).await.0, StatusCode::OK);
    let mut frames = thin.read(Duration::from_millis(300)).await;
    assert_eq!(frames[0].data["data"]["granted"]["max_rate"], 1);
    // The thinned count is told before the next delivered step event, a second later.
    tokio::time::sleep(Duration::from_millis(1100)).await;
    let body =
        json!({"model": "m", "messages": [user("again")], "max_tokens": 2, "temperature": 0});
    assert_eq!(chat(&app, body).await.0, StatusCode::OK);
    frames.extend(thin.read(Duration::from_millis(300)).await);
    let gap = frames
        .iter()
        .find(|f| f.event == "stream.gap")
        .expect("a rate gap");
    assert_eq!(gap.data["data"]["reason"], "rate");
    assert!(gap.data["data"]["missed"].as_u64().unwrap() > 0);
}

#[tokio::test]
async fn events_resume_after_last_event_id_in_hello() {
    let app = app_with(engine_with(fake(256), 4096, None), 2, None);
    let body = json!({"model": "m", "messages": [user("hi")], "max_tokens": 4, "temperature": 0});
    let mut first = Stream::open(&app, events_request("")).await;
    assert_eq!(chat(&app, body.clone()).await.0, StatusCode::OK);
    let seen = first.read(Duration::from_millis(200)).await;
    let last_id = seen.last().unwrap().id.clone();
    let (instance, last) = last_id.rsplit_once(':').unwrap();
    let last: u64 = last.parse().unwrap();
    drop(first);
    // Another reader keeps the engine emitting while the first is away.
    let mut other = Stream::open(&app, events_request("")).await;
    assert_eq!(chat(&app, body).await.0, StatusCode::OK);
    other.read(Duration::from_millis(100)).await;
    drop(other);
    let request = Request::get("/v1/engine/events")
        .header("host", "127.0.0.1:8000")
        .header("last-event-id", last_id.clone())
        .body(Body::empty())
        .unwrap();
    let mut again = Stream::open(&app, request).await;
    let frames = again.read(Duration::from_millis(200)).await;
    let hello = &frames[0].data["data"];
    let hello_seq = hello["seq"].as_u64().unwrap();
    assert!(frames.iter().all(|f| f.event != "stream.gap"));
    assert_eq!(hello["resumed"]["from_seq"].as_u64(), Some(last + 1));
    assert_eq!(hello["resumed"]["to_seq"].as_u64(), Some(hello_seq));
    assert_eq!(hello["resumed"]["missed"].as_u64(), Some(hello_seq - last));
    drop(again);
    // An id from another instance (a restarted producer) resumes nothing: hello alone.
    let stale = Request::get("/v1/engine/events")
        .header("host", "127.0.0.1:8000")
        .header("last-event-id", format!("0000{instance}:{last}"))
        .body(Body::empty())
        .unwrap();
    let mut fresh = Stream::open(&app, stale).await;
    let only = fresh.read(Duration::from_millis(150)).await;
    assert!(
        only[0].data["data"].get("resumed").is_none(),
        "nothing resumed from a stale id"
    );
}

/// A reader whose filter matches nothing gives its place back as soon as its client leaves,
/// with the engine idle and under load.
#[tokio::test]
async fn events_filtered_reader_frees_its_slot_on_disconnect() {
    let app = app_with(engine_with(fake(256), 4096, None), 1, None);
    for busy in [false, true] {
        // The previous probe's place may take a moment to come back.
        for _ in 0..100 {
            if app
                .clone()
                .oneshot(events_request("?types=x"))
                .await
                .unwrap()
                .status()
                == StatusCode::OK
            {
                break;
            }
            tokio::time::sleep(Duration::from_millis(10)).await;
        }
        tokio::time::sleep(Duration::from_millis(50)).await;
        let mut quiet = Stream::open(&app, events_request("?types=nothing.matches")).await;
        assert_eq!(
            quiet.read(Duration::from_millis(100)).await[0].event,
            "hello"
        );
        drop(quiet);
        if busy {
            let body = json!({"model": "m", "messages": [user("load")], "max_tokens": 30,
                              "temperature": 0});
            assert_eq!(chat(&app, body).await.0, StatusCode::OK);
        }
        let mut ok = false;
        for _ in 0..100 {
            let response = app.clone().oneshot(events_request("")).await.unwrap();
            if response.status() == StatusCode::OK {
                ok = true;
                break;
            }
            tokio::time::sleep(Duration::from_millis(10)).await;
        }
        assert!(ok, "the place came back (busy: {busy})");
    }
}

/// A request whose handler is dropped while it waits for the engine (the client left) retires
/// its event-stream name: the map of live names does not grow.
#[tokio::test]
async fn events_names_retired_on_cancel() {
    let slow = fake(256).with_delay(Duration::from_millis(150));
    let state = state(engine_with(slow, 4096, None), |c| {
        c.events_max_readers = Some(2)
    });
    let app = router(state.clone());
    let long =
        json!({"model": "m", "messages": [user("long")], "max_tokens": 20, "temperature": 0});
    let busy = tokio::spawn({
        let app = app.clone();
        async move { call(&app, post(&long)).await.0 }
    });
    tokio::time::sleep(Duration::from_millis(50)).await;
    for i in 0..5 {
        let body = json!({"model": "m", "messages": [user(&format!("c{i}"))], "max_tokens": 4});
        let _ = tokio::time::timeout(Duration::from_millis(20), call(&app, post(&body))).await;
    }
    assert_eq!(busy.await.unwrap(), StatusCode::OK);
    assert!(
        common::within(Duration::from_secs(5), || state.event_names_live() == 0).await,
        "live names left: {}",
        state.event_names_live()
    );
}

/// Review I2: a reader thinned by its rate and then lagging in the ring gets its gaps in order
/// (the pending rate gap before the lagged one), and every number received or counted once.
#[tokio::test]
async fn events_gaps_in_order_under_thinning_and_lag() {
    let checker = conformance::Checker::load(&spec_dir()).unwrap();
    let app = app_with(engine_with(fake(512), 16, None), 2, None);
    let response = app
        .clone()
        .oneshot(events_request("?max_rate=3"))
        .await
        .unwrap();
    let mut body = response.into_body();
    let mut text = String::new();
    for i in 0..6 {
        let body = json!({"model": "m", "messages": [user(&format!("t{i}"))], "max_tokens": 30,
                          "temperature": 0});
        assert_eq!(chat(&app, body).await.0, StatusCode::OK);
    }
    while let Ok(Some(Ok(frame))) =
        tokio::time::timeout(Duration::from_millis(900), body.frame()).await
    {
        if let Ok(bytes) = frame.into_data() {
            text.push_str(std::str::from_utf8(&bytes).unwrap());
        }
    }
    let end = text.rfind("\n\n").map_or(0, |i| i + 2);
    let frames = conformance::parse_sse(&text[..end]);
    let errors = checker.check_stream(&frames, true);
    assert!(errors.is_empty(), "{errors:#?}");
    let reasons: Vec<_> = frames
        .iter()
        .filter(|f| f.event == "stream.gap")
        .map(|f| f.data["data"]["reason"].as_str().unwrap().to_string())
        .collect();
    assert!(reasons.iter().any(|r| r == "rate"), "{reasons:?}");
    // SSE ids only increase.
    let seqs: Vec<u64> = frames
        .iter()
        .map(|f| f.id.rsplit_once(':').unwrap().1.parse().unwrap())
        .collect();
    assert!(seqs.windows(2).all(|w| w[0] < w[1]), "{seqs:?}");
}
