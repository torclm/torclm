//! What a request writes to the logs: one line each, never the client's text or its key.

mod common;

use std::io;
use std::sync::{Arc, Mutex};

use axum::body::Body;
use axum::http::{Request, StatusCode};
use common::*;
use serde_json::json;
use tracing::Level;
use tracing_subscriber::fmt::MakeWriter;

/// Everything the subscriber writes.
#[derive(Clone, Default)]
struct Captured(Arc<Mutex<Vec<u8>>>);

impl io::Write for Captured {
    fn write(&mut self, buf: &[u8]) -> io::Result<usize> {
        self.0.lock().unwrap().extend_from_slice(buf);
        Ok(buf.len())
    }
    fn flush(&mut self) -> io::Result<()> {
        Ok(())
    }
}

impl<'a> MakeWriter<'a> for Captured {
    type Writer = Captured;
    fn make_writer(&'a self) -> Captured {
        self.clone()
    }
}

impl Captured {
    /// The lines written so far.
    fn lines(&self) -> Vec<String> {
        String::from_utf8(self.0.lock().unwrap().clone())
            .unwrap()
            .lines()
            .map(str::to_string)
            .collect()
    }
}

/// Logs at `level` into the returned capture, on this thread (the tests run on one).
fn capture(level: Level) -> (Captured, tracing::subscriber::DefaultGuard) {
    let captured = Captured::default();
    let subscriber = tracing_subscriber::fmt()
        .with_max_level(level)
        .with_ansi(false)
        .with_writer(captured.clone())
        .finish();
    (captured, tracing::subscriber::set_default(subscriber))
}

const MARKER: &str = "PLANTEDMARKER";

#[tokio::test]
async fn a_completion_writes_one_line_without_the_prompt() {
    let (logs, _guard) = capture(Level::INFO);
    let app = app(engine(fake(256), 64));
    let body = json!({"messages": [user(&format!("hello {MARKER}"))], "max_tokens": 3,
        "temperature": 0, "stop": [MARKER]});
    let (status, reply) = call_json(&app, post(&body)).await;
    assert_eq!(status, StatusCode::OK, "{reply}");
    let lines = logs.lines();
    assert_eq!(lines.len(), 1, "{lines:?}");
    let line = &lines[0];
    for field in [
        " INFO ",
        "method=POST",
        "path=/v1/chat/completions",
        "status=200",
        "stream=false",
        "prompt_tokens=",
        "cached=0",
        "completion_tokens=3",
        "ttft_ms=",
        "duration_ms=",
        "finish=length",
    ] {
        assert!(line.contains(field), "{field} missing from {line}");
    }
    assert!(!line.contains(MARKER), "{line}");
}

#[tokio::test]
async fn a_streamed_completion_writes_one_line_when_it_ends() {
    let (logs, _guard) = capture(Level::INFO);
    let app = app(engine(fake(256), 64));
    let body = json!({"messages": [user(&format!("hello {MARKER}"))], "max_tokens": 4,
        "temperature": 0, "stream": true});
    let (status, _, stream) = call(&app, post(&body)).await;
    assert_eq!(status, StatusCode::OK);
    assert!(sse_data(&stream).last().is_some_and(|d| d == "[DONE]"));
    let lines = logs.lines();
    assert_eq!(lines.len(), 1, "{lines:?}");
    for field in [
        "stream=true",
        "status=200",
        "completion_tokens=4",
        "finish=length",
    ] {
        assert!(
            lines[0].contains(field),
            "{field} missing from {}",
            lines[0]
        );
    }
    assert!(!lines[0].contains(MARKER));
}

#[tokio::test]
async fn a_refused_request_writes_a_line_without_token_fields_or_its_text() {
    let (logs, _guard) = capture(Level::INFO);
    let app = app(engine(fake(256), 64));
    let body = json!({"messages": [user(MARKER)], "temperature": 9});
    let (status, _) = call_json(&app, post(&body)).await;
    assert_eq!(status, StatusCode::BAD_REQUEST);
    let lines = logs.lines();
    assert_eq!(lines.len(), 1, "{lines:?}");
    assert!(lines[0].contains("status=400"));
    assert!(lines[0].contains("param=temperature"));
    assert!(!lines[0].contains("tokens="), "{}", lines[0]);
    assert!(!lines[0].contains(MARKER));
}

#[tokio::test]
async fn a_refused_key_writes_a_line_that_never_holds_the_key() {
    let (logs, _guard) = capture(Level::INFO);
    let router = torclm_server::router(state(engine(fake(256), 64), |c| {
        c.api_key = Some(format!("right-{MARKER}"));
    }));
    let request = Request::post("/v1/chat/completions")
        .header("host", "localhost:8000")
        .header("content-type", "application/json")
        .header("authorization", format!("Bearer wrong-{MARKER}"))
        .body(Body::from(json!({"messages": [user("hi")]}).to_string()))
        .unwrap();
    let (status, _) = call_json(&router, request).await;
    assert_eq!(status, StatusCode::UNAUTHORIZED);
    let lines = logs.lines();
    assert_eq!(lines.len(), 1, "{lines:?}");
    assert!(lines[0].contains("status=401"));
    assert!(lines[0].contains("path=/v1/chat/completions"));
    assert!(!lines[0].contains(MARKER), "{}", lines[0]);
}

#[tokio::test]
async fn an_unknown_route_is_logged_without_the_path_the_client_chose() {
    let (logs, _guard) = capture(Level::INFO);
    let app = app(engine(fake(256), 64));
    let (status, _) = call_json(&app, get(&format!("/{MARKER}?key={MARKER}"))).await;
    assert_eq!(status, StatusCode::NOT_FOUND);
    let lines = logs.lines();
    assert_eq!(lines.len(), 1, "{lines:?}");
    assert!(lines[0].contains("path=other") && lines[0].contains("status=404"));
    assert!(!lines[0].contains(MARKER));
}

#[tokio::test]
async fn health_is_logged_at_debug_only() {
    let app = app(engine(fake(256), 64));
    {
        let (logs, _guard) = capture(Level::INFO);
        let (status, _) = call_json(&app, get("/health")).await;
        assert_eq!(status, StatusCode::OK);
        assert!(logs.lines().is_empty(), "{:?}", logs.lines());
    }
    let (logs, _guard) = capture(Level::DEBUG);
    call_json(&app, get("/health")).await;
    let lines = logs.lines();
    assert_eq!(lines.len(), 1, "{lines:?}");
    assert!(lines[0].contains(" DEBUG ") && lines[0].contains("path=/health"));
}

#[tokio::test]
async fn the_model_list_is_one_info_line() {
    let (logs, _guard) = capture(Level::INFO);
    let app = app(engine(fake(256), 64));
    call_json(&app, get("/v1/models")).await;
    let lines = logs.lines();
    assert_eq!(lines.len(), 1, "{lines:?}");
    assert!(lines[0].contains("path=/v1/models") && lines[0].contains("status=200"));
}

#[tokio::test]
async fn a_warm_request_logs_what_the_prefix_cache_held() {
    let (logs, _guard) = capture(Level::INFO);
    let app = app(engine(fake(256), 64));
    let message = format!("{MARKER} a b c d e f g h i j k l m n o p q r s t u v w x y z");
    let body = json!({"messages": [user(&message)], "max_tokens": 2, "temperature": 0,
        "cache_salt": format!("salt-{MARKER}")});
    for _ in 0..2 {
        let (status, reply) = call_json(&app, post(&body)).await;
        assert_eq!(status, StatusCode::OK, "{reply}");
    }
    let prompt = prompt_of(&[("user", &message)]);
    let hit = (prompt.len() - 1) / 16 * 16;
    assert!(hit > 0, "a prompt of {} tokens", prompt.len());
    let lines = logs.lines();
    assert_eq!(lines.len(), 2, "{lines:?}");
    assert!(lines[0].contains(" cached=0 "), "{}", lines[0]);
    assert!(
        lines[1].contains(&format!(" cached={hit} ")),
        "{}",
        lines[1]
    );
    // Neither the prompt nor the salt.
    for line in &lines {
        assert!(!line.contains(MARKER), "{line}");
    }
}
