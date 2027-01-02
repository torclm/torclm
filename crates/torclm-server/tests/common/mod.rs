//! Helpers of the server's tests: an engine over the paged fake, the app, requests, SSE parsing,
//! and the reply the fake gives.

// Each test file uses its own subset.
#![allow(dead_code)]

pub mod collector;

use std::path::PathBuf;
use std::sync::Arc;
use std::time::{Duration, Instant};

use axum::Router;
use axum::body::{Body, Bytes};
use axum::http::{HeaderMap, Request, StatusCode};
use http_body_util::BodyExt;
use serde_json::Value;
use torclm_api::{Message, RenderOptions};
use torclm_engine::testing::PagedFake;
use torclm_engine::{EngineConfig, EngineHandle, ROPE_AS_CONFIGURED, Step, prefix_root, spawn};
use torclm_server::{AppState, ServerConfig, TextSide, router};
use tower::ServiceExt;

/// The fixtures' vocabulary: 32 ids.
pub const VOCAB: usize = 32;

/// The name the tests serve the model as.
pub const SERVED: &str = "tiny-test-model";

pub fn fixtures() -> PathBuf {
    PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("tests/fixtures")
}

pub fn text() -> Arc<TextSide> {
    Arc::new(TextSide::open(&fixtures()).expect("the fixtures load"))
}

/// The engine's limits, with the prefix cache on, as `torclm serve` runs by default.
pub fn config(step_rows: usize) -> EngineConfig {
    EngineConfig {
        max_running: 4,
        step_rows,
        prefill_cap: step_rows.min(32),
        prompt_rows_alone: step_rows,
        control_capacity: 64,
        block_limit: None,
        prefix_cache: Some(prefix_root(
            "test fixtures",
            torclm_model::WeightFormat::Bf16,
            ROPE_AS_CONFIGURED,
            torclm_model::PrecisionConfig::default(),
            false,
        )),
        spec: None,
        events: None,
    }
}

/// An engine over `model`, whose steps hold `step_rows` rows.
pub fn engine<S: Step + Send + 'static>(model: S, step_rows: usize) -> EngineHandle {
    // The fake starts at once; a real model is spawned off the runtime (`torclm serve`).
    spawn(config(step_rows), move |inbox| inbox.run(model)).expect("the engine starts")
}

/// A paged fake with a context of `context` tokens and 4 contexts' worth of blocks.
pub fn fake(context: usize) -> PagedFake {
    PagedFake::new(VOCAB, context, 4 * context.div_ceil(16), 64)
}

pub fn state(engine: EngineHandle, configure: impl FnOnce(&mut ServerConfig)) -> AppState {
    let mut server = ServerConfig::new(SERVED);
    configure(&mut server);
    AppState::new(engine, text(), server, None, Vec::new())
}

pub fn app(engine: EngineHandle) -> Router {
    router(state(engine, |_| {}))
}

/// A user message.
pub fn user(content: &str) -> Value {
    serde_json::json!({"role": "user", "content": content})
}

/// `POST /v1/chat/completions` with `body` as JSON.
pub fn post(body: &Value) -> Request<Body> {
    Request::post("/v1/chat/completions")
        .header("host", "localhost:8000")
        .header("content-type", "application/json")
        .body(Body::from(body.to_string()))
        .unwrap()
}

pub fn get(path: &str) -> Request<Body> {
    Request::get(path)
        .header("host", "127.0.0.1:8000")
        .body(Body::empty())
        .unwrap()
}

/// Sends `request` to `app`; the status, headers and whole body.
pub async fn call(app: &Router, request: Request<Body>) -> (StatusCode, HeaderMap, Bytes) {
    let response = app.clone().oneshot(request).await.unwrap();
    let status = response.status();
    let headers = response.headers().clone();
    let body = tokio::time::timeout(PATIENCE, response.into_body().collect())
        .await
        .expect("the body ends")
        .unwrap()
        .to_bytes();
    (status, headers, body)
}

pub async fn call_json(app: &Router, request: Request<Body>) -> (StatusCode, Value) {
    let (status, _, body) = call(app, request).await;
    let value = serde_json::from_slice(&body)
        .unwrap_or_else(|e| panic!("not JSON ({e}): {}", String::from_utf8_lossy(&body)));
    (status, value)
}

/// The `data:` payloads of an SSE body, in order.
pub fn sse_data(body: &[u8]) -> Vec<String> {
    let text = std::str::from_utf8(body).expect("SSE is text");
    text.split("\n\n")
        // A keep-alive comment (`:`) carries no data.
        .filter(|event| event.lines().any(|line| line.starts_with("data: ")))
        .map(|event| {
            event
                .lines()
                .filter_map(|line| line.strip_prefix("data: "))
                .collect::<Vec<_>>()
                .join("\n")
        })
        .collect()
}

/// The prompt ids of `messages`, as the server renders them.
pub fn prompt_of(messages: &[(&str, &str)]) -> Vec<u32> {
    let messages: Vec<Message> = messages
        .iter()
        .map(|(role, content)| Message {
            role: role.to_string(),
            content: content.to_string(),
            reasoning_content: None,
            tool_calls: None,
        })
        .collect();
    let options = RenderOptions {
        add_generation_prompt: true,
        enable_thinking: None,
        tools: None,
    };
    text().prompt(&messages, &options).unwrap()
}

/// The `n` ids a greedy run of the paged fake gives after `prompt`.
pub fn greedy_ids(prompt: &[u32], n: usize) -> Vec<u32> {
    let fake = fake(1024);
    let mut tokens = prompt.to_vec();
    let mut out = Vec::new();
    for _ in 0..n {
        let id = fake.favoured(&tokens);
        tokens.push(id);
        out.push(id);
    }
    out
}

/// The text of `ids`, control tokens skipped.
pub fn decode(ids: &[u32]) -> String {
    text().tokenizer.decode(ids, true).unwrap()
}

pub const PATIENCE: Duration = Duration::from_secs(30);

/// Waits up to `limit` for `done`; whether it came.
pub async fn within(limit: Duration, mut done: impl FnMut() -> bool) -> bool {
    let start = Instant::now();
    while start.elapsed() < limit {
        if done() {
            return true;
        }
        tokio::time::sleep(Duration::from_millis(5)).await;
    }
    done()
}

/// Whether no block of the engine is held: every block free or cached, none leaked.
pub fn all_free(engine: &EngineHandle) -> bool {
    let stats = engine.stats();
    stats.total_blocks > 0
        && stats.referenced_blocks == 0
        && stats.free_blocks + stats.cached_blocks == stats.total_blocks
}
