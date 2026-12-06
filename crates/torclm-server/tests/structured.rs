//! Reasoning and function calls in the replies, plain and streamed, over a fake model that says
//! exactly the ids a test scripts (the fixture vocabulary holds the four Qwen3 tags).

mod common;

use std::io;
use std::path::PathBuf;
use std::sync::{Arc, Mutex};

use axum::Router;
use axum::http::StatusCode;
use common::{call, call_json, engine, fake, post};
use serde_json::{Value, json};
use torclm_api::{Message, RenderOptions};
use torclm_engine::testing::PagedFake;
use torclm_engine::{EngineError, Step};
use torclm_model::StepBatch;
use torclm_server::{AppState, ServerConfig, TextSide, router};
use tracing::Level;
use tracing_subscriber::fmt::MakeWriter;

// The ids of tests/fixtures-structured/tokenizer.json. Joined for display, the pieces are
// separated by spaces.
const END: u32 = 3;
const THINK: u32 = 5;
const THINK_END: u32 = 6;
const CALL: u32 = 7;
const CALL_END: u32 = 8;
const PLAN: u32 = 10;
const ANSWER: u32 = 11;
const NOT_JSON: u32 = 18;
const NEWLINES: u32 = 20;
/// The body of a call to `get_weather` with `{"city": "Paris"}`.
const WEATHER_BODY: [u32; 5] = [12, 13, 14, 15, 16];
/// The body of a call to `get_time` with `{}`.
const TIME_BODY: [u32; 1] = [17];

fn weather() -> Vec<u32> {
    [&[CALL][..], &WEATHER_BODY, &[CALL_END]].concat()
}

fn time() -> Vec<u32> {
    [&[CALL][..], &TIME_BODY, &[CALL_END]].concat()
}

/// The paged fake, with its answers replaced by `script`, then the end-of-sequence id.
struct Scripted {
    inner: PagedFake,
    prompt_len: usize,
    script: Vec<u32>,
}

impl Step for Scripted {
    fn step(&mut self, batch: &StepBatch) -> Result<Vec<Vec<f32>>, EngineError> {
        let mut out = self.inner.step(batch)?;
        for (answer, &row) in out.iter_mut().zip(batch.logit_rows()) {
            let at = batch.rows()[row].position as usize + 1 - self.prompt_len;
            let id = self.script.get(at).copied().unwrap_or(END);
            answer.fill(0.0);
            answer[id as usize] = 1.0;
        }
        Ok(out)
    }
    fn capacity(&self) -> usize {
        self.inner.capacity()
    }
    fn max_rows(&self) -> usize {
        self.inner.max_rows()
    }
    fn pool_blocks(&self) -> usize {
        self.inner.pool_blocks()
    }
    fn vocab(&self) -> usize {
        self.inner.vocab()
    }
}

fn text() -> Arc<TextSide> {
    let dir = PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("tests/fixtures-structured");
    Arc::new(TextSide::open(&dir).expect("the fixtures load"))
}

/// The request body for one user message, with `extra` fields.
fn body(extra: Value) -> Value {
    let mut body = json!({"messages": [{"role": "user", "content": "hello"}],
        "temperature": 0, "max_tokens": 64});
    body.as_object_mut()
        .unwrap()
        .extend(extra.as_object().unwrap().clone());
    body
}

/// An app whose model says `script` to `request`.
fn app_saying(script: Vec<u32>, request: &Value) -> Router {
    app_with(script, request, fake(256))
}

/// The same, with a model that takes 5 ms a step (a reply a client can leave).
fn app_saying_slowly(script: Vec<u32>, request: &Value) -> Router {
    app_with(
        script,
        request,
        fake(256).with_delay(std::time::Duration::from_millis(5)),
    )
}

fn app_with(script: Vec<u32>, request: &Value, inner: PagedFake) -> Router {
    let text = text();
    let enable_thinking = request["chat_template_kwargs"]["enable_thinking"].as_bool();
    let messages = [Message {
        role: "user".into(),
        content: "hello".into(),
        reasoning_content: None,
        tool_calls: None,
    }];
    let prompt = text
        .prompt(
            &messages,
            &RenderOptions {
                add_generation_prompt: true,
                enable_thinking,
                tools: None,
            },
        )
        .unwrap();
    let model = Scripted {
        inner,
        prompt_len: prompt.len(),
        script,
    };
    let state = AppState::new(
        engine(model, 64),
        text,
        ServerConfig::new("tiny-test-model"),
        None,
        vec![END],
    );
    router(state)
}

fn tools() -> Value {
    json!([{"type": "function", "function": {"name": "get_weather",
        "description": "Weather", "parameters": {"type": "object", "properties": {}}}}])
}

/// The one message of a plain reply, and its finish reason.
async fn plain(script: Vec<u32>, request: Value) -> (Value, String) {
    let app = app_saying(script, &request);
    let (status, reply) = call_json(&app, post(&request)).await;
    assert_eq!(status, StatusCode::OK, "{reply}");
    let choice = &reply["choices"][0];
    (
        choice["message"].clone(),
        choice["finish_reason"].as_str().unwrap().to_string(),
    )
}

/// A streamed reply gathered: reasoning, content, the tool-call deltas, the finish reasons seen.
#[derive(Debug, Default)]
struct Streamed {
    reasoning: String,
    content: String,
    calls: Vec<Value>,
    finishes: Vec<String>,
    chunks: usize,
}

async fn streamed(script: Vec<u32>, mut request: Value) -> Streamed {
    request["stream"] = json!(true);
    let app = app_saying(script, &request);
    let (status, _, raw) = call(&app, post(&request)).await;
    assert_eq!(status, StatusCode::OK);
    let data = common::sse_data(&raw);
    assert_eq!(data.last().unwrap(), "[DONE]");
    let mut out = Streamed::default();
    for d in &data[..data.len() - 1] {
        let chunk: Value = serde_json::from_str(d).unwrap();
        out.chunks += 1;
        let choice = &chunk["choices"][0];
        let delta = &choice["delta"];
        if let Some(t) = delta["reasoning_content"].as_str() {
            out.reasoning.push_str(t);
        }
        if let Some(t) = delta["content"].as_str() {
            out.content.push_str(t);
        }
        if let Some(calls) = delta["tool_calls"].as_array() {
            out.calls.extend(calls.iter().cloned());
        }
        if let Some(f) = choice["finish_reason"].as_str() {
            out.finishes.push(f.to_string());
        }
    }
    out
}

#[tokio::test]
async fn reasoning_goes_to_reasoning_content_and_the_rest_to_content() {
    let script = vec![THINK, PLAN, THINK_END, ANSWER];
    let (message, finish) = plain(script.clone(), body(json!({}))).await;
    assert_eq!(message["reasoning_content"], " plan ");
    assert_eq!(message["content"], "answer");
    assert_eq!(message.get("tool_calls"), None);
    assert_eq!(finish, "stop");

    let streamed = streamed(script, body(json!({}))).await;
    assert_eq!(streamed.reasoning, " plan ");
    assert_eq!(streamed.content, "answer");
    assert!(streamed.calls.is_empty());
    assert_eq!(streamed.finishes, ["stop"]);
}

#[tokio::test]
async fn a_function_call_becomes_tool_calls() {
    let script = [&[THINK, PLAN, THINK_END][..], &weather()].concat();
    let request = body(json!({"tools": tools()}));
    let (message, finish) = plain(script.clone(), request.clone()).await;
    assert_eq!(message["reasoning_content"], " plan ");
    assert_eq!(message["content"], Value::Null);
    let calls = message["tool_calls"].as_array().unwrap();
    assert_eq!(calls.len(), 1);
    let id = calls[0]["id"].as_str().unwrap();
    assert!(id.starts_with("call_") && id.len() == 29, "{id}");
    assert!(id[5..].bytes().all(|b| b.is_ascii_alphanumeric()), "{id}");
    assert_eq!(calls[0]["type"], "function");
    assert_eq!(calls[0]["function"]["name"], "get_weather");
    assert_eq!(calls[0]["function"]["arguments"], r#"{"city":"Paris"}"#);
    assert_eq!(finish, "tool_calls");

    let streamed = streamed(script, request).await;
    assert_eq!(streamed.reasoning, " plan ");
    assert_eq!(streamed.content, "", "no tag in the content");
    assert_eq!(streamed.calls.len(), 1);
    let call = &streamed.calls[0];
    assert_eq!(call["index"], 0);
    assert!(call["id"].as_str().unwrap().starts_with("call_"));
    assert_eq!(call["type"], "function");
    assert_eq!(call["function"]["name"], "get_weather");
    assert_eq!(call["function"]["arguments"], r#"{"city":"Paris"}"#);
    assert_eq!(streamed.finishes, ["tool_calls"]);
}

#[tokio::test]
async fn two_calls_keep_their_order_and_get_their_own_ids() {
    let script = [weather(), time()].concat();
    let request = body(json!({"tools": tools()}));
    let (message, finish) = plain(script.clone(), request.clone()).await;
    let calls = message["tool_calls"].as_array().unwrap();
    let names: Vec<&str> = calls
        .iter()
        .map(|c| c["function"]["name"].as_str().unwrap())
        .collect();
    assert_eq!(names, ["get_weather", "get_time"]);
    assert_ne!(calls[0]["id"], calls[1]["id"]);
    assert_eq!(message["content"], Value::Null);
    assert_eq!(finish, "tool_calls");

    let streamed = streamed(script, request).await;
    let indexes: Vec<u64> = streamed
        .calls
        .iter()
        .map(|c| c["index"].as_u64().unwrap())
        .collect();
    assert_eq!(indexes, [0, 1]);
    assert_eq!(streamed.calls[1]["function"]["arguments"], "{}");
    assert_eq!(streamed.content, "");
}

#[tokio::test]
async fn without_tools_a_call_stays_text_and_reasoning_is_still_split() {
    let script = [&[THINK, PLAN, THINK_END][..], &weather()].concat();
    let (message, finish) = plain(script.clone(), body(json!({}))).await;
    assert_eq!(message["reasoning_content"], " plan ");
    assert_eq!(
        message["content"],
        r#"<tool_call> {"name": "get_weather", "arguments": {"city": "Paris"}} </tool_call>"#
    );
    assert_eq!(message.get("tool_calls"), None);
    assert_eq!(finish, "stop");
    let streamed = streamed(script, body(json!({}))).await;
    assert_eq!(streamed.content, message["content"].as_str().unwrap());
    assert!(streamed.calls.is_empty());
}

#[tokio::test]
async fn a_prompt_that_opens_the_reasoning_starts_the_reply_in_it() {
    // enable_thinking true: this fixture's template ends the prompt with an open <think>.
    let request = body(json!({"chat_template_kwargs": {"enable_thinking": true}}));
    let script = vec![PLAN, THINK_END, ANSWER];
    let (message, _) = plain(script.clone(), request.clone()).await;
    assert_eq!(message["reasoning_content"], "plan ");
    assert_eq!(message["content"], "answer");
    let streamed = streamed(script, request).await;
    assert_eq!(streamed.reasoning, "plan ");
    assert_eq!(streamed.content, "answer");
}

#[tokio::test]
async fn thinking_switched_off_gives_plain_content() {
    let request = body(json!({"chat_template_kwargs": {"enable_thinking": false}}));
    let script = vec![ANSWER, ANSWER];
    let (message, finish) = plain(script.clone(), request.clone()).await;
    assert_eq!(message["content"], "answer answer");
    assert_eq!(message.get("reasoning_content"), None);
    assert_eq!(finish, "stop");
    let streamed = streamed(script, request).await;
    assert_eq!(streamed.content, "answer answer");
    assert_eq!(streamed.reasoning, "");
}

#[tokio::test]
async fn a_call_that_is_not_valid_json_stays_content() {
    let script = vec![CALL, NOT_JSON, CALL_END];
    let request = body(json!({"tools": tools()}));
    let (message, finish) = plain(script.clone(), request.clone()).await;
    assert_eq!(message["content"], "<tool_call> not-json </tool_call>");
    assert_eq!(message.get("tool_calls"), None);
    assert_eq!(finish, "stop");
    let streamed = streamed(script, request).await;
    assert_eq!(streamed.content, "<tool_call> not-json </tool_call>");
    assert!(streamed.calls.is_empty());
    assert_eq!(streamed.finishes, ["stop"]);
}

#[tokio::test]
async fn a_call_cut_by_length_stays_content() {
    let script = weather();
    let request = body(json!({"tools": tools(), "max_tokens": 4}));
    let (message, finish) = plain(script.clone(), request.clone()).await;
    assert_eq!(
        message["content"],
        r#"<tool_call> {"name": "get_weather", "arguments":"#
    );
    assert_eq!(message.get("tool_calls"), None);
    assert_eq!(finish, "length");
    let streamed = streamed(script, request).await;
    assert_eq!(streamed.content, message["content"].as_str().unwrap());
    assert_eq!(streamed.finishes, ["length"]);
}

#[tokio::test]
async fn reasoning_cut_by_length_stays_reasoning() {
    let script = vec![THINK, PLAN, PLAN, PLAN];
    let request = body(json!({"max_tokens": 3}));
    let (message, finish) = plain(script.clone(), request.clone()).await;
    assert_eq!(message["reasoning_content"], " plan plan");
    assert_eq!(message["content"], "");
    assert_eq!(finish, "length");
    let streamed = streamed(script, request).await;
    assert_eq!(streamed.reasoning, " plan plan");
    assert_eq!(streamed.content, "");
    assert_eq!(streamed.finishes, ["length"]);
}

#[tokio::test]
async fn a_stop_string_acts_on_the_raw_text_and_the_rest_is_parsed() {
    // The stop string is inside the reasoning's text: the reply ends there, as reasoning.
    let request = body(json!({"stop": ["plan"]}));
    let (message, finish) = plain(vec![THINK, PLAN, THINK_END, ANSWER], request).await;
    // What is left of the reasoning is whitespace: absent.
    assert_eq!(message.get("reasoning_content"), None);
    assert_eq!(message["content"], "");
    assert_eq!(finish, "stop");
}

#[tokio::test]
async fn usage_counts_the_reasoning_tokens() {
    let app_request = body(json!({}));
    let app = app_saying(vec![THINK, PLAN, THINK_END, ANSWER], &app_request);
    let (_, reply) = call_json(&app, post(&app_request)).await;
    assert!(reply["usage"]["completion_tokens"].as_u64().unwrap() >= 4);
}

#[tokio::test]
async fn tool_choice_none_with_tools_is_still_refused() {
    let request = body(json!({"tools": tools(), "tool_choice": "none"}));
    let app = app_saying(vec![ANSWER], &request);
    let (status, reply) = call_json(&app, post(&request)).await;
    assert_eq!(status, StatusCode::BAD_REQUEST, "{reply}");
    assert_eq!(reply["error"]["param"], "tool_choice");
}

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

#[tokio::test]
async fn the_log_line_counts_calls_and_shows_no_text() {
    let logs = Captured::default();
    let subscriber = tracing_subscriber::fmt()
        .with_max_level(Level::INFO)
        .with_ansi(false)
        .with_writer(logs.clone())
        .finish();
    let _guard = tracing::subscriber::set_default(subscriber);
    let script = [&[THINK, PLAN, THINK_END][..], &weather(), &time()].concat();
    let request = body(json!({"tools": tools()}));
    let app = app_saying(script, &request);
    let (status, _) = call_json(&app, post(&request)).await;
    assert_eq!(status, StatusCode::OK);
    let text = String::from_utf8(logs.0.lock().unwrap().clone()).unwrap();
    let lines: Vec<&str> = text.lines().collect();
    assert_eq!(lines.len(), 1, "{lines:?}");
    assert!(lines[0].contains("tool_calls=2"), "{}", lines[0]);
    // The line's finish is the reply's finish_reason.
    assert!(lines[0].contains("finish=tool_calls"), "{}", lines[0]);
    for secret in ["get_weather", "Paris", "plan", "get_time"] {
        assert!(!lines[0].contains(secret), "{}", lines[0]);
    }
}

#[tokio::test]
async fn a_streamed_reply_with_calls_logs_finish_tool_calls() {
    let logs = Captured::default();
    let subscriber = tracing_subscriber::fmt()
        .with_max_level(Level::INFO)
        .with_ansi(false)
        .with_writer(logs.clone())
        .finish();
    let _guard = tracing::subscriber::set_default(subscriber);
    let request = body(json!({"tools": tools()}));
    let reply = streamed(weather(), request).await;
    assert_eq!(reply.finishes, ["tool_calls"]);
    let text = String::from_utf8(logs.0.lock().unwrap().clone()).unwrap();
    assert!(text.contains("finish=tool_calls"), "{text}");
}

#[tokio::test]
async fn no_calls_no_tool_calls_field_in_the_log() {
    let logs = Captured::default();
    let subscriber = tracing_subscriber::fmt()
        .with_max_level(Level::INFO)
        .with_ansi(false)
        .with_writer(logs.clone())
        .finish();
    let _guard = tracing::subscriber::set_default(subscriber);
    let request = body(json!({"tools": tools()}));
    let app = app_saying(vec![ANSWER], &request);
    let (status, _) = call_json(&app, post(&request)).await;
    assert_eq!(status, StatusCode::OK);
    let text = String::from_utf8(logs.0.lock().unwrap().clone()).unwrap();
    assert!(!text.contains("tool_calls"), "{text}");
}

#[tokio::test]
async fn whitespace_before_a_call_is_absent_in_both_shapes() {
    let script = [&[NEWLINES][..], &weather()].concat();
    let request = body(json!({"tools": tools()}));
    let (message, finish) = plain(script.clone(), request.clone()).await;
    assert_eq!(message["content"], Value::Null);
    assert_eq!(finish, "tool_calls");
    let first = streamed(script, request).await;
    assert_eq!(first.content, "");
    assert_eq!(first.calls.len(), 1);
    // Text before the call keeps its whitespace in both.
    let script = [&[ANSWER, NEWLINES][..], &weather()].concat();
    let request = body(json!({"tools": tools()}));
    let (message, _) = plain(script.clone(), request.clone()).await;
    let again = streamed(script, request).await;
    assert_eq!(message["content"], again.content.as_str());
    assert!(again.content.starts_with("answer"));
}

#[tokio::test]
async fn whitespace_only_reasoning_is_absent_in_both_shapes() {
    let script = vec![THINK, NEWLINES, THINK_END, NEWLINES, ANSWER];
    let (message, _) = plain(script.clone(), body(json!({}))).await;
    assert_eq!(message.get("reasoning_content"), None);
    assert_eq!(message["content"], "answer");
    let streamed = streamed(script, body(json!({}))).await;
    assert_eq!(streamed.reasoning, "");
    assert_eq!(streamed.content, "answer");
    // Cut inside whitespace-only reasoning: still absent.
    let request = body(json!({"max_tokens": 2}));
    let (message, _) = plain(vec![THINK, NEWLINES, ANSWER], request.clone()).await;
    assert_eq!(message.get("reasoning_content"), None);
}

#[tokio::test]
async fn a_client_that_leaves_after_a_call_still_has_it_counted_in_the_log() {
    let logs = Captured::default();
    let subscriber = tracing_subscriber::fmt()
        .with_max_level(Level::INFO)
        .with_ansi(false)
        .with_writer(logs.clone())
        .finish();
    let _guard = tracing::subscriber::set_default(subscriber);
    let mut request = body(json!({"tools": tools(), "max_tokens": 200}));
    request["stream"] = json!(true);
    let script = [weather(), vec![ANSWER; 150]].concat();
    let app = app_saying_slowly(script, &request);
    let response = tower::ServiceExt::oneshot(app, post(&request))
        .await
        .unwrap();
    let mut body = response.into_body();
    let mut seen = String::new();
    while !seen.contains("tool_calls") {
        let frame = http_body_util::BodyExt::frame(&mut body)
            .await
            .expect("the stream goes on")
            .unwrap();
        if let Some(data) = frame.data_ref() {
            seen.push_str(&String::from_utf8_lossy(data));
        }
    }
    drop(body);
    let end = std::time::Instant::now();
    let text = loop {
        let text = String::from_utf8(logs.0.lock().unwrap().clone()).unwrap();
        if text.contains("finish=") || end.elapsed() > std::time::Duration::from_secs(10) {
            break text;
        }
        tokio::time::sleep(std::time::Duration::from_millis(10)).await;
    };
    assert!(text.contains("finish=cancelled"), "{text}");
    assert!(text.contains("tool_calls=1"), "{text}");
}
