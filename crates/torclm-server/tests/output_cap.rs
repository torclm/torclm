//! The output cap (`max_new_tokens`) and the over-context refusal, over the paged fake.

mod common;

use axum::Router;
use axum::http::StatusCode;
use common::*;
use serde_json::{Value, json};
use torclm_server::router;

/// An app over a model of `context` tokens, with the cap `cap`.
fn capped(context: usize, cap: Option<usize>) -> Router {
    router(state(engine(fake(context), 64), |c| c.max_new_tokens = cap))
}

/// `(completion_tokens, finish_reason)` of a reply to `body`.
async fn run(app: &Router, body: Value) -> (u64, String) {
    let (status, reply) = call_json(app, post(&body)).await;
    assert_eq!(status, StatusCode::OK, "{reply}");
    (
        reply["usage"]["completion_tokens"].as_u64().unwrap(),
        reply["choices"][0]["finish_reason"]
            .as_str()
            .unwrap()
            .to_string(),
    )
}

fn ask(extra: Value) -> Value {
    let mut body = json!({"messages": [user("hello")], "temperature": 0});
    body.as_object_mut()
        .unwrap()
        .extend(extra.as_object().unwrap().clone());
    body
}

#[tokio::test]
async fn without_a_cap_the_request_decides_then_the_context() {
    let app = capped(64, None);
    assert_eq!(
        run(&app, ask(json!({"max_tokens": 3}))).await,
        (3, "length".into())
    );
    let prompt = prompt_of(&[("user", "hello")]).len() as u64;
    // No limit asked: the reply runs to the end of the context.
    assert_eq!(
        run(&app, ask(json!({}))).await,
        (64 - prompt, "length".into())
    );
    // More than the context leaves is clamped, not refused.
    assert_eq!(
        run(&app, ask(json!({"max_tokens": 5000}))).await,
        (64 - prompt, "length".into())
    );
}

#[tokio::test]
async fn the_cap_is_the_default_and_the_upper_bound() {
    let app = capped(256, Some(5));
    assert_eq!(run(&app, ask(json!({}))).await, (5, "length".into()));
    assert_eq!(
        run(&app, ask(json!({"max_tokens": 2}))).await,
        (2, "length".into())
    );
    assert_eq!(
        run(&app, ask(json!({"max_tokens": 50}))).await,
        (5, "length".into())
    );
    assert_eq!(
        run(
            &app,
            ask(json!({"max_completion_tokens": 50, "max_tokens": 3}))
        )
        .await,
        (5, "length".into())
    );
    assert_eq!(
        run(
            &app,
            ask(json!({"max_completion_tokens": 4, "max_tokens": 50}))
        )
        .await,
        (4, "length".into())
    );
}

#[tokio::test]
async fn a_cap_beyond_the_context_leaves_the_context() {
    let app = capped(64, Some(10_000));
    let prompt = prompt_of(&[("user", "hello")]).len() as u64;
    assert_eq!(
        run(&app, ask(json!({}))).await,
        (64 - prompt, "length".into())
    );
}

#[tokio::test]
async fn a_capped_stream_ends_with_length() {
    let app = capped(256, Some(4));
    let (status, _, raw) = call(&app, post(&ask(json!({"stream": true, "max_tokens": 40})))).await;
    assert_eq!(status, StatusCode::OK);
    let data = sse_data(&raw);
    let finishes: Vec<String> = data[..data.len() - 1]
        .iter()
        .filter_map(|d| {
            let chunk: Value = serde_json::from_str(d).unwrap();
            chunk["choices"][0]["finish_reason"]
                .as_str()
                .map(str::to_string)
        })
        .collect();
    assert_eq!(finishes, ["length"]);
}

const LONG: &str = "a b c d e f g h i j k l m n o p q r s t";

/// The exact error OpenAI sends and OpenCode compacts on.
fn assert_context_error(error: &Value, max: usize, tokens: usize) {
    assert_eq!(
        *error,
        json!({"message": format!(
            "This model's maximum context length is {max} tokens. However, your messages \
             resulted in {tokens} tokens. Please reduce the length of the messages."),
            "type": "invalid_request_error", "param": "messages",
            "code": "context_length_exceeded"})
    );
}

#[tokio::test]
async fn a_prompt_beyond_the_context_is_openais_context_length_exceeded() {
    let tokens = prompt_of(&[("user", LONG)]).len();
    let app = capped(16, Some(4));
    let (status, reply) = call_json(&app, post(&json!({"messages": [user(LONG)]}))).await;
    assert_eq!(status, StatusCode::BAD_REQUEST);
    assert_context_error(&reply["error"], 16, tokens);
}

#[tokio::test]
async fn a_streaming_request_is_refused_the_same_way_before_the_stream() {
    let tokens = prompt_of(&[("user", LONG)]).len();
    let app = capped(16, None);
    let (status, headers, body) = call(
        &app,
        post(&json!({"messages": [user(LONG)], "stream": true})),
    )
    .await;
    assert_eq!(status, StatusCode::BAD_REQUEST);
    assert_eq!(headers["content-type"], "application/json");
    let reply: Value = serde_json::from_slice(&body).unwrap();
    assert_context_error(&reply["error"], 16, tokens);
}

#[tokio::test]
async fn a_prompt_that_leaves_no_room_for_one_token_is_refused_too() {
    let tokens = prompt_of(&[("user", "hello")]).len();
    // The context is exactly the prompt: no position is left for a reply.
    let app = capped(tokens, None);
    let (status, reply) = call_json(&app, post(&ask(json!({"max_tokens": 1})))).await;
    assert_eq!(status, StatusCode::BAD_REQUEST);
    assert_context_error(&reply["error"], tokens, tokens);
    // One more position and it fits.
    let app = capped(tokens + 1, None);
    assert_eq!(run(&app, ask(json!({}))).await, (1, "length".into()));
}

#[tokio::test]
async fn a_prompt_that_fits_the_context_but_not_the_pool_names_the_pool() {
    // A context of 256 tokens over a pool of 2 blocks (32 tokens).
    let model = torclm_engine::testing::PagedFake::new(VOCAB, 256, 2, 64);
    let app = router(state(engine(model, 64), |_| {}));
    let long = LONG.repeat(2);
    let tokens = prompt_of(&[("user", long.as_str())]).len();
    assert!((32..256).contains(&tokens), "{tokens}");
    let (status, reply) = call_json(&app, post(&json!({"messages": [user(&long)]}))).await;
    assert_eq!(status, StatusCode::BAD_REQUEST);
    assert_context_error(&reply["error"], 32, tokens);
}
