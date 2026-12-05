//! The server against the paged fake: response shapes, streaming, cancellation when a client
//! goes away or a stop string completes, refusals in OpenAI's shape, the key, the body limit,
//! and failures that end every stream and turn `/health` to 503.

mod common;

use std::io::{Read, Write};
use std::net::{Ipv4Addr, TcpStream};
use std::time::Duration;

use axum::http::StatusCode;
use common::*;
use serde_json::{Value, json};
use torclm_engine::{EngineError, Step};
use torclm_model::StepBatch;
use torclm_server::{ServerConfig, router, serve};

#[tokio::test]
async fn chat_completion_non_stream_shape() {
    let app = app(engine(fake(256), 64));
    let body = json!({"model": "what-the-client-says", "messages": [user("hello a b")],
        "max_tokens": 5, "temperature": 0});
    let (status, reply) = call_json(&app, post(&body)).await;
    assert_eq!(status, StatusCode::OK, "{reply}");
    let prompt = prompt_of(&[("user", "hello a b")]);
    let ids = greedy_ids(&prompt, 5);
    assert_eq!(reply["object"], "chat.completion");
    assert!(reply["id"].as_str().unwrap().starts_with("chatcmpl-"));
    assert_eq!(reply["id"].as_str().unwrap().len(), "chatcmpl-".len() + 32);
    assert!(reply["created"].as_u64().unwrap() > 0);
    assert_eq!(reply["model"], SERVED, "the served name, not the client's");
    let choice = &reply["choices"][0];
    assert_eq!(reply["choices"].as_array().unwrap().len(), 1);
    assert_eq!(choice["index"], 0);
    assert_eq!(choice["message"]["role"], "assistant");
    assert_eq!(choice["message"]["content"], decode(&ids));
    assert_eq!(choice["finish_reason"], "length");
    assert_eq!(choice["logprobs"], Value::Null);
    assert_eq!(
        reply["usage"],
        json!({"prompt_tokens": prompt.len(), "completion_tokens": 5,
            "total_tokens": prompt.len() + 5, "prompt_tokens_details": {"cached_tokens": 0}})
    );
}

#[tokio::test]
async fn stream_chunks_shape_and_done() {
    let app = app(engine(fake(256), 64));
    let body = json!({"messages": [user("hello c")], "max_tokens": 6, "temperature": 0,
        "stream": true, "stream_options": {"include_usage": true}});
    let (status, headers, raw) = call(&app, post(&body)).await;
    assert_eq!(status, StatusCode::OK);
    assert_eq!(headers["content-type"], "text/event-stream");
    let data = sse_data(&raw);
    assert_eq!(data.last().unwrap(), "[DONE]");
    let chunks: Vec<Value> = data[..data.len() - 1]
        .iter()
        .map(|d| serde_json::from_str(d).unwrap())
        .collect();
    let id = chunks[0]["id"].as_str().unwrap();
    for chunk in &chunks {
        assert_eq!(chunk["object"], "chat.completion.chunk");
        assert_eq!(chunk["id"], id, "one id for the whole reply");
        assert_eq!(chunk["model"], SERVED);
    }
    assert_eq!(
        chunks[0]["choices"][0]["delta"],
        json!({"role": "assistant", "content": ""})
    );
    let (usage, rest) = chunks.split_last().unwrap();
    let (last, middle) = rest.split_last().unwrap();
    assert_eq!(last["choices"][0]["delta"], json!({}));
    assert_eq!(last["choices"][0]["finish_reason"], "length");
    assert_eq!(usage["choices"], json!([]));
    let prompt = prompt_of(&[("user", "hello c")]);
    assert_eq!(
        usage["usage"],
        json!({"prompt_tokens": prompt.len(), "completion_tokens": 6,
            "total_tokens": prompt.len() + 6, "prompt_tokens_details": {"cached_tokens": 0}})
    );
    let text: String = middle[1..]
        .iter()
        .map(|c| {
            assert_eq!(c["choices"][0]["finish_reason"], Value::Null);
            c["choices"][0]["delta"]["content"]
                .as_str()
                .unwrap()
                .to_string()
        })
        .collect();
    assert_eq!(text, decode(&greedy_ids(&prompt, 6)));
}

/// A server on a real socket at 127.0.0.1; its address.
async fn listen(state: torclm_server::AppState) -> std::net::SocketAddr {
    let listener = tokio::net::TcpListener::bind((Ipv4Addr::LOCALHOST, 0))
        .await
        .unwrap();
    let addr = listener.local_addr().unwrap();
    tokio::spawn(serve(listener, state, std::future::pending()));
    addr
}

/// Sends `body` over a raw connection; reads until `until` appears in what came back.
fn raw_request(addr: std::net::SocketAddr, body: &Value, until: &str) -> TcpStream {
    let mut socket = TcpStream::connect(addr).unwrap();
    socket
        .set_read_timeout(Some(Duration::from_secs(10)))
        .unwrap();
    let body = body.to_string();
    write!(
        socket,
        "POST /v1/chat/completions HTTP/1.1\r\nhost: localhost\r\ncontent-type: \
         application/json\r\ncontent-length: {}\r\n\r\n{body}",
        body.len()
    )
    .unwrap();
    let mut seen = Vec::new();
    let mut buf = [0u8; 4096];
    while !String::from_utf8_lossy(&seen).contains(until) {
        let n = socket.read(&mut buf).unwrap();
        assert!(n > 0, "closed early: {}", String::from_utf8_lossy(&seen));
        seen.extend_from_slice(&buf[..n]);
    }
    socket
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn disconnect_cancels() {
    // A reply that would run for seconds: no max_tokens, a context of 1,024, a step every 5 ms.
    let engine = engine(fake(1024).with_delay(Duration::from_millis(5)), 64);
    let addr = listen(state(engine.clone(), |_| {})).await;
    let body = json!({"messages": [user("hello d")], "stream": true, "temperature": 0});
    let socket = tokio::task::spawn_blocking(move || raw_request(addr, &body, "data: "))
        .await
        .unwrap();
    assert!(
        within(Duration::from_secs(1), || !all_free(&engine)).await,
        "the request holds blocks while it runs"
    );
    drop(socket);
    assert!(
        within(Duration::from_secs(1), || all_free(&engine)).await,
        "blocks still held 1 s after the client left: {:?}",
        engine.stats()
    );
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn disconnect_cancels_a_whole_reply() {
    let engine = engine(fake(1024).with_delay(Duration::from_millis(5)), 64);
    let addr = listen(state(engine.clone(), |_| {})).await;
    let body = json!({"messages": [user("hello d")], "temperature": 0});
    let socket = tokio::task::spawn_blocking(move || {
        let mut socket = raw_request(addr, &body, "");
        socket.flush().unwrap();
        socket
    })
    .await
    .unwrap();
    assert!(
        within(Duration::from_secs(1), || !all_free(&engine)).await,
        "the request never started"
    );
    drop(socket);
    assert!(
        within(Duration::from_secs(1), || all_free(&engine)).await,
        "blocks still held 1 s after the client left: {:?}",
        engine.stats()
    );
}

/// `call_json`'s error body: status, `type`, `param`.
async fn refused(app: &axum::Router, body: &Value) -> (StatusCode, Value) {
    let (status, reply) = call_json(app, post(body)).await;
    assert_eq!(reply["error"]["type"], "invalid_request_error", "{reply}");
    (status, reply["error"].clone())
}

#[tokio::test]
async fn unsupported_parameter_is_400() {
    let app = app(engine(fake(256), 64));
    let (status, error) = refused(&app, &json!({"messages": [user("a")], "n": 2})).await;
    assert_eq!(status, StatusCode::BAD_REQUEST);
    assert_eq!(error["param"], "n");
    let (status, error) = refused(&app, &json!({"messages": [user("a")], "temperature": 3})).await;
    assert_eq!(status, StatusCode::BAD_REQUEST);
    assert_eq!(error["param"], "temperature");
}

#[tokio::test]
async fn prompt_beyond_context_is_400() {
    let app = app(engine(fake(16), 64));
    let long = "a b c d e f g h i j k l m n o p q r s t";
    let tokens = prompt_of(&[("user", long)]).len();
    let (status, error) = refused(&app, &json!({"messages": [user(long)]})).await;
    assert_eq!(status, StatusCode::BAD_REQUEST);
    assert_eq!(error["param"], "messages");
    let message = error["message"].as_str().unwrap();
    assert!(message.contains(&tokens.to_string()), "{message}");
    assert!(message.contains("16"), "{message}");
}

#[tokio::test]
async fn template_error_is_400_naming_messages() {
    let app = app(engine(fake(256), 64));
    let body = json!({"messages": [user("a"), {"role": "tool", "content": "b"}]});
    let (status, error) = refused(&app, &body).await;
    assert_eq!(status, StatusCode::BAD_REQUEST);
    assert_eq!(error["param"], "messages");
}

#[tokio::test]
async fn body_limit_is_413() {
    let app = router(state(engine(fake(256), 64), |c| c.body_limit = 1024));
    let body = json!({"messages": [user(&"a ".repeat(1000))]});
    let (status, reply) = call_json(&app, post(&body)).await;
    assert_eq!(status, StatusCode::PAYLOAD_TOO_LARGE);
    assert_eq!(reply["error"]["type"], "invalid_request_error");
    assert_eq!(reply["error"]["code"], "request_too_large");
    assert!(reply["error"]["message"].as_str().unwrap().contains("1024"));
}

#[tokio::test]
async fn json_content_type_is_required() {
    let app = app(engine(fake(256), 64));
    let request = axum::http::Request::post("/v1/chat/completions")
        .header("host", "localhost")
        .header("content-type", "text/plain")
        .body(axum::body::Body::from(
            json!({"messages": [user("a")]}).to_string(),
        ))
        .unwrap();
    let (status, reply) = call_json(&app, request).await;
    assert_eq!(status, StatusCode::UNSUPPORTED_MEDIA_TYPE);
    assert_eq!(reply["error"]["type"], "invalid_request_error");
}

#[tokio::test]
async fn api_key_required_when_set() {
    let app = router(state(engine(fake(256), 64), |c| {
        c.api_key = Some("test-key-1".to_string());
    }));
    let body = json!({"messages": [user("a")], "max_tokens": 1});
    let (status, headers, raw) = call(&app, post(&body)).await;
    assert_eq!(status, StatusCode::UNAUTHORIZED);
    assert_eq!(headers["www-authenticate"], "Bearer");
    let reply: Value = serde_json::from_slice(&raw).unwrap();
    assert_eq!(reply["error"]["code"], "invalid_api_key");
    let with = |key: &str| {
        let mut request = post(&body);
        request
            .headers_mut()
            .insert("authorization", format!("Bearer {key}").parse().unwrap());
        request
    };
    assert_eq!(call(&app, with("wrong")).await.0, StatusCode::UNAUTHORIZED);
    assert_eq!(call(&app, with("test-key-1")).await.0, StatusCode::OK);
    assert_eq!(
        call(&app, get("/v1/models")).await.0,
        StatusCode::UNAUTHORIZED
    );
    assert_eq!(call(&app, get("/health")).await.0, StatusCode::OK);
}

#[tokio::test]
async fn binds_localhost_by_default() {
    let config = ServerConfig::new(SERVED);
    assert_eq!(config.host, Ipv4Addr::LOCALHOST);
    assert_eq!(config.port, 8000);
    assert_eq!(config.api_key, None);
    assert_eq!(config.body_limit, 2 << 20);
    assert_eq!(config.max_connections, 128);
    assert!(config.prompt_workers >= 1);
    let listener = tokio::net::TcpListener::bind((config.host, 0))
        .await
        .unwrap();
    assert!(listener.local_addr().unwrap().ip().is_loopback());
    assert!(!format!("{config:?}").contains("key-text"));
    let keyed = ServerConfig {
        api_key: Some("key-text".to_string()),
        ..config
    };
    assert!(
        !format!("{keyed:?}").contains("key-text"),
        "Debug hides the key"
    );
}

#[tokio::test]
async fn health_503_after_device_error() {
    let engine = engine(fake(256).failing_at(1), 64);
    let app = app(engine);
    assert_eq!(call(&app, get("/health")).await.0, StatusCode::OK);
    let (status, reply) = call_json(&app, post(&json!({"messages": [user("a")]}))).await;
    assert_eq!(status, StatusCode::INTERNAL_SERVER_ERROR);
    assert_eq!(reply["error"]["type"], "server_error");
    let (status, reply) = call_json(&app, get("/health")).await;
    assert_eq!(status, StatusCode::SERVICE_UNAVAILABLE);
    assert_eq!(reply["status"], "failed");
    // A new request is refused before it reaches the engine.
    let (status, _) = call_json(&app, post(&json!({"messages": [user("a")]}))).await;
    assert_eq!(status, StatusCode::SERVICE_UNAVAILABLE);
}

#[tokio::test]
async fn stream_ends_with_error_event() {
    let app = app(engine(fake(256).failing_at(3), 64));
    let body = json!({"messages": [user("a")], "stream": true, "temperature": 0});
    let (status, _, raw) = call(&app, post(&body)).await;
    assert_eq!(status, StatusCode::OK, "the stream had started");
    let data = sse_data(&raw);
    assert!(!data.contains(&"[DONE]".to_string()), "{data:?}");
    let last: Value = serde_json::from_str(data.last().unwrap()).unwrap();
    assert_eq!(last["error"]["type"], "server_error", "{last}");
    assert!(
        last["error"]["message"]
            .as_str()
            .unwrap()
            .contains("planted")
    );
    assert_eq!(
        call(&app, get("/health")).await.0,
        StatusCode::SERVICE_UNAVAILABLE
    );
}

/// A model whose step panics: the engine thread dies without ending its requests' streams.
struct Panics;

impl Step for Panics {
    fn step(&mut self, _: &StepBatch) -> Result<Vec<Vec<f32>>, EngineError> {
        panic!("a planted panic in the step");
    }
    fn capacity(&self) -> usize {
        256
    }
    fn max_rows(&self) -> usize {
        64
    }
    fn pool_blocks(&self) -> usize {
        64
    }
    fn vocab(&self) -> usize {
        VOCAB
    }
}

#[tokio::test]
async fn a_stream_closed_without_an_end_is_an_error() {
    let app = app(engine(Panics, 64));
    let body = json!({"messages": [user("a")], "stream": true});
    let (_, _, raw) = call(&app, post(&body)).await;
    let data = sse_data(&raw);
    let last: Value = serde_json::from_str(data.last().unwrap()).unwrap();
    assert_eq!(last["error"]["type"], "server_error", "{data:?}");
    assert_eq!(
        call(&app, get("/health")).await.0,
        StatusCode::SERVICE_UNAVAILABLE
    );
}

#[tokio::test]
async fn stop_string_finishes_and_cancels() {
    let engine = engine(fake(1024).with_delay(Duration::from_millis(5)), 64);
    let app = app(engine.clone());
    let prompt = prompt_of(&[("user", "hello s")]);
    let ids = greedy_ids(&prompt, 40);
    // The stop: the first word from the third id on that did not occur before, with the space
    // before it (so the stop spans two pieces of text).
    let texts: Vec<String> = (0..=ids.len()).map(|n| decode(&ids[..n])).collect();
    let (stop, tokens) = (3..=ids.len())
        .find_map(|n| {
            let stop = format!(" {}", texts[n][texts[n - 1].len()..].trim());
            (stop.len() > 1 && !texts[n - 1].contains(&stop)).then_some((stop, n))
        })
        .expect("a new word");
    let full = decode(&ids);
    let at = full.find(&stop).unwrap();
    let body = json!({"messages": [user("hello s")], "stop": stop, "temperature": 0});
    let (status, reply) = call_json(&app, post(&body)).await;
    assert_eq!(status, StatusCode::OK, "{reply}");
    assert_eq!(reply["choices"][0]["message"]["content"], &full[..at]);
    assert_eq!(reply["choices"][0]["finish_reason"], "stop");
    assert_eq!(reply["usage"]["completion_tokens"], tokens);
    // The engine received the cancel: the blocks are back and no step runs any more (without
    // it, the request would run on to its context of 1,024 tokens, for seconds).
    assert!(
        within(Duration::from_secs(1), || all_free(&engine)).await,
        "{:?}",
        engine.stats()
    );
    let steps = engine.stats().steps;
    tokio::time::sleep(Duration::from_millis(100)).await;
    assert_eq!(engine.stats().steps, steps, "the engine still steps");
}

#[tokio::test]
async fn models_lists_the_served_name() {
    let app = app(engine(fake(256), 64));
    let (status, reply) = call_json(&app, get("/v1/models")).await;
    assert_eq!(status, StatusCode::OK);
    assert_eq!(reply["object"], "list");
    let model = &reply["data"][0];
    assert_eq!(model["id"], SERVED);
    assert_eq!(model["object"], "model");
    assert_eq!(model["owned_by"], "torclm");
    assert_eq!(model["max_model_len"], 256);
    assert_eq!(reply["data"].as_array().unwrap().len(), 1);
}

#[tokio::test]
async fn retrieve_model_returns_the_list_entry_or_404() {
    let app = app(engine(fake(256), 64));
    let (_, list) = call_json(&app, get("/v1/models")).await;
    let (status, reply) = call_json(&app, get(&format!("/v1/models/{SERVED}"))).await;
    assert_eq!(status, StatusCode::OK, "{reply}");
    assert_eq!(
        reply, list["data"][0],
        "the same object as the list's entry"
    );

    for other in [
        "/v1/models/other",
        "/v1/models/other/name",
        "/v1/models/%2E%2E",
    ] {
        let (status, reply) = call_json(&app, get(other)).await;
        assert_eq!(status, StatusCode::NOT_FOUND, "{other}: {reply}");
        assert_eq!(reply["error"]["type"], "invalid_request_error", "{other}");
        assert_eq!(reply["error"]["code"], "model_not_found", "{other}");
        assert_eq!(reply["error"]["param"], "model", "{other}");
    }
}

#[tokio::test]
async fn retrieve_model_matches_a_hub_id_with_a_slash_and_needs_the_key() {
    let app = router(state(engine(fake(256), 64), |c| {
        c.served_model_name = "Qwen/Qwen3-8B".to_string();
        c.api_key = Some("test-key-2".to_string());
    }));
    let keyed = |path: &str| {
        let mut request = get(path);
        request
            .headers_mut()
            .insert("authorization", "Bearer test-key-2".parse().unwrap());
        request
    };
    let (status, headers, _) = call(&app, get("/v1/models/Qwen/Qwen3-8B")).await;
    assert_eq!(status, StatusCode::UNAUTHORIZED);
    assert_eq!(headers["www-authenticate"], "Bearer");
    // An unknown name is refused for the key first: no answer says what is served.
    assert_eq!(
        call(&app, get("/v1/models/nothing")).await.0,
        StatusCode::UNAUTHORIZED
    );
    let (status, reply) = call_json(&app, keyed("/v1/models/Qwen/Qwen3-8B")).await;
    assert_eq!(status, StatusCode::OK, "{reply}");
    assert_eq!(reply["id"], "Qwen/Qwen3-8B");
    assert_eq!(reply["object"], "model");
    let (status, reply) = call_json(&app, keyed("/v1/models/Qwen")).await;
    assert_eq!(status, StatusCode::NOT_FOUND, "{reply}");
    assert_eq!(reply["error"]["code"], "model_not_found");
}

#[tokio::test]
async fn an_unknown_route_is_404_in_openai_shape() {
    let app = app(engine(fake(256), 64));
    let (status, reply) = call_json(&app, get("/v1/nothing")).await;
    assert_eq!(status, StatusCode::NOT_FOUND);
    assert_eq!(reply["error"]["type"], "invalid_request_error");
}

#[tokio::test]
async fn both_paths_release_a_held_stop_prefix_at_the_end() {
    // The reply's last word starts a stop string that never completes: the matcher holds it
    // back while the reply runs, and both paths release it when the reply ends (one tail rule).
    let app = app(engine(fake(256), 64));
    let prompt = prompt_of(&[("user", "hello t")]);
    let ids = greedy_ids(&prompt, 5);
    let full = decode(&ids);
    let last = full.rsplit(' ').next().unwrap();
    let stop = format!(" {last}-never");
    let body = json!({"messages": [user("hello t")], "max_tokens": 5, "temperature": 0,
        "stop": [stop]});
    let (status, reply) = call_json(&app, post(&body)).await;
    assert_eq!(status, StatusCode::OK, "{reply}");
    assert_eq!(reply["choices"][0]["message"]["content"], full);
    let mut streamed = body.clone();
    streamed["stream"] = json!(true);
    let (_, _, raw) = call(&app, post(&streamed)).await;
    let data = sse_data(&raw);
    let text: String = data[..data.len() - 1]
        .iter()
        .map(|d| serde_json::from_str::<Value>(d).unwrap())
        .filter_map(|c| {
            c["choices"][0]["delta"]["content"]
                .as_str()
                .map(str::to_string)
        })
        .collect();
    assert_eq!(text, full);
}

/// `GET /health` with `host` as the Host header (`None`: none).
fn health_at(host: Option<&str>) -> axum::http::Request<axum::body::Body> {
    let mut request = get("/health");
    request.headers_mut().remove("host");
    if let Some(host) = host {
        request.headers_mut().insert("host", host.parse().unwrap());
    }
    request
}

#[tokio::test]
async fn a_foreign_host_is_refused_on_every_route() {
    // DNS rebinding: a page whose own name now resolves to this machine still sends its name.
    let engine = engine(fake(256), 64);
    let app = app(engine.clone());
    for host in [
        None,
        Some("evil.example"),
        Some("evil.example:8000"),
        Some("198.51.100.3"),
    ] {
        let (status, reply) = call_json(&app, health_at(host)).await;
        assert_eq!(status, StatusCode::FORBIDDEN, "{host:?}");
        assert_eq!(reply["error"]["type"], "invalid_request_error");
    }
    let mut chat = post(&json!({"messages": [user("a")]}));
    chat.headers_mut()
        .insert("host", "rebound.example:8000".parse().unwrap());
    assert_eq!(call(&app, chat).await.0, StatusCode::FORBIDDEN);
    assert_eq!(engine.stats().steps, 0, "nothing reached the engine");
    for host in [
        "localhost",
        "localhost:8000",
        "127.0.0.1:8000",
        "[::1]:8000",
    ] {
        assert_eq!(
            call(&app, health_at(Some(host))).await.0,
            StatusCode::OK,
            "{host}"
        );
    }
}

#[tokio::test]
async fn the_configured_host_and_allowed_names_are_accepted() {
    let app = router(state(engine(fake(256), 64), |c| {
        c.host = "192.0.2.7".parse().unwrap();
        c.allowed_hosts = vec!["gpu-box.lan".to_string()];
    }));
    for host in [
        "192.0.2.7:8000",
        "gpu-box.lan:8000",
        "GPU-BOX.lan.",
        "localhost",
    ] {
        assert_eq!(
            call(&app, health_at(Some(host))).await.0,
            StatusCode::OK,
            "{host}"
        );
    }
    assert_eq!(
        call(&app, health_at(Some("192.0.2.8"))).await.0,
        StatusCode::FORBIDDEN
    );
}
