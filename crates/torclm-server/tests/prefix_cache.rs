//! The prefix cache as a client sees it: `usage.prompt_tokens_details.cached_tokens` in the
//! JSON reply and in the streamed usage chunk, always present, and the pool whole once idle.

mod common;

use std::time::Duration;

use axum::http::StatusCode;
use common::*;
use serde_json::{Value, json};

/// A message long enough for several full blocks of 16 tokens.
const LONG: &str = "a b c d e f g h i j k l m n o p q r s t u v w x y z a b c d e f g h";

/// The prompt tokens a second identical request finds cached: its full blocks, leaving one token.
fn hit(prompt: &[u32]) -> usize {
    (prompt.len() - 1) / 16 * 16
}

#[tokio::test]
async fn the_second_request_reports_its_cached_tokens() {
    let engine = engine(fake(256), 64);
    let app = app(engine.clone());
    let body = json!({"messages": [user(LONG)], "max_tokens": 4, "temperature": 0});
    let prompt = prompt_of(&[("user", LONG)]);
    assert!(hit(&prompt) >= 32, "a prompt of {} tokens", prompt.len());
    let (status, first) = call_json(&app, post(&body)).await;
    assert_eq!(status, StatusCode::OK, "{first}");
    assert_eq!(first["usage"]["prompt_tokens_details"]["cached_tokens"], 0);
    let (status, second) = call_json(&app, post(&body)).await;
    assert_eq!(status, StatusCode::OK, "{second}");
    assert_eq!(
        second["usage"],
        json!({"prompt_tokens": prompt.len(), "completion_tokens": 4,
            "total_tokens": prompt.len() + 4,
            "prompt_tokens_details": {"cached_tokens": hit(&prompt)}})
    );
    // Warm or cold, the same answer.
    assert_eq!(first["choices"], second["choices"]);
    assert!(
        within(Duration::from_secs(1), || all_free(&engine)).await,
        "{:?}",
        engine.stats()
    );
    let stats = engine.stats();
    assert!(stats.cached_blocks > 0, "{stats:?}");
    assert_eq!(stats.cached_tokens, hit(&prompt) as u64);
}

#[tokio::test]
async fn the_streamed_usage_chunk_reports_them_too() {
    let app = app(engine(fake(256), 64));
    let body = json!({"messages": [user(LONG)], "max_tokens": 3, "temperature": 0,
        "stream": true, "stream_options": {"include_usage": true}});
    let prompt = prompt_of(&[("user", LONG)]);
    let mut cached = Vec::new();
    for _ in 0..2 {
        let (status, _, raw) = call(&app, post(&body)).await;
        assert_eq!(status, StatusCode::OK);
        let data = sse_data(&raw);
        let usage: Value = serde_json::from_str(&data[data.len() - 2]).unwrap();
        assert_eq!(usage["choices"], json!([]));
        cached.push(usage["usage"]["prompt_tokens_details"]["cached_tokens"].clone());
    }
    assert_eq!(cached, [json!(0), json!(hit(&prompt))]);
}

#[tokio::test]
async fn a_reply_a_stop_string_ends_still_reports_them() {
    // The stop string ends the reply before the engine's `Finished`: the count comes from the
    // first token.
    let app = app(engine(fake(1024), 64));
    let prompt = prompt_of(&[("user", LONG)]);
    let ids = greedy_ids(&prompt, 12);
    let text = decode(&ids);
    let stop: String = decode(&ids[..6])[decode(&ids[..5]).len()..].to_string();
    assert!(!stop.trim().is_empty() && text.contains(&stop), "{text:?}");
    let warm = json!({"messages": [user(LONG)], "max_tokens": 2, "temperature": 0});
    let (status, _) = call_json(&app, post(&warm)).await;
    assert_eq!(status, StatusCode::OK);
    let body = json!({"messages": [user(LONG)], "max_tokens": 12, "temperature": 0,
        "stop": [stop]});
    let (status, reply) = call_json(&app, post(&body)).await;
    assert_eq!(status, StatusCode::OK, "{reply}");
    assert_eq!(reply["choices"][0]["finish_reason"], "stop", "{reply}");
    assert_eq!(
        reply["usage"]["prompt_tokens_details"]["cached_tokens"],
        hit(&prompt)
    );
}

#[tokio::test]
async fn a_salt_shares_only_with_the_same_salt() {
    let app = app(engine(fake(256), 64));
    let prompt = prompt_of(&[("user", LONG)]);
    let body = |salt: Option<&str>| {
        let mut body = json!({"messages": [user(LONG)], "max_tokens": 2, "temperature": 0});
        if let Some(salt) = salt {
            body["cache_salt"] = json!(salt);
        }
        body
    };
    let mut cached = Vec::new();
    for salt in [
        Some("tenant a"),
        Some("tenant b"),
        None,
        Some("tenant a"),
        None,
    ] {
        let (status, reply) = call_json(&app, post(&body(salt))).await;
        assert_eq!(status, StatusCode::OK, "{reply}");
        cached.push(reply["usage"]["prompt_tokens_details"]["cached_tokens"].clone());
    }
    // Another salt, or none, finds nothing; the same salt, or none again, finds its own.
    let hit = json!(hit(&prompt));
    assert_eq!(cached, [json!(0), json!(0), json!(0), hit.clone(), hit]);
    let (status, refused) = call_json(&app, post(&body(Some("")))).await;
    assert_eq!(status, StatusCode::BAD_REQUEST);
    assert_eq!(refused["error"]["param"], "cache_salt");
}
