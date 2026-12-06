//! Request validation and response shapes. The fixtures in `fixtures/openai/` are written from
//! OpenAI's published API reference: <https://platform.openai.com/docs/api-reference/chat/create>
//! (the request), `.../chat/object` (the response) and `.../chat/streaming` (the chunks).

use serde_json::{Value, json};
use torclm_api::{
    ApiErrorBody, ChatCompletion, ChatCompletionChunk, FinishReason, FunctionCall, ResponseMessage,
    ToolCall, Usage, ValidRequest, chat_completion_id, parse_request, validate,
};

fn fixture(name: &str) -> Value {
    let path = format!(
        "{}/tests/fixtures/openai/{name}",
        env!("CARGO_MANIFEST_DIR")
    );
    serde_json::from_slice(&std::fs::read(&path).unwrap_or_else(|e| panic!("{path}: {e}"))).unwrap()
}

fn request(body: Value) -> Result<ValidRequest, ApiErrorBody> {
    validate(parse_request(body.to_string().as_bytes())?)
}

fn user() -> Value {
    json!([{"role": "user", "content": "hi"}])
}

fn with(extra: Value) -> Value {
    let mut body = json!({"messages": user()});
    for (k, v) in extra.as_object().unwrap() {
        body[k] = v.clone();
    }
    body
}

/// The one error a request must give: status 400, naming `param`, and `needle` in the message.
fn refused(body: Value, param: &str, needle: &str) {
    let err = request(body).expect_err("must be refused");
    assert_eq!(err.status(), 400);
    assert_eq!(err.error.kind, "invalid_request_error");
    assert_eq!(err.error.param.as_deref(), Some(param), "{err:?}");
    assert!(
        err.error.message.contains(needle),
        "{:?} lacks {needle:?}",
        err.error.message
    );
}

#[test]
fn request_fixtures_parse() {
    let minimal = request(fixture("request_minimal.json")).unwrap();
    assert_eq!(minimal.messages.len(), 2);
    assert!(minimal.render.add_generation_prompt);
    assert!(!minimal.stream);

    let full = request(fixture("request_full.json")).unwrap();
    assert_eq!(full.messages[1].content, "Name\nthree colors.");
    assert_eq!(full.max_tokens, Some(64));
    assert_eq!(full.stops, ["\n\n", "END"]);
    assert!(full.stream && full.include_usage);
    assert_eq!(full.sampling.seed, Some(-7));
    assert_eq!(full.sampling.temperature, Some(0.7));
    assert_eq!(full.sampling.top_k, Some(40));
    assert_eq!(full.render.enable_thinking, Some(false));
    assert!(full.render.tools.is_some());
}

fn masked(mut v: Value) -> Value {
    v["id"] = json!("ID");
    v["created"] = json!(0);
    v
}

#[test]
fn response_shapes_match_fixtures() {
    let id = chat_completion_id(0x0123456789abcdef0123456789abcdef);
    assert_eq!(id, "chatcmpl-0123456789abcdef0123456789abcdef");
    let (created, model) = (1741569952, "qwen3-8b");

    let completion = ChatCompletion::new(
        id.clone(),
        created,
        model.into(),
        ResponseMessage::text("Hello! How can I help you today?".into()),
        FinishReason::Stop,
        Usage::new(19, 10, 16),
    );
    assert_eq!(
        serde_json::to_value(&completion).unwrap(),
        fixture("chat_completion.json")
    );

    let chunks = [
        (
            "chunk_first.json",
            ChatCompletionChunk::first(&id, created, model),
        ),
        (
            "chunk_content.json",
            ChatCompletionChunk::content(&id, created, model, "Hello".into()),
        ),
        (
            "chunk_last.json",
            ChatCompletionChunk::last(&id, created, model, FinishReason::Length),
        ),
        (
            "chunk_usage.json",
            ChatCompletionChunk::usage(&id, created, model, Usage::new(19, 10, 16)),
        ),
    ];
    for (name, chunk) in chunks {
        assert_eq!(
            masked(serde_json::to_value(&chunk).unwrap()),
            masked(fixture(name)),
            "{name}"
        );
    }
}

#[test]
fn error_bodies_have_openai_shape() {
    let too_large = serde_json::to_value(ApiErrorBody::request_too_large(1_048_576)).unwrap();
    assert_eq!(too_large["error"]["type"], "invalid_request_error");
    assert_eq!(too_large["error"]["code"], "request_too_large");
    assert_eq!(too_large["error"]["param"], Value::Null);
    assert!(
        too_large["error"]["message"]
            .as_str()
            .unwrap()
            .contains("1048576")
    );
    assert_eq!(ApiErrorBody::request_too_large(1).status(), 413);
    let key = ApiErrorBody::invalid_api_key();
    assert_eq!(
        (key.status(), key.error.code.as_deref()),
        (401, Some("invalid_api_key"))
    );
    assert_eq!(ApiErrorBody::server_error("x").status(), 500);
    let busy = ApiErrorBody::unavailable("full");
    assert_eq!(
        (busy.status(), busy.error.kind.as_str()),
        (503, "server_error")
    );
}

#[test]
fn validate_no_messages() {
    refused(json!({"messages": []}), "messages", "at least one");
    refused(json!({}), "messages", "at least one");
}

#[test]
fn validate_n() {
    refused(with(json!({"n": 2})), "n", "got 2");
}

#[test]
fn validate_logprobs() {
    refused(with(json!({"logprobs": true})), "logprobs", "false");
    refused(with(json!({"top_logprobs": 3})), "top_logprobs", "got 3");
}

#[test]
fn validate_temperature() {
    refused(
        with(json!({"temperature": 3})),
        "temperature",
        "[0, 2], got 3",
    );
}

#[test]
fn validate_top_p_and_top_k() {
    refused(with(json!({"top_p": 0})), "top_p", "(0, 1], got 0");
    refused(with(json!({"top_p": 1.5})), "top_p", "got 1.5");
    refused(with(json!({"top_k": -2})), "top_k", "got -2");
    assert!(request(with(json!({"top_k": -1, "top_p": 1}))).is_ok());
}

#[test]
fn validate_max_tokens() {
    refused(with(json!({"max_tokens": 0})), "max_tokens", "got 0");
    refused(
        with(json!({"max_completion_tokens": -5})),
        "max_completion_tokens",
        "got -5",
    );
}

#[test]
fn max_completion_tokens_wins() {
    let v = request(with(json!({"max_tokens": 10, "max_completion_tokens": 20}))).unwrap();
    assert_eq!(v.max_tokens, Some(20));
    assert_eq!(
        request(with(json!({"max_tokens": 10}))).unwrap().max_tokens,
        Some(10)
    );
    assert_eq!(request(with(json!({}))).unwrap().max_tokens, None);
}

#[test]
fn validate_stop() {
    refused(
        with(json!({"stop": ["a", "b", "c", "d", "e"]})),
        "stop",
        "got 5",
    );
    refused(
        with(json!({"stop": "x".repeat(257)})),
        "stop",
        "at most 256 bytes, got one of 257",
    );
    assert!(request(with(json!({"stop": "x".repeat(256)}))).is_ok());
    refused(with(json!({"stop": ""})), "stop", "empty");
    assert_eq!(request(with(json!({"stop": "x"}))).unwrap().stops, ["x"]);
    assert_eq!(
        request(with(json!({"stop": ["a", "b", "c", "d"]})))
            .unwrap()
            .stops
            .len(),
        4
    );
}

#[test]
fn validate_image_part() {
    let body = json!({"messages": [{"role": "user", "content": [
        {"type": "text", "text": "what is this"},
        {"type": "image_url", "image_url": {"url": "http://x/y.png"}}
    ]}]});
    refused(body, "messages[0].content[1].type", "image_url");
}

#[test]
fn validate_role() {
    refused(
        json!({"messages": [{"role": "robot", "content": "x"}]}),
        "messages[0].role",
        "\"robot\"",
    );
}

#[test]
fn validate_unknown_field() {
    refused(with(json!({"foo": 1})), "foo", "`foo`");
}

#[test]
fn validate_other_unsupported_values() {
    refused(with(json!({"logit_bias": {"5": 1}})), "logit_bias", "empty");
    refused(
        with(json!({"response_format": {"type": "json_object"}})),
        "response_format",
        "json_object",
    );
    refused(
        with(json!({"stream_options": {"include_usage": true}})),
        "stream_options",
        "stream",
    );
}

#[test]
fn penalties_are_served_in_minus_two_to_two() {
    for name in ["presence_penalty", "frequency_penalty"] {
        for ok in [
            json!(-2),
            json!(-2.0),
            json!(0),
            json!(0.5),
            json!(2),
            json!(2.0),
        ] {
            assert!(request(with(json!({ name: ok }))).is_ok(), "{name} {ok}");
        }
        for (bad, shown) in [
            (json!(2.0001), "got 2.0001"),
            (json!(-2.5), "got -2.5"),
            (json!(100), "got 100"),
        ] {
            refused(with(json!({ name: bad })), name, shown);
        }
        // Not a number: refused by the parser, naming the field.
        assert!(request(with(json!({ name: "1" }))).is_err());
    }
    let valid = request(with(
        json!({"presence_penalty": 1.5, "frequency_penalty": -0.5}),
    ))
    .unwrap()
    .sampling;
    assert_eq!(valid.presence_penalty, Some(1.5));
    assert_eq!(valid.frequency_penalty, Some(-0.5));
    let none = request(with(json!({}))).unwrap().sampling;
    assert_eq!(
        (none.presence_penalty, none.frequency_penalty),
        (None, None)
    );
}

#[test]
fn tool_choice_auto_and_none_only() {
    assert!(request(with(json!({"tool_choice": "auto"}))).is_ok());
    assert!(request(with(json!({"tool_choice": "none"}))).is_ok());
    let tools = json!([{"type": "function", "function": {"name": "f", "parameters": {}}}]);
    assert!(request(with(json!({"tools": tools, "tool_choice": "auto"}))).is_ok());
    refused(
        with(json!({"tools": tools, "tool_choice": "none"})),
        "tool_choice",
        "none",
    );
    refused(
        with(json!({"tool_choice": "required"})),
        "tool_choice",
        "required",
    );
    refused(
        with(json!({"tool_choice": {"type": "function", "function": {"name": "f"}}})),
        "tool_choice",
        "not supported",
    );
}

#[test]
fn malformed_body_is_a_400() {
    let err = parse_request(br#"{"messages": 3}"#).unwrap_err();
    assert_eq!(err.status(), 400);
    assert!(parse_request(b"not json").is_err());
}

#[test]
fn neutral_values_are_accepted() {
    let body = with(json!({
        "n": 1, "presence_penalty": 0, "frequency_penalty": 0.0, "logit_bias": {},
        "response_format": {"type": "text"}, "user": "x", "metadata": {"a": 1}, "store": false,
        "parallel_tool_calls": false, "logprobs": false, "top_logprobs": 0
    }));
    assert!(request(body).is_ok());
}

#[test]
fn negative_seed_is_accepted() {
    let v = request(with(json!({"seed": -1}))).unwrap();
    assert_eq!(v.sampling.seed, Some(-1));
    assert_eq!(v.sampling.seed.map(|s| s as u64), Some(u64::MAX));
}

#[test]
fn enable_thinking_reaches_the_template() {
    let v = request(with(
        json!({"chat_template_kwargs": {"enable_thinking": false}}),
    ))
    .unwrap();
    assert_eq!(v.render.enable_thinking, Some(false));
    assert_eq!(
        request(with(json!({}))).unwrap().render.enable_thinking,
        None
    );
    refused(
        with(json!({"chat_template_kwargs": {"enable_thinking": "no"}})),
        "chat_template_kwargs.enable_thinking",
        "boolean",
    );
    refused(
        with(json!({"chat_template_kwargs": {"other": 1}})),
        "chat_template_kwargs.other",
        "other",
    );
}

fn parse_err(body: &str) -> ApiErrorBody {
    parse_request(body.as_bytes()).unwrap_err()
}

#[test]
fn type_errors_name_the_field() {
    let err = parse_err(r#"{"messages": [{"role": "user", "content": "x"}], "n": "two"}"#);
    assert_eq!((err.status(), err.error.param.as_deref()), (400, Some("n")));
    assert!(err.error.message.contains("`n`"));

    let err = parse_err(r#"{"messages": [{"role": "user", "content": "x"}], "stop": 5}"#);
    assert_eq!(err.error.param.as_deref(), Some("stop"));

    let err = parse_err(r#"{"messages": [{"role": "user", "content": "x"}, {"content": "y"}]}"#);
    assert_eq!(err.error.param.as_deref(), Some("messages[1].role"));
    let err = parse_err(r#"{"messages": [{"role": 3}]}"#);
    assert_eq!(err.error.param.as_deref(), Some("messages[0].role"));
    let err = parse_err(r#"{"messages": "hi"}"#);
    assert_eq!(err.error.param.as_deref(), Some("messages"));
}

#[test]
fn echoed_values_are_short_and_content_is_never_echoed() {
    let long = "x".repeat(5000);
    let err = request(json!({"messages": [{"role": long}]})).unwrap_err();
    assert!(
        err.error.message.chars().count() < 300,
        "{}",
        err.error.message
    );
    let err =
        request(json!({"messages": [{"role": "user", "content": {"secret": long}}]})).unwrap_err();
    assert!(!err.error.message.contains("secret"));
    assert!(err.error.message.contains("an object"));
    let err = request(with(json!({long.clone(): 1}))).unwrap_err();
    assert!(
        err.error.message.chars().count() < 300,
        "{}",
        err.error.message
    );
    assert!(err.error.param.unwrap().chars().count() < 300);
    let err = request(with(json!({"response_format": {"type": long}}))).unwrap_err();
    assert!(err.error.message.chars().count() < 300);
}

#[test]
fn null_content_and_tool_calls_are_absent() {
    let v =
        request(json!({"messages": [{"role": "assistant", "content": null, "tool_calls": null}]}))
            .unwrap();
    assert_eq!(v.messages[0].content, "");
    assert_eq!(v.messages[0].tool_calls, None);
}

#[test]
fn duplicate_keys_are_refused_at_every_level() {
    let top = parse_err(r#"{"messages": [{"role": "user", "content": "x"}], "n": 1, "n": 2}"#);
    assert_eq!(top.status(), 400);
    assert!(
        top.error.message.contains("duplicate field `n`"),
        "{}",
        top.error.message
    );
    let inner = parse_err(r#"{"messages": [{"role": "user", "role": "system", "content": "x"}]}"#);
    assert!(
        inner.error.message.contains("duplicate field `role`"),
        "{}",
        inner.error.message
    );
    let deep = parse_err(
        r#"{"messages": [{"role": "user", "content": [{"type": "text", "text": "a", "text": "b"}]}]}"#,
    );
    assert!(deep.error.message.contains("duplicate field `text`"));
}

fn call(name: &str, arguments: &str) -> ToolCall {
    ToolCall::new(
        "call_abcdefghijklmnopqrstuvwx".into(),
        FunctionCall {
            name: name.into(),
            arguments: arguments.into(),
        },
    )
}

#[test]
fn a_reply_with_reasoning_and_a_call_has_openai_shape() {
    let message = ResponseMessage::structured(
        " \n".into(),
        "I should look it up.".into(),
        vec![call("get_weather", r#"{"city":"Paris"}"#)],
    );
    let completion = ChatCompletion::new(
        "chatcmpl-x".into(),
        1,
        "m".into(),
        message,
        FinishReason::ToolCalls,
        Usage::new(3, 4, 0),
    );
    let value = serde_json::to_value(&completion).unwrap();
    assert_eq!(
        value["choices"][0],
        serde_json::json!({
            "index": 0,
            "message": {
                "role": "assistant",
                "content": null,
                "reasoning_content": "I should look it up.",
                "tool_calls": [{
                    "id": "call_abcdefghijklmnopqrstuvwx",
                    "type": "function",
                    "function": {"name": "get_weather", "arguments": "{\"city\":\"Paris\"}"}
                }]
            },
            "finish_reason": "tool_calls",
            "logprobs": null
        })
    );
}

#[test]
fn a_plain_message_has_no_reasoning_or_call_fields() {
    let message = ResponseMessage::structured("Hi".into(), String::new(), Vec::new());
    assert_eq!(
        serde_json::to_value(&message).unwrap(),
        serde_json::json!({"role": "assistant", "content": "Hi"})
    );
    // Whitespace-only content stays a string when there is no call.
    let message = ResponseMessage::structured(" ".into(), String::new(), Vec::new());
    assert_eq!(serde_json::to_value(&message).unwrap()["content"], " ");
}

#[test]
fn streamed_deltas_have_openai_shape() {
    let chunk = ChatCompletionChunk::reasoning("id", 1, "m", "hmm".into());
    let value = serde_json::to_value(&chunk).unwrap();
    assert_eq!(
        value["choices"][0]["delta"],
        serde_json::json!({"reasoning_content": "hmm"})
    );
    let chunk = ChatCompletionChunk::tool_call("id", 1, "m", 1, call("f", "{}"));
    let value = serde_json::to_value(&chunk).unwrap();
    assert_eq!(
        value["choices"][0]["delta"],
        serde_json::json!({"tool_calls": [{
            "index": 1,
            "id": "call_abcdefghijklmnopqrstuvwx",
            "type": "function",
            "function": {"name": "f", "arguments": "{}"}
        }]})
    );
    let last = ChatCompletionChunk::last("id", 1, "m", FinishReason::ToolCalls);
    let value = serde_json::to_value(&last).unwrap();
    assert_eq!(value["choices"][0]["finish_reason"], "tool_calls");
}

#[test]
fn whitespace_only_reasoning_is_left_out() {
    let message = ResponseMessage::structured("Hi".into(), "\n\n".into(), Vec::new());
    assert_eq!(
        serde_json::to_value(&message).unwrap(),
        serde_json::json!({"role": "assistant", "content": "Hi"})
    );
}

#[test]
fn cache_salt_is_a_short_non_empty_string_never_echoed() {
    let ok = request(with(json!({"cache_salt": "tenant-7f3a"}))).unwrap();
    assert!(ok.cache_salt.is_some());
    assert_eq!(format!("{:?}", ok.cache_salt), "Some(CacheSalt(..))");
    assert!(request(with(json!({}))).unwrap().cache_salt.is_none());
    assert!(
        request(with(json!({"cache_salt": null})))
            .unwrap()
            .cache_salt
            .is_none()
    );
    refused(with(json!({"cache_salt": ""})), "cache_salt", "non-empty");
    let long = "s".repeat(129);
    refused(
        with(json!({"cache_salt": long})),
        "cache_salt",
        "at most 128",
    );
    let err = request(with(json!({"cache_salt": long}))).unwrap_err();
    assert!(
        !err.error.message.contains(&long[..20]),
        "the salt is echoed"
    );
    for other in [
        json!(7123),
        json!(true),
        json!(2.5),
        json!(["s3cr3t"]),
        json!({"k": "s3cr3t"}),
    ] {
        refused(
            with(json!({"cache_salt": other})),
            "cache_salt",
            "non-empty string",
        );
        let err = request(with(json!({"cache_salt": other}))).unwrap_err();
        let body = serde_json::to_string(&err).unwrap();
        assert!(
            !body.contains("7123") && !body.contains("s3cr3t") && !body.contains("2.5"),
            "{body}"
        );
    }
}
