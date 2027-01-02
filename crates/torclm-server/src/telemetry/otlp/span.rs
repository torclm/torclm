//! A request's span: its attributes, the W3C Trace Context headers, the content opt-in.

use std::time::{Duration, SystemTime};

use axum::http::{HeaderMap, HeaderValue};
use opentelemetry::propagation::{Extractor, Injector, TextMapPropagator};
use opentelemetry::trace::{Span as _, Status, TraceContextExt};
use opentelemetry::{Context, KeyValue};
use opentelemetry_sdk::propagation::TraceContextPropagator;
use opentelemetry_semantic_conventions::attribute::ERROR_TYPE;
use torclm_api::{FunctionCall, Message, Part};

use super::{OtlpFacts, genai};

/// The server's request headers, read by the propagator.
pub(super) struct Headers<'a>(pub(super) &'a HeaderMap);

impl Extractor for Headers<'_> {
    fn get(&self, key: &str) -> Option<&str> {
        self.0.get(key).and_then(|v| v.to_str().ok())
    }

    fn keys(&self) -> Vec<&str> {
        self.0.keys().map(|k| k.as_str()).collect()
    }
}

/// The response's headers, written by the propagator.
struct Inject<'a>(&'a mut HeaderMap);

impl Injector for Inject<'_> {
    fn set(&mut self, key: &str, value: String) {
        if let (Ok(name), Ok(value)) = (
            axum::http::HeaderName::try_from(key),
            HeaderValue::try_from(value),
        ) {
            self.0.insert(name, value);
        }
    }
}

/// What a request asked for, as the span says it.
#[derive(Debug, Clone, Default, PartialEq)]
pub(crate) struct RequestParams {
    pub max_tokens: Option<usize>,
    pub temperature: f32,
    pub top_p: f32,
    pub top_k: usize,
    pub seed: Option<i64>,
    pub stream: bool,
    /// `gen_ai.input.messages` (JSON), only when content is exported.
    pub input_messages: Option<String>,
}

/// The reply's text, gathered only when content is exported.
#[derive(Debug, Default)]
pub(super) struct Output {
    reasoning: String,
    content: String,
    calls: Vec<FunctionCall>,
}

/// How a request ended, as its span says it.
#[derive(Debug, Clone, Default, PartialEq)]
pub(crate) struct SpanEnd {
    pub response_id: String,
    /// The finish word (`stop`, `length`, `tool_calls`, `cancelled`, `error`), if it ended.
    pub finish: Option<&'static str>,
    /// The HTTP status sent, if one was.
    pub status: Option<u16>,
    pub prompt_tokens: Option<usize>,
    pub completion_tokens: Option<usize>,
    pub cached_tokens: Option<usize>,
    pub queued: Option<Duration>,
    pub spec: Option<(usize, usize)>,
}

/// One request's span, from its arrival to its end.
pub(crate) struct RequestSpan {
    pub(super) span: opentelemetry_sdk::trace::Span,
    pub(super) propagated: bool,
    pub(super) content: bool,
    pub(super) output: Output,
    pub(super) facts: OtlpFacts,
}

impl RequestSpan {
    /// The request's parameters, once parsed.
    pub fn request(&mut self, params: &RequestParams) {
        let s = &mut self.span;
        if let Some(n) = params.max_tokens {
            s.set_attribute(KeyValue::new(genai::REQUEST_MAX_TOKENS, n as i64));
        }
        s.set_attribute(KeyValue::new(
            genai::REQUEST_TEMPERATURE,
            f64::from(params.temperature),
        ));
        s.set_attribute(KeyValue::new(genai::REQUEST_TOP_P, f64::from(params.top_p)));
        s.set_attribute(KeyValue::new(genai::REQUEST_TOP_K, params.top_k as f64));
        if let Some(seed) = params.seed {
            s.set_attribute(KeyValue::new(genai::REQUEST_SEED, seed));
        }
        s.set_attribute(KeyValue::new(genai::REQUEST_STREAM, params.stream));
        if self.content
            && let Some(messages) = &params.input_messages
        {
            s.set_attribute(KeyValue::new(genai::INPUT_MESSAGES, messages.clone()));
        }
    }

    /// The first token arrived at `at`.
    pub fn first_token(&mut self, at: SystemTime) {
        self.span
            .add_event_with_timestamp("first_token", at, Vec::new());
    }

    /// Parts of the reply (kept only when content is exported).
    pub fn output(&mut self, parts: &[Part]) {
        if !self.content {
            return;
        }
        for part in parts {
            match part {
                Part::Reasoning(text) => self.output.reasoning.push_str(text),
                Part::Content(text) => self.output.content.push_str(text),
                Part::ToolCall(call) => self.output.calls.push(call.clone()),
            }
        }
    }

    /// `traceparent` (and `tracestate`) of this span, into a response's headers, when the
    /// request carried one.
    pub fn respond(&self, headers: &mut HeaderMap) {
        if !self.propagated {
            return;
        }
        let cx = Context::new().with_remote_span_context(self.span.span_context().clone());
        TraceContextPropagator::new().inject_context(&cx, &mut Inject(headers));
    }

    /// Ends the span.
    pub fn end(mut self, end: &SpanEnd) {
        let s = &mut self.span;
        s.set_attribute(KeyValue::new(genai::RESPONSE_ID, end.response_id.clone()));
        s.set_attribute(KeyValue::new(
            genai::RESPONSE_MODEL,
            self.facts.model.clone(),
        ));
        if let Some(finish) = end.finish {
            s.set_attribute(KeyValue::new(
                genai::RESPONSE_FINISH_REASONS,
                opentelemetry::Value::Array(vec![opentelemetry::StringValue::from(finish)].into()),
            ));
        }
        if let Some(n) = end.prompt_tokens {
            s.set_attribute(KeyValue::new(genai::USAGE_INPUT_TOKENS, n as i64));
        }
        if let Some(n) = end.completion_tokens {
            s.set_attribute(KeyValue::new(genai::USAGE_OUTPUT_TOKENS, n as i64));
        }
        if let Some(n) = end.cached_tokens {
            s.set_attribute(KeyValue::new("torclm.cached_tokens", n as i64));
            if n > 0 {
                s.set_attribute(KeyValue::new(
                    genai::USAGE_CACHE_READ_INPUT_TOKENS,
                    n as i64,
                ));
            }
        }
        if let Some(queued) = end.queued {
            s.set_attribute(KeyValue::new(
                "torclm.queue_ms",
                queued.as_secs_f64() * 1000.0,
            ));
        }
        if let Some((proposed, accepted)) = end.spec {
            s.set_attribute(KeyValue::new("torclm.spec.proposed", proposed as i64));
            s.set_attribute(KeyValue::new("torclm.spec.accepted", accepted as i64));
        }
        // Errors: a refusal names its status (not a server error), a failure is one.
        match (end.finish, end.status) {
            (Some("error"), _) => {
                s.set_attribute(KeyValue::new(ERROR_TYPE, "500"));
                s.set_status(Status::error("the reply failed"));
            }
            (None, Some(status)) if status >= 400 => {
                s.set_attribute(KeyValue::new(ERROR_TYPE, status.to_string()));
                if status >= 500 {
                    s.set_status(Status::error("the request failed"));
                }
            }
            (Some("cancelled"), _) => {
                s.set_attribute(KeyValue::new(ERROR_TYPE, "cancelled"));
            }
            _ => {}
        }
        if self.content
            && let Some(finish) = end.finish
        {
            let messages = output_messages(&self.output, finish);
            s.set_attribute(KeyValue::new(genai::OUTPUT_MESSAGES, messages));
        }
        s.end();
    }
}

/// `gen_ai.input.messages` of a conversation: the conventions' JSON (role and parts).
pub(crate) fn input_messages(messages: &[Message]) -> String {
    let list: Vec<serde_json::Value> = messages
        .iter()
        .map(|m| {
            let mut parts = Vec::new();
            if let Some(reasoning) = m.reasoning_content.as_deref().filter(|r| !r.is_empty()) {
                parts.push(serde_json::json!({"type": "reasoning", "content": reasoning}));
            }
            if !m.content.is_empty() {
                parts.push(serde_json::json!({"type": "text", "content": m.content}));
            }
            if let Some(serde_json::Value::Array(calls)) = &m.tool_calls {
                for call in calls {
                    let function = &call["function"];
                    parts.push(serde_json::json!({
                        "type": "tool_call",
                        "id": call.get("id"),
                        "name": function.get("name"),
                        "arguments": function.get("arguments"),
                    }));
                }
            }
            serde_json::json!({"role": m.role, "parts": parts})
        })
        .collect();
    serde_json::Value::Array(list).to_string()
}

/// `gen_ai.output.messages` of a reply.
fn output_messages(output: &Output, finish: &str) -> String {
    let mut parts = Vec::new();
    if !output.reasoning.is_empty() {
        parts.push(serde_json::json!({"type": "reasoning", "content": output.reasoning}));
    }
    if !output.content.is_empty() {
        parts.push(serde_json::json!({"type": "text", "content": output.content}));
    }
    for call in &output.calls {
        let arguments: serde_json::Value = serde_json::from_str(&call.arguments)
            .unwrap_or_else(|_| serde_json::Value::String(call.arguments.clone()));
        parts.push(serde_json::json!({
            "type": "tool_call", "name": call.name, "arguments": arguments,
        }));
    }
    serde_json::json!([{"role": "assistant", "parts": parts, "finish_reason": finish}]).to_string()
}
