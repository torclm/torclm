//! The routes: chat completions (JSON or SSE), the model list and the served model, health,
//! metrics.

use std::sync::atomic::Ordering;

use axum::Router;
use axum::body::Bytes;
use axum::extract::rejection::BytesRejection;
use axum::extract::{DefaultBodyLimit, Path, State};
use axum::http::{HeaderMap, Method, StatusCode, Uri, header};
use axum::middleware::{from_fn, from_fn_with_state};
use axum::response::sse::{KeepAlive, Sse};
use axum::response::{IntoResponse, Response};
use axum::routing::{get, post};
use serde_json::json;
use tokio::sync::mpsc::UnboundedReceiver;
use torclm_api::{
    ApiErrorBody, ChatCompletion, Part, ReplyParser, ResponseMessage, ToolCall, Usage,
    ValidRequest, parse_request, validate,
};
use torclm_engine::{Event, Health, RequestOptions, Sampling, SamplingRequest, fallback_seed};
use torclm_model::RequestId;
use torclm_model::generation::SamplingDefaults;

use crate::auth::{AllowedHosts, KeyDigest, require_host, require_key};
use crate::error::{HttpError, json, sampling_refused};
use crate::events::NameGuard;
use crate::ids::{new_call_id, new_chat_id};
use crate::limit::with_permit;
use crate::reply::{Ending, Outcome, Reply, await_spec_after_stop, finish_word};
use crate::reply_limit::reply_limit;
use crate::request_log::{Logged, RequestLog, access_log};
use crate::stream::{CancelOnDrop, ChunkHeader, ReplyStream};
use crate::telemetry::otlp::{RequestParams, input_messages};
use crate::{AppState, PromptError, TextSide, unix_seconds};

pub(crate) fn router(state: AppState) -> Router {
    let mut v1 = Router::new()
        .route("/v1/chat/completions", post(chat_completions))
        .route("/v1/models", get(models))
        // The rest of the path is the id: a hub id (`owner/name`) holds a `/`.
        .route("/v1/models/{*model}", get(model))
        .route("/v1/engine/describe", get(describe))
        .route("/v1/engine/events", get(crate::events::events));
    if let Some(key) = state.config.api_key.as_deref() {
        v1 = v1.route_layer(from_fn_with_state(KeyDigest::of(key), require_key));
    }
    let limit = state.config.body_limit;
    let hosts = AllowedHosts::new(state.config.host, &state.config.allowed_hosts);
    // The console's routes (`--console` without its own port): their own session and headers.
    let console = crate::console::mounted_router(&state);
    let mut app = Router::new()
        .merge(v1)
        .route("/health", get(health))
        // Open, as vLLM's: counts and timings only (decision of 1 January 2027); the docs say to
        // block it at the proxy. Still behind the `Host` check.
        .route("/metrics", get(metrics))
        .fallback(not_found)
        .with_state(state);
    if let Some(console) = console {
        app = app.merge(console);
    }
    app.layer(DefaultBodyLimit::max(limit))
        // Outermost: every route, the fallback included, checks the Host first.
        .layer(from_fn_with_state(hosts, require_host))
        // Outside that: the line of every request the routes do not log themselves.
        .layer(from_fn(access_log))
}

/// `GET /v1/engine/describe`: the description given at start-up, 404 without one.
async fn describe(State(state): State<AppState>, headers: HeaderMap) -> Response {
    match &state.description {
        Some(described) => described.respond(&headers),
        None => not_found().await,
    }
}

/// What a request keeps once its prompt is made: the conversation and the tools are gone, so a
/// long reply does not hold them (only the prompt ids, in the engine).
struct Kept {
    max_tokens: Option<usize>,
    stops: Vec<String>,
    stream: bool,
    include_usage: bool,
    sampling: Sampling,
    /// The prompt ends inside an open `<think>`: the reply starts in reasoning.
    reasoning_open: bool,
    /// The request has `tools`: `<tool_call>` blocks of the reply become function calls.
    tools: bool,
    /// The prefix cache's salt (never logged).
    cache_salt: Option<torclm_api::CacheSalt>,
    /// The client's seed, if it gave one (for the span).
    seed: Option<i64>,
    /// The conversation as `gen_ai.input.messages`, only with OTLP content on.
    input_messages: Option<String>,
}

/// A request accepted by the engine.
struct Admitted {
    kept: Kept,
    prompt_tokens: usize,
    request: RequestId,
    events: UnboundedReceiver<Event>,
    /// Just before the engine was asked (the start of its queue clock, within microseconds).
    submitted: std::time::Instant,
    /// Its name in the event stream, retired when dropped.
    name: Option<NameGuard>,
}

async fn chat_completions(
    State(state): State<AppState>,
    method: Method,
    uri: Uri,
    headers: HeaderMap,
    body: Result<Bytes, BytesRejection>,
) -> Response {
    let arrived = std::time::SystemTime::now();
    let mut log = RequestLog::new(new_chat_id(), &method, &uri, state.telemetry.clone());
    let otlp = state.telemetry.otlp();
    log.traced(otlp.and_then(|o| o.request_span(&headers, arrived)));
    let capture = otlp.is_some_and(|o| o.content());
    let trace_headers = log.trace_headers();
    let admitted = match admit(&state, &headers, body, log.id(), capture).await {
        Ok(admitted) => admitted,
        Err(error) => {
            log.refused(&error);
            return Logged::mark(with_headers(error.into_response(), trace_headers));
        }
    };
    let Admitted {
        kept,
        prompt_tokens,
        request,
        events,
        submitted,
        name,
    } = admitted;
    log.admitted(submitted);
    log.counts(prompt_tokens, 0);
    log.stream(kept.stream);
    log.params(|| RequestParams {
        max_tokens: kept.max_tokens,
        temperature: kept.sampling.temperature,
        top_p: kept.sampling.top_p,
        top_k: kept.sampling.top_k,
        seed: kept.seed,
        stream: kept.stream,
        input_messages: kept.input_messages.clone(),
    });
    let mut guard = CancelOnDrop::new(state.engine.clone(), request);
    if let Some(name) = name {
        guard.name(name);
    }
    let reply = Reply::new(&state.text.tokenizer, kept.stops, prompt_tokens);
    let parser = ReplyParser::new(kept.reasoning_open, kept.tools);
    let header = ChunkHeader {
        id: log.id().to_string(),
        created: unix_seconds(),
        model: state.config.served_model_name.clone(),
    };
    if kept.stream {
        log.streaming();
        let stream = ReplyStream::new(
            events,
            reply,
            parser,
            guard,
            log,
            header,
            kept.include_usage,
            state.broken.clone(),
        );
        // A comment every 15 s while nothing else is sent (waiting, or preempted), so a proxy or
        // a client with an idle timeout does not close the stream; OpenAI clients ignore it.
        Logged::mark(with_headers(
            Sse::new(stream)
                .keep_alive(KeepAlive::default())
                .into_response(),
            trace_headers,
        ))
    } else {
        let response = whole(&state, events, reply, parser, guard, log, header).await;
        Logged::mark(with_headers(response, trace_headers))
    }
}

/// `response` with `headers` added (the span's `traceparent`, when the request sent one).
fn with_headers(mut response: Response, headers: HeaderMap) -> Response {
    response.headers_mut().extend(headers);
    response
}

/// Checks, renders and submits a request; every refusal is an OpenAI-shaped error.
async fn admit(
    state: &AppState,
    headers: &HeaderMap,
    body: Result<Bytes, BytesRejection>,
    public_id: &str,
    capture: bool,
) -> Result<Admitted, HttpError> {
    let body = body.map_err(|rejection| {
        if rejection.status() == StatusCode::PAYLOAD_TOO_LARGE {
            HttpError::from_body(ApiErrorBody::request_too_large(state.config.body_limit))
        } else {
            HttpError::invalid("the request body could not be read", None)
        }
    })?;
    let json_body = headers
        .get(header::CONTENT_TYPE)
        .and_then(|v| v.to_str().ok())
        .and_then(|v| v.split(';').next())
        .is_some_and(|v| v.trim().eq_ignore_ascii_case("application/json"));
    if !json_body {
        return Err(HttpError::with_status(
            StatusCode::UNSUPPORTED_MEDIA_TYPE,
            "the request body must be JSON, sent with `Content-Type: application/json`",
        ));
    }
    // Parsing, rendering and tokenizing are CPU work and memory proportional to the body: off
    // the async threads, and at most `prompt_workers` requests at once; the others wait for a
    // turn (never refused for load, as the engine's queue), holding only their body.
    let text = state.text.clone();
    let defaults = state.defaults;
    let (kept, prompt) = with_permit(&state.prompt_permits, move || {
        prepare(&text, defaults.as_ref(), &body, capture)
    })
    .await
    .ok_or_else(|| HttpError::server("rendering the prompt failed"))??;
    let prompt_tokens = prompt.len();
    state
        .engine
        .limits()
        .check_prompt(prompt_tokens)
        .map_err(HttpError::from)?;

    // Every field set here, none from a default: a client's request is never greedy by accident.
    let options = RequestOptions {
        max_tokens: Some(reply_limit(
            kept.max_tokens,
            state.config.max_new_tokens,
            state.engine.limits().bound(),
            prompt_tokens,
        )),
        stop_ids: state.eos.clone(),
        sampling: kept.sampling,
        top_logprobs: 0,
        forced: Vec::new(),
        capture_logits: false,
        cache_salt: kept.cache_salt.clone(),
    };
    let submitted = std::time::Instant::now();
    // With the event stream on, the request's public id is named before the engine sees it.
    // The guard is made with the name: a refusal, or this future dropped while it waits, retires
    // the name as the end of the reply does.
    let mut name = None;
    let names = state.events.as_ref().map(|e| e.names.clone());
    let named = |id| {
        if let Some(names) = names {
            name = Some(NameGuard::register(names, id, public_id));
        }
    };
    let (request, events) = state.engine.submit_with(prompt, options, named).await?;
    Ok(Admitted {
        kept,
        prompt_tokens,
        request,
        events,
        submitted,
        name,
    })
}

/// Parses and checks a body, resolves its sampling, renders and tokenizes its conversation: what
/// the request keeps, and its prompt ids. Runs on a blocking thread.
/// With `capture` (OTLP content on), the conversation is also kept as `gen_ai.input.messages`.
fn prepare(
    text: &TextSide,
    defaults: Option<&SamplingDefaults>,
    body: &[u8],
    capture: bool,
) -> Result<(Kept, Vec<u32>), HttpError> {
    let ValidRequest {
        model: _,
        messages,
        render,
        max_tokens,
        stops,
        stream,
        include_usage,
        sampling: fields,
        cache_salt,
    } = parse_request(body)
        .and_then(validate)
        .map_err(HttpError::from_body)?;
    let sampling = Sampling::resolve(
        &SamplingRequest {
            temperature: fields.temperature,
            top_k: fields.top_k,
            top_p: fields.top_p,
            presence_penalty: fields.presence_penalty,
            frequency_penalty: fields.frequency_penalty,
            // OpenAI's seed is a signed integer: its bit pattern keys the draws.
            seed: fields.seed.map(|s| s as u64),
        },
        defaults,
        fallback_seed(),
    )
    .map_err(sampling_refused)?;
    let seed = fields.seed;
    let tools = render.tools.is_some();
    let (prompt, reasoning_open) =
        text.prompt_and_state(&messages, &render)
            .map_err(|e| match e {
                PromptError::Render(e) => HttpError::invalid(
                    format!("the chat template could not render `messages`: {e}"),
                    Some("messages"),
                ),
                PromptError::Encode(e) => HttpError::server(format!("tokenizing the prompt: {e}")),
            })?;
    let kept = Kept {
        max_tokens,
        stops,
        stream,
        include_usage,
        sampling,
        reasoning_open,
        tools,
        cache_salt,
        seed,
        input_messages: capture.then(|| input_messages(&messages)),
    };
    Ok((kept, prompt))
}

/// A non-streamed reply: every event read, then one `chat.completion`. If the client goes away
/// first, axum drops this future, and with it the guard: the request is cancelled.
async fn whole(
    state: &AppState,
    mut events: UnboundedReceiver<Event>,
    mut reply: Reply,
    mut parser: ReplyParser,
    mut guard: CancelOnDrop,
    mut log: RequestLog,
    header: ChunkHeader,
) -> Response {
    let mut message = Message::default();
    loop {
        let event = events.recv().await;
        match reply.on_event(event) {
            Outcome::Text(text) => {
                let parts = parser.push(&text);
                log.output(&parts);
                message.add(parts);
                log.queued(reply.queued());
                log.counts(reply.prompt_tokens(), reply.completion_tokens());
                log.cached(reply.cached_tokens());
            }
            Outcome::Done {
                text,
                ending,
                prompt_tokens,
                completion_tokens,
                cached_tokens,
            } => {
                log.queued(reply.queued());
                log.cached(Some(cached_tokens));
                log.spec(reply.spec());
                guard.ended(ending);
                let mut parts = parser.push(&text);
                parts.extend(parser.finish());
                log.output(&parts);
                message.add(parts);
                let finish = if message.tool_calls.is_empty() {
                    ending.api()
                } else {
                    torclm_api::FinishReason::ToolCalls
                };
                log.tool_calls(message.tool_calls.len());
                let word = finish_word(ending, finish);
                if ending == Ending::StopString {
                    // The counts come with the engine's end of the cancelled request: the line
                    // waits for them, the reply does not. A shutdown may drop this task before the
                    // end arrives, and with it the line: a log line only, the reply is sent.
                    tokio::spawn(async move {
                        log.spec(await_spec_after_stop(&mut events, completion_tokens).await);
                        log.ended(word, 200, prompt_tokens, completion_tokens);
                    });
                } else {
                    log.ended(word, 200, prompt_tokens, completion_tokens);
                }
                let body = ChatCompletion::new(
                    header.id,
                    header.created,
                    header.model,
                    message.into_response(),
                    finish,
                    Usage::new(prompt_tokens, completion_tokens, cached_tokens),
                );
                return json(StatusCode::OK, &body);
            }
            Outcome::Failed {
                message,
                engine_gone,
                engine_ended,
            } => {
                if engine_gone {
                    state.broken.store(true, Ordering::SeqCst);
                }
                if engine_ended {
                    guard.disarm();
                } else {
                    // The text side failed while the request still runs: cancel it now.
                    guard.cancel();
                }
                log.ended(
                    "error",
                    500,
                    reply.prompt_tokens(),
                    reply.completion_tokens(),
                );
                return HttpError::server(message).into_response();
            }
        }
    }
}

/// The parts of a non-streamed reply, gathered.
#[derive(Default)]
struct Message {
    reasoning: String,
    content: String,
    tool_calls: Vec<ToolCall>,
}

impl Message {
    fn add(&mut self, parts: Vec<Part>) {
        for part in parts {
            match part {
                Part::Reasoning(text) => self.reasoning.push_str(&text),
                Part::Content(text) => self.content.push_str(&text),
                Part::ToolCall(call) => self.tool_calls.push(ToolCall::new(new_call_id(), call)),
            }
        }
    }

    fn into_response(self) -> ResponseMessage {
        ResponseMessage::structured(self.content, self.reasoning, self.tool_calls)
    }
}

/// The served model, as one entry of the list and as the answer to a retrieve.
fn model_object(state: &AppState) -> serde_json::Value {
    json!({
        "id": state.config.served_model_name,
        "object": "model",
        "created": state.started,
        "owned_by": "torclm",
        "max_model_len": state.engine.limits().bound(),
    })
}

async fn models(State(state): State<AppState>) -> Response {
    let body = json!({
        "object": "list",
        "data": [model_object(&state)],
    });
    json(StatusCode::OK, &body)
}

/// OpenAI's "retrieve model": the served model under its name, else 404 `model_not_found`.
async fn model(State(state): State<AppState>, Path(name): Path<String>) -> Response {
    if name == state.config.served_model_name {
        json(StatusCode::OK, &model_object(&state))
    } else {
        HttpError::from_body(ApiErrorBody::model_not_found(&name)).into_response()
    }
}

async fn health(State(state): State<AppState>) -> Response {
    let failed = state.engine.health() == Health::Failed || state.broken.load(Ordering::SeqCst);
    if failed {
        json(
            StatusCode::SERVICE_UNAVAILABLE,
            &json!({"status": "failed"}),
        )
    } else {
        json(StatusCode::OK, &json!({"status": "ok"}))
    }
}

/// The metrics, in the format `Accept` prefers (Prometheus text by default).
async fn metrics(State(state): State<AppState>, headers: HeaderMap) -> Response {
    state
        .scraped_ms
        .store(crate::unix_millis(), Ordering::Relaxed);
    // The event stream's counts, read at the scrape (they live with its readers).
    if let Some(events) = &state.events {
        let t = &state.telemetry;
        t.events_readers()
            .set((events.readers.open() + events.console_readers.open()) as i64);
        // One scrape at a time adds the delta, so concurrent scrapes never count it twice.
        let _one = events
            .scrape
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        let dropped = events.readers.dropped() + events.console_readers.dropped();
        t.events_dropped()
            .inc_by(dropped.saturating_sub(t.events_dropped().get()));
    }
    let (body, content_type) = state.telemetry.encode(&headers);
    ([(header::CONTENT_TYPE, content_type)], body).into_response()
}

pub(crate) async fn not_found() -> Response {
    HttpError::with_status(StatusCode::NOT_FOUND, "no such route").into_response()
}
