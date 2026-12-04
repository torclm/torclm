//! The routes: chat completions (JSON or SSE), the model list, health.

use std::sync::atomic::Ordering;

use axum::Router;
use axum::body::Bytes;
use axum::extract::rejection::BytesRejection;
use axum::extract::{DefaultBodyLimit, State};
use axum::http::{HeaderMap, StatusCode, header};
use axum::middleware::from_fn_with_state;
use axum::response::sse::Sse;
use axum::response::{IntoResponse, Response};
use axum::routing::{get, post};
use serde_json::json;
use tokio::sync::mpsc::UnboundedReceiver;
use torclm_api::{
    ApiErrorBody, ChatCompletion, Usage, ValidRequest, chat_completion_id, parse_request, validate,
};
use torclm_engine::{Event, Health, RequestOptions, Sampling, SamplingRequest, fallback_seed};
use torclm_model::RequestId;

use crate::auth::{AllowedHosts, KeyDigest, require_host, require_key};
use crate::error::{HttpError, RequestLog, json, sampling_refused};
use crate::reply::{Outcome, Reply};
use crate::stream::{CancelOnDrop, ChunkHeader, ReplyStream};
use crate::{AppState, PromptError, unix_seconds};

pub(crate) fn router(state: AppState) -> Router {
    let mut v1 = Router::new()
        .route("/v1/chat/completions", post(chat_completions))
        .route("/v1/models", get(models));
    if let Some(key) = state.config.api_key.as_deref() {
        v1 = v1.route_layer(from_fn_with_state(KeyDigest::of(key), require_key));
    }
    let limit = state.config.body_limit;
    let hosts = AllowedHosts::new(state.config.host, &state.config.allowed_hosts);
    Router::new()
        .merge(v1)
        .route("/health", get(health))
        .fallback(not_found)
        .layer(DefaultBodyLimit::max(limit))
        // Outermost: every route, the fallback included, checks the Host first.
        .layer(from_fn_with_state(hosts, require_host))
        .with_state(state)
}

/// A fresh `chatcmpl-` id. Ids must be unique, not secret: 128 bits from the engine's
/// process-wide seed sequence (randomly keyed at start-up).
fn new_id() -> String {
    let high = u128::from(fallback_seed());
    let low = u128::from(fallback_seed());
    chat_completion_id(high << 64 | low)
}

/// A request accepted by the engine.
struct Admitted {
    valid: ValidRequest,
    prompt_tokens: usize,
    request: RequestId,
    events: UnboundedReceiver<Event>,
}

async fn chat_completions(
    State(state): State<AppState>,
    headers: HeaderMap,
    body: Result<Bytes, BytesRejection>,
) -> Response {
    let mut log = RequestLog::new(new_id());
    let admitted = match admit(&state, &headers, body).await {
        Ok(admitted) => admitted,
        Err(error) => {
            log.refused(&error);
            return error.into_response();
        }
    };
    let Admitted {
        valid,
        prompt_tokens,
        request,
        events,
    } = admitted;
    log.counts(prompt_tokens, 0);
    let guard = CancelOnDrop::new(state.engine.clone(), request);
    let reply = Reply::new(&state.text.tokenizer, valid.stops, prompt_tokens);
    let header = ChunkHeader {
        id: log.id().to_string(),
        created: unix_seconds(),
        model: state.config.served_model_name.clone(),
    };
    if valid.stream {
        let stream = ReplyStream::new(
            events,
            reply,
            guard,
            log,
            header,
            valid.include_usage,
            state.broken.clone(),
        );
        Sse::new(stream).into_response()
    } else {
        whole(&state, events, reply, guard, log, header).await
    }
}

/// Checks, renders and submits a request; every refusal is an OpenAI-shaped error.
async fn admit(
    state: &AppState,
    headers: &HeaderMap,
    body: Result<Bytes, BytesRejection>,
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
    let valid = parse_request(&body)
        .and_then(validate)
        .map_err(HttpError::from_body)?;
    drop(body);

    let fields = valid.sampling;
    let sampling = Sampling::resolve(
        &SamplingRequest {
            temperature: fields.temperature,
            top_k: fields.top_k,
            top_p: fields.top_p,
            // OpenAI's seed is a signed integer: its bit pattern keys the draws.
            seed: fields.seed.map(|s| s as u64),
        },
        state.defaults.as_ref(),
        fallback_seed(),
    )
    .map_err(sampling_refused)?;

    // Rendering and tokenizing are CPU work proportional to the body: off the async threads.
    let text = state.text.clone();
    let (messages, render) = (valid.messages.clone(), valid.render.clone());
    let prompt = tokio::task::spawn_blocking(move || text.prompt(&messages, &render))
        .await
        .map_err(|_| HttpError::server("rendering the prompt failed"))?
        .map_err(|e| match e {
            PromptError::Render(e) => HttpError::invalid(
                format!("the chat template could not render `messages`: {e}"),
                Some("messages"),
            ),
            PromptError::Encode(e) => HttpError::server(format!("tokenizing the prompt: {e}")),
        })?;
    let prompt_tokens = prompt.len();
    state
        .engine
        .limits()
        .check_prompt(prompt_tokens)
        .map_err(HttpError::from)?;

    // Every field set here, none from a default: a client's request is never greedy by accident.
    let options = RequestOptions {
        max_tokens: valid.max_tokens,
        stop_ids: state.eos.clone(),
        sampling,
        top_logprobs: 0,
        forced: Vec::new(),
        capture_logits: false,
    };
    let (request, events) = state.engine.submit(prompt, options).await?;
    Ok(Admitted {
        valid,
        prompt_tokens,
        request,
        events,
    })
}

/// A non-streamed reply: every event read, then one `chat.completion`. If the client goes away
/// first, axum drops this future, and with it the guard: the request is cancelled.
async fn whole(
    state: &AppState,
    mut events: UnboundedReceiver<Event>,
    mut reply: Reply,
    mut guard: CancelOnDrop,
    mut log: RequestLog,
    header: ChunkHeader,
) -> Response {
    let mut content = String::new();
    loop {
        let event = events.recv().await;
        match reply.on_event(event) {
            Outcome::Text(text) => {
                content.push_str(&text);
                log.counts(reply.prompt_tokens(), reply.completion_tokens());
            }
            Outcome::Done {
                text,
                ending,
                prompt_tokens,
                completion_tokens,
            } => {
                guard.ended(ending);
                content.push_str(&text);
                log.ended(ending.word(), prompt_tokens, completion_tokens);
                let body = ChatCompletion::new(
                    header.id,
                    header.created,
                    header.model,
                    content,
                    ending.api(),
                    Usage::new(prompt_tokens, completion_tokens),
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
                log.ended("error", reply.prompt_tokens(), reply.completion_tokens());
                return HttpError::server(message).into_response();
            }
        }
    }
}

async fn models(State(state): State<AppState>) -> Response {
    let body = json!({
        "object": "list",
        "data": [{
            "id": state.config.served_model_name,
            "object": "model",
            "created": state.started,
            "owned_by": "torclm",
            "max_model_len": state.engine.limits().bound(),
        }],
    });
    json(StatusCode::OK, &body)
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

async fn not_found() -> Response {
    HttpError::with_status(StatusCode::NOT_FOUND, "no such route").into_response()
}
