//! Error responses in OpenAI's shape, and the one log line of each request.
//!
//! The log line never holds a message: messages name the client's values (a stop string, a
//! field name, a number), and what reaches standard error must not repeat a client's text. A
//! refusal logs its status and the field at fault; a reply logs its counts and finish reason.

use std::time::Instant;

use axum::http::{HeaderValue, StatusCode, header};
use axum::response::{IntoResponse, Response};
use serde::Serialize;
use torclm_api::ApiErrorBody;
use torclm_engine::{EngineError, SubmitError};

/// A refusal or a failure, with its HTTP status.
#[derive(Debug)]
pub(crate) struct HttpError {
    pub status: StatusCode,
    pub body: ApiErrorBody,
}

impl HttpError {
    /// The status the body says (400, 401, 413, 500, 503).
    pub fn from_body(body: ApiErrorBody) -> HttpError {
        HttpError {
            status: StatusCode::from_u16(body.status()).unwrap_or(StatusCode::BAD_REQUEST),
            body,
        }
    }

    /// 400 naming `param`.
    pub fn invalid(message: impl Into<String>, param: Option<&str>) -> HttpError {
        HttpError::from_body(ApiErrorBody::invalid_request(message, param))
    }

    /// A status other than the body's own (415), with an `invalid_request_error` body.
    pub fn with_status(status: StatusCode, message: impl Into<String>) -> HttpError {
        HttpError {
            status,
            body: ApiErrorBody::invalid_request(message, None),
        }
    }

    /// 500.
    pub fn server(message: impl Into<String>) -> HttpError {
        HttpError::from_body(ApiErrorBody::server_error(message))
    }

    /// The field at fault, for the log line.
    pub fn param(&self) -> Option<&str> {
        self.body.error.param.as_deref()
    }
}

impl From<SubmitError> for HttpError {
    fn from(e: SubmitError) -> HttpError {
        match e {
            SubmitError::EmptyPrompt
            | SubmitError::TooLong { .. }
            | SubmitError::NeverFits { .. }
            | SubmitError::Invalid(_) => HttpError::invalid(e.to_string(), Some("messages")),
            SubmitError::ShuttingDown | SubmitError::Failed => {
                HttpError::from_body(ApiErrorBody::unavailable(e.to_string()))
            }
        }
    }
}

/// A sampling setting the engine refused (the same ranges `validate` checks), naming the field.
pub(crate) fn sampling_refused(e: EngineError) -> HttpError {
    match e {
        EngineError::Sampling { field, .. } => HttpError::invalid(e.to_string(), Some(field)),
        other => HttpError::server(other.to_string()),
    }
}

impl IntoResponse for HttpError {
    fn into_response(self) -> Response {
        let mut response = json(self.status, &self.body);
        if self.status == StatusCode::UNAUTHORIZED {
            // RFC 6750 §3: a 401 says which scheme it wants.
            response
                .headers_mut()
                .insert(header::WWW_AUTHENTICATE, HeaderValue::from_static("Bearer"));
        }
        response
    }
}

/// `value` as a JSON response with `status`.
pub(crate) fn json<T: Serialize>(status: StatusCode, value: &T) -> Response {
    match serde_json::to_vec(value) {
        Ok(bytes) => (
            status,
            [(
                header::CONTENT_TYPE,
                HeaderValue::from_static("application/json"),
            )],
            bytes,
        )
            .into_response(),
        Err(_) => StatusCode::INTERNAL_SERVER_ERROR.into_response(),
    }
}

/// The request's id and start, for its one log line.
pub(crate) struct RequestLog {
    id: String,
    started: Instant,
    written: bool,
    prompt_tokens: usize,
    completion_tokens: usize,
}

impl RequestLog {
    pub fn new(id: String) -> RequestLog {
        RequestLog {
            id,
            started: Instant::now(),
            written: false,
            prompt_tokens: 0,
            completion_tokens: 0,
        }
    }

    pub fn id(&self) -> &str {
        &self.id
    }

    /// The counts so far, for a request that ends without saying (its client went away).
    pub fn counts(&mut self, prompt_tokens: usize, completion_tokens: usize) {
        self.prompt_tokens = prompt_tokens;
        self.completion_tokens = completion_tokens;
    }

    /// A refusal: the status and the field, never the message.
    pub fn refused(&mut self, error: &HttpError) {
        let param = error
            .param()
            .map_or(String::new(), |p| format!(", param {}", truncated(p)));
        self.write(format!("status {}{param}", error.status.as_u16()));
    }

    /// A reply's end: `finish` is a fixed word (`eos`, `stop_string`, `error`, ...).
    pub fn ended(&mut self, finish: &str, prompt_tokens: usize, completion_tokens: usize) {
        self.counts(prompt_tokens, completion_tokens);
        self.write(format!(
            "prompt {prompt_tokens} tokens, completion {completion_tokens} tokens, finish {finish}"
        ));
    }

    fn write(&mut self, what: String) {
        if self.written {
            return;
        }
        self.written = true;
        eprintln!(
            "request {}: {what}, {:.2} s",
            self.id,
            self.started.elapsed().as_secs_f64()
        );
    }
}

impl Drop for RequestLog {
    /// A request dropped before it ended: its client went away (the guard beside this one
    /// cancelled it in the engine).
    fn drop(&mut self) {
        if !self.written {
            let (prompt, completion) = (self.prompt_tokens, self.completion_tokens);
            self.write(format!(
                "prompt {prompt} tokens, completion {completion} tokens, finish cancelled \
                 (client gone)"
            ));
        }
    }
}

/// A field name as logged. The names `validate` puts in `param` are the server's own words, or
/// the name of a field this server does not know, which the client chose: kept to 64 characters
/// of `[A-Za-z0-9_.[]]` (others become `?`), so a log line stays one short line and carries no
/// client text beyond a field name.
fn truncated(param: &str) -> String {
    param
        .chars()
        .take(64)
        .map(|c| {
            if c.is_ascii_alphanumeric() || matches!(c, '_' | '.' | '[' | ']') {
                c
            } else {
                '?'
            }
        })
        .collect()
}
