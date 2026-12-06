//! Error responses in OpenAI's shape.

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

    /// The field at fault, for the request's log line.
    pub fn param(&self) -> Option<&str> {
        self.body.error.param.as_deref()
    }
}

impl From<SubmitError> for HttpError {
    fn from(e: SubmitError) -> HttpError {
        match e {
            // A prompt that leaves no room for a reply, whatever bounds it (the context, or the
            // pool when it is smaller): OpenAI's refusal, which clients know how to act on.
            SubmitError::TooLong { tokens, context } => {
                HttpError::from_body(ApiErrorBody::context_length_exceeded(context, tokens))
            }
            SubmitError::NeverFits {
                tokens,
                pool_tokens,
            } => HttpError::from_body(ApiErrorBody::context_length_exceeded(pool_tokens, tokens)),
            SubmitError::EmptyPrompt | SubmitError::Invalid(_) => {
                HttpError::invalid(e.to_string(), Some("messages"))
            }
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
