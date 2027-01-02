//! The console's routes: its page and files, and its JSON routes under `/console/api/`.
//!
//! | Route | Session | What |
//! | --- | --- | --- |
//! | `GET /console/api/session` | no | `key_required`, `signed_in`, `warning` |
//! | `POST /console/api/login` | no | `{"key": "…"}` → 204 and the session cookie; 401, 429 |
//! | `POST /console/api/logout` | no | ends the session, clears the cookie |
//! | `GET /console/api/describe` | yes | the engine's description (`GET /v1/engine/describe`) |
//! | `GET /console/api/events` | yes | the event stream (`GET /v1/engine/events`, same query) |
//! | `GET /console/api/metrics-snapshot` | yes | the observability counts as JSON |
//!
//! "Session: yes" means: with a console key, a live session cookie, else 401. `POST` routes
//! check that `Origin` is the console's own (403 otherwise) and take `application/json` only
//! (415), so a page elsewhere can neither post a login nor a logout.

use axum::body::{Body, Bytes};
use axum::extract::{Path, State};
use axum::http::{HeaderMap, HeaderValue, Request, StatusCode, Uri, header};
use axum::response::{IntoResponse, Response};
use serde_json::json;
use tower::ServiceExt;

use crate::Console;
use crate::auth::{COOKIE, session_cookie};

/// A JSON error `{"error": {"message": …}}` with `status`.
pub fn error(status: StatusCode, message: &str) -> Response {
    json_response(status, &json!({"error": {"message": message}}))
}

fn json_response(status: StatusCode, value: &serde_json::Value) -> Response {
    (
        status,
        [
            (
                header::CONTENT_TYPE,
                HeaderValue::from_static("application/json"),
            ),
            (header::CACHE_CONTROL, HeaderValue::from_static("no-store")),
        ],
        value.to_string(),
    )
        .into_response()
}

impl Console {
    /// Whether the request may read: no key, or a live session.
    fn signed_in(&self, headers: &HeaderMap) -> bool {
        if self.config.key.is_none() {
            return true;
        }
        headers
            .get_all(header::COOKIE)
            .iter()
            .filter_map(|v| v.to_str().ok())
            .filter_map(session_cookie)
            .any(|id| self.sessions.touch(id))
    }

    /// Whether a state-changing request comes from the console's own page: its `Origin` is
    /// this console's scheme and `Host`.
    fn same_origin(&self, headers: &HeaderMap) -> bool {
        let (Some(origin), Some(host)) = (
            headers.get(header::ORIGIN).and_then(|v| v.to_str().ok()),
            headers.get(header::HOST).and_then(|v| v.to_str().ok()),
        ) else {
            return false;
        };
        let scheme = if self.config.secure_cookie {
            "https"
        } else {
            "http"
        };
        origin.eq_ignore_ascii_case(&format!("{scheme}://{host}"))
    }

    fn cookie(&self, value: &str, clear: bool) -> HeaderValue {
        let secure = if self.config.secure_cookie {
            "; Secure"
        } else {
            ""
        };
        let age = if clear { "; Max-Age=0" } else { "" };
        HeaderValue::from_str(&format!(
            "{COOKIE}={value}; HttpOnly; SameSite=Strict; Path=/console{secure}{age}"
        ))
        .unwrap_or(HeaderValue::from_static("torclm_console=; Max-Age=0"))
    }
}

/// A `POST`'s refusal before its body is read: a foreign `Origin` (403) or a body other than
/// JSON (415).
fn refuse_post(console: &Console, headers: &HeaderMap) -> Option<Response> {
    if !console.same_origin(headers) {
        return Some(error(
            StatusCode::FORBIDDEN,
            "the request does not come from this console's page",
        ));
    }
    let json = headers
        .get(header::CONTENT_TYPE)
        .and_then(|v| v.to_str().ok())
        .is_some_and(|v| {
            v.split(';')
                .next()
                .is_some_and(|m| m.trim().eq_ignore_ascii_case("application/json"))
        });
    (!json).then(|| error(StatusCode::UNSUPPORTED_MEDIA_TYPE, "send application/json"))
}

fn unauthorized() -> Response {
    error(StatusCode::UNAUTHORIZED, "sign in with the console key")
}

/// `GET /console/`: the page.
pub(crate) async fn page(headers: HeaderMap) -> Response {
    crate::assets::respond("index.html", &headers)
}

/// `GET /console/{path}`: a file of the page.
pub(crate) async fn asset(Path(path): Path<String>, headers: HeaderMap) -> Response {
    crate::assets::respond(&path, &headers)
}

/// `GET /console/api/session`.
pub(crate) async fn session(State(console): State<Console>, headers: HeaderMap) -> Response {
    json_response(
        StatusCode::OK,
        &json!({
            "key_required": console.config.key.is_some(),
            "signed_in": console.signed_in(&headers),
            "warning": console.config.warning,
        }),
    )
}

/// `POST /console/api/login`.
pub(crate) async fn login(
    State(console): State<Console>,
    headers: HeaderMap,
    body: Bytes,
) -> Response {
    if let Some(refused) = refuse_post(&console, &headers) {
        return refused;
    }
    let Some(key) = &console.config.key else {
        return StatusCode::NO_CONTENT.into_response();
    };
    if let Some(wait) = console.limiter.wait() {
        let mut response = error(
            StatusCode::TOO_MANY_REQUESTS,
            "too many failed sign-ins: wait a minute",
        );
        let seconds = wait.as_secs().max(1).to_string();
        if let Ok(v) = HeaderValue::from_str(&seconds) {
            response.headers_mut().insert(header::RETRY_AFTER, v);
        }
        return response;
    }
    let sent = serde_json::from_slice::<serde_json::Value>(&body)
        .ok()
        .and_then(|v| v.get("key").and_then(|k| k.as_str()).map(str::to_string));
    let Some(sent) = sent else {
        return error(StatusCode::BAD_REQUEST, "send {\"key\": \"…\"}");
    };
    if !key.admits(&sent) {
        console.limiter.failed();
        return error(StatusCode::UNAUTHORIZED, "that is not the console key");
    }
    match console.sessions.open() {
        Ok(id) => (
            StatusCode::NO_CONTENT,
            [
                (header::SET_COOKIE, console.cookie(&id, false)),
                (header::CACHE_CONTROL, HeaderValue::from_static("no-store")),
            ],
        )
            .into_response(),
        Err(_) => error(
            StatusCode::INTERNAL_SERVER_ERROR,
            "no randomness for a session id",
        ),
    }
}

/// `POST /console/api/logout`.
pub(crate) async fn logout(State(console): State<Console>, headers: HeaderMap) -> Response {
    if let Some(refused) = refuse_post(&console, &headers) {
        return refused;
    }
    for id in headers
        .get_all(header::COOKIE)
        .iter()
        .filter_map(|v| v.to_str().ok())
        .filter_map(session_cookie)
    {
        console.sessions.close(id);
    }
    (
        StatusCode::NO_CONTENT,
        [(header::SET_COOKIE, console.cookie("", true))],
    )
        .into_response()
}

/// Calls the backend's `path` in-process, passing on the headers a reader may send.
async fn forward(
    console: &Console,
    path: &str,
    query: Option<&str>,
    headers: &HeaderMap,
) -> Response {
    let uri = match query {
        Some(q) => format!("{path}?{q}"),
        None => path.to_string(),
    };
    let mut request = Request::get(uri);
    for name in [header::ACCEPT, header::IF_NONE_MATCH] {
        for value in headers.get_all(&name) {
            request = request.header(&name, value);
        }
    }
    if let Some(v) = headers.get("last-event-id") {
        request = request.header("last-event-id", v);
    }
    let Ok(request) = request.body(Body::empty()) else {
        return error(StatusCode::BAD_REQUEST, "a malformed request");
    };
    match console.backend.router.clone().oneshot(request).await {
        Ok(response) => response,
        Err(never) => match never {},
    }
}

/// `GET /console/api/describe`.
pub(crate) async fn describe(State(console): State<Console>, headers: HeaderMap) -> Response {
    if !console.signed_in(&headers) {
        return unauthorized();
    }
    forward(&console, "/v1/engine/describe", None, &headers).await
}

/// `GET /console/api/events`.
pub(crate) async fn events(
    State(console): State<Console>,
    uri: Uri,
    headers: HeaderMap,
) -> Response {
    if !console.signed_in(&headers) {
        return unauthorized();
    }
    forward(&console, "/v1/engine/events", uri.query(), &headers).await
}

/// `GET /console/api/metrics-snapshot`: what the Observe screen shows of `/metrics`, OTLP and
/// the event stream, as the serving side reports it (no request text, no endpoint headers).
pub(crate) async fn metrics_snapshot(
    State(console): State<Console>,
    headers: HeaderMap,
) -> Response {
    if !console.signed_in(&headers) {
        return unauthorized();
    }
    json_response(StatusCode::OK, &(console.backend.snapshot)())
}

/// Any other `/console/api/` path.
pub(crate) async fn no_route() -> Response {
    error(StatusCode::NOT_FOUND, "no such route")
}
