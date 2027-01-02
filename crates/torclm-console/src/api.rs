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
use std::future::Future;
use std::pin::Pin;
use std::sync::Arc;
use std::task::{Context, Poll};
use std::time::Duration;

use axum::Extension;
use axum::extract::{Path, State};
use axum::http::{HeaderMap, HeaderValue, Request, StatusCode, Uri, header};
use axum::response::{IntoResponse, Response};
use futures_core::Stream;
use serde_json::json;
use tower::ServiceExt;

use crate::auth::{COOKIE, session_cookie};
use crate::{Console, PeerIp};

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
        self.config.key.is_none() || self.session(headers).is_some()
    }

    /// The live session the request's cookie names (used now), if any.
    fn session(&self, headers: &HeaderMap) -> Option<String> {
        headers
            .get_all(header::COOKIE)
            .iter()
            .filter_map(|v| v.to_str().ok())
            .filter_map(session_cookie)
            .find(|id| self.sessions.touch(id))
            .map(str::to_string)
    }

    /// Whether a state-changing request comes from the console's own page: `Some(https)` when
    /// `Origin`'s host and port are the request's `Host` (default ports aside), over http or
    /// https (a TLS-terminating proxy that keeps `Host` forwards an https origin to a plain
    /// listener); `None` otherwise.
    fn origin_scheme(&self, headers: &HeaderMap) -> Option<bool> {
        let origin = headers.get(header::ORIGIN)?.to_str().ok()?;
        let host = headers.get(header::HOST)?.to_str().ok()?;
        let (https, authority) = if let Some(rest) = origin.strip_prefix("https://") {
            (true, rest)
        } else {
            (false, origin.strip_prefix("http://")?)
        };
        let default = if https { ":443" } else { ":80" };
        let norm = |a: &str| {
            let a = a.to_ascii_lowercase();
            a.strip_suffix(default).map_or(a.clone(), str::to_string)
        };
        (!authority.contains('/') && norm(authority) == norm(host)).then_some(https)
    }

    fn cookie(&self, value: &str, clear: bool, https: bool) -> HeaderValue {
        let secure = if https || self.config.secure_cookie {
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
fn refuse_post(console: &Console, headers: &HeaderMap) -> Result<bool, Response> {
    let Some(https) = console.origin_scheme(headers) else {
        return Err(error(
            StatusCode::FORBIDDEN,
            "the request does not come from this console's page",
        ));
    };
    let json = headers
        .get(header::CONTENT_TYPE)
        .and_then(|v| v.to_str().ok())
        .is_some_and(|v| {
            v.split(';')
                .next()
                .is_some_and(|m| m.trim().eq_ignore_ascii_case("application/json"))
        });
    if json {
        Ok(https)
    } else {
        Err(error(
            StatusCode::UNSUPPORTED_MEDIA_TYPE,
            "send application/json",
        ))
    }
}

/// 429 with `Retry-After` in whole seconds.
fn too_many(wait: Duration) -> Response {
    let mut response = error(
        StatusCode::TOO_MANY_REQUESTS,
        "too many sign-in attempts from this address: try again in a second",
    );
    if let Ok(v) = HeaderValue::from_str(&wait.as_secs().max(1).to_string()) {
        response.headers_mut().insert(header::RETRY_AFTER, v);
    }
    response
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
    peer: Option<Extension<PeerIp>>,
    headers: HeaderMap,
    body: Bytes,
) -> Response {
    let https = match refuse_post(&console, &headers) {
        Ok(https) => https,
        Err(refused) => return refused,
    };
    let Some(key) = &console.config.key else {
        return StatusCode::NO_CONTENT.into_response();
    };
    let peer = peer.map(|Extension(p)| p.0);
    // A token from the peer's bucket first (checked and taken at once): without one, the guess
    // is not evaluated.
    if let Some(wait) = console.limiter.wait(peer) {
        return too_many(wait);
    }
    let sent = serde_json::from_slice::<serde_json::Value>(&body)
        .ok()
        .and_then(|v| v.get("key").and_then(|k| k.as_str()).map(str::to_string));
    let Some(sent) = sent else {
        return error(StatusCode::BAD_REQUEST, "send {\"key\": \"…\"}");
    };
    if !key.admits(&sent) {
        return match console.limiter.failed() {
            Some(wait) => too_many(wait),
            None => error(StatusCode::UNAUTHORIZED, "that is not the console key"),
        };
    }
    console.limiter.succeeded(peer);
    match console.sessions.open() {
        Ok(id) => (
            StatusCode::NO_CONTENT,
            [
                (header::SET_COOKIE, console.cookie(&id, false, https)),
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
    let https = match refuse_post(&console, &headers) {
        Ok(https) => https,
        Err(refused) => return refused,
    };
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
        [(header::SET_COOKIE, console.cookie("", true, https))],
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
    if console.config.key.is_none() {
        return forward(&console, "/v1/engine/events", uri.query(), &headers).await;
    }
    let Some(id) = console.session(&headers) else {
        return unauthorized();
    };
    let Some(ended) = console.sessions.ended(&id) else {
        return unauthorized();
    };
    let response = forward(&console, "/v1/engine/events", uri.query(), &headers).await;
    // The stream lives as long as its session: sign-out, expiry or eviction ends the body.
    let (parts, body) = response.into_parts();
    let sessions = Arc::clone(&console.sessions);
    let end = async move {
        let mut ended = ended;
        loop {
            tokio::select! {
                changed = ended.changed() => if changed.is_err() || *ended.borrow() { return },
                () = tokio::time::sleep(SESSION_CHECK) => if !sessions.is_live(&id) { return },
            }
        }
    };
    let guarded = Until {
        inner: body.into_data_stream(),
        end: Box::pin(end),
    };
    Response::from_parts(parts, Body::from_stream(guarded))
}

/// How often a streaming session is checked for idle expiry (sign-out ends it at once).
const SESSION_CHECK: Duration = Duration::from_secs(30);

/// A body stream that ends when `end` completes.
struct Until {
    inner: axum::body::BodyDataStream,
    end: Pin<Box<dyn Future<Output = ()> + Send>>,
}

impl Stream for Until {
    type Item = Result<Bytes, axum::Error>;

    fn poll_next(mut self: Pin<&mut Self>, cx: &mut Context<'_>) -> Poll<Option<Self::Item>> {
        if self.end.as_mut().poll(cx).is_ready() {
            return Poll::Ready(None);
        }
        Pin::new(&mut self.inner).poll_next(cx)
    }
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
