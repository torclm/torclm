//! The embedded web console (0.9.0, design `docs/console.md`): a reader of the engine's
//! self-description and live event stream, served by the engine's own binary.
//!
//! The console is a set of routes under `/console/`: the page and its files
//! ([`assets`], embedded at build time), and its JSON routes under `/console/api/` ([`api`]):
//! `session`, `login`, `logout`, `describe`, `events` (the event stream, spec "TorcLM engine
//! events v1") and `metrics-snapshot`. It owns no data path: `describe` and `events` are the
//! serving side's own handlers, called in-process through a [`Backend`] (no network hop, no
//! CORS, the API key never reaches the browser), so the same console runs over `torclm serve`
//! and over the CPU-only mock engine (`torclm-mock --console`).
//!
//! Security (design §6.3): a key file makes the console ask for the key once, which opens a
//! session held in an `HttpOnly; SameSite=Strict` cookie ([`auth`]); state-changing routes
//! check `Origin`; every response carries a strict Content Security Policy (no inline script or
//! style, no `eval`, nothing from another origin) and the usual hardening headers; every route
//! checks `Host` ([`host`]). Without a key file the console is open: on a loopback address
//! that is the machine's own user; on another address the server starts with a warning
//! ([`warning`]), logged and shown in the console's header.

pub mod api;
pub mod assets;
pub mod auth;
pub mod host;

use std::net::IpAddr;
use std::path::Path;
use std::sync::Arc;

use axum::Router;
use axum::extract::{DefaultBodyLimit, Request, State};
use axum::http::{HeaderValue, StatusCode, header};
use axum::middleware::{Next, from_fn, from_fn_with_state};
use axum::response::{IntoResponse, Redirect, Response};
use axum::routing::{get, post};

use auth::{Clock, ConsoleKey, IDLE, LoginLimiter, Sessions};
use host::AllowedHosts;

/// The Content Security Policy of every console response (design §6.3).
pub const CSP: &str = "default-src 'none'; script-src 'self'; style-src 'self'; \
                       font-src 'self'; img-src 'self' data:; connect-src 'self'; \
                       base-uri 'none'; form-action 'self'; frame-ancestors 'none'";

/// The shortest console key accepted (from a key file, or the API key standing in for one).
pub const MIN_KEY_CHARS: usize = 16;

/// Event-stream readers the console may hold at once (its tabs), apart from the public
/// route's cap.
pub const CONSOLE_READERS: usize = 4;

/// The largest body a console route reads (a login is a few dozen bytes).
const BODY_LIMIT: usize = 16 << 10;

/// What the console reads from the serving side, in-process.
#[derive(Clone)]
pub struct Backend {
    /// Serves `GET /v1/engine/describe` and `GET /v1/engine/events` with no key check (the
    /// console checks its own session first); never exposed on a listener by itself.
    pub router: Router,
    /// The counts of `metrics-snapshot`, read at each `GET /console/api/metrics-snapshot`.
    pub snapshot: Arc<dyn Fn() -> serde_json::Value + Send + Sync>,
}

/// How the console is exposed.
#[derive(Clone)]
pub struct ConsoleConfig {
    /// The console key (`--console-key-file`); `None`: no login.
    pub key: Option<ConsoleKey>,
    /// The `Host` values the console answers for.
    pub hosts: AllowedHosts,
    /// Shown in the console's header while it lasts (see [`warning`]).
    pub warning: Option<String>,
    /// Whether the session cookie is marked `Secure` (the console is reached over TLS, through
    /// a proxy that terminates it).
    pub secure_cookie: bool,
    /// The clock of sessions and login limits (tests move it by hand).
    pub clock: Clock,
}

impl ConsoleConfig {
    /// A console bound to `bind`, reached also by `names`, with `key` if any, and the warning
    /// [`warning`] gives for them.
    pub fn new(bind: IpAddr, names: &[String], key: Option<ConsoleKey>) -> ConsoleConfig {
        ConsoleConfig {
            warning: warning(bind, names, key.is_some()),
            key,
            hosts: AllowedHosts::new(bind, names),
            secure_cookie: false,
            clock: auth::system_clock(),
        }
    }
}

/// The warning of a console without a key that may be reached from elsewhere: bound to an
/// address other than loopback, or answering for a host name other than a loopback one
/// (`--allowed-host`, the sign of a reverse proxy in front). `None` with a key, or when only
/// the machine itself can reach it. A warning, not a refusal (the owner's answer of
/// 1 January 2027).
pub fn warning(bind: IpAddr, names: &[String], has_key: bool) -> Option<String> {
    if has_key {
        return None;
    }
    let loopback_name = |n: &String| {
        let n = host::normalize_host(n);
        let bare = n.trim_start_matches('[').trim_end_matches(']');
        n == "localhost" || bare.parse::<IpAddr>().is_ok_and(|ip| ip.is_loopback())
    };
    let outside: Vec<&String> = names.iter().filter(|n| !loopback_name(n)).collect();
    if bind.is_loopback() && outside.is_empty() {
        return None;
    }
    let reach = if bind.is_loopback() {
        format!(
            "reached as {} (--allowed-host)",
            outside
                .iter()
                .map(|n| n.as_str())
                .collect::<Vec<_>>()
                .join(", ")
        )
    } else {
        format!("on {bind}")
    };
    Some(format!(
        "console open without a key {reach}: anyone who can reach it sees every request's \
         timings (set --console-key-file)"
    ))
}

/// The peer address of a request, when the serving side knows it (a request extension it sets
/// from the connection): the sign-in's failures are counted per address.
#[derive(Clone, Copy, Debug)]
pub struct PeerIp(pub IpAddr);

/// Reads the console key from `path`: its content without trailing white space; an empty key,
/// or one shorter than 16 characters, is refused (a guessable key).
pub fn read_key_file(path: &Path) -> Result<ConsoleKey, String> {
    let text = std::fs::read_to_string(path)
        .map_err(|e| format!("cannot read the console key file {}: {e}", path.display()))?;
    let key = text.trim_end();
    if key.chars().count() < MIN_KEY_CHARS {
        return Err(format!(
            "the console key file {} holds a key shorter than 16 characters",
            path.display()
        ));
    }
    Ok(ConsoleKey::new(key))
}

/// The console's state.
#[derive(Clone)]
pub(crate) struct Console {
    pub(crate) config: Arc<ConsoleConfig>,
    pub(crate) sessions: Arc<Sessions>,
    pub(crate) limiter: Arc<LoginLimiter>,
    pub(crate) backend: Backend,
}

/// The console's routes, all under `/console`, for a listener that serves other routes too
/// (the API listener): merge them into its router.
pub fn router(config: ConsoleConfig, backend: Backend) -> Router {
    let console = Console {
        sessions: Arc::new(Sessions::new(IDLE, Arc::clone(&config.clock))),
        limiter: Arc::new(LoginLimiter::new(Arc::clone(&config.clock))),
        config: Arc::new(config),
        backend,
    };
    let hosts = console.config.hosts.clone();
    Router::new()
        .route(
            "/console",
            get(|| async { Redirect::permanent("/console/") }),
        )
        .route("/console/", get(api::page))
        .route("/console/api/session", get(api::session))
        .route("/console/api/login", post(api::login))
        .route("/console/api/logout", post(api::logout))
        .route("/console/api/describe", get(api::describe))
        .route("/console/api/events", get(api::events))
        .route("/console/api/metrics-snapshot", get(api::metrics_snapshot))
        .route(
            "/console/api/{*rest}",
            get(api::no_route).post(api::no_route),
        )
        .route("/console/{*path}", get(api::asset))
        .layer(DefaultBodyLimit::max(BODY_LIMIT))
        .layer(from_fn_with_state(hosts, require_host))
        .layer(from_fn(security_headers))
        .with_state(console)
}

/// The console alone on its own listener (`--console-port`): [`router`], `/` sending to
/// `/console/`, and a 404 for the rest, every answer with the console's headers.
pub fn listener_router(config: ConsoleConfig, backend: Backend) -> Router {
    let hosts = config.hosts.clone();
    router(config, backend)
        .route("/", get(|| async { Redirect::to("/console/") }))
        .fallback(|| async { api::error(StatusCode::NOT_FOUND, "no such route") })
        .layer(from_fn_with_state(hosts, require_host))
        .layer(from_fn(security_headers))
}

/// Refuses (403) a request whose `Host` is missing or not allowed.
async fn require_host(State(hosts): State<AllowedHosts>, request: Request, next: Next) -> Response {
    let admitted = request
        .headers()
        .get(header::HOST)
        .and_then(|v| v.to_str().ok())
        .is_some_and(|v| hosts.admits(v));
    if admitted {
        next.run(request).await
    } else {
        api::error(
            StatusCode::FORBIDDEN,
            "the Host header names a host this console does not answer for",
        )
    }
}

/// The headers of every console response (design §6.3).
async fn security_headers(request: Request, next: Next) -> Response {
    let mut response = next.run(request).await;
    let h = response.headers_mut();
    h.insert(
        header::CONTENT_SECURITY_POLICY,
        HeaderValue::from_static(CSP),
    );
    h.insert(
        header::X_CONTENT_TYPE_OPTIONS,
        HeaderValue::from_static("nosniff"),
    );
    h.insert(
        header::REFERRER_POLICY,
        HeaderValue::from_static("no-referrer"),
    );
    h.insert(
        "cross-origin-opener-policy",
        HeaderValue::from_static("same-origin"),
    );
    h.insert(
        "cross-origin-resource-policy",
        HeaderValue::from_static("same-origin"),
    );
    h.insert(header::X_FRAME_OPTIONS, HeaderValue::from_static("DENY"));
    response.into_response()
}
