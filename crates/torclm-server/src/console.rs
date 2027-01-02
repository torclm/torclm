//! The embedded web console over this server (`torclm serve --console`, crate `torclm-console`):
//! its backend (the description and the event stream, called in-process, with no key check:
//! the console checks its own session first) and its `metrics-snapshot`.

use std::sync::Arc;
use std::sync::atomic::Ordering;

use axum::Router;
use axum::extract::State;
use axum::http::HeaderMap;
use axum::response::Response;
use axum::routing::get;
use serde_json::{Value, json};
use torclm_console::{Backend, ConsoleConfig};
use torclm_engine::Health;

use crate::AppState;

/// The console's configuration for this server, when it serves one.
fn config(state: &AppState) -> Option<ConsoleConfig> {
    let settings = state.config.console.as_ref()?;
    Some(ConsoleConfig::new(
        state.config.host,
        &state.config.allowed_hosts,
        settings.key.clone(),
    ))
}

/// The routes the console reads, in-process only.
fn backend(state: &AppState) -> Backend {
    let router = Router::new()
        .route("/v1/engine/describe", get(describe))
        .route("/v1/engine/events", get(crate::events::events_for_console))
        .with_state(state.clone());
    let snapshot_state = state.clone();
    Backend {
        router,
        snapshot: Arc::new(move || snapshot(&snapshot_state)),
    }
}

async fn describe(State(state): State<AppState>, headers: HeaderMap) -> Response {
    match &state.description {
        Some(described) => described.respond(&headers),
        None => crate::routes::not_found().await,
    }
}

/// The console's routes to merge into the API listener's router: `Some` when the console is
/// on and has no port of its own.
pub(crate) fn mounted_router(state: &AppState) -> Option<Router> {
    let settings = state.config.console.as_ref()?;
    if settings.port.is_some() {
        return None;
    }
    Some(torclm_console::router(config(state)?, backend(state)))
}

/// The console alone, for its own listener: `Some` when the console has a port.
pub(crate) fn listener_router(state: &AppState) -> Option<Router> {
    state.config.console.as_ref()?.port?;
    Some(torclm_console::listener_router(
        config(state)?,
        backend(state),
    ))
}

/// The warning of this server's console, if any (logged at start; the console shows it too).
pub fn warning(config: &crate::ServerConfig) -> Option<String> {
    let console = config.console.as_ref()?;
    torclm_console::warning(config.host, console.key.is_some())
}

/// `metrics-snapshot`: health, start, the last scrape, OTLP, the event stream's readers.
fn snapshot(state: &AppState) -> Value {
    let failed = state.engine.health() == Health::Failed || state.broken.load(Ordering::SeqCst);
    let scraped = state.scraped_ms.load(Ordering::Relaxed);
    let (readers, dropped, max) = state.events.as_ref().map_or((0, 0, 0), |e| {
        (e.readers.open(), e.readers.dropped(), e.max_readers)
    });
    json!({
        "health": if failed { "failed" } else { "ok" },
        "started_unix_ms": state.started_ms,
        "metrics": {"enabled": true, "path": "/metrics",
                    "last_scrape_unix_ms": (scraped > 0).then_some(scraped)},
        "otlp": {"enabled": false, "endpoint": null, "dropped_total": 0},
        "events": {"public": state.config.events_max_readers.is_some(),
                   "path": "/v1/engine/events", "readers": readers, "max_readers": max,
                   "dropped_total": dropped},
    })
}
