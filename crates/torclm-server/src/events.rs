//! `GET /v1/engine/events` (0.9.0 W17): the live engine event stream, spec "TorcLM engine
//! events v1" (`docs/spec/events/README.md`).
//!
//! Off unless the server was started with events (`torclm serve --events`: the engine keeps its
//! tap, [`torclm_engine::tap`]); then on the API listener, behind the API key like every `/v1/`
//! route. A connection is admitted if a reader place is free (else `503`), negotiates its
//! version, types and rate ([`torclm_events::handshake`]; `406` or `400` when it cannot),
//! subscribes on the engine thread (a snapshot and every event after it), and is served by the
//! shared transport ([`torclm_events::sse`]): `hello`, events as CloudEvents, `stream.gap` for
//! what it lost, a keepalive comment every 15 s.
//!
//! The engine names requests by number; this side maps each to its public id (the response's
//! `id`), registered before the engine sees the request ([`Names`]). No event carries prompt or
//! reply text, a token id, a client address or a key.

mod convert;
mod names;

use std::sync::Arc;

use axum::extract::State;
use axum::http::{HeaderMap, Uri};
use axum::response::{IntoResponse, Response};
use torclm_events::data::{EventData, Granted, Hello, Server};
use torclm_events::handshake::negotiate;
use torclm_events::sse::{self, Connection, Readers};
use torclm_events::{DEFAULT_MAX_RATE, SPEC_MAJORS, THINNED};

pub(crate) use names::{NameGuard, Names};

use crate::AppState;

/// The event stream's state, when the server serves one.
pub(crate) struct EventsState {
    pub(crate) readers: Readers,
    /// The console's readers, capped apart ([`torclm_console::CONSOLE_READERS`]): console tabs
    /// never take the public route's places, nor the reverse.
    pub(crate) console_readers: Readers,
    pub(crate) names: Arc<Names>,
    /// The CloudEvents `source`: a random instance id.
    source: Arc<str>,
    pub(crate) max_readers: usize,
    /// Held while a scrape brings `torclm_events_dropped_total` up to the readers' count.
    pub(crate) scrape: std::sync::Mutex<()>,
}

impl EventsState {
    pub(crate) fn new(max_readers: usize) -> EventsState {
        EventsState {
            readers: Readers::new(max_readers),
            console_readers: Readers::new(torclm_console::CONSOLE_READERS),
            names: Arc::new(Names::default()),
            source: Arc::from(torclm_events::instance_source()),
            max_readers,
            scrape: std::sync::Mutex::new(()),
        }
    }
}

/// `GET /v1/engine/events` on the API listener: 404 unless `--events` (the console's stream
/// alone does not make it public).
pub(crate) async fn events(
    State(state): State<AppState>,
    uri: Uri,
    headers: HeaderMap,
) -> Response {
    if state.config.events_max_readers.is_none() {
        return crate::routes::not_found().await;
    }
    serve_events(state, uri, headers, false).await
}

/// The same stream for the console, in-process (the console checked its session).
pub(crate) async fn events_for_console(
    State(state): State<AppState>,
    uri: Uri,
    headers: HeaderMap,
) -> Response {
    serve_events(state, uri, headers, true).await
}

async fn serve_events(state: AppState, uri: Uri, headers: HeaderMap, console: bool) -> Response {
    let Some(events) = state.events.as_ref() else {
        return crate::routes::not_found().await;
    };
    let (readers, cap) = if console {
        (&events.console_readers, torclm_console::CONSOLE_READERS)
    } else {
        (&events.readers, events.max_readers)
    };
    let grant = match negotiate(uri.query(), &headers, DEFAULT_MAX_RATE) {
        Ok(grant) => grant,
        Err(refusal) => return sse::refused(refusal),
    };
    let Some(slot) = readers.admit() else {
        return sse::too_many_readers(cap);
    };
    let Some(sub) = state.engine.subscribe_events().await else {
        // The engine is gone (shutting down, or failed).
        return crate::error::HttpError::server("the engine is not running").into_response();
    };
    let described = state.description.as_deref();
    let (version, commit) = described.map_or_else(
        || (env!("CARGO_PKG_VERSION").to_string(), None),
        |d| d.server.clone(),
    );
    let names = Arc::clone(&events.names);
    let hello = EventData::Hello(Box::new(Hello {
        seq: sub.snapshot.seq,
        spec_version: grant.version_string(),
        server: Server {
            name: "torclm".to_string(),
            version,
            commit,
            spec_majors: SPEC_MAJORS.to_vec(),
        },
        granted: Granted {
            types: grant.types.iter().map(|t| (*t).to_string()).collect(),
            max_rate: grant.max_rate,
            thinned: THINNED.iter().map(|t| (*t).to_string()).collect(),
        },
        describe_etag: described.map(crate::describe::Described::etag),
        snapshot: convert::snapshot(&sub.snapshot, &names),
        resumed: None,
    }));
    let connection = Connection {
        grant,
        source: Arc::clone(&events.source),
        id: sse::random_id(),
        hello,
        hello_us: sub.snapshot.unix_us,
        slot,
    };
    let context = convert::Context {
        names,
        model: state.config.served_model_name.clone(),
        weight_bytes_read: described.and_then(|d| d.weight_bytes_read),
    };
    let guard = sub.guard;
    let convert = move |stamped: &torclm_engine::tap::Stamped| {
        // The engine emits while this reader lives: the guard lives as long as this closure.
        let _ = &guard;
        (context.data(stamped), stamped.unix_us)
    };
    sse::respond(connection, sub.ring, convert, readers)
}
