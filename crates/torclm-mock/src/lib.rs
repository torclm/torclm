//! A CPU-only mock engine (0.9.0 W17): it serves what an inference engine's observers read,
//! `GET /metrics`, `GET /v1/engine/describe` and `GET /v1/engine/events`, from a scenario
//! ([`Scenario`]: quiet, busy with a queue, EAGLE-3 speculation, a mixture-of-experts model, a
//! slow reader producing `stream.gap`), with no model and no GPU.
//!
//! It is the event spec's reference emitter: its events go through the same crate as the
//! engine's ([`torclm_events`]: types, envelope, handshake, transport), and its tests validate
//! every event against the spec's JSON Schemas. A console or a conformance reader can be built
//! and tried against it on any machine.

mod metrics;
pub mod scenario;
pub mod sim;

use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::{Arc, Mutex, PoisonError};

use axum::Router;
use axum::extract::State;
use axum::http::{HeaderMap, HeaderValue, StatusCode, Uri, header};
use axum::response::{IntoResponse, Response};
use axum::routing::get;
use serde_json::Value;
use sha2::{Digest, Sha256};
use torclm_events::data::{EventData, Granted, Hello, Server};
use torclm_events::handshake::negotiate;
use torclm_events::sse::{self, Connection, Readers};
use torclm_events::{DEFAULT_MAX_RATE, DEFAULT_MAX_READERS, SPEC_MAJORS, THINNED};

pub use scenario::Scenario;
use sim::Sim;

/// A running mock: its simulated engine and what it serves.
#[derive(Clone)]
pub struct Mock {
    sim: Arc<Mutex<Sim>>,
    readers: Readers,
    describe: Arc<(Vec<u8>, String)>,
    source: Arc<str>,
    /// Unix milliseconds of the last `GET /metrics` (0: never) and of the mock's start.
    scraped_ms: Arc<AtomicU64>,
    started_ms: u64,
}

impl Mock {
    /// A mock playing `scenario`, its engine not yet started ([`Mock::run`]).
    pub fn new(scenario: Scenario) -> Result<Mock, String> {
        let mut doc: Value = scenario.description()?;
        // What the mock serves of the observability routes (W19: the console reads it).
        doc["observability"] = serde_json::json!({
            "metrics": {"path": "/metrics"},
            "events": {"path": "/v1/engine/events", "enabled": true, "spec": ["1.0"]},
            "otlp": {"enabled": false},
        });
        let body = serde_json::to_vec(&doc).map_err(|e| e.to_string())?;
        let digest = Sha256::digest(&body);
        let hex: String = digest[..16].iter().map(|b| format!("{b:02x}")).collect();
        Ok(Mock {
            sim: Arc::new(Mutex::new(Sim::new(scenario))),
            readers: Readers::new(DEFAULT_MAX_READERS),
            describe: Arc::new((body, format!("\"{hex}\""))),
            source: Arc::from(format!("torclm-mock/{}", sse::random_id())),
            scraped_ms: Arc::new(AtomicU64::new(0)),
            started_ms: sse::now_us() / 1000,
        })
    }

    /// Runs the simulated engine on the current runtime until the mock is dropped.
    pub fn run(&self) -> tokio::task::JoinHandle<()> {
        let sim = Arc::downgrade(&self.sim);
        tokio::spawn(async move {
            loop {
                let Some(sim) = sim.upgrade() else { return };
                let pause = sim.lock().unwrap_or_else(PoisonError::into_inner).step();
                drop(sim);
                tokio::time::sleep(pause).await;
            }
        })
    }

    /// The routes.
    pub fn router(&self) -> Router {
        Router::new()
            .route("/metrics", get(metrics))
            .route("/v1/engine/describe", get(describe))
            .route("/v1/engine/events", get(events))
            .route("/health", get(|| async { StatusCode::OK }))
            .with_state(self.clone())
    }

    /// The routes with the embedded console under `/console/` (`torclm-mock --console`): the
    /// console reads this mock's description and event stream in-process, as it reads
    /// `torclm serve`'s.
    pub fn router_with_console(&self, config: torclm_console::ConsoleConfig) -> Router {
        let mock = self.clone();
        let backend = torclm_console::Backend {
            router: self.router(),
            snapshot: Arc::new(move || mock.snapshot()),
        };
        self.router().merge(torclm_console::router(config, backend))
    }

    /// The console's `metrics-snapshot`: the observability routes' state.
    pub fn snapshot(&self) -> Value {
        let scraped = self.scraped_ms.load(Ordering::Relaxed);
        serde_json::json!({
            "health": "ok",
            "started_unix_ms": self.started_ms,
            "metrics": {"enabled": true, "path": "/metrics",
                        "last_scrape_unix_ms": (scraped > 0).then_some(scraped)},
            "otlp": {"enabled": false, "endpoint": null, "dropped_total": 0},
            "events": {"public": true, "path": "/v1/engine/events",
                       "readers": self.readers.open(), "max_readers": DEFAULT_MAX_READERS,
                       "dropped_total": self.readers.dropped()},
        })
    }
}

async fn describe(State(mock): State<Mock>, headers: HeaderMap) -> Response {
    let (body, etag) = &*mock.describe;
    let tag = HeaderValue::from_str(etag).unwrap_or(HeaderValue::from_static("\"\""));
    let hit = headers
        .get(header::IF_NONE_MATCH)
        .and_then(|v| v.to_str().ok())
        .is_some_and(|v| v.split(',').any(|t| t.trim() == etag || t.trim() == "*"));
    if hit {
        return (StatusCode::NOT_MODIFIED, [(header::ETAG, tag)]).into_response();
    }
    (
        [
            (header::ETAG, tag),
            (
                header::CONTENT_TYPE,
                HeaderValue::from_static("application/json"),
            ),
        ],
        body.clone(),
    )
        .into_response()
}

async fn metrics(State(mock): State<Mock>) -> Response {
    mock.scraped_ms
        .store(sse::now_us() / 1000, Ordering::Relaxed);
    let text = {
        let sim = mock.sim.lock().unwrap_or_else(PoisonError::into_inner);
        metrics::render(&sim, &mock.readers)
    };
    (
        [(
            header::CONTENT_TYPE,
            "text/plain; version=0.0.4; charset=utf-8",
        )],
        text,
    )
        .into_response()
}

async fn events(State(mock): State<Mock>, uri: Uri, headers: HeaderMap) -> Response {
    let grant = match negotiate(uri.query(), &headers, DEFAULT_MAX_RATE) {
        Ok(grant) => grant,
        Err(refusal) => return sse::refused(refusal),
    };
    let Some(slot) = mock.readers.admit() else {
        return sse::too_many_readers(DEFAULT_MAX_READERS);
    };
    // The snapshot and the ring are taken under the engine's lock, between two steps.
    let (seq, at, snapshot, ring) = mock
        .sim
        .lock()
        .unwrap_or_else(PoisonError::into_inner)
        .subscribe();
    let hello = EventData::Hello(Box::new(Hello {
        seq,
        spec_version: grant.version_string(),
        server: Server {
            name: "torclm-mock".to_string(),
            version: env!("CARGO_PKG_VERSION").to_string(),
            commit: None,
            spec_majors: SPEC_MAJORS.to_vec(),
        },
        granted: Granted {
            types: grant.types.iter().map(|t| (*t).to_string()).collect(),
            max_rate: grant.max_rate,
            thinned: THINNED.iter().map(|t| (*t).to_string()).collect(),
        },
        describe_etag: Some(mock.describe.1.clone()),
        snapshot,
        resumed: None,
    }));
    let connection = Connection {
        grant,
        source: Arc::clone(&mock.source),
        id: sse::random_id(),
        hello,
        hello_us: at,
        slot,
    };
    sse::respond(
        connection,
        ring,
        |item: &sim::Item| (item.data.clone(), item.unix_us),
        &mock.readers,
    )
}
