//! TorcLM's HTTP server: OpenAI's Chat Completions over the engine thread (design §3.6, §3.7).
//!
//! - `POST /v1/chat/completions`: the request is parsed and checked ([`torclm_api::validate`]),
//!   the conversation rendered with the model's chat template and tokenized off the async
//!   threads, then submitted to the engine through its [`EngineHandle`]. The reply comes back as
//!   one JSON body, or as server-sent events (`stream: true`): a first chunk with the role,
//!   content deltas, a last chunk with the finish reason, a usage chunk when asked, `[DONE]`.
//! - `GET /v1/models`: the one served model. `GET /health`: 200, or 503 once the engine failed.
//! - `GET /v1/engine/describe`: what the engine runs ([`EngineDescription`]).
//! - `GET /v1/engine/events`: the live engine event stream, when started with one (`events`).
//!
//! Exposure (the calibration's hard rule): the server listens where its caller binds it (`torclm
//! serve` binds `127.0.0.1` unless `--host` says otherwise); with a key, every `/v1/` route needs
//! `Authorization: Bearer <key>`; bodies are limited ([`ServerConfig::body_limit`], 413 beyond);
//! at most [`ServerConfig::max_connections`] connections are open at once (more wait to be
//! accepted), and at most [`ServerConfig::prompt_workers`] requests are parsed, rendered and
//! tokenized at once (more wait for a turn), so the work done on requests before the engine sees
//! them is bounded in size and in number;
//! there is no CORS layer, and a request must say `Content-Type: application/json`, so a web
//! page cannot post to it without the browser asking first (a question nothing here answers).
//! Every route checks the `Host` header (DNS rebinding: a page whose name is made to resolve to
//! this machine is same-origin with the server, so CORS does not protect it, but its requests
//! still carry its own name): only loopback names and addresses, the configured address, any
//! IP literal when listening on all addresses, and the names given in
//! [`ServerConfig::allowed_hosts`] pass; anything else is a 403.
//! `GET /metrics` serves counts and timings in the Prometheus text format (OpenMetrics text when
//! asked): open, without the key (as vLLM's), behind the same `Host` check; never a request's text.
//! Each request writes one line to standard error: its id, the token counts, the finish reason
//! and the seconds, or the status and the field at fault. Never a prompt, a completion, a key,
//! or an error message (a message can quote the client's values).
//!
//! A client that goes away cancels its request: the SSE stream, or the pending JSON response,
//! owns a guard that sends the engine a cancel when it is dropped. A stop string is found here,
//! on the text, and also ends the request in the engine.

mod auth;
pub(crate) mod console;
mod describe;
mod error;
mod events;
mod ids;
mod limit;
mod reply;
mod reply_limit;
mod request_log;
mod routes;
mod stream;
mod telemetry;

use std::fmt;
use std::future::{Future, IntoFuture};
use std::net::{IpAddr, Ipv4Addr};
use std::num::NonZeroUsize;
use std::path::Path;
use std::sync::Arc;
use std::sync::atomic::AtomicBool;
use std::time::{Duration, SystemTime, UNIX_EPOCH};

use axum::Router;
use torclm_api::{ApiError, ChatTemplate, Message, RenderOptions, Tokenizer};
use torclm_engine::EngineHandle;
use torclm_model::generation::SamplingDefaults;

pub use console::warning as console_warning;
pub use describe::{
    DOCUMENT_TYPE, DescribeFacts, DeviceFacts, EngineDescription, MemoryFacts, ObservabilityFacts,
    SCHEMA_VERSION,
};
pub use reply::{Ending, Outcome, Reply};
pub use telemetry::otlp::{
    GENAI_SEMCONV, Otlp, OtlpError, OtlpFacts, OtlpOptions, OtlpSettings, Tuning,
};
pub use telemetry::{BuildInfo, FinishedReason, Telemetry};
pub use torclm_console::auth::ConsoleKey;
pub use torclm_console::host::normalize_host;

/// The default body limit: 2 MiB. A prompt at the 32,768-token context cap is about 130 to 200 KB
/// of text, so this leaves ample room for a long conversation and its tool schemas, while a body
/// can never cost much to parse, render and tokenize before the context check refuses it.
pub const DEFAULT_BODY_LIMIT: usize = 2 << 20;

/// The default cap on open connections: 128, far above the few clients the engine serves, and
/// with [`DEFAULT_BODY_LIMIT`] a bound of 256 MiB on the bodies waiting for a turn.
pub const DEFAULT_MAX_CONNECTIONS: usize = 128;

/// Events the engine's ring holds for the event stream's readers (seconds of history at decode
/// rates; [`torclm_engine::EngineConfig::events`]).
pub const EVENTS_RING: usize = torclm_events::RING_CAPACITY;

/// Readers of the event stream at once, by default (`--events-max-readers`).
pub const EVENTS_MAX_READERS: usize = torclm_events::DEFAULT_MAX_READERS;

/// The default port.
pub const DEFAULT_PORT: u16 = 8000;

/// How long [`serve`] waits, after its shutdown signal, for open connections to end before it
/// returns anyway: every stream has been told to end by then, so only a client that stopped
/// reading is still there.
pub const SHUTDOWN_GRACE: Duration = Duration::from_secs(10);

/// How the server is exposed and what it calls its model.
#[derive(Clone, PartialEq, Eq)]
pub struct ServerConfig {
    /// The address to listen on; `127.0.0.1` unless the operator asks for another.
    pub host: IpAddr,
    /// The port.
    pub port: u16,
    /// The key every `/v1/` request must carry as `Authorization: Bearer <key>`; `None`: no key.
    pub api_key: Option<String>,
    /// The model's name in `/v1/models` and in every response.
    pub served_model_name: String,
    /// The largest request body read, in bytes; a larger one is a 413.
    pub body_limit: usize,
    /// The most connections open at once; more wait in the listen queue until one closes.
    pub max_connections: usize,
    /// The most requests parsed, rendered and tokenized at once (the machine's CPU threads by
    /// default); more wait for a turn.
    pub prompt_workers: usize,
    /// Host names a request's `Host` header may carry besides the loopback names and addresses
    /// and [`host`](ServerConfig::host) (a name the machine is reached by, `--allowed-host`).
    pub allowed_hosts: Vec<String>,
    /// The output cap (`--override-generation-config`'s `max_new_tokens`): the reply limit of a
    /// request that sets none, and the most any request gets. `None`: no cap.
    pub max_new_tokens: Option<usize>,
    /// The live event stream, `GET /v1/engine/events` (`--events`): `Some(n)` serves it to at most
    /// `n` readers at once (`--events-max-readers`; the engine must run with its tap,
    /// [`torclm_engine::EngineConfig::events`]); `None` (the default) answers 404.
    pub events_max_readers: Option<usize>,
    /// The embedded web console (`--console`); `None` (the default): not served.
    pub console: Option<ConsoleSettings>,
}

/// How the console is served (`--console`, `--console-port`, `--console-key-file`).
#[derive(Clone, Debug, PartialEq, Eq, Default)]
pub struct ConsoleSettings {
    /// Its own listener's port (same address as the API); `None`: under `/console/` on the API
    /// listener.
    pub port: Option<u16>,
    /// The console key's digest, read from the key file; `None`: no sign-in (a warning when the
    /// address is not loopback).
    pub key: Option<ConsoleKey>,
}

impl ServerConfig {
    /// The defaults (`127.0.0.1`, port 8000, no key, a body limit of 2 MiB, 128 connections, one
    /// prompt worker a CPU thread, no extra host name) for a model served as `served_model_name`
    /// ([`served_name`] gives the model folder's name).
    pub fn new(served_model_name: impl Into<String>) -> ServerConfig {
        ServerConfig {
            host: IpAddr::V4(Ipv4Addr::LOCALHOST),
            port: DEFAULT_PORT,
            api_key: None,
            served_model_name: served_model_name.into(),
            body_limit: DEFAULT_BODY_LIMIT,
            max_connections: DEFAULT_MAX_CONNECTIONS,
            prompt_workers: std::thread::available_parallelism().map_or(1, NonZeroUsize::get),
            allowed_hosts: Vec::new(),
            max_new_tokens: None,
            events_max_readers: None,
            console: None,
        }
    }
}

/// Never shows the key, only whether there is one.
impl fmt::Debug for ServerConfig {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("ServerConfig")
            .field("host", &self.host)
            .field("port", &self.port)
            .field("api_key", &self.api_key.as_ref().map(|_| "<set>"))
            .field("served_model_name", &self.served_model_name)
            .field("body_limit", &self.body_limit)
            .field("max_connections", &self.max_connections)
            .field("prompt_workers", &self.prompt_workers)
            .field("allowed_hosts", &self.allowed_hosts)
            .field("max_new_tokens", &self.max_new_tokens)
            .field("events_max_readers", &self.events_max_readers)
            .field(
                "console",
                &self.console.as_ref().map(|c| (c.port, c.key.is_some())),
            )
            .finish()
    }
}

/// The name a model folder is served as by default: the folder's own name.
pub fn served_name(dir: &Path) -> String {
    dir.file_name()
        .map(|name| name.to_string_lossy().into_owned())
        .filter(|name| !name.is_empty())
        .unwrap_or_else(|| "model".to_string())
}

/// The text side of a model: its chat template and its tokenizer.
pub struct TextSide {
    /// The model's chat template.
    pub template: ChatTemplate,
    /// The model's tokenizer, shared with every reply's [`torclm_api::TextStream`].
    pub tokenizer: Arc<Tokenizer>,
}

/// Why a conversation could not become a prompt.
#[derive(Debug)]
pub enum PromptError {
    /// The chat template refused or failed on these messages: the client's to fix.
    Render(ApiError),
    /// The tokenizer failed on the rendered text.
    Encode(ApiError),
}

impl fmt::Display for PromptError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            PromptError::Render(e) | PromptError::Encode(e) => e.fmt(f),
        }
    }
}

impl TextSide {
    /// Reads the chat template and the tokenizer of the model folder `dir`.
    pub fn open(dir: &Path) -> Result<TextSide, ApiError> {
        Ok(TextSide {
            template: ChatTemplate::from_dir(dir)?,
            tokenizer: Arc::new(Tokenizer::from_dir(dir)?),
        })
    }

    /// The prompt ids of a conversation: rendered by the template, then tokenized (the rendered
    /// text carries its control tokens, so the tokenizer adds none).
    pub fn prompt(
        &self,
        messages: &[Message],
        options: &RenderOptions,
    ) -> Result<Vec<u32>, PromptError> {
        self.prompt_and_state(messages, options).map(|(ids, _)| ids)
    }

    /// [`TextSide::prompt`], and whether the rendered prompt ends inside an open `<think>`
    /// (so the reply starts in reasoning, see [`torclm_api::prompt_opens_reasoning`]).
    pub fn prompt_and_state(
        &self,
        messages: &[Message],
        options: &RenderOptions,
    ) -> Result<(Vec<u32>, bool), PromptError> {
        let text = self
            .template
            .render(messages, options)
            .map_err(PromptError::Render)?;
        let opens_reasoning = torclm_api::prompt_opens_reasoning(&text);
        let ids = self
            .tokenizer
            .encode(&text, false)
            .map_err(PromptError::Encode)?;
        Ok((ids, opens_reasoning))
    }
}

/// What every request handler shares.
#[derive(Clone)]
pub struct AppState {
    /// The engine thread's handle.
    pub engine: EngineHandle,
    /// Template and tokenizer.
    pub text: Arc<TextSide>,
    /// Exposure and names.
    pub config: Arc<ServerConfig>,
    /// The checkpoint's sampling defaults (`generation_config.json`), for the fields a request
    /// leaves out; `None`: greedy.
    pub defaults: Option<SamplingDefaults>,
    /// The ids that end a reply.
    pub eos: Vec<u32>,
    /// Set when a reply's events stopped without an end: the engine thread is gone.
    broken: Arc<AtomicBool>,
    /// One permit a request being parsed, rendered and tokenized ([`ServerConfig::prompt_workers`]).
    prompt_permits: Arc<tokio::sync::Semaphore>,
    /// Unix seconds when the state was made (the model's `created`).
    started: u64,
    /// `GET /v1/engine/describe`'s document (`None`: the route answers 404).
    description: Option<Arc<describe::Described>>,
    /// The metrics `GET /metrics` serves, recorded as requests end.
    pub telemetry: Arc<Telemetry>,
    /// The event stream (`None`: the route answers 404).
    events: Option<Arc<events::EventsState>>,
    /// Unix milliseconds of the last `GET /metrics` (0: never), for the console.
    scraped_ms: Arc<std::sync::atomic::AtomicU64>,
    /// Unix milliseconds when the state was made.
    started_ms: u64,
}

impl AppState {
    /// The state of a server over `engine`.
    pub fn new(
        engine: EngineHandle,
        text: Arc<TextSide>,
        config: ServerConfig,
        defaults: Option<SamplingDefaults>,
        eos: Vec<u32>,
    ) -> AppState {
        let prompt_permits = Arc::new(tokio::sync::Semaphore::new(config.prompt_workers.max(1)));
        let build = BuildInfo {
            version: env!("CARGO_PKG_VERSION").to_string(),
            commit: "unknown".to_string(),
            model: config.served_model_name.clone(),
            precision: "unknown".to_string(),
        };
        let telemetry = Arc::new(Telemetry::new(
            engine.clone(),
            build,
            engine.limits().bound(),
        ));
        // The console reads the stream too, without making the public route serve it.
        let events = config
            .events_max_readers
            .or(config.console.as_ref().map(|_| EVENTS_MAX_READERS))
            .filter(|_| engine.events_on())
            .map(|max| Arc::new(events::EventsState::new(max)));
        AppState {
            telemetry,
            engine,
            text,
            config: Arc::new(config),
            prompt_permits,
            defaults,
            eos,
            broken: Arc::new(AtomicBool::new(false)),
            started: unix_seconds(),
            description: None,
            events,
            scraped_ms: Arc::new(std::sync::atomic::AtomicU64::new(0)),
            started_ms: unix_millis(),
        }
    }

    /// Requests the event stream names and has not retired (tests: nothing leaks).
    #[doc(hidden)]
    pub fn event_names_live(&self) -> usize {
        self.events.as_ref().map_or(0, |e| e.names.live())
    }

    /// The state with the engine's description, served at `GET /v1/engine/describe`.
    pub fn with_description(mut self, description: &EngineDescription) -> AppState {
        self.description = Some(Arc::new(describe::Described::new(description)));
        self
    }
}

impl AppState {
    /// This state, with `torclm_build_info` naming the commit built from and the precision
    /// served (both `unknown` otherwise). Call before serving: the metrics start again empty.
    pub fn with_build_info(mut self, commit: Option<&str>, precision: &str) -> AppState {
        let build = BuildInfo {
            version: env!("CARGO_PKG_VERSION").to_string(),
            commit: commit.unwrap_or("unknown").to_string(),
            model: self.config.served_model_name.clone(),
            precision: precision.to_string(),
        };
        let telemetry = Telemetry::new(self.engine.clone(), build, self.engine.limits().bound());
        if let Some(otlp) = self.telemetry.otlp() {
            telemetry.set_otlp(otlp.clone());
        }
        self.telemetry = Arc::new(telemetry);
        self
    }

    /// This state, exporting over OTLP with `settings` (call inside the tokio runtime that
    /// serves: the exporters run on it). The exporter is returned too, to flush and stop it
    /// ([`Otlp::shutdown_blocking`]) once serving ends. Spans dropped for a full queue or a
    /// failed export are counted in `torclm_otlp_dropped_total`.
    pub fn with_otlp(
        self,
        settings: &OtlpSettings,
        tuning: Tuning,
        facts: OtlpFacts,
    ) -> Result<(AppState, Arc<Otlp>), OtlpError> {
        let otlp = Arc::new(Otlp::start(
            settings,
            tuning,
            facts,
            self.telemetry.otlp_dropped().clone(),
            self.engine.clone(),
        )?);
        self.telemetry.set_otlp(otlp.clone());
        Ok((self, otlp))
    }
}

/// Milliseconds since the Unix epoch (0 if the clock is before it).
pub(crate) fn unix_millis() -> u64 {
    SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map_or(0, |d| u64::try_from(d.as_millis()).unwrap_or(u64::MAX))
}

/// Seconds since the Unix epoch (0 if the clock is before it).
pub(crate) fn unix_seconds() -> u64 {
    SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map_or(0, |d| d.as_secs())
}

/// The routes, with the key check, the body limit and the state.
pub fn router(state: AppState) -> Router {
    routes::router(state)
}

/// Serves `router(state)` on `listener`, with at most [`ServerConfig::max_connections`] open at
/// once, until `shutdown` completes; then stops accepting, shuts the engine down (every open
/// stream ends with an error event), and returns once the open connections are done, or after
/// [`SHUTDOWN_GRACE`].
pub async fn serve(
    listener: tokio::net::TcpListener,
    state: AppState,
    shutdown: impl Future<Output = ()> + Send + 'static,
) -> std::io::Result<()> {
    serve_with_console(listener, None, state, shutdown).await
}

/// [`serve`], and the console on `console_listener` when the state has a console with its own
/// port ([`ConsoleSettings::port`]): both stop on `shutdown`.
pub async fn serve_with_console(
    listener: tokio::net::TcpListener,
    console_listener: Option<tokio::net::TcpListener>,
    state: AppState,
    shutdown: impl Future<Output = ()> + Send + 'static,
) -> std::io::Result<()> {
    let console = match (console_listener, console::listener_router(&state)) {
        (Some(l), Some(router)) => Some((l, router)),
        _ => None,
    };
    let engine = state.engine.clone();
    let listener = limit::Limited::new(listener, state.config.max_connections);
    let (told, stopping) = tokio::sync::oneshot::channel::<()>();
    let signal = async move {
        shutdown.await;
        engine.shutdown();
        let _ = told.send(());
    };
    let (console_stop, console_stopping) = tokio::sync::watch::channel(false);
    let console_task = console.map(|(listener, router)| {
        let mut stopping = console_stopping;
        let listener = limit::Limited::new(listener, state.config.max_connections);
        tokio::spawn(
            axum::serve(
                listener,
                router
                    .layer(axum::middleware::from_fn(limit::peer_ip))
                    .into_make_service_with_connect_info::<limit::Peer>(),
            )
            .with_graceful_shutdown(async move {
                let _ = stopping.wait_for(|stop| *stop).await;
            })
            .into_future(),
        )
    });
    let signal = async move {
        signal.await;
        let _ = console_stop.send(true);
    };
    let app = router(state)
        .layer(axum::middleware::from_fn(limit::peer_ip))
        .into_make_service_with_connect_info::<limit::Peer>();
    let server = axum::serve(listener, app)
        .with_graceful_shutdown(signal)
        .into_future();
    let grace = async move {
        match stopping.await {
            Ok(()) => tokio::time::sleep(SHUTDOWN_GRACE).await,
            Err(_) => std::future::pending().await,
        }
    };
    let served = tokio::select! {
        served = server => served,
        () = grace => Ok(()),
    };
    if let Some(task) = console_task {
        task.abort();
    }
    served
}
