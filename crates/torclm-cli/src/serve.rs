//! `torclm serve --model <folder or hub id>`: the model behind an OpenAI-compatible endpoint.
//!
//! The engine thread loads the model (about 15 s for 16 GB of weights) before any async runtime exists,
//! then the HTTP side runs on tokio ([`torclm_server::serve`]). The listening socket is bound
//! first, so a busy port is refused before the load. SIGINT or SIGTERM shut down gracefully
//! (exit 0); an engine failure ends the server with exit 1.

use std::net::{IpAddr, SocketAddr};
use std::path::{Path, PathBuf};
use std::sync::Arc;
use std::time::Instant;

use torclm_cache::BLOCK_SIZE;
use torclm_engine::{EngineConfig, EngineHandle, Session, SessionOptions, spawn};
use torclm_gpu::{Gpu, MemoryPlan};
use torclm_model::generation::{SamplingDefaults, eos_ids, sampling_defaults};
use torclm_model::plan::check_context;
use torclm_model::{LoadStats, ModelShape};
use torclm_server::{AppState, ServerConfig, TextSide, served_name};
use tracing::{info, warn};

use crate::config::{API_KEY_VARIABLE, Config};
use crate::error::CliError;
use crate::fmt::size;
use crate::logging::log_open;

/// What the command line asked for.
#[derive(Clone, PartialEq, Eq)]
pub struct Options {
    /// The address to listen on.
    pub host: IpAddr,
    /// The port.
    pub port: u16,
    /// Host names clients may use besides the loopback ones and `host` (`--allowed-host`).
    pub allowed_hosts: Vec<String>,
    /// The model's name in the API (default: the hub id, or the folder's name).
    pub served_model_name: Option<String>,
    /// The key from `--api-key` (wins over `TORCLM_API_KEY`).
    pub api_key: Option<String>,
    /// The most tokens one request holds, prompt and reply.
    pub context: usize,
    /// Token slots of the KV pool, shared by every request.
    pub kv_tokens: usize,
    /// Requests running at once.
    pub max_running: usize,
    /// Rows one step computes at most.
    pub step_rows: usize,
    /// Rows of a prompt chunk while another request runs.
    pub prefill_cap: usize,
    /// Every projection on the tensor-core GEMM: a reply never depends on its companions.
    pub reproducible: bool,
}

/// What a command without GPU kernels says.
pub const NO_KERNELS: &str = "this build has no GPU kernels, so it cannot run a model; build \
    with `cargo oxide build --arch sm_121a --materialize-cubin -- --release -p torclm-cli \
    --features kernels`";

/// What the engine thread reports once the model is loaded.
pub struct Started {
    /// The engine.
    pub engine: EngineHandle,
    /// The memory plan the session was admitted with.
    pub plan: MemoryPlan,
    /// How the weights were loaded.
    pub load: LoadStats,
    /// The model's numbers.
    pub shape: ModelShape,
    /// Says so when the model declares more positions than the engine serves.
    pub position_note: Option<String>,
    /// `(kv_tokens, step_rows)`.
    pub geometry: (usize, usize),
    /// Seconds from the call to ready.
    pub seconds: f64,
}

/// Checks `context` against the model in `dir` (exit 64 when out of range), then starts the
/// engine thread over that model: the device and the session are opened on the thread, the GPU's
/// only owner. Blocks until the model is loaded: call it outside any async runtime.
pub fn start_engine(
    dir: &Path,
    session: SessionOptions,
    config: EngineConfig,
) -> Result<Started, CliError> {
    let family = torclm_families::open(dir)?;
    let position_note = family.position_note();
    check_context(family.shape(), session.context).map_err(|_| {
        CliError::Usage(format!(
            "--context {}: the model supports 1 to {} tokens",
            session.context,
            family.shape().max_positions
        ))
    })?;
    session
        .check()
        .map_err(|e| CliError::Usage(e.to_string()))?;
    config
        .check()
        .map_err(|e| CliError::Usage(format!("engine limits: {e}")))?;
    let started = Instant::now();
    info!(folder = %dir.display(), "opening model");
    let dir: PathBuf = dir.to_path_buf();
    let (facts_tx, facts_rx) = std::sync::mpsc::channel();
    let engine = spawn(config, move |inbox| {
        // The device and the model live on the engine thread only.
        let gpu = Gpu::open(0)?;
        let family = torclm_families::open(&dir)?;
        let shape = *family.shape();
        let session = Session::open_with(&gpu, &dir, family, &session, &mut log_open())?;
        let _ = facts_tx.send((
            *session.plan(),
            *session.load_stats(),
            shape,
            session.geometry(),
        ));
        inbox.run(session)
    })?;
    let (plan, load, shape, geometry) = facts_rx
        .recv()
        .map_err(|_| CliError::failed("the engine started without describing its model"))?;
    let seconds = started.elapsed().as_secs_f64();
    info!("ready in {seconds:.1} s");
    Ok(Started {
        engine,
        plan,
        load,
        shape,
        position_note,
        geometry,
        seconds,
    })
}

/// The start-up facts, one a line: weights, pool, workspace, total, memory, the probe, limits.
pub fn print_started(started: &Started, context: usize) {
    let r = &started.plan.request;
    let (kv_tokens, step_rows) = started.geometry;
    if let Some(note) = &started.position_note {
        println!("{note}");
    }
    println!(
        "weights: {}, loaded in {:.1} s",
        size(r.weights),
        started.load.seconds
    );
    println!(
        "KV pool: {kv_tokens} tokens in {} blocks of {BLOCK_SIZE}, {} requests at the full \
         context of {context}: {}",
        kv_tokens / BLOCK_SIZE,
        kv_tokens / context.max(1),
        size(r.state)
    );
    println!(
        "workspace for steps of {step_rows} rows: {}",
        size(r.workspace)
    );
    println!("total (weights + KV pool + workspace): {}", size(r.total()));
    println!("MemAvailable: {}", size(started.plan.available));
    println!("kept for the system: {}", size(started.plan.reserve));
    match started.plan.device {
        Some(device) => println!("device probe: {} allocatable", size(device)),
        None => println!("device probe: none"),
    }
    println!("usable: {}", size(started.plan.usable));
    println!("ready in {:.1} s", started.seconds);
}

fn print_sampling(defaults: Option<&SamplingDefaults>) {
    match defaults {
        Some(d) => println!(
            "sampling defaults (generation_config.json): temperature {}, top-k {}, top-p {}",
            d.temperature, d.top_k, d.top_p
        ),
        None => println!("sampling defaults: none (greedy unless a request asks)"),
    }
}

/// Runs the command.
pub fn run(dir: &Path, options: Options, config: &Config) -> Result<(), CliError> {
    if !cfg!(feature = "kernels") {
        return Err(CliError::Unsupported(NO_KERNELS.to_string()));
    }
    let (api_key, key_source) = match (&options.api_key, &config.api_key) {
        (Some(key), _) if key.is_empty() => {
            return Err(CliError::Usage(
                "--api-key is empty; give a key, or leave the flag out".to_string(),
            ));
        }
        (Some(key), _) => (Some(key.clone()), "--api-key"),
        (None, Some(key)) => (Some(key.clone()), API_KEY_VARIABLE),
        (None, None) => (None, ""),
    };
    let engine_config = EngineConfig {
        max_running: options.max_running,
        step_rows: options.step_rows,
        prefill_cap: options.prefill_cap,
        ..EngineConfig::default()
    };
    let session = SessionOptions {
        context: options.context,
        kv_tokens: options.kv_tokens,
        step_rows: options.step_rows,
        reserve: config.host_reserve_bytes,
        reproducible: options.reproducible,
    };
    // The text side first: a folder without a tokenizer or template fails before the load.
    let text = Arc::new(TextSide::open(dir)?);
    let eos = eos_ids(dir)?;
    let defaults = sampling_defaults(dir)?;
    let address = SocketAddr::new(options.host, options.port);
    let listener = std::net::TcpListener::bind(address)
        .and_then(|l| l.set_nonblocking(true).map(|()| l))
        .map_err(|e| CliError::failed(format!("cannot listen on {address}: {e}")))?;
    let address = listener.local_addr().unwrap_or(address);

    let started = start_engine(dir, session, engine_config)?;
    print_started(&started, options.context);
    println!(
        "limits: context {} tokens per request, {} running, steps of {} rows, prompt chunks of \
         {} rows while others run{}",
        options.context,
        options.max_running,
        options.step_rows,
        options.prefill_cap,
        if options.reproducible {
            "; reproducible (every projection on the tensor-core GEMM)"
        } else {
            ""
        }
    );
    print_sampling(defaults.as_ref());
    match &api_key {
        Some(_) => println!("API key: required (from {key_source})"),
        None => println!("API key: none"),
    }
    if api_key.is_none() && !options.host.is_loopback() {
        warn!(
            "listening on {address} without an API key: anyone who can reach this address can \
             use the model; set {API_KEY_VARIABLE}"
        );
    }
    let name = options
        .served_model_name
        .clone()
        .unwrap_or_else(|| served_name(dir));
    println!("model: {name}");
    if !options.allowed_hosts.is_empty() {
        println!("host names allowed: {}", options.allowed_hosts.join(", "));
    }
    println!("listening on http://{address}");
    info!(%address, "listening");

    let server = ServerConfig {
        host: options.host,
        port: address.port(),
        api_key,
        served_model_name: name,
        allowed_hosts: options.allowed_hosts.clone(),
        ..ServerConfig::new(String::new())
    };
    let engine = started.engine.clone();
    let state = AppState::new(started.engine, text, server, defaults, eos);
    serve_until_stopped(listener, state, engine)
}

/// Runs the HTTP side until a signal or the end of the engine thread; the engine's result.
fn serve_until_stopped(
    listener: std::net::TcpListener,
    state: AppState,
    engine: EngineHandle,
) -> Result<(), CliError> {
    // The thread that waits for the engine thread to end (after a shutdown or a failure).
    let ended = Arc::new(tokio::sync::Notify::new());
    let watcher = {
        let (engine, ended) = (engine.clone(), Arc::clone(&ended));
        std::thread::Builder::new()
            .name("torclm-engine-watch".to_string())
            .spawn(move || {
                let result = engine.join();
                ended.notify_one();
                result
            })
            .map_err(|e| CliError::failed(format!("starting a thread: {e}")))?
    };
    let runtime = tokio::runtime::Builder::new_multi_thread()
        .enable_all()
        .thread_name("torclm-http")
        .build()
        .map_err(|e| CliError::failed(format!("starting the async runtime: {e}")))?;
    let served = runtime.block_on(async move {
        let listener = tokio::net::TcpListener::from_std(listener)?;
        let shutdown = async move {
            tokio::select! {
                () = signal() => info!("shutting down: signal received"),
                () = ended.notified() => warn!("shutting down: the engine stopped"),
            }
        };
        torclm_server::serve(listener, state, shutdown).await
    });
    // Every stream was told to end; stop the HTTP side's tasks.
    runtime.shutdown_timeout(std::time::Duration::from_secs(1));
    engine.shutdown();
    let result = watcher
        .join()
        .map_err(|_| CliError::failed("the engine watcher panicked"))?;
    served.map_err(|e| CliError::failed(format!("serving: {e}")))?;
    result.map_err(|e| CliError::failed(format!("the engine failed: {e}")))
}

/// SIGINT (Ctrl-C) or SIGTERM. A signal that cannot be listened for is never received (the
/// server is then stopped by the other one, or by killing it).
async fn signal() {
    let interrupt = async {
        if tokio::signal::ctrl_c().await.is_err() {
            std::future::pending::<()>().await;
        }
    };
    #[cfg(unix)]
    let terminate = async {
        use tokio::signal::unix::{SignalKind, signal};
        match signal(SignalKind::terminate()) {
            Ok(mut term) => {
                term.recv().await;
            }
            Err(_) => std::future::pending::<()>().await,
        }
    };
    #[cfg(not(unix))]
    let terminate = std::future::pending::<()>();
    tokio::select! {
        () = interrupt => {}
        () = terminate => {}
    }
}
