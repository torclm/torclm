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

use torclm_cache::{BLOCK_SIZE, blocks_for};
use torclm_engine::{EngineConfig, EngineHandle, Session, SessionOptions, spawn};
use torclm_gpu::{Gpu, MemoryPlan, mem_total_bytes};
use torclm_model::generation::{SamplingDefaults, eos_ids, sampling_defaults};
use torclm_model::plan::{check_context, serve_request};
use torclm_model::{Checkpoint, LoadStats, ModelShape};
use torclm_server::{AppState, ServerConfig, TextSide, served_name};
use tracing::{info, warn};

use crate::config::{API_KEY_VARIABLE, Config};
use crate::error::CliError;
use crate::fmt::size;
use crate::logging::log_open;

/// What the command line asked for.
#[derive(Clone, PartialEq)]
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
    /// The most tokens one request holds, prompt and reply (`None`: the positions the model is
    /// served at).
    pub max_model_len: Option<usize>,
    /// Bytes of the KV pool, shared by every request (`None`: from the fraction, or 18 GiB).
    pub kv_cache_memory_bytes: Option<u64>,
    /// The fraction of the machine's memory the server may use (`None`: not given).
    pub gpu_memory_utilization: Option<f64>,
    /// Requests running at once.
    pub max_num_seqs: usize,
    /// Rows one step computes at most.
    pub max_num_batched_tokens: usize,
    /// Rows of a prompt chunk while another request runs.
    pub long_prefill_token_threshold: usize,
    /// Every projection on the tensor-core GEMM: a reply never depends on its companions.
    pub reproducible: bool,
    /// The start-up line naming the vLLM-only options given, if any.
    pub vllm_note: Option<String>,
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
            "--max-model-len {}: the model supports 1 to {} tokens",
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

/// The key to require and where it came from (`--api-key` or the variable): `(None, "")` when
/// there is none. Both given and different is refused, naming both and printing neither.
fn resolve_api_key(
    flag: Option<&str>,
    config: &Config,
) -> Result<(Option<String>, &'static str), CliError> {
    match (flag, config.api_key.as_deref()) {
        (Some(""), _) => Err(CliError::Usage(
            "--api-key is empty; give a key, or leave the flag out".to_string(),
        )),
        (Some(flag), Some(variable)) if flag != variable => Err(CliError::Usage(format!(
            "--api-key and {API_KEY_VARIABLE} are both set and differ; keep one of them"
        ))),
        (Some(flag), _) => Ok((Some(flag.to_string()), "--api-key")),
        (None, Some(variable)) => Ok((Some(variable.to_string()), API_KEY_VARIABLE)),
        (None, None) => Ok((None, "")),
    }
}

/// The KV pool's default size: 18 GiB, which is 131,072 tokens of an 8B model with 147,456 bytes a token, the pool the engine
/// had before `--kv-cache-memory-bytes`. Fixed, not a fraction of memory as in vLLM: the memory
/// is shared with the system.
pub const DEFAULT_KV_POOL_BYTES: u64 = 18 << 30;

/// The KV pool's size and what to say about how it was chosen.
#[derive(Debug, Clone, PartialEq, Eq)]
struct Pool {
    /// Bytes of pool.
    bytes: u64,
    /// A start-up line, when the choice deserves one.
    note: Option<String>,
}

/// The KV pool's bytes. `bytes` (`--kv-cache-memory-bytes`) wins over `fraction`
/// (`--gpu-memory-utilization`), as in vLLM, and says so when both are given. A `fraction` of
/// `total` bytes of memory is the budget for everything the server holds: the pool is what is
/// left after `fixed` (weights and workspace), refused with the numbers when nothing is left.
/// With neither, [`DEFAULT_KV_POOL_BYTES`].
fn pool_bytes(
    bytes: Option<u64>,
    fraction: Option<f64>,
    total: u64,
    fixed: u64,
) -> Result<Pool, CliError> {
    match (bytes, fraction) {
        (Some(bytes), None) => Ok(Pool { bytes, note: None }),
        (Some(bytes), Some(_)) => Ok(Pool {
            bytes,
            note: Some(
                "--gpu-memory-utilization is ignored: --kv-cache-memory-bytes sets the KV pool"
                    .to_string(),
            ),
        }),
        (None, None) => Ok(Pool {
            bytes: DEFAULT_KV_POOL_BYTES,
            note: None,
        }),
        (None, Some(fraction)) => {
            // `f64` to `u64` saturates; the fraction is in (0, 1], so the budget is at most `total`.
            let budget = ((total as f64) * fraction) as u64;
            let budget = budget.min(total);
            match budget.checked_sub(fixed).filter(|left| *left > 0) {
                Some(left) => Ok(Pool {
                    bytes: left,
                    note: Some(format!(
                        "--gpu-memory-utilization {fraction}: {} of {} for weights and \
                         workspace ({}) and a KV pool of {}",
                        size(budget),
                        size(total),
                        size(fixed),
                        size(left)
                    )),
                }),
                None => Err(CliError::Usage(format!(
                    "--gpu-memory-utilization {fraction} allows {} of the {} of memory; the \
                     weights and workspace alone need {}, so no KV pool is left: raise the \
                     fraction",
                    size(budget),
                    size(total),
                    size(fixed)
                ))),
            }
        }
    }
}

/// The KV pool's token slots for `bytes` of pool at `bytes_per_token` a token: whole blocks of
/// [`BLOCK_SIZE`], rounded down. It must hold one request of `max_model_len` tokens at least.
fn kv_pool_tokens(
    bytes: u64,
    bytes_per_token: u64,
    max_model_len: usize,
) -> Result<usize, CliError> {
    let tokens = usize::try_from(bytes / bytes_per_token.max(1)).unwrap_or(usize::MAX);
    let tokens = tokens - tokens % BLOCK_SIZE;
    if tokens < max_model_len {
        let needed = blocks_for(max_model_len).saturating_mul(BLOCK_SIZE) as u64 * bytes_per_token;
        return Err(CliError::Usage(format!(
            "--kv-cache-memory-bytes {} holds {tokens} tokens ({} a token) but --max-model-len \
             {max_model_len} needs {} at least: raise --kv-cache-memory-bytes or lower \
             --max-model-len",
            size(bytes),
            size(bytes_per_token),
            size(needed)
        )));
    }
    Ok(tokens)
}

/// Runs the command.
pub fn run(dir: &Path, options: Options, config: &Config) -> Result<(), CliError> {
    if !cfg!(feature = "kernels") {
        return Err(CliError::Unsupported(NO_KERNELS.to_string()));
    }
    let (api_key, key_source) = resolve_api_key(options.api_key.as_deref(), config)?;
    // The model's numbers decide the default context and the pool's tokens.
    let family = torclm_families::open(dir)?;
    let max_model_len = options
        .max_model_len
        .unwrap_or(family.shape().max_positions);
    let spec = family.state_spec();
    let bytes_per_token = spec.bytes_per_token();
    let pool = match (
        options.kv_cache_memory_bytes,
        options.gpu_memory_utilization,
    ) {
        (None, Some(fraction)) => {
            // Weights and workspace are counted as the memory plan counts them, with no pool.
            let weights = family.loadable(&Checkpoint::open(dir)?)?.device_bytes();
            let fixed = serve_request(
                weights,
                &spec,
                family.shape(),
                0,
                options.max_num_batched_tokens,
            )
            .total();
            pool_bytes(None, Some(fraction), mem_total_bytes()?, fixed)?
        }
        (bytes, fraction) => pool_bytes(bytes, fraction, 0, 0)?,
    };
    let kv_tokens = kv_pool_tokens(pool.bytes, bytes_per_token, max_model_len)?;
    drop(family);
    let engine_config = EngineConfig {
        max_running: options.max_num_seqs,
        step_rows: options.max_num_batched_tokens,
        prefill_cap: options.long_prefill_token_threshold,
        ..EngineConfig::default()
    };
    let session = SessionOptions {
        context: max_model_len,
        kv_tokens,
        step_rows: options.max_num_batched_tokens,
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
    print_started(&started, max_model_len);
    println!(
        "limits: context {} tokens per request, {} running, steps of {} rows, prompt chunks of \
         {} rows while others run{}",
        max_model_len,
        options.max_num_seqs,
        options.max_num_batched_tokens,
        options.long_prefill_token_threshold,
        if options.reproducible {
            "; reproducible (every projection on the tensor-core GEMM)"
        } else {
            ""
        }
    );
    if let Some(note) = &pool.note {
        println!("{note}");
    }
    if let Some(note) = &options.vllm_note {
        println!("{note}");
    }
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

#[cfg(test)]
mod tests {
    use super::*;

    /// An 8B model: 36 layers, 8 KV heads of 128, keys and values in BF16.
    const BYTES_PER_TOKEN_8B: u64 = 147_456;

    fn with_key(key: Option<&str>) -> Config {
        Config::from_reserve_gib(None)
            .unwrap()
            .with_api_key(key.map(str::to_string))
            .unwrap()
    }

    #[test]
    fn the_default_pool_holds_what_the_old_default_did() {
        let tokens = kv_pool_tokens(18 << 30, BYTES_PER_TOKEN_8B, 40_960).unwrap();
        assert_eq!(tokens, 131_072);
    }

    #[test]
    fn the_pool_is_whole_blocks_and_holds_one_full_request() {
        let tokens = kv_pool_tokens(10_000_000, 1000, 100).unwrap();
        assert_eq!(tokens, 10_000);
        assert_eq!(tokens % BLOCK_SIZE, 0);
        let error = kv_pool_tokens(1 << 30, BYTES_PER_TOKEN_8B, 40_960).unwrap_err();
        assert_eq!(error.exit_code(), 64);
        assert!(error.message().contains("--kv-cache-memory-bytes"));
        assert!(error.message().contains("--max-model-len 40960"));
    }

    const GIB: u64 = 1 << 30;

    #[test]
    fn a_fraction_of_the_memory_less_weights_and_workspace_is_the_pool() {
        // 120 GiB total, 0.5: a 60 GiB budget; 16 GiB of weights and 1 GiB of workspace.
        let pool = pool_bytes(None, Some(0.5), 120 * GIB, 17 * GIB).unwrap();
        assert_eq!(pool.bytes, 43 * GIB);
        assert!(pool.note.unwrap().contains("--gpu-memory-utilization 0.5"));
        // The whole machine.
        assert_eq!(
            pool_bytes(None, Some(1.0), 120 * GIB, 17 * GIB)
                .unwrap()
                .bytes,
            103 * GIB
        );
    }

    #[test]
    fn a_fraction_too_small_for_the_weights_is_refused_with_the_numbers() {
        for fraction in [0.1, 0.14] {
            let error = pool_bytes(None, Some(fraction), 120 * GIB, 17 * GIB).unwrap_err();
            assert_eq!(error.exit_code(), 64, "{fraction}");
            let message = error.message();
            assert!(message.contains("--gpu-memory-utilization"), "{message}");
            assert!(message.contains("no KV pool is left"), "{message}");
            assert!(message.contains("GiB"), "{message}");
        }
    }

    #[test]
    fn the_bytes_win_over_the_fraction_and_say_so() {
        let both = pool_bytes(Some(5 * GIB), Some(0.9), 120 * GIB, 17 * GIB).unwrap();
        assert_eq!(both.bytes, 5 * GIB);
        assert!(both.note.unwrap().contains("is ignored"));
        let bytes = pool_bytes(Some(5 * GIB), None, 120 * GIB, 17 * GIB).unwrap();
        assert_eq!((bytes.bytes, bytes.note), (5 * GIB, None));
    }

    #[test]
    fn with_neither_the_pool_is_18_gib() {
        let pool = pool_bytes(None, None, 120 * GIB, 17 * GIB).unwrap();
        assert_eq!((pool.bytes, pool.note), (18 * GIB, None));
        assert_eq!(
            kv_pool_tokens(pool.bytes, BYTES_PER_TOKEN_8B, 40_960).unwrap(),
            131_072
        );
    }

    #[test]
    fn a_pool_from_a_fraction_too_small_for_the_context_is_refused() {
        let pool = pool_bytes(None, Some(0.2), 120 * GIB, 17 * GIB).unwrap();
        assert_eq!(pool.bytes, 7 * GIB);
        let error = kv_pool_tokens(pool.bytes, BYTES_PER_TOKEN_8B, 131_072).unwrap_err();
        assert!(error.message().contains("--max-model-len 131072"));
    }

    #[test]
    fn the_flag_and_the_variable() {
        assert_eq!(resolve_api_key(None, &with_key(None)).unwrap(), (None, ""));
        let (key, from) = resolve_api_key(None, &with_key(Some("from-env"))).unwrap();
        assert_eq!((key.as_deref(), from), (Some("from-env"), API_KEY_VARIABLE));
        let (key, from) = resolve_api_key(Some("from-flag"), &with_key(None)).unwrap();
        assert_eq!((key.as_deref(), from), (Some("from-flag"), "--api-key"));
        // The same key twice is fine; the flag is the source.
        let (key, from) = resolve_api_key(Some("same"), &with_key(Some("same"))).unwrap();
        assert_eq!((key.as_deref(), from), (Some("same"), "--api-key"));
        assert!(resolve_api_key(Some(""), &with_key(None)).is_err());
    }

    #[test]
    fn two_different_keys_are_refused_without_printing_either() {
        let error =
            resolve_api_key(Some("flag-secret"), &with_key(Some("env-secret"))).unwrap_err();
        assert_eq!(error.exit_code(), 64);
        let message = error.message();
        assert!(message.contains("--api-key") && message.contains(API_KEY_VARIABLE));
        assert!(!message.contains("flag-secret") && !message.contains("env-secret"));
    }
}
