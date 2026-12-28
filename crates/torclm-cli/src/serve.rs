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
use torclm_cache::BlockHash;
use torclm_engine::launch::LaunchOptions;
use torclm_engine::{
    EngineConfig, EngineHandle, Session, SessionOptions, checkpoint_name, prefix_root,
    rope_settings, spawn,
};
use torclm_gpu::{Gpu, MemoryPlan, mem_total_bytes};
use torclm_model::generation::{GenerationOverride, SamplingDefaults, eos_ids, sampling_defaults};
use torclm_model::plan::serve_request;
use torclm_model::{
    Checkpoint, GemmInput, HfOverrides, LoadStats, ModelShape, PrecisionConfig, PrecisionRequest,
    StepGeometry, WeightFormat, Workspace, Yarn,
};
use torclm_server::{AppState, ServerConfig, TextSide, served_name};
use tracing::{info, warn};

use crate::config::{API_KEY_VARIABLE, Config};
use crate::error::CliError;
use crate::fmt::size;
use crate::inspect::check_model_len;
use crate::logging::log_open;
use crate::options::{output_cap_line, prefix_cache_line, resolve_precision, spec_line};
use crate::pool::{kv_pool_tokens, pool_bytes};

/// What the command line asked for.
#[derive(Clone)]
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
    /// `--override-generation-config`: the output cap and the sampling defaults it replaces.
    pub generation_override: GenerationOverride,
    /// `--hf-overrides` (YaRN), none by default.
    pub hf_overrides: HfOverrides,
    /// Requests running at once.
    pub max_num_seqs: usize,
    /// Rows one step computes at most.
    pub max_num_batched_tokens: usize,
    /// Rows of a prompt chunk while another request runs.
    pub long_prefill_token_threshold: usize,
    /// Every projection on the tensor-core GEMM: a reply never depends on its companions.
    pub reproducible: bool,
    /// The precision options (`--exact`, `--kv-cache-dtype`, `--gemm-a`), resolved once the
    /// checkpoint's weight format is known.
    pub precision: PrecisionRequest,
    /// What the steps launch with (`--enforce-eager`, `--no-pdl`).
    pub launch: LaunchOptions,
    /// `--speculative-config` (`None`: off).
    pub spec: Option<torclm_engine::SpecConfig>,
    /// The EAGLE-3 drafter `spec` names, checked against the model (`None` for any other).
    pub drafter: Option<torclm_model::eagle3::Eagle3Checkpoint>,
    /// The prefix cache (`--enable-prefix-caching`, the default).
    pub prefix_caching: bool,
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
    /// How the checkpoint stores its projections.
    pub weights: WeightFormat,
    /// Lines about what the checkpoint ships and the engine does not use (KV cache scales).
    pub weight_notes: Vec<String>,
    /// The lines naming the precision the model is served with (`precision …`, what `auto`
    /// chose, the KV cache's type).
    pub precision_lines: Vec<String>,
    /// How the session launches its steps: the `launch:` line, with the graphs' shapes and
    /// memory, or why they are off.
    pub launch: String,
    /// Seconds from the call to ready.
    pub seconds: f64,
}

/// Checks `context` against the model in `dir` with `overrides` (exit 64 when out of range),
/// then starts the engine thread over that model: the device and the session are opened on the
/// thread, the GPU's only owner. Blocks until the model is loaded: call it outside any async
/// runtime. `precision_lines` name the session's precision at start-up.
pub fn start_engine(
    dir: &Path,
    overrides: &HfOverrides,
    session: SessionOptions,
    config: EngineConfig,
    precision_lines: Vec<String>,
    drafter: Option<torclm_model::eagle3::Eagle3Checkpoint>,
) -> Result<Started, CliError> {
    let family = torclm_families::open_with(dir, overrides)?;
    let position_note = family.position_note();
    check_model_len(&*family, session.context)?;
    session
        .check()
        .map_err(|e| CliError::Usage(e.to_string()))?;
    config
        .check()
        .map_err(|e| CliError::Usage(format!("engine limits: {e}")))?;
    // The notes read the headers once more here (milliseconds), after the usage checks: the
    // session that opens them runs on the engine thread and hands back only its figures.
    let weights = family.weight_format();
    let weight_notes = family.weight_notes(&Checkpoint::open(dir)?);
    let started = Instant::now();
    info!(folder = %dir.display(), "opening model");
    let dir: PathBuf = dir.to_path_buf();
    let overrides = *overrides;
    let (facts_tx, facts_rx) = std::sync::mpsc::channel();
    let engine = spawn(config, move |inbox| {
        // The device and the model live on the engine thread only.
        let gpu = Gpu::open(0)?;
        let family = torclm_families::open_with(&dir, &overrides)?;
        let shape = *family.shape();
        let session = Session::open_with_drafter(
            &gpu,
            &dir,
            family,
            &session,
            drafter.as_ref(),
            &mut log_open(),
        )?;
        let _ = facts_tx.send((
            *session.plan(),
            *session.load_stats(),
            shape,
            session.geometry(),
            session.launch_line(),
        ));
        inbox.run(session)
    })?;
    let (plan, load, shape, geometry, launch) = facts_rx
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
        weights,
        weight_notes,
        precision_lines,
        launch,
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
    println!("{}", started.weights.line());
    for note in &started.weight_notes {
        println!("{note}");
    }
    for line in &started.precision_lines {
        println!("{line}");
    }
    println!("{}", started.launch);
    println!("ready in {:.1} s", started.seconds);
}

fn print_sampling(defaults: Option<&SamplingDefaults>, overridden: bool) {
    // The wording is the one it always had unless a sampling key replaces the checkpoint's.
    let source = if overridden {
        "generation_config.json, replaced in part by --override-generation-config"
    } else {
        "generation_config.json"
    };
    match defaults {
        Some(d) => {
            // The penalties come only from the override: named only when one is on.
            let penalties = if d.presence_penalty != 0.0 || d.frequency_penalty != 0.0 {
                format!(
                    ", presence penalty {}, frequency penalty {}",
                    d.presence_penalty, d.frequency_penalty
                )
            } else {
                String::new()
            };
            println!(
                "sampling defaults ({source}): temperature {}, top-k {}, top-p {}{penalties}",
                d.temperature, d.top_k, d.top_p
            );
        }
        None => println!("sampling defaults: none (greedy unless a request asks)"),
    }
}

/// The prefix cache's chain root for the checkpoint in `dir` served with `yarn` (or the RoPE as
/// configured), under `precision`, in the given mode (`None` when the cache is off). A hash of
/// local facts (the folder, its `config.json`): never printed.
pub fn prefix_cache(
    dir: &Path,
    yarn: Option<&Yarn>,
    on: bool,
    precision: PrecisionConfig,
    reproducible: bool,
) -> Result<Option<BlockHash>, CliError> {
    if !on {
        return Ok(None);
    }
    let checkpoint = checkpoint_name(dir)?;
    Ok(Some(prefix_root(
        &checkpoint,
        &rope_settings(yarn),
        precision,
        reproducible,
    )))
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

/// Runs the command.
pub fn run(dir: &Path, options: Options, config: &Config) -> Result<(), CliError> {
    if !cfg!(feature = "kernels") {
        return Err(CliError::Unsupported(NO_KERNELS.to_string()));
    }
    let (api_key, key_source) = resolve_api_key(options.api_key.as_deref(), config)?;
    // The model's numbers decide the default context and the pool's tokens.
    let family = torclm_families::open_with(dir, &options.hf_overrides)?;
    let max_model_len = options
        .max_model_len
        .unwrap_or(family.shape().max_positions);
    // The model's own limit first: the pool cannot help a length the model does not serve.
    check_model_len(&*family, max_model_len)?;
    let precision = resolve_precision(options.precision, &*family, options.reproducible)?;
    let yarn = family.yarn();
    let spec = family.state_spec().with_kv(precision.config.kv);
    // With `--gpu-memory-utilization`, the drafter's weights, buffers and KV pool come out of the
    // same share: its pool's layer is counted in a token's bytes (the two pools hold the same
    // slots), the rest as fixed bytes. With `--kv-cache-memory-bytes`, that pool is the
    // target's, and the drafter's comes on top (docs/serving.md).
    let drafter_cost = options.drafter.as_ref().map(|d| {
        drafter_cost(
            d,
            &spec,
            family.shape(),
            options.max_num_batched_tokens,
            options.max_num_seqs,
        )
    });
    let bytes_per_token = match (&drafter_cost, options.gpu_memory_utilization) {
        (Some(c), Some(_)) if options.kv_cache_memory_bytes.is_none() => c.bytes_per_token,
        _ => spec.bytes_per_token(),
    };
    let pool = match (
        options.kv_cache_memory_bytes,
        options.gpu_memory_utilization,
    ) {
        (None, Some(fraction)) => {
            // Weights and workspace are counted as the memory plan counts them, with no pool.
            let weights = family.planned_weight_bytes(&family.loadable(&Checkpoint::open(dir)?)?);
            let a8 = match precision.config.gemm_a {
                GemmInput::Bf16 => 0,
                GemmInput::Fp8 { .. } => {
                    Workspace::a8_bytes(family.shape(), options.max_num_batched_tokens)
                }
                GemmInput::Fp4 => {
                    Workspace::a4_bytes(family.shape(), options.max_num_batched_tokens)
                }
            };
            let steps = StepGeometry {
                rows: options.max_num_batched_tokens,
                sequences: options.max_num_seqs,
                max_model_len,
            };
            let fixed = serve_request(weights, &spec, family.shape(), 0, steps, a8)
                .total()
                .saturating_add(drafter_cost.map_or(0, |c| c.fixed));
            pool_bytes(None, Some(fraction), mem_total_bytes()?, fixed)?
        }
        (bytes, fraction) => pool_bytes(bytes, fraction, 0, 0)?,
    };
    let kv_tokens = kv_pool_tokens(pool.bytes, bytes_per_token, max_model_len, pool.source)?;
    drop(family);
    let session = SessionOptions {
        context: max_model_len,
        kv_tokens,
        step_rows: options.max_num_batched_tokens,
        max_running: options.max_num_seqs,
        reserve: config.host_reserve_bytes,
        reproducible: options.reproducible,
        precision: precision.config,
        launch: options.launch,
    };
    // Refused here, before the port and the load, when this build cannot serve the precision.
    session
        .check()
        .map_err(|e| CliError::Usage(e.to_string()))?;
    // The cache root names the session's own precision and mode: one source for both.
    let engine_config = EngineConfig {
        max_running: options.max_num_seqs,
        step_rows: options.max_num_batched_tokens,
        prefill_cap: options.long_prefill_token_threshold,
        prefix_cache: prefix_cache(
            dir,
            yarn.as_ref(),
            options.prefix_caching,
            session.precision,
            session.reproducible,
        )?,
        spec: options.spec.clone(),
        ..EngineConfig::default()
    };
    // The text side first: a folder without a tokenizer or template fails before the load.
    let text = Arc::new(TextSide::open(dir)?);
    let eos = eos_ids(dir)?;
    let defaults = options.generation_override.apply(sampling_defaults(dir)?);
    let address = SocketAddr::new(options.host, options.port);
    let listener = std::net::TcpListener::bind(address)
        .and_then(|l| l.set_nonblocking(true).map(|()| l))
        .map_err(|e| CliError::failed(format!("cannot listen on {address}: {e}")))?;
    let address = listener.local_addr().unwrap_or(address);

    let started = start_engine(
        dir,
        &options.hf_overrides,
        session,
        engine_config,
        precision.lines,
        options.drafter.clone(),
    )?;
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
    println!("{}", prefix_cache_line(options.prefix_caching));
    println!("{}", spec_line(options.spec.as_ref()));
    if let Some(note) = &pool.note {
        println!("{note}");
    }
    if let Some(note) = &options.vllm_note {
        println!("{note}");
    }
    let sampling_overridden = options.generation_override.sets_sampling();
    print_sampling(defaults.as_ref(), sampling_overridden);
    if let Some(cap) = options.generation_override.max_new_tokens {
        eprintln!("{}", output_cap_line(cap));
    }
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
        max_new_tokens: options.generation_override.max_new_tokens,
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

/// What an EAGLE-3 drafter adds to `--gpu-memory-utilization`'s sizing of the pool: its fixed
/// bytes (weights, aux rows, pass buffers, RoPE table) and a token's bytes over the target's
/// state `spec` and the drafter's layer (the draft pool holds the target pool's slots).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
struct DrafterCost {
    fixed: u64,
    bytes_per_token: u64,
}

fn drafter_cost(
    d: &torclm_model::eagle3::Eagle3Checkpoint,
    spec: &torclm_model::StateSpec,
    shape: &torclm_model::ModelShape,
    step_rows: usize,
    sequences: usize,
) -> DrafterCost {
    layout_cost(
        &d.layout,
        d.device_bytes(),
        spec,
        shape,
        (step_rows, sequences),
    )
}

fn layout_cost(
    layout: &torclm_model::eagle3::Eagle3Layout,
    weights: u64,
    spec: &torclm_model::StateSpec,
    shape: &torclm_model::ModelShape,
    (step_rows, sequences): (usize, usize),
) -> DrafterCost {
    let buffers =
        torclm_model::draft::DraftHead::workspace_bytes(layout, shape, step_rows, sequences);
    DrafterCost {
        fixed: weights.saturating_add(buffers),
        bytes_per_token: spec.clone().with_draft_layer(layout).bytes_per_token(),
    }
}

#[cfg(test)]
mod tests {
    #[test]
    fn gpu_memory_utilization_counts_the_drafter() {
        use torclm_model::{KvDtype, LayerState, ModelShape, StateSpec};
        let shape = ModelShape {
            hidden: 4096,
            layers: 36,
            heads: 32,
            kv_heads: 8,
            head_dim: 128,
            intermediate: 12288,
            vocab: 151_936,
            max_positions: 40_960,
        };
        let config = include_str!("../../torclm-model/tests/fixtures/eagle3/config.json");
        let layout = torclm_model::eagle3::Eagle3Layout::from_config(config, &shape).unwrap();
        for kv in [KvDtype::Bf16, KvDtype::Fp8E4m3] {
            let spec = StateSpec {
                layers: vec![
                    LayerState::FullAttentionKv {
                        kv_heads: 8,
                        head_dim: 128,
                        dtype: kv,
                    };
                    36
                ],
            };
            let c = super::layout_cost(&layout, 799_303_680, &spec, &shape, (8192, 8));
            // A token holds the draft layer's BF16 keys and values too.
            assert_eq!(c.bytes_per_token, spec.bytes_per_token() + 2 * 8 * 128 * 2);
            // Weights, aux rows (3 x 8,192 x 4,096 BF16) and the pass buffers come off the share.
            assert!(c.fixed > 799_303_680 + 3 * 8192 * 4096 * 2);
            assert_eq!(
                c.fixed - 799_303_680,
                torclm_model::draft::DraftHead::workspace_bytes(&layout, &shape, 8192, 8)
            );
        }
    }

    use super::*;

    fn with_key(key: Option<&str>) -> Config {
        Config::from_reserve_gib(None)
            .unwrap()
            .with_api_key(key.map(str::to_string))
            .unwrap()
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
