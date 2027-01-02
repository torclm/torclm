//! The `torclm` command.
//!
//! - `torclm check`: does this machine run TorcLM, and how fast does it stream memory.
//! - `torclm inspect <model>`: what a checkpoint holds and whether it fits in memory.
//! - `torclm load <model>`: load the weights onto the GPU and check them against the files.
//! - `torclm tokenize <model> --messages <file>`: the prompt and token ids of a conversation.
//! - `torclm chat --model <model>`: a conversation with the model, one turn a line.
//! - `torclm serve --model <model>`: an OpenAI-compatible Chat Completions endpoint.
//! - `torclm bench --model <model>`: the engine's speed on fixed workloads, with receipts.
//!
//! A model is a folder or a Hugging Face hub id ([`hub`]), made a folder before anything else
//! runs.
//!
//! Output is plain text, one fact a line. Errors go to standard error. Exit codes: 0 done,
//! 1 failed, 2 the model does not fit in memory, 3 unsupported hardware or driver, 64 wrong
//! command line.

mod bench;
mod chat;
mod check;
mod config;
mod describe;
mod error;
mod fmt;
mod hub;
mod inspect;
mod load;
mod logging;
mod options;
mod otlp;
mod pool;
mod serve;
mod serve_http;
mod tokenize;

use std::net::{IpAddr, Ipv4Addr};
use std::path::PathBuf;
use std::process::ExitCode;

use clap::{Args, Parser, Subcommand, ValueEnum};

use crate::config::{Config, HubConfig};
use crate::error::{CliError, EXIT_USAGE};
use crate::logging::LogLevel;
use crate::options::{
    AUTO_LEN, ConsoleArgs, EventsArgs, HfOverridesArg, LaunchArgs, ModelArg, OtlpArgs,
    PrecisionArgs, PrefixCaching, SpecArgs, VllmOnly, fraction_arg, generation_override_arg,
    kv_bytes_arg, max_model_len_arg, positive_arg,
};
use torclm_model::generation::GenerationOverride;

/// A `--temperature` value: a number in [0, 2] (0 is greedy).
fn temperature_arg(text: &str) -> Result<f32, String> {
    match text.parse::<f32>() {
        Ok(t) if (0.0..=2.0).contains(&t) => Ok(t),
        Ok(t) => Err(format!("{t} is outside [0, 2]")),
        Err(e) => Err(format!("`{text}` is not a number: {e}")),
    }
}

/// An `--allowed-host` value: a host name, without a port or brackets, normalized as the server
/// compares it (lowercase, one trailing dot dropped).
fn allowed_host_arg(text: &str) -> Result<String, String> {
    let name = torclm_server::normalize_host(text.trim());
    if name.is_empty() || name.contains([':', '[', ']', '/']) || name.contains(char::is_whitespace)
    {
        return Err(format!(
            "`{text}` is not a host name: give the name alone, without a port, brackets or a path"
        ));
    }
    Ok(name)
}

/// Tokens On Rust and CUDA, for language models.
// No `Debug`: the command line can hold an API key, which must never be printed.
#[derive(Parser)]
#[command(name = "torclm", version = config::version(), about)]
struct Cli {
    /// How much to log to standard error (the environment variable `RUST_LOG`, in the
    /// `tracing` filter syntax, wins over this when it is set).
    #[arg(long, global = true, value_enum, default_value_t = LogLevel::Info)]
    log_level: LogLevel,
    #[command(subcommand)]
    command: Command,
}

/// How a model given by hub id is fetched.
#[derive(Args)]
struct HubArgs {
    /// The revision of a model given by hub id: a branch, a tag or a commit.
    #[arg(long, value_name = "REV", default_value = hub::DEFAULT_REVISION)]
    revision: String,
    /// Use the Hugging Face cache only, never download (also `HF_HUB_OFFLINE=1`).
    #[arg(long)]
    offline: bool,
}

impl HubArgs {
    fn fetch(&self) -> hub::Fetch {
        hub::Fetch {
            revision: self.revision.clone(),
            offline: self.offline,
        }
    }
}

#[derive(Subcommand)]
enum Command {
    /// Check this machine: device, driver, memory, and the streaming read ceiling.
    Check,
    /// Show what a checkpoint holds and whether it fits in memory.
    Inspect {
        /// The model: a folder, or a Hugging Face hub id (`owner/name`) looked up in the
        /// Hugging Face cache and downloaded when missing. An existing folder is a folder; a
        /// value starting with `/`, `./`, `../` or `~` is always one.
        #[arg(value_name = "FOLDER|ID")]
        model: String,
        #[command(flatten)]
        hub: HubArgs,
        /// Tokens of context to plan the KV cache and workspace for (vLLM's number forms:
        /// 128k, 128K; default 4096).
        #[arg(long, default_value_t = inspect::DEFAULT_CONTEXT, value_parser = max_model_len_arg, allow_negative_numbers = true)]
        max_model_len: usize,
        #[command(flatten)]
        hf_overrides: HfOverridesArg,
        #[command(flatten)]
        precision: PrecisionArgs,
        #[command(flatten)]
        launch: LaunchArgs,
    },
    /// Load a checkpoint onto the GPU and check three tensors against the files.
    Load {
        /// The model: a folder, or a Hugging Face hub id (`owner/name`) looked up in the
        /// Hugging Face cache and downloaded when missing. An existing folder is a folder; a
        /// value starting with `/`, `./`, `../` or `~` is always one.
        #[arg(value_name = "FOLDER|ID")]
        model: String,
        #[command(flatten)]
        hub: HubArgs,
        #[command(flatten)]
        spec: SpecArgs,
    },
    /// Show the prompt a conversation becomes and its token ids.
    Tokenize {
        /// The model: a folder, or a Hugging Face hub id (`owner/name`) looked up in the
        /// Hugging Face cache and downloaded when missing. An existing folder is a folder; a
        /// value starting with `/`, `./`, `../` or `~` is always one.
        #[arg(value_name = "FOLDER|ID")]
        model: String,
        #[command(flatten)]
        hub: HubArgs,
        /// JSON file: a list of `{"role", "content"}` messages, or an object with a `messages`
        /// list.
        #[arg(long)]
        messages: PathBuf,
        /// Do not end the prompt with the start of an assistant turn.
        #[arg(long)]
        no_generation_prompt: bool,
        /// Set the template's thinking switch (left unset when not given).
        #[arg(long, value_enum)]
        thinking: Option<Switch>,
    },
    /// Talk with a model: one turn a line on standard input, the reply streamed.
    Chat {
        #[command(flatten)]
        model: ModelArg,
        #[command(flatten)]
        hub: HubArgs,
        /// Ask the chat template not to think.
        #[arg(long)]
        no_think: bool,
        /// Tokens of context: the conversation and the reply must fit (memory is planned for
        /// it; vLLM's number forms: 8k, 8K; `auto` or -1: the default, 4096).
        #[arg(long, default_value_t = inspect::DEFAULT_CONTEXT, value_parser = max_model_len_arg, allow_negative_numbers = true)]
        max_model_len: usize,
        /// Stop each reply after this many tokens (default: at its end or the context's).
        #[arg(long)]
        max_tokens: Option<usize>,
        /// Softmax temperature in [0, 2]; 0 is greedy (default: the checkpoint's sampling).
        #[arg(long, value_parser = temperature_arg)]
        temperature: Option<f32>,
        /// The key of the random draws, for a reply that can be drawn again (default: fresh).
        #[arg(long)]
        seed: Option<u64>,
        #[command(flatten)]
        prefix_caching: PrefixCaching,
        #[command(flatten)]
        hf_overrides: HfOverridesArg,
        #[command(flatten)]
        precision: PrecisionArgs,
        #[command(flatten)]
        launch: LaunchArgs,
        #[command(flatten)]
        spec: SpecArgs,
    },
    /// Serve the model over HTTP: OpenAI's Chat Completions (`/v1/chat/completions`), with
    /// `/v1/models` and `/health`.
    Serve {
        #[command(flatten)]
        model: ModelArg,
        #[command(flatten)]
        hub: HubArgs,
        /// The address to listen on. Anything but a loopback address exposes the model to the
        /// network: set a key.
        #[arg(long, default_value_t = IpAddr::V4(Ipv4Addr::LOCALHOST))]
        host: IpAddr,
        /// The port to listen on.
        #[arg(long, default_value_t = torclm_server::DEFAULT_PORT)]
        port: u16,
        /// A host name clients reach the server by (repeatable). Requests whose `Host` header
        /// is not a loopback name or address, the `--host` address, or one of these, are refused
        /// (a defence against DNS rebinding).
        #[arg(long = "allowed-host", value_name = "NAME", value_parser = allowed_host_arg)]
        allowed_hosts: Vec<String>,
        /// The model's name in the API (default: the hub id, or the model folder's name).
        #[arg(long)]
        served_model_name: Option<String>,
        /// Require `Authorization: Bearer <key>`. Prefer the TORCLM_API_KEY variable: a flag
        /// shows in the process list. Both set to different keys is refused.
        #[arg(long)]
        api_key: Option<String>,
        /// Tokens one request holds at most, prompt and reply (vLLM's number forms: 128k,
        /// 128K; `auto` or -1, or leaving it out: the positions the model is served at,
        /// 40,960 for the supported family).
        #[arg(long, value_parser = max_model_len_arg, allow_negative_numbers = true)]
        max_model_len: Option<usize>,
        /// Bytes of the KV pool, shared by every request (18G and 18Gi are 18 GiB). Wins over
        /// `--gpu-memory-utilization`. With neither, the pool is 18 GiB. It does not depend on
        /// `--max-model-len`, which it must hold at least once.
        #[arg(long, value_parser = kv_bytes_arg)]
        kv_cache_memory_bytes: Option<u64>,
        /// The fraction (0 to 1] of the machine's total memory this server may use for the
        /// weights, the KV pool and the workspace; the pool gets what is left. Ignored when
        /// `--kv-cache-memory-bytes` is given.
        #[arg(long, value_name = "FRACTION", value_parser = fraction_arg)]
        gpu_memory_utilization: Option<f64>,
        /// Generation defaults as a JSON object, as in vLLM: `max_new_tokens` (the reply limit of
        /// a request that sets none, and the most any request gets; clamped silently, the reply
        /// ends with `length`), and `temperature`, `top_p`, `top_k`, `presence_penalty`,
        /// `frequency_penalty` (they replace the sampling defaults; a request's own values still
        /// win). Any other key is refused.
        #[arg(long, value_name = "JSON", value_parser = generation_override_arg)]
        override_generation_config: Option<GenerationOverride>,
        #[command(flatten)]
        hf_overrides: HfOverridesArg,
        /// Requests running at once; the others wait.
        #[arg(long, default_value_t = 8, value_parser = positive_arg)]
        max_num_seqs: usize,
        /// Rows one step computes at most (prompt rows and decode rows together).
        #[arg(long, default_value = "2048", value_parser = positive_arg)]
        max_num_batched_tokens: usize,
        /// Rows of a prompt chunk while another request runs (alone, a prompt is not cut).
        #[arg(long, default_value_t = 512, value_parser = positive_arg)]
        long_prefill_token_threshold: usize,
        /// Every projection on the tensor-core GEMM, so a reply never depends on the requests
        /// beside it.
        #[arg(long)]
        reproducible: bool,
        #[command(flatten)]
        precision: PrecisionArgs,
        #[command(flatten)]
        launch: LaunchArgs,
        #[command(flatten)]
        spec: SpecArgs,
        #[command(flatten)]
        prefix_caching: PrefixCaching,
        #[command(flatten)]
        events: EventsArgs,
        #[command(flatten)]
        console: ConsoleArgs,
        #[command(flatten)]
        otlp: OtlpArgs,
        #[command(flatten)]
        vllm: Box<VllmOnly>,
    },
    /// Measure the engine's speed on fixed workloads through the engine core (no HTTP): decode
    /// against the day's memory ceiling, prompts against the tensor cores' peak.
    Bench {
        #[command(flatten)]
        model: ModelArg,
        #[command(flatten)]
        hub: HubArgs,
        /// Tokens one request holds at most (as for `serve`; `auto` or -1, or leaving it out:
        /// the positions the model is served at).
        #[arg(long, value_parser = max_model_len_arg, allow_negative_numbers = true)]
        max_model_len: Option<usize>,
        /// Bytes of the KV pool (as for `serve`; default 18 GiB).
        #[arg(long, value_parser = kv_bytes_arg)]
        kv_cache_memory_bytes: Option<u64>,
        #[command(flatten)]
        hf_overrides: HfOverridesArg,
        /// Every projection on the tensor-core GEMM.
        #[arg(long)]
        reproducible: bool,
        #[command(flatten)]
        precision: PrecisionArgs,
        #[command(flatten)]
        launch: LaunchArgs,
        #[command(flatten)]
        spec: SpecArgs,
        /// Measurement of the event stream's cost: the engine keeps its event tap with this many
        /// in-process readers (0: the tap, no reader). Off when absent.
        #[arg(long, hide = true, value_parser = clap::value_parser!(u16).range(0..=64))]
        events_readers: Option<u16>,
        /// The workloads, comma separated: names such as `decode-b1-short` or `ttft-32k-warm`,
        /// or the groups `all` (the default), `decode`, `ttft`. `ttft-120k-cold` needs YaRN
        /// (`--hf-overrides`); `all` holds it when YaRN is on.
        #[arg(long, value_name = "LIST")]
        workloads: Option<String>,
        /// Also write the results as CSV to this file (replaced if it exists).
        #[arg(long, value_name = "FILE")]
        csv: Option<PathBuf>,
        /// A free-text note printed in the header: the machine's state (CI idle or not, what
        /// else runs).
        #[arg(long, value_name = "TEXT")]
        note: Option<String>,
    },
}

#[derive(Debug, Clone, Copy, ValueEnum)]
enum Switch {
    On,
    Off,
}

fn main() -> ExitCode {
    let cli = match Cli::try_parse() {
        Ok(cli) => cli,
        Err(e) => {
            let _ = e.print();
            return ExitCode::from(if e.use_stderr() { EXIT_USAGE } else { 0 });
        }
    };
    logging::init(cli.log_level);
    match run(cli.command) {
        Ok(()) => ExitCode::SUCCESS,
        Err(e) => {
            eprintln!("error: {}", e.message());
            ExitCode::from(e.exit_code())
        }
    }
}

/// The context of `chat` and `inspect`: the default for `auto` or -1.
fn or_default(max_model_len: usize) -> usize {
    if max_model_len == AUTO_LEN {
        inspect::DEFAULT_CONTEXT
    } else {
        max_model_len
    }
}

/// The folder of `model`, resolved with the hub settings of the environment.
fn model(model: &str, hub: &HubArgs, config: &HubConfig) -> Result<hub::Model, CliError> {
    hub::resolve(model, &hub.fetch(), config)
}

fn run(command: Command) -> Result<(), CliError> {
    match command {
        Command::Check => check::run(),
        Command::Inspect {
            model: value,
            hub,
            max_model_len,
            hf_overrides,
            precision,
            launch,
        } => {
            let precision = precision.request()?;
            let config = Config::from_env()?;
            let model = model(&value, &hub, &config.hub)?;
            inspect::run(
                &model.dir,
                or_default(max_model_len),
                &hf_overrides.get(),
                (precision, launch),
                &config,
            )
        }
        Command::Load {
            model: value,
            hub,
            spec,
        } => {
            let drafter = spec.drafter_model()?;
            let config = Config::from_env()?;
            let model = model(&value, &hub, &config.hub)?;
            let drafter = drafter.map(|(value, weights)| load::DrafterArg {
                value,
                offline: hub.offline,
                weights,
            });
            load::run(&model.dir, drafter, &config)
        }
        Command::Tokenize {
            model: value,
            hub,
            messages,
            no_generation_prompt,
            thinking,
        } => {
            let model = model(&value, &hub, &HubConfig::from_env()?)?;
            tokenize::run(
                &model.dir,
                &messages,
                tokenize::Options {
                    generation_prompt: !no_generation_prompt,
                    thinking: thinking.map(|s| matches!(s, Switch::On)),
                },
            )
        }
        Command::Chat {
            model: value,
            hub,
            no_think,
            max_model_len,
            max_tokens,
            temperature,
            seed,
            prefix_caching,
            hf_overrides,
            precision,
            launch,
            spec,
        } => {
            let precision = precision.request()?;
            let spec = spec.config()?;
            let config = Config::from_env()?;
            let model = model(value.value(), &hub, &config.hub)?;
            let drafter = load::drafter_for(spec.as_ref(), &model.dir, hub.offline, &config)?;
            chat::run(
                &model.dir,
                chat::Options {
                    no_think,
                    context: or_default(max_model_len),
                    max_tokens,
                    temperature,
                    seed,
                    prefix_caching: prefix_caching.on(),
                    hf_overrides: hf_overrides.get(),
                    precision,
                    launch: launch.options(),
                },
                spec,
                drafter,
                &config,
            )
        }
        Command::Bench {
            model: value,
            hub,
            max_model_len,
            kv_cache_memory_bytes,
            hf_overrides,
            reproducible,
            precision,
            launch,
            spec,
            events_readers,
            workloads,
            csv,
            note,
        } => {
            torclm_engine::tap::set_harness_readers(events_readers.map(usize::from));
            let precision = precision.request()?;
            let spec = spec.config()?;
            let config = Config::from_env()?;
            let model = model(value.value(), &hub, &config.hub)?;
            let drafter = load::drafter_for(spec.as_ref(), &model.dir, hub.offline, &config)?;
            bench::run(
                &model,
                bench::Options {
                    max_model_len: max_model_len.filter(|n| *n != AUTO_LEN),
                    kv_cache_memory_bytes,
                    hf_overrides: hf_overrides.get(),
                    reproducible,
                    precision,
                    launch: launch.options(),
                    spec,
                    drafter,
                    workloads,
                    csv,
                    note,
                },
                &config,
            )
        }
        Command::Serve {
            model: value,
            hub,
            host,
            port,
            allowed_hosts,
            served_model_name,
            api_key,
            max_model_len,
            kv_cache_memory_bytes,
            gpu_memory_utilization,
            override_generation_config,
            hf_overrides,
            max_num_seqs,
            max_num_batched_tokens,
            long_prefill_token_threshold,
            reproducible,
            precision,
            launch,
            spec,
            prefix_caching,
            events,
            console,
            otlp,
            vllm,
        } => {
            let precision = precision.request()?;
            let otlp = otlp.settings()?;
            let spec = spec.config()?;
            let config = Config::from_env()?;
            let model = model(value.value(), &hub, &config.hub)?;
            let drafter = load::drafter_for(spec.as_ref(), &model.dir, hub.offline, &config)?;
            let served_model_name = served_model_name
                .or(model.hub_id)
                .or_else(|| hub::cache_snapshot_id(&model.dir));
            serve::run(
                &model.dir,
                serve::Options {
                    host,
                    port,
                    allowed_hosts,
                    served_model_name,
                    api_key,
                    max_model_len: max_model_len.filter(|n| *n != AUTO_LEN),
                    kv_cache_memory_bytes,
                    gpu_memory_utilization,
                    generation_override: override_generation_config.unwrap_or_default(),
                    hf_overrides: hf_overrides.get(),
                    max_num_seqs,
                    max_num_batched_tokens,
                    long_prefill_token_threshold,
                    reproducible,
                    precision,
                    launch: launch.options(),
                    spec,
                    drafter,
                    prefix_caching: prefix_caching.on(),
                    events: events.max_readers(),
                    console: console.options(),
                    vllm_note: vllm.note(),
                    otlp,
                },
                &config,
            )
        }
    }
}
