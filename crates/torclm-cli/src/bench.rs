//! `torclm bench --model <folder or hub id>`: the engine's speed on fixed workloads, through the
//! engine core on this thread (no HTTP), each figure beside its yardstick (design §2): decode
//! against the day's memory ceiling, prompts against the tensor cores' peak. The workloads,
//! their runs and the formulas are `torclm_engine::bench`'s; this command loads the model as
//! `serve` does, renders the prompts, prints the receipt header and one line a workload, and
//! writes the CSV.

use std::fmt::Write as _;
use std::ops::RangeInclusive;
use std::path::{Path, PathBuf};
use std::process::{Command, Stdio};
use std::time::{Duration, Instant};

use serde::Deserialize;
use sha2::{Digest, Sha256};
use torclm_api::{ChatTemplate, Message, RenderOptions, Tokenizer, sized_prompt};
use torclm_engine::bench::{
    Bench, CSV_HEADER, Costs, DECODE_STEPS, GpuState, Outcome, PromptSize, Prompts, REPLY_TOKENS,
    RunInfo, Workload, Yardstick, needs, parse_workloads,
};
use torclm_engine::launch::LaunchOptions;
use torclm_engine::{EngineConfig, Session, SessionOptions};
use torclm_gpu::{Gpu, cuda_version, mem_available_bytes};
use torclm_model::generation::{eos_ids, sampling_defaults};
use torclm_model::{HfOverrides, PrecisionRequest};
use tracing::info;

use crate::config::{Config, version};
use crate::error::CliError;
use crate::fmt::{gib, size};
use crate::hub::{self, cache_snapshot_id};
use crate::inspect::check_model_len;
use crate::logging::log_open;
use crate::options::{resolve_precision, spec_line};
use crate::pool::{kv_pool_tokens, pool_bytes};
use crate::serve::{NO_KERNELS, prefix_cache};

/// The prompts the workloads are made of: the repository's oracle prompts, whose first two are
/// the one-line question and the long text the speed receipts have always used.
const PROMPTS: &str = include_str!("../../../oracle/prompts.json");

/// The reply workloads' conversations (`code-edit`, `json-extract`, `free-text`, `chat`): the
/// prompts 0.7.0's speculative-decoding spikes measured, thinking off.
const REPLIES: &str = include_str!("bench_replies.json");

/// The one-line question's id in [`PROMPTS`].
const SHORT_ID: &str = "01-one-line";

/// The text repeated to make the sized prompts.
const LONG_ID: &str = "02-long-text";

/// What the command line asked for.
pub struct Options {
    /// Tokens one request holds at most (`None`: the positions the model is served at).
    pub max_model_len: Option<usize>,
    /// Bytes of the KV pool (`None`: 18 GiB, as `serve`).
    pub kv_cache_memory_bytes: Option<u64>,
    /// `--hf-overrides` (YaRN).
    pub hf_overrides: HfOverrides,
    /// Every projection on the tensor-core GEMM.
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
    /// `--workloads` (`None`: all).
    pub workloads: Option<String>,
    /// Where to write the CSV, if anywhere.
    pub csv: Option<PathBuf>,
    /// The operator's note for the header (the machine's state: CI idle or not, what else runs).
    pub note: Option<String>,
}

/// One oracle prompt as `prompts.json` holds it.
#[derive(Deserialize)]
struct Conversation {
    id: String,
    messages: Vec<Message>,
    options: RenderOptions,
}

fn conversation(id: &str) -> Result<Conversation, CliError> {
    conversation_in(PROMPTS, id)
}

fn conversation_in(file: &str, id: &str) -> Result<Conversation, CliError> {
    let all: Vec<Conversation> = serde_json::from_str(file)
        .map_err(|e| CliError::failed(format!("the built-in prompts: {e}")))?;
    all.into_iter()
        .find(|c| c.id == id)
        .ok_or_else(|| CliError::failed(format!("no prompt {id} among the built-in prompts")))
}

/// The prompts `workloads` use: the one-line question as the template renders it, and the long
/// text repeated and cut at a word into each size's range.
fn prompts(dir: &Path, workloads: &[Workload]) -> Result<Prompts, CliError> {
    let template = ChatTemplate::from_dir(dir)?;
    let tokenizer = Tokenizer::from_dir(dir)?;
    let short = conversation(SHORT_ID)?;
    let long = conversation(LONG_ID)?;
    let [message] = long.messages.as_slice() else {
        return Err(CliError::failed(format!("{LONG_ID} is not one message")));
    };
    let mut prompts = Prompts::new();
    for size in PromptSize::ALL {
        if !workloads.iter().any(|w| w.uses(size)) {
            continue;
        }
        let ids = match size.tokens() {
            None if size == PromptSize::Short => {
                let text = template.render(&short.messages, &short.options)?;
                tokenizer.encode(&text, false)?
            }
            None => {
                // A reply prompt: its conversation, named by the workload.
                let c = conversation_in(REPLIES, size.label())?;
                let text = template.render(&c.messages, &c.options)?;
                tokenizer.encode(&text, false)?
            }
            Some(range) => {
                let started = Instant::now();
                let ids = sized_prompt(&template, &tokenizer, message, &long.options, range)?.ids;
                info!(
                    "{} prompt: {} tokens, made in {:.1} s",
                    size.label(),
                    ids.len(),
                    started.elapsed().as_secs_f64()
                );
                ids
            }
        };
        prompts.insert(size, ids);
    }
    Ok(prompts)
}

/// The command line as given, each argument quoted when it holds anything but plain characters
/// (for reading, never for a shell).
fn command_line() -> String {
    std::env::args()
        .map(|a| {
            let plain = !a.is_empty()
                && a.chars()
                    .all(|c| c.is_ascii_alphanumeric() || "-_./:=,@+".contains(c));
            if plain {
                a
            } else {
                format!("'{}'", a.replace('\'', "'\\''"))
            }
        })
        .collect::<Vec<_>>()
        .join(" ")
}

/// The checkpoint's name, revision and `config.json` digest, for the header; and what names it
/// in a CSV row: the revision, or `config.json sha256 <digest>` for a folder outside the cache.
fn checkpoint_line(model: &hub::Model) -> Result<(String, String), CliError> {
    let dir = &model.dir;
    let config = dir.join("config.json");
    let bytes = std::fs::read(&config)
        .map_err(|e| CliError::failed(format!("{}: {e}", config.display())))?;
    let digest = Sha256::digest(&bytes)
        .iter()
        .fold(String::new(), |mut s, b| {
            let _ = write!(s, "{b:02x}");
            s
        });
    let name = model
        .hub_id
        .clone()
        .or_else(|| cache_snapshot_id(dir))
        .unwrap_or_else(|| "a folder outside the Hugging Face cache".to_string());
    let revision = cache_snapshot_id(dir)
        .and_then(|_| dir.file_name())
        .map(|n| n.to_string_lossy().into_owned());
    let line = format!(
        "checkpoint: {name}, revision {}, config.json sha256 {digest}",
        revision
            .as_deref()
            .unwrap_or("unknown (not a cache snapshot)")
    );
    Ok((
        line,
        revision.unwrap_or_else(|| format!("config.json sha256 {digest}")),
    ))
}

/// The header lines the yardstick and the machine give.
fn machine_lines(gpu: &Gpu, yardstick: &Yardstick, before_load: u64) -> Vec<String> {
    let info = gpu.info();
    vec![
        format!(
            "device: {}, compute capability {}.{}, {} multiprocessors, driver CUDA {}",
            info.name,
            info.compute_capability.0,
            info.compute_capability.1,
            info.sm_count,
            cuda_version(info.driver_cuda_version)
        ),
        format!("MemAvailable before the load: {}", gib(before_load)),
        format!(
            "memory ceiling: {:.1} GB/s (best run over 256 MiB, from {}); over 1 GiB a run: \
             {:.1} GB/s (information, not the yardstick)",
            yardstick.ceiling_gb_s, yardstick.ceiling_kernel, yardstick.large_gb_s
        ),
        format!(
            "tensor-core peak: {:.1} TFLOP/s (mma_probe_peak, dense BF16, median run)",
            yardstick.peak_tflop_s
        ),
    ]
}

/// The lines saying how each figure is made.
fn method_lines() -> [String; 5] {
    [
        format!(
            "decode: {DECODE_STEPS} decode steps timed once every request has its first id, \
             median of 5 runs after 1 warm-up; share = (weight bytes + KV bytes read) / step \
             time / memory ceiling"
        ),
        "prompts: submit to the first id, alone; 4K median of 5 after 1 warm-up, 32K of 3 \
         after 1, 120K one run; cold = prefix cache off, warm = the same prompt computed just \
         before with the cache on; share = (2 x projection parameters x rows computed + causal \
         attention FLOP) / time / tensor-core peak"
            .to_string(),
        "mixed-load: four short-prompt requests decode, then the 32K prompt arrives: its submit \
         to its first id beside them (512-row chunks: never a request alone), median of 3 \
         after 1 (named only, not in all)"
            .to_string(),
        "sampling: the checkpoint's defaults, one seed a request, no stop id".to_string(),
        format!(
            "replies (code-edit, json-extract, free-text, chat): one greedy request alone, to its \
             end-of-sequence id or {REPLY_TOKENS} ids, median of 3 after 1 warm-up; tokens/s = \
             (ids - 1) / (last id - first id); code-edit-b4: four such requests together, \
             (ids - 4) / (last id - first id); chat-sampled: chat sampled with the checkpoint's \
             defaults, seed 0; --speculative-config applies to them only"
        ),
    ]
}

/// The context the 120K workload needs for its longest prompt ([`needs`]: the prompt and its
/// first id).
fn long_context_needed() -> usize {
    let longest = PromptSize::K120
        .tokens()
        .map_or(0, |r: RangeInclusive<usize>| *r.end());
    needs(
        Workload::Ttft {
            prompt: PromptSize::K120,
            warm: false,
        },
        longest,
    )
    .0
}

/// Runs the command.
pub fn run(model: &hub::Model, options: Options, config: &Config) -> Result<(), CliError> {
    if !cfg!(feature = "kernels") {
        return Err(CliError::Unsupported(NO_KERNELS.to_string()));
    }
    let dir = &model.dir;
    let family = torclm_families::open_with(dir, &options.hf_overrides)?;
    let context = options
        .max_model_len
        .unwrap_or(family.shape().max_positions);
    check_model_len(&*family, context)?;
    let yarn = family.yarn();
    let long_context = yarn.is_some() && context >= long_context_needed();
    let workloads =
        parse_workloads(options.workloads.as_deref(), long_context).map_err(CliError::Usage)?;
    let precision = resolve_precision(options.precision, &*family, options.reproducible)?;
    // The pool in its type, and the decode yardstick's KV bytes with it (prompt shares stay
    // against the BF16 peak).
    let spec = family.state_spec().with_kv(precision.config.kv);
    let pool = pool_bytes(options.kv_cache_memory_bytes, None, 0, 0)?;
    let kv_tokens = kv_pool_tokens(pool.bytes, spec.bytes_per_token(), context, pool.source)?;
    let weights = family.weight_format();
    let costs = Costs::of(family.shape(), spec.bytes_per_token(), weights);
    let engine = EngineConfig::default();
    let session_options = SessionOptions {
        context,
        kv_tokens,
        step_rows: engine.model_rows(),
        max_running: engine.max_running,
        reserve: config.host_reserve_bytes,
        reproducible: options.reproducible,
        precision: precision.config,
        launch: options.launch,
    };
    session_options
        .check()
        .map_err(|e| CliError::Usage(e.to_string()))?;
    let prefix_root = prefix_cache(
        dir,
        weights,
        yarn.as_ref(),
        true,
        session_options.precision,
        session_options.reproducible,
    )?
    .ok_or_else(|| CliError::failed("no prefix cache root"))?;
    let sampling = sampling_defaults(dir)?;
    let eos = eos_ids(dir)?;
    let (checkpoint, revision) = checkpoint_line(model)?;
    let date = utc_now()?;
    let prompts = prompts(dir, &workloads)?;

    let gpu = Gpu::open(0)?;
    info!("measuring the memory ceiling and the tensor-core peak");
    let yardstick = Yardstick::measure(&gpu)?;
    let before_load = mem_available_bytes()?;
    let family = torclm_families::open_with(dir, &options.hf_overrides)?;
    let mut session = Session::open_with_drafter(
        &gpu,
        dir,
        family,
        &session_options,
        options.drafter.as_ref(),
        &mut log_open(),
    )?;
    let run = RunInfo {
        date,
        commit: version().to_string(),
        revision,
        mode: if options.reproducible {
            "reproducible"
        } else {
            "default"
        }
        .to_string(),
        yarn: yarn
            .as_ref()
            .map_or_else(|| "none".to_string(), |y| format!("factor {}", y.factor)),
        max_model_len: context,
        precision: precision.config.to_string(),
        weights: weights.name().to_string(),
        launch: session.launch_mode().to_string(),
    };

    println!("torclm bench {}", version());
    println!("date: {}", run.date);
    println!("{}", weights.line());
    println!("launch {}", run.launch);
    println!("{}", session.launch_line());
    for line in &precision.lines {
        println!("{line}");
    }
    println!("{checkpoint}");
    println!("command: {}", command_line());
    println!(
        "note: {}",
        options
            .note
            .as_deref()
            .map_or_else(|| "none".to_string(), |n| n.escape_debug().to_string())
    );
    for line in machine_lines(&gpu, &yardstick, before_load) {
        println!("{line}");
    }
    println!(
        "MemAvailable with the model loaded: {}; weights {}, KV pool {} ({kv_tokens} tokens)",
        gib(mem_available_bytes()?),
        size(session.plan().request.weights),
        size(session.plan().request.state)
    );
    println!(
        "engine: context {context}, {} running, steps of {} rows ({} for a prompt alone), \
         prompt chunks of {} rows while others run, {}, YaRN {}",
        engine.max_running,
        engine.step_rows,
        engine.prompt_rows_alone,
        engine.prefill_cap,
        if options.reproducible {
            "reproducible (every projection on the tensor-core GEMM)"
        } else {
            "default mode"
        },
        if yarn.is_some() { "on" } else { "off" }
    );
    for line in method_lines() {
        println!("{line}");
    }
    println!("{}", spec_line(options.spec.as_ref()));

    let mut bench = Bench {
        session: &mut session,
        costs,
        sampling,
        prefix_root,
        spec: options.spec.clone(),
        eos,
    };
    let mut rows = vec![CSV_HEADER.to_string()];
    let mut failed = None;
    for workload in workloads {
        info!("running {}", workload.name());
        let state = gpu_state();
        match bench.run(workload, &prompts) {
            Ok(Outcome::Measured(line)) => {
                // Every line names the precision it ran under (design §5.8).
                println!(
                    "{} [precision {}; {}]",
                    line.text(&yardstick, &run),
                    run.precision,
                    state.text()
                );
                rows.push(line.csv_row(&run, &yardstick, state));
            }
            Ok(Outcome::Skipped(why)) => println!("{}: skipped: {why}", workload.name()),
            Err(e) => {
                println!("{}: failed: {e}", workload.name());
                failed = Some(format!("{}: {e}", workload.name()));
                break;
            }
        }
    }
    if let Some(path) = &options.csv {
        write_csv(path, &rows)?;
    }
    match failed {
        Some(e) => Err(CliError::failed(e)),
        None => Ok(()),
    }
}

/// How long `nvidia-smi` may take before the bench goes on without its reading.
const GPU_STATE_TIMEOUT: Duration = Duration::from_secs(2);

/// The GPU's temperature and SM clock now, from `nvidia-smi` (the NVIDIA container runtime
/// provides it with the driver); both `None` when it is missing, fails or takes longer than
/// [`GPU_STATE_TIMEOUT`]. Recorded, not controlled: the bench neither waits for the GPU to cool
/// nor fixes its clocks.
fn gpu_state() -> GpuState {
    let mut command = Command::new("nvidia-smi");
    command.args([
        "--query-gpu=temperature.gpu,clocks.sm",
        "--format=csv,noheader,nounits",
        "--id=0",
    ]);
    output_within(command, GPU_STATE_TIMEOUT)
        .map(|out| GpuState::from_nvidia_smi(&out))
        .unwrap_or_default()
}

/// The standard output of `command` if it exits successfully within `timeout`; `None` if it
/// cannot start, fails, or is still running then (it is killed). Its output is a line, so the
/// pipe cannot fill while it runs.
fn output_within(mut command: Command, timeout: Duration) -> Option<String> {
    let mut child = command
        .stdin(Stdio::null())
        .stdout(Stdio::piped())
        .stderr(Stdio::null())
        .spawn()
        .ok()?;
    let deadline = Instant::now() + timeout;
    loop {
        match child.try_wait() {
            Ok(Some(_)) => break,
            Ok(None) if Instant::now() < deadline => std::thread::sleep(Duration::from_millis(10)),
            _ => {
                let _ = child.kill();
                let _ = child.wait();
                return None;
            }
        }
    }
    let out = child.wait_with_output().ok()?;
    out.status
        .success()
        .then(|| String::from_utf8_lossy(&out.stdout).into_owned())
}

/// Now, UTC, RFC 3339 to the second (`2026-12-07T09:36:01Z`).
fn utc_now() -> Result<String, CliError> {
    let now = time::OffsetDateTime::now_utc()
        .replace_nanosecond(0)
        .map_err(CliError::failed)?;
    now.format(&time::format_description::well_known::Rfc3339)
        .map_err(CliError::failed)
}

fn write_csv(path: &Path, rows: &[String]) -> Result<(), CliError> {
    let mut text = rows.join("\n");
    text.push('\n');
    std::fs::write(path, text)
        .map_err(|e| CliError::failed(format!("writing {}: {e}", path.display())))?;
    println!("CSV: {} ({} rows)", path.display(), rows.len() - 1);
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_command_that_outlasts_its_timeout_gives_nothing() {
        let mut quick = Command::new("echo");
        quick.arg("64, 2405");
        assert_eq!(
            output_within(quick, Duration::from_secs(5)).as_deref(),
            Some("64, 2405\n")
        );
        let mut slow = Command::new("sleep");
        slow.arg("5");
        let started = Instant::now();
        assert_eq!(output_within(slow, Duration::from_millis(200)), None);
        assert!(started.elapsed() < Duration::from_secs(4));
        assert_eq!(
            output_within(Command::new("false"), Duration::from_secs(5)),
            None
        );
        let missing = Command::new("torclm-no-such-program");
        assert_eq!(output_within(missing, Duration::from_secs(5)), None);
    }

    #[test]
    fn the_built_in_prompts_hold_the_two_the_workloads_use() {
        let short = conversation(SHORT_ID).unwrap();
        assert_eq!(short.messages.len(), 1);
        assert_eq!(short.options.enable_thinking, Some(false));
        let long = conversation(LONG_ID).unwrap();
        assert_eq!(long.messages.len(), 1);
        assert!(long.messages[0].content.len() > 4000);
        assert!(conversation("no-such-prompt").is_err());
    }

    #[test]
    fn the_reply_prompts_are_built_in_without_thinking() {
        for size in [
            PromptSize::CodeEdit,
            PromptSize::JsonExtract,
            PromptSize::FreeText,
            PromptSize::Chat,
        ] {
            let c = conversation_in(REPLIES, size.label()).unwrap();
            assert_eq!(c.messages.len(), 1, "{}", size.label());
            assert_eq!(c.options.enable_thinking, Some(false));
        }
    }

    #[test]
    fn the_date_is_utc_to_the_second() {
        let date = utc_now().unwrap();
        assert_eq!(date.len(), 20, "{date}");
        assert!(date.ends_with('Z') && date.as_bytes()[10] == b'T', "{date}");
    }

    #[test]
    fn the_long_workload_needs_a_context_past_its_prompt() {
        assert_eq!(long_context_needed(), 120_051);
    }
}
