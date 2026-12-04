//! The speed receipts against the owner's decision 4, with `torclm serve`'s defaults (a context of
//! 32,768 tokens, a pool of 131,072, 8 running, steps of 2,048 rows, prompt chunks of 512 while
//! others run, the checkpoint's sampling defaults). They take minutes, so they run only when
//! `--only` selects them (`--only speed`).
//!
//! Targets (decision 4), each the median of [`RUNS`] runs after [`WARMUPS`] warm-up:
//! - `speed_ttft_engine`: submit to the first `Token` event, a 4,000-token prompt alone: ≤ 3 s.
//! - `speed_ttft_http`: request written to the first content chunk, the same prompt, streaming,
//!   through `torclm_server` on `127.0.0.1:0` in this process: ≤ 3 s.
//! - `speed_decode_batch1`: tokens/s over [`DECODE_TOKENS`] decode steps after a prompt of 19
//!   tokens (≥ 14) and of 4,000 (≥ 12).
//! - `speed_decode_batch4`: total tokens/s of 4 requests at 1K context: ≥ 45 (4K: information).
//!
//! Information: `speed_decode_batch8` (8 requests at 1K and 4K), `speed_reproducible_cost`
//! (batch-1 decode with every projection on the tensor-core GEMM, against the default),
//! `speed_chunk_cap` (the inter-token gaps of a decoding request while a 4,000-token prompt
//! prefills, with chunk caps of 256, 512 and 1,024 rows), and `speed_upload_share` (the time
//! uploading the step's batch takes in a decode step, at batch 1 and 8; above 1 % the brief
//! switches the upload to preallocated buffers).
//!
//! Decode is measured on [`EngineCore`] driven step by step on this thread (one load serves every
//! mode and chunk cap); a window starts once every request has its first id, so it holds decode
//! steps only, and its tokens/s is the ids generated in the window over its wall time. The two
//! times to first token go through the engine thread ([`spawn`]), as `torclm serve` runs it. No
//! stop id: a reply never ends early. The prompts: `01-one-line` (19 tokens), and `02-long-text`'s
//! user message repeated and cut at a word to 1,000-1,050 and 4,000-4,050 tokens
//! ([`sized_prompt`]); concurrent requests share the prompt and differ by their seed.

mod http;
mod lab;
mod thread;

use std::ops::RangeInclusive;
use std::path::Path;
use std::time::{Duration, Instant};

use serde::Deserialize;
use torclm_api::{ChatTemplate, Message, RenderOptions, Tokenizer, sized_prompt};
use torclm_engine::{
    EngineConfig, EngineError, RequestOptions, Sampling, SamplingRequest, Session, SessionOptions,
};
use torclm_gpu::{DEFAULT_HOST_RESERVE_BYTES, Gpu, mem_available_bytes};
use torclm_model::generation::{SamplingDefaults, eos_ids, sampling_defaults};
use torclm_oracle::read_dir;

use lab::Lab;
use thread::through_the_thread;

const TTFT_ENGINE: &str = "speed_ttft_engine";
const TTFT_HTTP: &str = "speed_ttft_http";
const DECODE_1: &str = "speed_decode_batch1";
const DECODE_4: &str = "speed_decode_batch4";
const DECODE_8: &str = "speed_decode_batch8";
const REPRODUCIBLE: &str = "speed_reproducible_cost";
const CHUNK_CAP: &str = "speed_chunk_cap";
const UPLOAD: &str = "speed_upload_share";

/// The checks, in the order they run: those on the engine core first (one load), then those
/// through the engine thread (a second load; the server's shutdown ends it).
const NAMES: [&str; 8] = [
    DECODE_1,
    DECODE_4,
    DECODE_8,
    REPRODUCIBLE,
    CHUNK_CAP,
    UPLOAD,
    TTFT_ENGINE,
    TTFT_HTTP,
];

/// `torclm serve`'s default context and KV pool (`crates/torclm-cli/src/main.rs`).
const CONTEXT: usize = 32_768;
const KV_TOKENS: usize = 131_072;

/// The pool measured with when `MemAvailable` cannot hold the default one (printed).
const KV_TOKENS_FALLBACK: usize = 32_768;

/// `torclm serve`'s default step budget.
const STEP_ROWS: usize = 2048;

/// Timed runs, and warm-up runs before them.
const RUNS: usize = 5;
const WARMUPS: usize = 1;

/// Decode steps a decode window holds.
const DECODE_TOKENS: usize = 128;

/// The long and the middle prompts' token counts.
const LONG: RangeInclusive<usize> = 4000..=4050;
const MID: RangeInclusive<usize> = 1000..=1050;

/// The chunk caps compared.
const CHUNK_CAPS: [usize; 3] = [256, 512, 1024];

/// Ids the decoding request has before the long prompt arrives (`speed_chunk_cap`).
const DECODE_LEAD: usize = 8;

/// Decode steps timed per batch (`speed_upload_share`).
const UPLOAD_STEPS: usize = 32;

/// The share of a decode step above which the upload changes (the brief).
const UPLOAD_LIMIT: f64 = 0.01;

/// A run still busy after this many steps is a livelock.
const MAX_STEPS: usize = 20_000;

/// How long a load waits for memory the previous session freed to come back.
const MEMORY_WAIT: Duration = Duration::from_secs(120);

/// Decision 4's targets.
const TTFT_TARGET_S: f64 = 3.0;
const DECODE_1_SHORT_TARGET: f64 = 14.0;
const DECODE_1_LONG_TARGET: f64 = 12.0;
const DECODE_4_TARGET: f64 = 45.0;

fn text(e: impl std::fmt::Display) -> String {
    e.to_string()
}

/// The checks' names (for `--only`).
pub fn names() -> impl Iterator<Item = &'static str> {
    NAMES.iter().copied()
}

/// What the checks measure with.
struct Inputs {
    /// `01-one-line`'s prompt (19 tokens).
    short: Vec<u32>,
    /// 1,000 to 1,050 tokens.
    mid: Vec<u32>,
    /// 4,000 to 4,050 tokens.
    long: Vec<u32>,
    /// The long prompt's message text, for the HTTP request.
    long_content: String,
    defaults: Option<SamplingDefaults>,
    eos: Vec<u32>,
}

impl Inputs {
    /// A request as a client gets it by default: the checkpoint's sampling with `seed`, no stop
    /// id (a reply never ends early), no limit but the context.
    fn options(&self, seed: u64) -> Result<RequestOptions, String> {
        let request = SamplingRequest {
            seed: Some(seed),
            ..SamplingRequest::default()
        };
        Ok(RequestOptions {
            sampling: Sampling::resolve(&request, self.defaults.as_ref(), 0).map_err(text)?,
            ..RequestOptions::default()
        })
    }
}

/// `02-long-text`'s conversation, as its oracle file holds it.
#[derive(Deserialize)]
struct Conversation {
    messages: Vec<Message>,
    options: RenderOptions,
}

fn inputs(model_dir: &Path, oracle_dir: &Path) -> Result<Inputs, String> {
    let (_, references) = read_dir(oracle_dir).map_err(text)?;
    let short = references
        .iter()
        .find(|r| r.id == "01-one-line")
        .ok_or("no 01-one-line in the oracle folder")?
        .input_ids
        .clone();
    let path = oracle_dir.join("02-long-text.json");
    let bytes = std::fs::read(&path).map_err(|e| format!("{}: {e}", path.display()))?;
    let conversation: Conversation =
        serde_json::from_slice(&bytes).map_err(|e| format!("{}: {e}", path.display()))?;
    let message = match conversation.messages.as_slice() {
        [one] if one.role == "user" => one,
        _ => return Err("02-long-text is not one user message".to_string()),
    };
    let template = ChatTemplate::from_dir(model_dir).map_err(text)?;
    let tokenizer = Tokenizer::from_dir(model_dir).map_err(text)?;
    let sized = |range| {
        sized_prompt(&template, &tokenizer, message, &conversation.options, range).map_err(text)
    };
    let (mid, long) = (sized(MID)?, sized(LONG)?);
    let defaults = sampling_defaults(model_dir).map_err(text)?;
    println!(
        "INFO speed: prompts of {} tokens (01-one-line), {} and {} tokens (02-long-text's message \
         repeated, cut at a word); sampling {}",
        short.len(),
        mid.ids.len(),
        long.ids.len(),
        match &defaults {
            Some(d) => format!(
                "the checkpoint's: temperature {}, top-k {}, top-p {}",
                d.temperature, d.top_k, d.top_p
            ),
            None => "greedy (the checkpoint recommends none)".to_string(),
        }
    );
    Ok(Inputs {
        short,
        mid: mid.ids,
        long: long.ids,
        long_content: long.content,
        defaults,
        eos: eos_ids(model_dir).map_err(text)?,
    })
}

fn gib(bytes: u64) -> f64 {
    bytes as f64 / f64::from(1u32 << 30)
}

fn mem_line(when: &str) {
    match mem_available_bytes() {
        Ok(bytes) => println!("INFO speed: MemAvailable {when}: {:.1} GiB", gib(bytes)),
        Err(e) => println!("INFO speed: MemAvailable {when}: unreadable ({e})"),
    }
}

/// `torclm serve`'s session options with a pool of `kv_tokens`.
fn session_options(kv_tokens: usize) -> SessionOptions {
    SessionOptions {
        context: CONTEXT,
        kv_tokens,
        step_rows: STEP_ROWS,
        reserve: DEFAULT_HOST_RESERVE_BYTES,
        reproducible: false,
    }
}

/// Runs every speed check `selected` keeps, handing each result to `report`.
pub fn run(
    gpu: &Gpu,
    model_dir: &Path,
    oracle_dir: &Path,
    selected: &dyn Fn(&str) -> bool,
    report: &mut dyn FnMut(&str, Result<(), String>),
) {
    let wanted: Vec<&str> = names().filter(|name| selected(name)).collect();
    if wanted.is_empty() {
        return;
    }
    let inputs = match inputs(model_dir, oracle_dir) {
        Ok(inputs) => inputs,
        Err(e) => {
            for name in wanted {
                report(name, Err(format!("preparing the prompts: {e}")));
            }
            return;
        }
    };
    mem_line("before the first load");
    let mut kv_tokens = KV_TOKENS;
    let on_core: Vec<&str> = wanted
        .iter()
        .copied()
        .filter(|n| *n != TTFT_ENGINE && *n != TTFT_HTTP)
        .collect();
    if !on_core.is_empty() {
        let opened = match open_session(gpu, model_dir, KV_TOKENS) {
            Err(EngineError::Plan(e)) => {
                println!(
                    "INFO speed: the default pool of {KV_TOKENS} tokens does not fit ({e}); \
                     measuring with a pool of {KV_TOKENS_FALLBACK}"
                );
                kv_tokens = KV_TOKENS_FALLBACK;
                open_session(gpu, model_dir, KV_TOKENS_FALLBACK)
            }
            other => other,
        };
        let mut session = match opened {
            Ok(session) => session,
            Err(e) => {
                for name in wanted {
                    report(name, Err(format!("loading the model: {e}")));
                }
                return;
            }
        };
        mem_line("with the model loaded");
        println!(
            "INFO speed: engine core: context {CONTEXT}, pool {kv_tokens} tokens, {} running, \
             steps of {STEP_ROWS} rows, prompt chunks of {} rows while others run; median of \
             {RUNS} runs after {WARMUPS} warm-up",
            EngineConfig::default().max_running,
            EngineConfig::default().prefill_cap
        );
        let mut lab = Lab {
            session: &mut session,
            inputs: &inputs,
            pool: kv_tokens,
            batch1: None,
        };
        for name in on_core {
            let result = match name {
                DECODE_1 => lab.decode_batch1(),
                DECODE_4 => lab.decode_batch4(),
                DECODE_8 => lab.decode_batch8(),
                REPRODUCIBLE => lab.reproducible_cost(),
                CHUNK_CAP => lab.chunk_cap(),
                UPLOAD => lab.upload_share(),
                _ => Err(format!("{name} has no measurement")),
            };
            report(name, result);
        }
        drop(session);
        // cuda-core frees with `cuMemFreeAsync`: let the frees run before the next load.
        let _ = gpu.context().synchronize();
        let _ = gpu.stream().synchronize();
    }
    let (engine, http) = (selected(TTFT_ENGINE), selected(TTFT_HTTP));
    if engine || http {
        through_the_thread(model_dir, &inputs, kv_tokens, engine, http, report);
    }
}

/// Opens the session (`torclm serve`'s options with a pool of `kv_tokens`), retrying a plan
/// refused for memory for up to [`MEMORY_WAIT`] when an earlier session's frees may still run.
fn open_session<'g>(
    gpu: &'g Gpu,
    model_dir: &Path,
    kv_tokens: usize,
) -> Result<Session<'g>, EngineError> {
    let started = Instant::now();
    loop {
        let family = torclm_families::open(model_dir)?;
        match Session::open(gpu, model_dir, family, &session_options(kv_tokens)) {
            Err(EngineError::Plan(e))
                if kv_tokens < KV_TOKENS && started.elapsed() < MEMORY_WAIT =>
            {
                println!("INFO speed: waiting for memory ({e})");
                std::thread::sleep(Duration::from_secs(5));
            }
            other => return other,
        }
    }
}

/// The median (the upper middle for an even count); an error, not a panic, when there is no
/// value (no timed step of the kind asked for), so the check fails and the others still run.
fn median(values: &[f64]) -> Result<f64, String> {
    let mut values = values.to_vec();
    values.sort_by(f64::total_cmp);
    values
        .get(values.len() / 2)
        .copied()
        .ok_or_else(|| "no measurement to take the median of".to_string())
}

fn list(values: &[f64], digits: usize) -> String {
    values
        .iter()
        .map(|v| format!("{v:.digits$}"))
        .collect::<Vec<_>>()
        .join(", ")
}

/// [`WARMUPS`] warm-ups, then [`RUNS`] timed runs of `one`.
fn repeat<T>(mut one: impl FnMut() -> Result<T, String>) -> Result<Vec<T>, String> {
    for _ in 0..WARMUPS {
        one()?;
    }
    (0..RUNS).map(|_| one()).collect()
}

/// `Ok` when met, else the numbers.
fn verdict(met: bool, what: String) -> Result<(), String> {
    if met {
        println!("INFO speed verdict: {what}: met");
        Ok(())
    } else {
        println!("INFO speed verdict: {what}: missed");
        Err(format!("{what}: missed"))
    }
}

#[cfg(test)]
mod tests {
    use super::median;

    #[test]
    fn the_median_of_nothing_is_an_error_not_a_panic() {
        assert_eq!(median(&[5.0, 1.0, 3.0]), Ok(3.0));
        assert_eq!(median(&[4.0, 1.0]), Ok(4.0));
        assert!(median(&[]).is_err());
    }
}
