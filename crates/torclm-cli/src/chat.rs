//! `torclm chat --model <folder or hub id>`: a conversation with the model in the terminal.
//!
//! Each line of standard input is one user turn. Every turn renders the whole conversation with
//! the model's chat template and submits it whole. With the prefix cache on (the default), the
//! engine finds the full blocks of 16 tokens an earlier turn computed as its prompt, unchanged,
//! and computes only the rest: the template drops the thinking of earlier assistant turns, so the
//! latest reply's tokens differ from the ones the model generated, and only blocks whose tokens
//! and everything before them are the same are reused (the cache names a block by its whole
//! prefix). Each turn is
//! submitted to the engine thread, as `torclm serve` submits a request, and the reply is
//! streamed as whole characters through the same [`Reply`] the server uses. Sampling follows the
//! checkpoint's defaults unless `--temperature` says otherwise (`--temperature 0` is M2's greedy
//! chat). Timings go to standard error.

use std::io::{BufRead, IsTerminal, Write};
use std::path::Path;
use std::time::Instant;

use torclm_api::{Message, RenderOptions};
use torclm_engine::launch::LaunchOptions;
use torclm_engine::{
    EngineConfig, EngineHandle, Event, FinishReason, RequestOptions, Sampling, SamplingRequest,
    SessionOptions, fallback_seed,
};
use torclm_gpu::mem_available_bytes;
use torclm_model::generation::{SamplingDefaults, eos_ids, sampling_defaults};
use torclm_model::{Checkpoint, HfOverrides, ModelShape, PrecisionRequest};
use torclm_server::{Ending, Outcome, PromptError, Reply, TextSide};

use crate::config::Config;
use crate::error::CliError;
use crate::inspect::RunSizing;
use crate::options::{prefix_cache_line, resolve_precision, spec_line};
use crate::serve::{NO_KERNELS, prefix_cache, print_started, start_engine};

/// What the command line asked for.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Options {
    /// Ask the template not to think (`enable_thinking=false`).
    pub no_think: bool,
    /// Tokens of context: the conversation and the reply must fit.
    pub context: usize,
    /// Stop a reply after this many tokens (`None`: at the end of the reply or the context).
    pub max_tokens: Option<usize>,
    /// Softmax temperature (`None`: the checkpoint's; 0: greedy).
    pub temperature: Option<f32>,
    /// The key of the draws (`None`: a fresh one per turn).
    pub seed: Option<u64>,
    /// The prefix cache (`--enable-prefix-caching`, the default).
    pub prefix_caching: bool,
    /// `--hf-overrides` (YaRN), none by default.
    pub hf_overrides: HfOverrides,
    /// The precision options (`--exact`, `--kv-cache-dtype`, `--gemm-a`), resolved once the
    /// checkpoint's weight format is known.
    pub precision: PrecisionRequest,
    /// What the steps launch with (`--enforce-eager`, `--no-pdl`).
    pub launch: LaunchOptions,
}

/// The text side of a model folder: how a conversation becomes ids and ids become text.
pub struct Text {
    /// The chat template and the tokenizer.
    pub side: TextSide,
    /// The ids that end a reply.
    pub eos: Vec<u32>,
}

impl Text {
    /// Reads the template, the tokenizer and the end-of-sequence ids of the folder `dir`.
    pub fn open(dir: &Path) -> Result<Text, CliError> {
        Ok(Text {
            side: TextSide::open(dir)?,
            eos: eos_ids(dir)?,
        })
    }
}

/// How a conversation is run.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Settings {
    /// What the command line asked for.
    pub options: Options,
    /// The checkpoint's sampling defaults.
    pub defaults: Option<SamplingDefaults>,
    /// Bytes one decoded token reads (for the GB/s figure): see [`bytes_per_token`].
    pub bytes_per_token: u64,
    /// Standard input is a terminal: show a prompt rather than echo what was read.
    pub terminal: bool,
}

/// Bytes of a BF16 value, the only weight type the families load.
const BF16_BYTES: u64 = 2;

/// The bytes a decoded token reads from `weights` bytes of weights: every weight once, except
/// the embedding table, of which it reads one row (its token's). With the head as its own tensor
/// the table is not read again as the head. With tied embeddings (`tied`) the table is the head,
/// so the token reads all of it, and its embedding row besides.
pub fn bytes_per_token(weights: u64, shape: &ModelShape, tied: bool) -> u64 {
    let row = shape.hidden as u64 * BF16_BYTES;
    if tied {
        return weights.saturating_add(row);
    }
    let table = shape.vocab as u64 * row;
    weights.saturating_sub(table) + row
}

/// Runs `torclm chat` on the model in `dir`; `spec` is `--speculative-config` (`None`: off).
pub fn run(
    dir: &Path,
    options: Options,
    spec: Option<torclm_engine::SpecConfig>,
    drafter: Option<torclm_model::eagle3::Eagle3Checkpoint>,
    config: &Config,
) -> Result<(), CliError> {
    if !cfg!(feature = "kernels") {
        return Err(CliError::Unsupported(NO_KERNELS.to_string()));
    }
    // Refused before the load, with the hint, when the context does not fit.
    let family = torclm_families::open_with(dir, &options.hf_overrides)?;
    let tied = family.tied_embeddings();
    let precision = resolve_precision(options.precision, &*family, false)?;
    RunSizing::of(
        &*family,
        &Checkpoint::open(dir)?,
        options.context,
        precision.config.kv,
    )?
    .plan(mem_available_bytes()?, config.host_reserve_bytes)?;
    let text = Text::open(dir)?;
    let defaults = sampling_defaults(dir)?;
    // M2's geometry, on the engine thread: one request, a pool of its own context (whole
    // blocks), the whole prompt in one step.
    let session = SessionOptions {
        precision: precision.config,
        launch: options.launch,
        ..SessionOptions::single_request(options.context, config.host_reserve_bytes)
    };
    let engine = EngineConfig {
        max_running: 1,
        step_rows: options.context,
        prefill_cap: options.context,
        prompt_rows_alone: options.context,
        prefix_cache: prefix_cache(
            dir,
            family.weight_format(),
            family.yarn().as_ref(),
            options.prefix_caching,
            session.precision,
            session.reproducible,
        )?,
        spec: spec.clone(),
        ..EngineConfig::default()
    };
    let started = start_engine(
        dir,
        &options.hf_overrides,
        session,
        engine,
        precision.lines,
        drafter,
    )?;
    print_started(&started, options.context);
    println!("{}", prefix_cache_line(options.prefix_caching));
    println!("{}", spec_line(spec.as_ref()));
    let stdin = std::io::stdin();
    let settings = Settings {
        options,
        defaults,
        bytes_per_token: bytes_per_token(started.load.bytes, &started.shape, tied),
        terminal: stdin.is_terminal(),
    };
    println!("one line is one turn; /reset starts a new conversation; end of input ends");
    let talked = converse(
        &started.engine,
        &text,
        settings,
        stdin.lock(),
        &mut std::io::stdout().lock(),
        &mut std::io::stderr().lock(),
    );
    started.engine.shutdown();
    let joined = started.engine.join();
    talked?;
    joined.map_err(CliError::from)
}

/// Reads one turn a line from `input` until its end, answering each on `out` and reporting
/// timings and notes on `err`. A line `/reset` starts a new conversation.
pub fn converse(
    engine: &EngineHandle,
    text: &Text,
    settings: Settings,
    mut input: impl BufRead,
    out: &mut impl Write,
    err: &mut impl Write,
) -> Result<(), CliError> {
    let mut messages: Vec<Message> = Vec::new();
    let mut line = String::new();
    loop {
        if settings.terminal {
            write!(out, "> ").map_err(io)?;
            out.flush().map_err(io)?;
        }
        line.clear();
        if input.read_line(&mut line).map_err(io)? == 0 {
            return Ok(());
        }
        let turn = line.trim();
        if turn.is_empty() {
            continue;
        }
        if !settings.terminal {
            writeln!(out, "> {turn}").map_err(io)?;
        }
        if turn == "/reset" {
            messages.clear();
            writeln!(err, "[new conversation]").map_err(io)?;
            continue;
        }
        messages.push(message("user", turn));
        match answer(engine, text, settings, &messages, out, err)? {
            Answer::Reply(reply) => messages.push(message("assistant", &reply)),
            Answer::Refused => {
                messages.pop();
            }
            Answer::ContextFull => messages.clear(),
        }
    }
}

fn message(role: &str, content: &str) -> Message {
    Message {
        role: role.to_string(),
        content: content.to_string(),
        reasoning_content: None,
        tool_calls: None,
    }
}

fn io(e: std::io::Error) -> CliError {
    CliError::failed(format!("cannot write the reply: {e}"))
}

/// What became of one turn.
enum Answer {
    /// The model replied with this text (kept in the conversation).
    Reply(String),
    /// The conversation does not fit the context: the last message was not sent.
    Refused,
    /// The reply filled the context: the conversation is over.
    ContextFull,
}

/// Renders the conversation, submits it to the engine and streams the reply to `messages`,
/// whose last one is the user's.
fn answer(
    engine: &EngineHandle,
    text: &Text,
    settings: Settings,
    messages: &[Message],
    out: &mut impl Write,
    err: &mut impl Write,
) -> Result<Answer, CliError> {
    let prompt = text
        .side
        .prompt(
            messages,
            &RenderOptions {
                add_generation_prompt: true,
                enable_thinking: settings.options.no_think.then_some(false),
                tools: None,
            },
        )
        .map_err(|e| match e {
            PromptError::Render(e) | PromptError::Encode(e) => CliError::from(e),
        })?;
    let limits = engine.limits();
    let context = limits.bound();
    let prompt_tokens = prompt.len();
    if limits.check_prompt(prompt_tokens).is_err() {
        writeln!(
            err,
            "[this conversation is {prompt_tokens} tokens with your message, and the context \
             holds {context}, with no room left for a reply: the message was not sent; /reset \
             starts a new conversation, or run again with a larger --max-model-len]"
        )
        .map_err(io)?;
        return Ok(Answer::Refused);
    }
    let sampling = Sampling::resolve(
        &SamplingRequest {
            temperature: settings.options.temperature,
            top_k: None,
            top_p: None,
            presence_penalty: None,
            frequency_penalty: None,
            seed: settings.options.seed,
        },
        settings.defaults.as_ref(),
        fallback_seed(),
    )?;
    let options = RequestOptions {
        max_tokens: settings.options.max_tokens,
        stop_ids: text.eos.clone(),
        sampling,
        top_logprobs: 0,
        forced: Vec::new(),
        capture_logits: false,
        cache_salt: None,
    };

    let submitted = Instant::now();
    let (_, mut events) = engine
        .blocking_submit(prompt, options)
        .map_err(|e| CliError::failed(format!("the engine refused the turn: {e}")))?;
    let mut reply = Reply::new(&text.side.tokenizer, Vec::new(), prompt_tokens);
    let mut stored = String::new();
    let mut first: Option<Instant> = None;
    let (ending, completion_tokens, cached_tokens) = loop {
        let event = events.blocking_recv();
        if first.is_none() && matches!(event, Some(Event::Token { .. })) {
            first = Some(Instant::now());
        }
        match reply.on_event(event) {
            Outcome::Text(piece) => {
                write_piece(out, &piece)?;
                stored.push_str(&piece);
            }
            Outcome::Done {
                text: piece,
                ending,
                completion_tokens,
                cached_tokens,
                ..
            } => {
                write_piece(out, &piece)?;
                stored.push_str(&piece);
                writeln!(out).map_err(io)?;
                out.flush().map_err(io)?;
                break (ending, completion_tokens, cached_tokens);
            }
            Outcome::Failed { message, .. } => {
                return Err(CliError::failed(format!("the engine failed: {message}")));
            }
        }
    };
    let ended = Instant::now();
    let timing = Timing {
        prompt_tokens,
        cached_tokens,
        completion_tokens,
        prefill_seconds: first.map_or(0.0, |f| (f - submitted).as_secs_f64()),
        decode_seconds: first.map_or(0.0, |f| (ended - f).as_secs_f64()),
    };
    writeln!(err, "{}", timing.line(settings.bytes_per_token)).map_err(io)?;

    Ok(match ending {
        Ending::Engine(FinishReason::MaxTokens) => {
            writeln!(
                err,
                "[stopped after {completion_tokens} tokens (--max-tokens)]"
            )
            .map_err(io)?;
            let closed = close_unfinished_thinking(&stored);
            if closed != stored {
                writeln!(
                    err,
                    "[the reply stopped inside its thinking: it is kept in the conversation \
                     with the thinking closed]"
                )
                .map_err(io)?;
            }
            Answer::Reply(closed)
        }
        Ending::Engine(FinishReason::ContextFull) => {
            writeln!(
                err,
                "[the context of {context} tokens is full, which ends this conversation; the \
                 next line starts a new one, or run again with a larger --max-model-len]"
            )
            .map_err(io)?;
            Answer::ContextFull
        }
        Ending::Engine(_) | Ending::StopString => Answer::Reply(stored),
    })
}

/// Writes a piece of the reply at once (whole characters only).
fn write_piece(out: &mut impl Write, piece: &str) -> Result<(), CliError> {
    if !piece.is_empty() {
        out.write_all(piece.as_bytes()).map_err(io)?;
        out.flush().map_err(io)?;
    }
    Ok(())
}

/// What closes a thinking block in the model's chat template: a line break, the closing tag and
/// a blank line. The template splits an assistant message on it, so the next render drops the
/// thinking as it drops that of any earlier turn.
const THINK_CLOSE: &str = "\n</think>\n\n";

/// `reply` with its thinking closed when it ends inside one (a `<think>` with no `</think>`
/// after it), as it is stored in the conversation. A reply stopped by `--max-tokens` can end
/// there; stored as it is, the next render would show the half-thought as the answer.
fn close_unfinished_thinking(reply: &str) -> String {
    let open = reply.rfind("<think>");
    let close = reply.rfind("</think>");
    match (open, close) {
        (Some(o), Some(c)) if c > o => reply.to_string(),
        (Some(_), _) => format!("{reply}{THINK_CLOSE}"),
        (None, _) => reply.to_string(),
    }
}

/// One turn's times: the prefill is the time to the first token (it comes out of the prefill
/// step), the decode the time from it to the end, over one fewer step than tokens.
struct Timing {
    prompt_tokens: usize,
    /// Prompt tokens the prefix cache held, not computed again.
    cached_tokens: usize,
    completion_tokens: usize,
    prefill_seconds: f64,
    decode_seconds: f64,
}

impl Timing {
    /// `prefill 19 tokens in 1.20 s; decode 63 tokens at 7.10 tokens/s, 107.4 GB/s read`, where
    /// the bandwidth is [`bytes_per_token`] over the time of a decode step; `(96 from the prefix
    /// cache)` after the prefill's time when the cache held some of the prompt.
    fn line(&self, bytes_per_token: u64) -> String {
        let mut prefill = format!(
            "prefill {} tokens in {:.2} s",
            self.prompt_tokens, self.prefill_seconds
        );
        if self.cached_tokens > 0 {
            prefill.push_str(&format!(" ({} from the prefix cache)", self.cached_tokens));
        }
        let steps = self.completion_tokens.saturating_sub(1);
        if steps == 0 || self.decode_seconds <= 0.0 {
            return format!("{prefill}; decode 0 tokens");
        }
        let per_token = self.decode_seconds / steps as f64;
        format!(
            "{prefill}; decode {steps} tokens at {:.2} tokens/s, {:.1} GB/s read",
            1.0 / per_token,
            bytes_per_token as f64 / per_token / 1e9
        )
    }
}

#[cfg(test)]
mod tests;
