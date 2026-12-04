//! `torclm chat --model-dir <dir>`: a conversation with the model in the terminal.
//!
//! Each line of standard input is one user turn. Every turn renders the whole conversation with
//! the model's chat template and prefills it again from the start: the template drops the
//! thinking of earlier assistant turns, so the tokens of earlier turns are not the ones the
//! model computed last time, and reusing their keys and values would be wrong. The reply is
//! greedy and streamed as text (see [`crate::stream`]). Timings go to standard error.

use std::io::{BufRead, IsTerminal, Write};
use std::path::Path;

use torclm_api::{ChatTemplate, Message, RenderOptions, Tokenizer};
use torclm_engine::{
    GenerateOptions, Generated, Session, SessionOptions, Step, StopReason, generate,
};
use torclm_gpu::{Gpu, mem_available_bytes};
use torclm_model::Checkpoint;
use torclm_model::generation::eos_ids;

use crate::config::Config;
use crate::error::CliError;
use crate::fmt::size;
use crate::inspect::RunSizing;
use crate::stream::new_text;

/// What the command line asked for.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct Options {
    /// Ask the template not to think (`enable_thinking=false`).
    pub no_think: bool,
    /// Tokens of context: the conversation and the reply must fit.
    pub context: usize,
    /// Stop a reply after this many tokens (`None`: at the end of the reply or the context).
    pub max_tokens: Option<usize>,
}

/// The text side of a model folder: how a conversation becomes ids and ids become text.
pub struct Text {
    /// The model's chat template.
    pub template: ChatTemplate,
    /// The model's tokenizer.
    pub tokenizer: Tokenizer,
    /// The ids that end a reply.
    pub eos: Vec<u32>,
}

impl Text {
    /// Reads the template, the tokenizer and the end-of-sequence ids of the folder `dir`.
    pub fn open(dir: &Path) -> Result<Text, CliError> {
        Ok(Text {
            template: ChatTemplate::from_dir(dir)?,
            tokenizer: Tokenizer::from_dir(dir)?,
            eos: eos_ids(dir)?,
        })
    }
}

/// How a conversation is run.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct Settings {
    /// What the command line asked for.
    pub options: Options,
    /// Bytes of weights read once for every decoded token (for the GB/s figure).
    pub weight_bytes: u64,
    /// Standard input is a terminal: show a prompt rather than echo what was read.
    pub terminal: bool,
}

/// What a command without GPU kernels says.
const NO_KERNELS: &str = "this build has no GPU kernels, so it cannot run a model; build with \
    `cargo oxide build --arch sm_121a --materialize-cubin -- --release -p torclm-cli \
    --features kernels`";

/// Runs the command.
pub fn run(dir: &Path, options: Options, config: &Config) -> Result<(), CliError> {
    if !cfg!(feature = "kernels") {
        return Err(CliError::Unsupported(NO_KERNELS.to_string()));
    }
    let ckpt = Checkpoint::open(dir)?;
    let family = torclm_families::open(dir)?;
    let sizing = RunSizing::of(&*family, &ckpt, options.context)?;
    let memory = sizing.plan(mem_available_bytes()?, config.host_reserve_bytes)?;
    print!("{}", sizing.lines());
    println!("MemAvailable: {}", size(memory.available));
    println!("kept for the system: {}", size(memory.reserve));
    println!("usable: {}", size(memory.usable));
    println!("plan: fits");

    let text = Text::open(dir)?;
    let gpu = Gpu::open(0)?;
    let mut session = Session::open(
        &gpu,
        dir,
        family,
        // M2's geometry until the chat moves onto the engine: one request, a pool of its own
        // context (whole blocks) and the whole prompt in one step.
        &SessionOptions::single_request(options.context, config.host_reserve_bytes),
    )?;
    println!(
        "loaded {} in {:.1} s",
        size(session.load_stats().bytes),
        session.load_stats().seconds
    );
    let stdin = std::io::stdin();
    let settings = Settings {
        options,
        weight_bytes: session.load_stats().bytes,
        terminal: stdin.is_terminal(),
    };
    println!("one line is one turn; /reset starts a new conversation; end of input ends");
    converse(
        &mut session,
        &text,
        settings,
        stdin.lock(),
        &mut std::io::stdout().lock(),
        &mut std::io::stderr().lock(),
    )
}

/// Reads one turn a line from `input` until its end, answering each on `out` and reporting
/// timings and notes on `err`. A line `/reset` starts a new conversation.
pub fn converse<S: Step>(
    model: &mut S,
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
        match answer(model, text, settings, &messages, out, err)? {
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

/// Renders, prefills and streams the reply to `messages`, whose last one is the user's.
fn answer<S: Step>(
    model: &mut S,
    text: &Text,
    settings: Settings,
    messages: &[Message],
    out: &mut impl Write,
    err: &mut impl Write,
) -> Result<Answer, CliError> {
    let prompt = text.template.render(
        messages,
        &RenderOptions {
            add_generation_prompt: true,
            enable_thinking: settings.options.no_think.then_some(false),
            tools: None,
        },
    )?;
    let prompt_ids = text.tokenizer.encode(&prompt, false)?;
    let context = model.capacity();
    if prompt_ids.len() >= context {
        writeln!(
            err,
            "[this conversation is {} tokens with your message, and the context holds {context}, \
             with no room left for a reply: the message was not sent; /reset starts a new \
             conversation, or run again with a larger --context]",
            prompt_ids.len()
        )
        .map_err(io)?;
        return Ok(Answer::Refused);
    }

    let mut chosen: Vec<u32> = Vec::new();
    let mut printed = String::new();
    let mut failure: Option<CliError> = None;
    let generated = generate(
        model,
        &prompt_ids,
        &GenerateOptions {
            max_tokens: settings.options.max_tokens,
            eos: text.eos.clone(),
            top_logprobs: 0,
        },
        &mut |id| {
            if failure.is_some() {
                return;
            }
            chosen.push(id);
            if let Err(e) = stream_new(text, &chosen, &mut printed, out) {
                failure = Some(e);
            }
        },
    )?;
    if let Some(e) = failure {
        return Err(e);
    }
    let reply = text.tokenizer.decode(&generated.ids, true)?;
    finish(&printed, &reply, out, err)?;
    writeln!(err, "{}", timings(&generated, settings.weight_bytes)).map_err(io)?;

    Ok(match generated.stop {
        StopReason::Eos(_) => Answer::Reply(reply),
        StopReason::MaxTokens => {
            writeln!(
                err,
                "[stopped after {} tokens (--max-tokens)]",
                generated.ids.len()
            )
            .map_err(io)?;
            let stored = close_unfinished_thinking(&reply);
            if stored != reply {
                writeln!(
                    err,
                    "[the reply stopped inside its thinking: it is kept in the conversation \
                     with the thinking closed]"
                )
                .map_err(io)?;
            }
            Answer::Reply(stored)
        }
        StopReason::ContextFull => {
            writeln!(
                err,
                "[the context of {context} tokens is full, which ends this conversation; the \
                 next line starts a new one, or run again with a larger --context]"
            )
            .map_err(io)?;
            Answer::ContextFull
        }
    })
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

/// Ends the streamed reply: prints what `reply` adds to the `printed` text, then a newline. What
/// is still held back is a character that never completed, shown as it is. When the decoder
/// revised text already shown, so `printed` is not where `reply` starts, nothing is lost: a note
/// goes to `err` and the whole reply is printed again on its own line.
fn finish(
    printed: &str,
    reply: &str,
    out: &mut impl Write,
    err: &mut impl Write,
) -> Result<(), CliError> {
    match reply.strip_prefix(printed) {
        Some(rest) => out.write_all(rest.as_bytes()).map_err(io)?,
        None => {
            writeln!(
                err,
                "[the tokenizer revised text already shown; the whole reply follows]"
            )
            .map_err(io)?;
            writeln!(out).map_err(io)?;
            out.write_all(reply.as_bytes()).map_err(io)?;
        }
    }
    writeln!(out).map_err(io)?;
    out.flush().map_err(io)
}

/// Prints what `chosen` adds to the `printed` text: only whole characters.
///
/// It decodes every id chosen so far at each step, so a reply of `n` tokens costs O(n^2) decode
/// work. At M2's lengths (a few thousand tokens) that is estimated, not measured, to stay well
/// below the time of one decode step; an incremental decoder is the fix when replies grow.
fn stream_new(
    text: &Text,
    chosen: &[u32],
    printed: &mut String,
    out: &mut impl Write,
) -> Result<(), CliError> {
    let decoded = text.tokenizer.decode(chosen, true)?;
    if let Some(new) = new_text(printed, &decoded).filter(|new| !new.is_empty()) {
        out.write_all(new.as_bytes()).map_err(io)?;
        out.flush().map_err(io)?;
        printed.push_str(new);
    }
    Ok(())
}

/// `prefill 19 tokens in 1.20 s; decode 63 tokens at 7.1 tokens/s, 116.3 GB/s read`: the first
/// token comes out of the prefill, so the decode steps are one fewer than the tokens chosen. The
/// bandwidth assumes every weight byte is read once per decoded token.
fn timings(generated: &Generated, weight_bytes: u64) -> String {
    let prefill = format!(
        "prefill {} tokens in {:.2} s",
        generated.prompt_tokens, generated.prefill_seconds
    );
    let steps = generated.ids.len().saturating_sub(1);
    if steps == 0 || generated.decode_seconds <= 0.0 {
        return format!("{prefill}; decode 0 tokens");
    }
    let per_token = generated.decode_seconds / steps as f64;
    format!(
        "{prefill}; decode {steps} tokens at {:.2} tokens/s, {:.1} GB/s read",
        1.0 / per_token,
        weight_bytes as f64 / per_token / 1e9
    )
}

#[cfg(test)]
mod tests;
