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
        &SessionOptions {
            context: options.context,
            reserve: config.host_reserve_bytes,
        },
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
    // What is still held back is a character that never completed: show it as it is.
    let reply = text.tokenizer.decode(&generated.ids, true)?;
    if let Some(rest) = reply.strip_prefix(printed.as_str()) {
        out.write_all(rest.as_bytes()).map_err(io)?;
    }
    writeln!(out).map_err(io)?;
    out.flush().map_err(io)?;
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
            Answer::Reply(reply)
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

/// Prints what `chosen` adds to the `printed` text: only whole characters.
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
mod tests {
    use std::collections::BTreeMap;

    use torclm_engine::EngineError;
    use torclm_model::{RowKind, StepBatch};

    use super::*;

    /// The id of the end-of-reply token in the test tokenizer (after the 256 byte tokens).
    const END: u32 = 256;

    /// GPT-2's map from a byte to the printable character the byte-level vocabulary spells it with.
    fn byte_char(byte: u8) -> char {
        let printable = |b: u8| matches!(b, 33..=126 | 161..=172 | 174..=255);
        if printable(byte) {
            return byte as char;
        }
        let rank = (0..byte).filter(|&b| !printable(b)).count() as u32;
        char::from_u32(256 + rank).unwrap()
    }

    /// A byte-level tokenizer with one token a byte and no merges, so a character of several
    /// bytes is always split across tokens.
    fn byte_tokenizer() -> Tokenizer {
        let vocab: BTreeMap<String, u32> = (0..=255u8)
            .map(|b| (byte_char(b).to_string(), u32::from(b)))
            .collect();
        let json = serde_json::json!({
            "version": "1.0", "truncation": null, "padding": null,
            "added_tokens": [{"id": END, "content": "<|end|>", "single_word": false,
                "lstrip": false, "rstrip": false, "normalized": false, "special": true}],
            "normalizer": null,
            "pre_tokenizer": {"type": "ByteLevel", "add_prefix_space": false,
                "trim_offsets": true, "use_regex": true},
            "post_processor": null,
            "decoder": {"type": "ByteLevel", "add_prefix_space": true,
                "trim_offsets": true, "use_regex": true},
            "model": {"type": "BPE", "vocab": vocab, "merges": []},
        });
        let dir = tempfile::tempdir().unwrap();
        std::fs::write(dir.path().join("tokenizer.json"), json.to_string()).unwrap();
        Tokenizer::from_dir(dir.path()).unwrap()
    }

    fn text() -> Text {
        Text {
            template: ChatTemplate::from_source(
                "{% for m in messages %}{{ m.role }}: {{ m.content }}\n{% endfor %}\
                 {% if enable_thinking is false %}(no thinking)\n{% endif %}\
                 {% if add_generation_prompt %}assistant: {% endif %}",
            )
            .unwrap(),
            tokenizer: byte_tokenizer(),
            eos: vec![END],
        }
    }

    /// A model that answers each prefill with the next scripted reply, one id a step, and
    /// remembers the prompts it was given.
    struct Scripted {
        replies: Vec<Vec<u32>>,
        next_reply: usize,
        position: usize,
        capacity: usize,
        prompts: Vec<Vec<u32>>,
    }

    impl Scripted {
        fn new(replies: &[&str], capacity: usize) -> Scripted {
            let tokenizer = byte_tokenizer();
            Scripted {
                replies: replies
                    .iter()
                    .map(|r| {
                        let mut ids = tokenizer.encode(r, false).unwrap();
                        ids.push(END);
                        ids
                    })
                    .collect(),
                next_reply: 0,
                position: 0,
                capacity,
                prompts: Vec::new(),
            }
        }
    }

    impl Step for Scripted {
        fn step(&mut self, batch: &StepBatch) -> Result<Vec<Vec<f32>>, EngineError> {
            if batch.rows()[0].kind == RowKind::Prompt {
                self.prompts
                    .push(batch.rows().iter().map(|r| r.token).collect());
                assert_eq!(
                    batch.rows()[0].position,
                    0,
                    "a turn prefills from the start"
                );
                self.position = 0;
                self.next_reply = self.prompts.len() - 1;
            }
            let reply = &self.replies[self.next_reply.min(self.replies.len() - 1)];
            let id = *reply.get(self.position).unwrap_or(&END);
            self.position += 1;
            let mut logits = vec![0.0; self.vocab()];
            logits[id as usize] = 1.0;
            Ok(vec![logits])
        }
        fn capacity(&self) -> usize {
            self.capacity
        }
        fn vocab(&self) -> usize {
            300
        }
    }

    /// Records every write, to see what was printed and when.
    #[derive(Default)]
    struct Chunks(Vec<Vec<u8>>);

    impl Write for Chunks {
        fn write(&mut self, buf: &[u8]) -> std::io::Result<usize> {
            self.0.push(buf.to_vec());
            Ok(buf.len())
        }
        fn flush(&mut self) -> std::io::Result<()> {
            Ok(())
        }
    }

    impl Chunks {
        fn all(&self) -> String {
            String::from_utf8(self.0.concat()).unwrap()
        }
    }

    fn run_chat(model: &mut Scripted, options: Options, input: &str) -> (Chunks, String) {
        let mut out = Chunks::default();
        let mut err = Vec::new();
        let settings = Settings {
            options,
            weight_bytes: 1_000_000,
            terminal: false,
        };
        converse(
            model,
            &text(),
            settings,
            input.as_bytes(),
            &mut out,
            &mut err,
        )
        .unwrap();
        (out, String::from_utf8(err).unwrap())
    }

    fn options() -> Options {
        Options {
            no_think: false,
            context: 4096,
            max_tokens: None,
        }
    }

    #[test]
    fn a_character_split_across_tokens_is_printed_once_whole() {
        // 好 is three tokens, 😀 four: each written only when its last byte has arrived.
        let mut model = Scripted::new(&["a好😀!"], 4096);
        let (out, _) = run_chat(&mut model, options(), "hi\n");
        let printed: Vec<String> = out
            .0
            .iter()
            .map(|c| String::from_utf8(c.clone()).expect("every write is whole characters"))
            .collect();
        assert!(
            printed.iter().all(|c| !c.contains('\u{FFFD}')),
            "{printed:?}"
        );
        assert_eq!(out.all(), "> hi\na好😀!\n");
        // After the echo of the line (three writes), one write a whole character.
        let pieces: Vec<&str> = printed[3..].iter().map(String::as_str).collect();
        assert_eq!(pieces, ["a", "好", "😀", "!", "\n"]);
    }

    #[test]
    fn a_character_that_never_completes_is_shown_at_the_end_as_it_is() {
        // The reply ends after the first byte of 好 (an end token in the middle).
        let mut model = Scripted::new(&[], 4096);
        let tokenizer = byte_tokenizer();
        let mut ids = tokenizer.encode("ok好", false).unwrap();
        ids.truncate(3);
        ids.push(END);
        model.replies = vec![ids];
        let (out, _) = run_chat(&mut model, options(), "hi\n");
        assert_eq!(out.all(), "> hi\nok\u{FFFD}\n");
        assert!(out.0.iter().all(|c| std::str::from_utf8(c).is_ok()));
    }

    #[test]
    fn each_turn_prefills_the_whole_conversation_from_the_start() {
        let mut model = Scripted::new(&["Paris", "Rome"], 4096);
        let (out, err) = run_chat(&mut model, options(), "capital of France?\nAnd Italy?\n");
        assert!(
            out.all().contains("Paris\n> And Italy?\nRome\n"),
            "{}",
            out.all()
        );
        assert_eq!(model.prompts.len(), 2);
        assert!(model.prompts[1].len() > model.prompts[0].len());
        // The second prompt holds the first turn: user, assistant reply, user.
        let second = byte_tokenizer().decode(&model.prompts[1], false).unwrap();
        assert_eq!(
            second,
            "user: capital of France?\nassistant: Paris<|end|>\nuser: And Italy?\nassistant: "
                .replace("<|end|>", "")
        );
        let lines: Vec<&str> = err.lines().collect();
        assert_eq!(lines.len(), 2, "{err}");
        assert!(lines[0].starts_with("prefill "), "{err}");
        assert!(
            lines[0].contains(&format!("prefill {} tokens in ", model.prompts[0].len())),
            "{err}"
        );
        assert!(lines[1].contains("decode 4 tokens at "), "{err}");
        assert!(lines[1].contains(" GB/s read"), "{err}");
    }

    #[test]
    fn reset_starts_a_new_conversation_and_no_think_reaches_the_template() {
        let mut model = Scripted::new(&["one", "two"], 4096);
        let no_think = Options {
            no_think: true,
            ..options()
        };
        let (_, err) = run_chat(&mut model, no_think, "first\n/reset\nsecond\n\n");
        assert!(err.contains("[new conversation]"), "{err}");
        assert_eq!(model.prompts.len(), 2);
        let second = byte_tokenizer().decode(&model.prompts[1], false).unwrap();
        assert_eq!(second, "user: second\n(no thinking)\nassistant: ");
    }

    #[test]
    fn max_tokens_stops_a_reply_and_says_so() {
        let mut model = Scripted::new(&["abcdef"], 4096);
        let limited = Options {
            max_tokens: Some(3),
            ..options()
        };
        let (out, err) = run_chat(&mut model, limited, "go\n");
        assert_eq!(out.all(), "> go\nabc\n");
        assert!(
            err.contains("stopped after 3 tokens (--max-tokens)"),
            "{err}"
        );
    }

    #[test]
    fn a_message_that_leaves_no_room_for_a_reply_is_not_sent() {
        let mut model = Scripted::new(&["ok"], 30);
        let (out, err) = run_chat(
            &mut model,
            options(),
            "a message that is far too long to fit\nhi\n",
        );
        assert!(err.contains("the message was not sent"), "{err}");
        assert!(err.contains("the context holds 30"), "{err}");
        // The next, short turn still works, and the refused one is not in the conversation.
        assert!(out.all().ends_with("> hi\nok\n"), "{}", out.all());
        let prompt = byte_tokenizer().decode(&model.prompts[0], false).unwrap();
        assert_eq!(prompt, "user: hi\nassistant: ");
    }

    #[test]
    fn a_reply_that_fills_the_context_ends_the_conversation() {
        // The prompt "user: hi\nassistant: " is 20 tokens; the reply runs into the cap of 24.
        let mut model = Scripted::new(&["abcdefghijklmnop", "next"], 24);
        let (out, err) = run_chat(&mut model, options(), "hi\nx\n");
        assert!(
            err.contains("the context of 24 tokens is full, which ends this conversation"),
            "{err}"
        );
        assert!(out.all().contains("> x\nnext\n"), "{}", out.all());
        // The second turn started a new conversation: no trace of the first.
        let prompt = byte_tokenizer().decode(&model.prompts[1], false).unwrap();
        assert_eq!(prompt, "user: x\nassistant: ");
    }
}
