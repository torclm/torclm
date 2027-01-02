//! Tests of `torclm chat` on a scripted model behind the engine thread, and a byte-level
//! tokenizer.

use std::collections::BTreeMap;
use std::sync::{Arc, Mutex};

use torclm_api::{ChatTemplate, Tokenizer};
use torclm_engine::{EngineError, Step, spawn};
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
        side: TextSide {
            template: ChatTemplate::from_source(
                "{% for m in messages %}{{ m.role }}: {{ m.content }}\n{% endfor %}\
                 {% if enable_thinking is false %}(no thinking)\n{% endif %}\
                 {% if add_generation_prompt %}assistant: {% endif %}",
            )
            .unwrap(),
            tokenizer: Arc::new(byte_tokenizer()),
        },
        eos: vec![END],
    }
}

/// A model that answers each prefill with the next scripted reply, one id a step, and
/// remembers the prompts it was given (in `prompts`, shared with the test, as the model runs on
/// the engine thread).
struct Scripted {
    replies: Vec<Vec<u32>>,
    next_reply: usize,
    position: usize,
    capacity: usize,
    prompts: Arc<Mutex<Vec<Vec<u32>>>>,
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
            prompts: Arc::default(),
        }
    }

    fn prompts(&self) -> Vec<Vec<u32>> {
        self.prompts.lock().unwrap().clone()
    }
}

impl Step for Scripted {
    fn step(&mut self, batch: &StepBatch) -> Result<Vec<Vec<f32>>, EngineError> {
        if batch.rows()[0].kind == RowKind::Prompt {
            let mut prompts = self.prompts.lock().unwrap();
            prompts.push(batch.rows().iter().map(|r| r.token).collect());
            assert_eq!(
                batch.rows()[0].position,
                0,
                "a turn prefills from the start"
            );
            self.position = 0;
            self.next_reply = prompts.len() - 1;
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
    fn max_rows(&self) -> usize {
        self.capacity
    }
    fn pool_blocks(&self) -> usize {
        self.capacity.div_ceil(16)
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

/// Runs a conversation over `model` behind the engine thread (the model is moved there; its
/// prompts stay readable through [`Scripted::prompts`]); what was printed and noted.
fn run_chat(model: &Scripted, options: Options, input: &str) -> (Chunks, String) {
    let model = Scripted {
        replies: model.replies.clone(),
        next_reply: 0,
        position: 0,
        capacity: model.capacity,
        prompts: Arc::clone(&model.prompts),
    };
    let config = EngineConfig {
        max_running: 1,
        step_rows: model.capacity,
        prefill_cap: model.capacity,
        prompt_rows_alone: model.capacity,
        ..EngineConfig::default()
    };
    let engine = spawn(config, move |inbox| inbox.run(model)).unwrap();
    let mut out = Chunks::default();
    let mut err = Vec::new();
    let settings = Settings {
        options,
        defaults: None,
        bytes_per_token: 1_000_000,
        terminal: false,
    };
    converse(
        &engine,
        &text(),
        settings,
        input.as_bytes(),
        &mut out,
        &mut err,
    )
    .unwrap();
    engine.shutdown();
    engine.join().unwrap();
    (out, String::from_utf8(err).unwrap())
}

fn options() -> Options {
    Options {
        no_think: false,
        context: 4096,
        max_tokens: None,
        temperature: None,
        seed: None,
        prefix_caching: true,
        hf_overrides: torclm_model::HfOverrides::default(),
        precision: torclm_model::PrecisionRequest::default(),
        launch: torclm_engine::launch::LaunchOptions::default(),
    }
}

#[test]
fn a_character_split_across_tokens_is_printed_once_whole() {
    // 好 is three tokens, 😀 four: each written only when its last byte has arrived.
    let model = Scripted::new(&["a好😀!"], 4096);
    let (out, _) = run_chat(&model, options(), "hi\n");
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
fn a_character_that_never_completes_is_dropped() {
    // The reply ends after the first byte of 好 (an end token in the middle): the reply ends at
    // its last whole character, as the server's do (one tail rule).
    let mut model = Scripted::new(&[], 4096);
    let tokenizer = byte_tokenizer();
    let mut ids = tokenizer.encode("ok好", false).unwrap();
    ids.truncate(3);
    ids.push(END);
    model.replies = vec![ids];
    let (out, _) = run_chat(&model, options(), "hi\n");
    assert_eq!(out.all(), "> hi\nok\n");
    assert!(out.0.iter().all(|c| std::str::from_utf8(c).is_ok()));
}

#[test]
fn each_turn_prefills_the_whole_conversation_from_the_start() {
    let model = Scripted::new(&["Paris", "Rome"], 4096);
    let (out, err) = run_chat(&model, options(), "capital of France?\nAnd Italy?\n");
    assert!(
        out.all().contains("Paris\n> And Italy?\nRome\n"),
        "{}",
        out.all()
    );
    assert_eq!(model.prompts().len(), 2);
    assert!(model.prompts()[1].len() > model.prompts()[0].len());
    // The second prompt holds the first turn: user, assistant reply, user.
    let second = byte_tokenizer().decode(&model.prompts()[1], false).unwrap();
    assert_eq!(
        second,
        "user: capital of France?\nassistant: Paris<|end|>\nuser: And Italy?\nassistant: "
            .replace("<|end|>", "")
    );
    let lines: Vec<&str> = err.lines().collect();
    assert_eq!(lines.len(), 2, "{err}");
    assert!(lines[0].starts_with("prefill "), "{err}");
    assert!(
        lines[0].contains(&format!("prefill {} tokens in ", model.prompts()[0].len())),
        "{err}"
    );
    assert!(lines[1].contains("decode 4 tokens at "), "{err}");
    assert!(lines[1].contains(" GB/s read"), "{err}");
}

#[test]
fn reset_starts_a_new_conversation_and_no_think_reaches_the_template() {
    let model = Scripted::new(&["one", "two"], 4096);
    let no_think = Options {
        no_think: true,
        ..options()
    };
    let (_, err) = run_chat(&model, no_think, "first\n/reset\nsecond\n\n");
    assert!(err.contains("[new conversation]"), "{err}");
    assert_eq!(model.prompts().len(), 2);
    let second = byte_tokenizer().decode(&model.prompts()[1], false).unwrap();
    assert_eq!(second, "user: second\n(no thinking)\nassistant: ");
}

#[test]
fn max_tokens_stops_a_reply_and_says_so() {
    let model = Scripted::new(&["abcdef"], 4096);
    let limited = Options {
        max_tokens: Some(3),
        ..options()
    };
    let (out, err) = run_chat(&model, limited, "go\n");
    assert_eq!(out.all(), "> go\nabc\n");
    assert!(
        err.contains("stopped after 3 tokens (--max-tokens)"),
        "{err}"
    );
}

#[test]
fn a_message_that_leaves_no_room_for_a_reply_is_not_sent() {
    let model = Scripted::new(&["ok"], 30);
    let (out, err) = run_chat(
        &model,
        options(),
        "a message that is far too long to fit\nhi\n",
    );
    assert!(err.contains("the message was not sent"), "{err}");
    assert!(err.contains("the context holds 30"), "{err}");
    // The next, short turn still works, and the refused one is not in the conversation.
    assert!(out.all().ends_with("> hi\nok\n"), "{}", out.all());
    let prompt = byte_tokenizer().decode(&model.prompts()[0], false).unwrap();
    assert_eq!(prompt, "user: hi\nassistant: ");
}

#[test]
fn a_reply_that_fills_the_context_ends_the_conversation() {
    // The prompt "user: hi\nassistant: " is 20 tokens; the reply runs into the cap of 24.
    let model = Scripted::new(&["abcdefghijklmnop", "next"], 24);
    let (out, err) = run_chat(&model, options(), "hi\nx\n");
    assert!(
        err.contains("the context of 24 tokens is full, which ends this conversation"),
        "{err}"
    );
    assert!(out.all().contains("> x\nnext\n"), "{}", out.all());
    // The second turn started a new conversation: no trace of the first.
    let prompt = byte_tokenizer().decode(&model.prompts()[1], false).unwrap();
    assert_eq!(prompt, "user: x\nassistant: ");
}

#[test]
fn unclosed_think_is_closed_when_stored() {
    assert_eq!(
        close_unfinished_thinking("<think>\nabc"),
        "<think>\nabc\n</think>\n\n"
    );
    assert_eq!(
        close_unfinished_thinking("<think>a</think>b"),
        "<think>a</think>b"
    );
    assert_eq!(close_unfinished_thinking("plain"), "plain");
    // A second thinking block left open after a closed one is closed too.
    assert_eq!(
        close_unfinished_thinking("<think>a</think>b<think>c"),
        "<think>a</think>b<think>c\n</think>\n\n"
    );
}

#[test]
fn a_reply_stopped_inside_its_thinking_is_stored_closed() {
    let model = Scripted::new(&["<think>\nabcdef", "ok"], 4096);
    let limited = Options {
        max_tokens: Some(9),
        ..options()
    };
    let (out, err) = run_chat(&model, limited, "go\nmore\n");
    // What was streamed is the model's text, unchanged; only what is stored is closed.
    assert!(out.all().contains("> go\n<think>\na\n"), "{}", out.all());
    assert!(err.contains("stopped inside its thinking"), "{err}");
    let second = byte_tokenizer().decode(&model.prompts()[1], false).unwrap();
    assert_eq!(
        second,
        "user: go\nassistant: <think>\na\n</think>\n\n\nuser: more\nassistant: "
    );
}

#[test]
fn a_seeded_sampled_turn_is_drawn_again_identically() {
    // Temperature 1 over the scripted logits (one id at 1.0, 299 at 0): the draws depend on the
    // seed, and the same seed draws the same reply.
    let sampled = Options {
        temperature: Some(1.0),
        seed: Some(7),
        max_tokens: Some(8),
        ..options()
    };
    let model = Scripted::new(&["abcdefgh"], 4096);
    let (first, _) = run_chat(&model, sampled, "go\n");
    let (again, _) = run_chat(&model, sampled, "go\n");
    assert_eq!(first.all(), again.all());
    let greedy = Options {
        temperature: Some(0.0),
        max_tokens: Some(8),
        ..options()
    };
    let (exact, _) = run_chat(&model, greedy, "go\n");
    assert_eq!(exact.all(), "> go\nabcdefgh\n");
    assert_ne!(first.all(), exact.all(), "temperature 1 samples");
}

#[test]
fn bytes_per_token_counts_one_embedding_row() {
    // The served 8B checkpoint: 16.38 GB of weights, a table of 151,936 × 4,096 BF16 values (1.24 GB), of which
    // a token reads one row of 8 KiB.
    let shape = ModelShape {
        hidden: 4096,
        layers: 36,
        heads: 32,
        kv_heads: 8,
        head_dim: 128,
        intermediate: 12_288,
        vocab: 151_936,
        max_positions: 40_960,
    };
    let weights = 16_381_470_720;
    let table = 151_936 * 4096 * 2;
    assert_eq!(
        bytes_per_token(weights, &shape, false),
        weights - table + 8192
    );
    // Tied embeddings: the table is also the head, so a token reads all of it.
    assert_eq!(bytes_per_token(weights, &shape, true), weights + 8192);
}
