# Tokenizer and chat template

Crate: `crates/torclm-api`. It turns a conversation into the token ids a model was trained on, and ids back into text.

## What it does

`ChatTemplate` renders a list of messages (role, content, optional reasoning and tool calls), plus options (add the start of an assistant turn, thinking on or off, tool definitions), into the prompt text. `Tokenizer` turns that text into ids and ids into text. `torclm tokenize <model> --messages <file>` shows both steps (a model folder or a Hugging Face hub id).

## How it works

**The template is the model's own.** The prompt format is defined by the Jinja template that ships with the model (`chat_template.jinja`, or the `chat_template` entry of `tokenizer_config.json`). It is executed, not re-implemented, with `minijinja` set up like the Hugging Face implementation: trim and strip of block lines on, Python string, list and dict methods (`split`, `strip`, `startswith`, ...) through `minijinja-contrib`, and the `raise_exception` function.

**The supported subset is what that adds up to, and everything else fails loudly.** A template that uses a method, filter, function, test or statement that is not implemented fails with an error naming it (`TemplateFeature`). An undefined variable is an error when it is printed, iterated or indexed, and allowed only where the template tests it (`is defined`, or a plain `if`). A template with several named templates is refused. A prompt is never rendered with a feature silently missing.

**`tojson`** is written to produce what Python's `json.dumps(value, ensure_ascii=False)` produces: `", "` and `": "` separators, the keys in the order given, non-ASCII characters left as they are, floats as Python prints them (`1e-07`, `1e+16`), and `NaN`, `Infinity`, `-Infinity`. Its `indent`, `sort_keys` and other arguments are not supported and fail with `TemplateFeature`.

**The tokenizer** is the Hugging Face `tokenizers` crate over the model's `tokenizer.json`; the file defines everything (normalizer, merges, added tokens, decoder), so ids match the reference for the same file. Decoding applies no whitespace clean-up.

**Control tokens in user text.** The template pastes message text into the prompt as it is, and the tokenizer recognises control tokens anywhere. A user who types the text of a control token (for example the start-of-turn marker) therefore produces that token, in TorcLM and in the reference alike. This is kept on purpose for now, so that ids match the reference; whether the server escapes such text is decided when there is a server. One of the eight oracle conversations does exactly this.

**What is proven.** Byte-exactness of the rendered prompt and of the ids is proven on the eight conversations in `oracles/` (one line, a long text, three turns, tool definitions, thinking on and off, French and Chinese, code with emoji and literal control tokens), made by the reference implementation, and only on those. For any other template the engine relies on `minijinja` behaving like Jinja2; where they differ the failure is meant to be an error, but a difference that silently changes the text is possible in principle and is ruled out only for the oracle set.

## Rules it enforces

- The model's template is the only authority on the prompt format.
- An unsupported feature is an error, never a silent change.
- The ids for the oracle conversations equal the reference's, byte for byte.

## Where the code is

`crates/torclm-api/src/`: `template.rs`, `tokenizer.rs`, `error.rs`. Tests: `crates/torclm-api/tests/template.rs` (the subset, `tojson`, the refusals) and `crates/torclm-api/tests/oracle.rs` (the oracle comparison: it reads the model's tokenizer and template files from the folder named by `TORCLM_TEST_MODEL_DIR` and is skipped, with a message, when that is not set). The reference outputs and how they were made: [oracle/README.md](../oracle/README.md) and `oracles/`.

## Not done yet

- No streaming decode (a token at a time with partial characters held back), no stop strings.
- No tool-call or reasoning parsing of the model's output.
- No escaping policy for control tokens in user text.
- Templates beyond the oracle set are not proven exact.
