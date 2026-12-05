# Changelog

Every release of TorcLM, newest first. The format follows [Keep a Changelog](https://keepachangelog.com/en/1.1.0/), and versions follow [Semantic Versioning](https://semver.org/spec/v2.0.0.html): before 1.0, a minor version may change the command line and the API.

## [Unreleased]

## [0.1.0] - 2026-12-05

The first release (the earlier tags `v0.0.1` and `v0.0.2` are reference points for the book, not releases): `torclm serve` answers OpenAI's Chat Completions with Qwen3-8B, and other Qwen3 sizes, on a DGX Spark, for one person and a few agents at once, with every kernel written in Rust. Pre-alpha: it works, it is checked, and it is young.

### Runs on

- One NVIDIA GPU of compute capability 12.1 (the DGX Spark's GB10), aarch64 Linux, a driver for CUDA 13.0 or newer (R580). The archive's `torclm` binary carries its kernels, compiled ahead of time for `sm_121a`: nothing is compiled at run time.
- One model family, Qwen3, in BF16: the dense checkpoints with heads of 128, each at the level of checking it has reached ([Qwen3](docs/qwen3.md#the-checkpoints-it-runs) has the revisions and the memory each needs):
  - [`Qwen/Qwen3-8B`](https://huggingface.co/Qwen/Qwen3-8B) at revision `b968826d9c46dd6066d109eabc6255188de91218`: checked against Hugging Face `transformers`, alone and batched; the model the engine is tuned on, and the only one with speed targets.
  - [`Qwen/Qwen3-4B`](https://huggingface.co/Qwen/Qwen3-4B) at revision `1cfa9a7208912126459214e8b04321603b3df60c`: checked against `transformers`, alone and batched, under its own tolerances, looser than 8B's (each model is held to what its own two references measured).
  - `Qwen/Qwen3-0.6B`, `Qwen/Qwen3-1.7B`, `Qwen/Qwen3-4B-Instruct-2507`, `Qwen/Qwen3-14B`, `Qwen/Qwen3-32B`: run (they load, answer plain and streamed, and call tools), without a comparison against a reference.

### Added

- `torclm serve --model <folder or hub id>`: OpenAI Chat Completions on `http://127.0.0.1:8000/v1/chat/completions`, as one JSON reply or streamed as server-sent events, with `/v1/models`, `GET /v1/models/{model}` (the served model, or a 404 `model_not_found`) and `/health`.
  - Requests share every GPU step (continuous batching, up to 8 running, steps of up to 2,048 rows); a long prompt is cut into chunks of 512 rows while others run, so the others keep talking.
  - A paged KV cache (blocks of 16 tokens, a pool of 131,072 tokens by default). More work than memory means waiting, or preemption and recompute of the last admitted request, never a refusal for load and never a deadlock.
  - A client that goes away (a tab closed, `curl` killed, a timeout) stops costing anything within one step.
  - Sampling with temperature, top-k, top-p and a seed, defaulting to the checkpoint's `generation_config.json` (temperature 0.6, top-k 20, top-p 0.95); temperature 0 is greedy.
  - Stop strings (up to 4 of 256 bytes) found on the text wherever the tokens cut it and never shown, even in part; characters split over several tokens (Chinese, emoji) are held back until whole.
  - `--reproducible`: a reply that is bit-identical whatever runs beside it, at a cost of about 20 % of decode speed.
  - Refusals before anything reaches the engine: an OpenAI-shaped 400 naming the field and the numbers for every parameter it cannot honour, 401 without the key when one is set, 403 for a foreign `Host` header, 413 for a body over 2 MiB, 415 for a POST that is not JSON.
- **Reasoning and tool calls** parsed from Qwen3's reply, plain and streamed:
  - The reasoning between `<think>` and `</think>` goes to `message.reasoning_content` (`delta.reasoning_content` when streamed), never to `content`; the tags are never shown. A reply cut inside its reasoning keeps it as reasoning; with `chat_template_kwargs.enable_thinking: false` the reply is plain content.
  - When the request has `tools`, each `<tool_call>` whose body is a JSON object with a string `name` and an object `arguments` becomes an entry of `message.tool_calls` (`{"id": "call_…", "type": "function", "function": {"name", "arguments"}}`, the arguments as a JSON string), in the order written; `finish_reason` is `tool_calls` and `content` is `null` when nothing else is left. Streamed, a call is held until its closing tag and sent as one delta carrying the whole call.
  - Nothing constrains what the model writes: a call that is not valid JSON, has the wrong shape or is cut by the end of the reply stays in `content` as the model wrote it, and the reply ends `stop` or `length` as usual.
  - The request's log line gains `tool_calls=<n>`: a count, never a name, an argument or any text.
- **Tied embeddings**: checkpoints whose head is the embedding table (`tie_word_embeddings`, no `lm_head.weight`: Qwen3-0.6B, 1.7B and 4B) load and run; a GPU check with planted faults covers it.
- **Positions capped at 40,960**: a checkpoint that declares a longer context (the 2507 variants declare 262,144) loads and is served at most 40,960 positions, and says so at start-up.
- `torclm chat --model <folder or hub id>`: a conversation in the terminal, one turn a line, through the same engine.
- **A model by folder or by Hugging Face hub id** (`--model Qwen/Qwen3-8B`; `--model-dir` stays as an alias), for `serve`, `chat`, `inspect`, `load` and `tokenize`:
  - The Hugging Face cache comes first, the same folder `hf download` fills (`HF_HUB_CACHE`, `HF_HOME`, `~/.cache/huggingface/hub`), so a model downloaded once is shared with the Hugging Face tools; a complete snapshot is used with no network call at all. `--revision` picks a branch, a tag or a commit.
  - Otherwise TorcLM downloads into that cache itself: only an allow-list of files (the configuration, tokenizer and template files and the top-level `*.safetensors`; never pickles, code or subfolders), the free space checked first, each file checked against the hub's size and, for the large ones, its SHA-256, under the Hugging Face CLI's own locks; an interrupted download resumes and never looks complete.
  - `--offline` (or `HF_HUB_OFFLINE=1`): the cache only, and a clear error naming `hf download` when the model is missing.
  - A gated or private model takes a token from `HF_TOKEN` or the Hugging Face CLI's login file; it goes to the hub's own address only and is never printed or logged.
  - The served name is the hub id (`"model": "Qwen/Qwen3-8B"`; `--served-model-name` overrides it), also for a folder given by path that is a snapshot inside a Hugging Face cache (`.../models--Qwen--Qwen3-8B/snapshots/<commit>`), instead of its commit hash.
- **Logs** on standard error, one line each with a UTC timestamp: start-up progress (the model's resolution, the memory plan, the weights by tenths with their speed, `ready in`), then one line per request with its id, status, token counts, time to first token, duration, decode speed and finish reason. Never a prompt, a reply, a key or an error message. `--log-level error|warn|info|debug|trace` (default `info`); `RUST_LOG`, in the `tracing` filter syntax, wins over it.
- `torclm check`, `torclm inspect`, `torclm load`, `torclm tokenize`: is this machine supported and how fast does it stream memory; what a checkpoint holds and whether it fits; load it and check it against its files; how a conversation is tokenized.
- `torclm --version` prints the release and the commit it was built from.
- Kernels, all in Rust (cuda-oxide): a tensor-core BF16 GEMM for prompts, a GEMV for decode, paged attention for prefill and for decode (split at fixed 512-position boundaries), RMSNorm, RoPE, SwiGLU, embedding, residual add. Each is checked against a float64 CPU reference with planted faults, and the ones with shared memory or `cp.async` pass compute-sanitizer.

### Checked

Measured on a DGX Spark with Qwen3-8B and `torclm serve`'s defaults, median of 5 runs, on the release's code (commit 781c11b; the one later commit of the release changes only these figures in this changelog, the README, the roadmap and the Qwen3 note); receipts in the release pull request:

| What | Measured (two passes) | Target |
| --- | --- | --- |
| First token of a 4,000-token prompt, in the engine / over HTTP | 1.55 / 1.55 s, 1.54 / 1.54 s | ≤ 3 s |
| Decode, one request, short prompt | 14.21, 14.21 tokens/s | ≥ 14 |
| Decode, one request, at 4K context | 13.88, 13.90 tokens/s | ≥ 12 |
| Decode, 4 requests at 1K context, in total | 54.76, 54.87 tokens/s | ≥ 45 |
| Decode, 8 requests at 1K context, in total (information) | 102.7, 102.6 tokens/s | |

Decode is measured on the engine core, an upper bound for `torclm serve`; the first token also over HTTP. `--reproducible` costs 20 to 21 % of decode speed.

- Qwen3-8B, the comparison with Hugging Face `transformers` that M2 committed before TorcLM's first forward pass, unchanged and never loosened: all 8 prompts pass, alone; corpus NLL difference 0.000910 against a tolerance of 0.004385.
- The eight engine equality tests pass (batched against solo, companions, preemption and resume, cancellation, pressure, determinism; E1 in both modes, E4 in the reproducible mode, the others in the default mode).
- Qwen3-4B, under its own references and tolerances, committed before TorcLM ran it: the comparison passes (corpus NLL difference 0.003521 against 0.0066792) and so do the eight engine equality tests, at commit `b240176`.

### Limits

Honest limits of 0.1.0:

- **Tool calls are parsed, not guaranteed valid**: nothing constrains what the model writes, so a malformed call stays text. `tool_choice: "required"`, a named function and calls valid by construction (grammars) come in M6; until then they are a 400.
- **No prefix cache**: every request prefills its whole conversation (M4).
- **One model family**, Qwen3: 8B and 4B checked against `transformers`, the 0.6B, 1.7B, 4B-Instruct-2507, 14B and 32B checkpoints run without a comparison against a reference (a subtle error in their numbers could still pass); only 8B is tuned and has speed targets. Qwen3-4B-Thinking-2507 has not been run.
- **Sampling on the CPU**: no logprobs, no penalties, no structured output. With top-k off and top-p below 1 a row sorts every id, about 9 ms that every request's step waits for (the GPU sampler comes in M4).
- **Memory**: for Qwen3-8B the defaults (context 32,768 tokens per request, up to 40,960 by flag; pool 131,072 tokens; 8 running) need about 36 GB; `--kv-tokens 32768` needs about 22 GB. Qwen3-32B needs about 100 GB with the defaults, 74.7 GB with `--kv-tokens 32768`.
- **Exposure**: it listens on `127.0.0.1` unless `--host` says otherwise; an optional bearer key (`TORCLM_API_KEY`); no CORS; prompts and completions are never logged.
- **Server limits**: bodies of at most 2 MiB; at most 128 connections open at once, `/health` included (more wait to be accepted); parsing, rendering and tokenizing for at most one request per CPU thread at once (more wait for a turn); a waiting stream gets an SSE comment every 15 seconds.
- **No per-connection timeouts**: beyond a trusted network, put it behind a reverse proxy with timeouts and TLS.
- **No proxy support for hub downloads**: `HTTPS_PROXY` and the like are ignored; behind a proxy, download with `hf download` and run TorcLM on the cache (`--offline`).
- **No packages**: one archive for aarch64 Linux, `sm_121a`; other machines build from source.

[Unreleased]: https://github.com/torclm/torclm/compare/v0.1.0...HEAD
[0.1.0]: https://github.com/torclm/torclm/releases/tag/v0.1.0
