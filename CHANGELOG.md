# Changelog

Every release of TorcLM, newest first. The format follows [Keep a Changelog](https://keepachangelog.com/en/1.1.0/), and versions follow [Semantic Versioning](https://semver.org/spec/v2.0.0.html): before 1.0, a minor version may change the command line and the API.

## [Unreleased]

### Added

- FP8 checkpoints are read and checked (M4b, the first step of release 0.3.0; they are not served yet: the forward pass refuses them until the FP8 kernels land). `config.json`'s `quantization_config` is read: `quant_method: fp8` with `fmt` e4m3 and `weight_block_size` `[128, 128]` (one BF16 scale per 128 × 128 block, as `Qwen/Qwen3-8B-FP8` ships), and ModelOpt's `quant_method: modelopt` with `quant_algo: FP8`, static scales and only `lm_head` left out (one FP32 scale per matrix, as `nvidia/Qwen3-8B-FP8` ships); any other layout is refused at start-up naming its field. The weight check expects e4m3 projections, each with its scale, and BF16 embedding, norms and `lm_head`, and refuses anything else naming the tensor. The scales are read on the host, never loaded with the weights; a checkpoint's KV cache scales are checked and not used (one start-up line says so). Start-up, `torclm inspect` and the `torclm bench` header print the weight format (`weights bf16`, `weights fp8 e4m3, 128x128 block scales`, `weights fp8 e4m3, per-tensor scales`); `torclm bench` counts the weights' bytes as stored and gains a last CSV column, `weights` ([measuring speed](docs/bench.md)).
- A third reference for the `--exact` sets of Qwen3-4B and Qwen3-8B (the owner's decision of 8 December 2026): `oracle/generate.py --attention torclm_gemm` computes every projection as the engine's tensor-core GEMM does (`oracle/gemm_route.py`, bit for bit with `gemm_mma` on real rows of both models) and attention as `--exact` does. `cargo xtask oracle-tolerances --third <folder>` takes ε_nll_corpus from the widest of the three pairwise standard errors ([checks](docs/checks.md#the-oracle-comparison-rule-cratestorclm-oracle)).

### Changed

- The references accumulate in FP32 to the end (the owner's decision of 9 December 2026): `oracle/generate.py` disallows PyTorch's BF16 and FP16 reduced-precision reductions and TF32 for every run and records it in the manifest. PyTorch's default had moved 27 to 50 % of the outputs of some projections by a BF16 step. The `--exact` standard references of Qwen3-4B and Qwen3-8B were regenerated this way (`<revision>-fp32r`) with their third references, and the `-v4` tolerances derived from them: ε_nll_corpus 0.0026507 for Qwen3-4B (was 0.0038004) and 0.0027011 for Qwen3-8B (was 0.0025825), δ 1.5 for both. Derived after the engine had been compared with the earlier references, from the references only, by the same method, and committed before any engine run against them. Tighter on the corpus for Qwen3-4B (−30 %), looser per prompt for both: δ 1.5 (was 1.25 and 1.0), ε +17 % for Qwen3-4B and ×2.3 for Qwen3-8B, Qwen3-4B's per-prompt NLL limit +46 %. Qwen3-4B's batching check (E1) under `--exact`, over its limit before, now passes (corpus 0.001780 and 0.002329 against 0.0026507) ([checks](docs/checks.md#the-oracle-comparison-rule-cratestorclm-oracle), [oracle](oracle/README.md)).
- A reference set without a folder or a tolerances file of its own for the standard set's newer references (`-fp32r`, `-v4`) keeps its latest ones, and each set's run prints the folder and the file it took.

## [0.2.0] - 2026-12-08

Qwen3-8B in BF16, faster (M4a): tensor-core attention for prompts, fused projections and row kernels, a faster decode attention at short contexts, and `torclm bench` to measure them. Measured with `torclm bench` at `2b7bd42` (where Qwen3-8B runs the same kernels as in this release) against the build before this work, on a DGX Spark on 8 December 2026: the first token of a 4,000-token prompt comes in 0.96 s instead of 1.49, of a 32,000-token prompt in 13.3 s instead of 44.3, of a 120,000-token prompt (YaRN) in 1.9 min instead of 9.1; one request decodes at 14.4 tokens/s instead of 14.0, eight at 1K at 103 instead of 101. The prompt targets for time to first token were met; the decode targets and the prompt projections' share of the peak were not ([README](README.md#status)). No CUDA graphs yet (planned for 0.5.0). The default now rounds the prompt attention's weights to BF16 and is held to references made with the same rounding; `--exact` keeps 0.1.0's FP32 attention and its figures (corpus NLL difference 0.000910, YaRN 0.000648) ([precision](docs/serving.md#precision)).

### Added

- `torclm bench`: the engine's speed on fixed workloads (decode at batch 1, 4 and 8 after prompts of a line, 1K and 4K tokens; time to first token at 4K and 32K, cold and warm, and at 120K with YaRN), each line with its median, its range and its share of the day's memory ceiling (decode) or tensor-core peak (prompts), a receipt header and `--csv` ([measuring speed](docs/bench.md)).
- The precision configuration (design §5.8): the lossy choices a model is served with, printed at start-up (`precision attention_p=bf16`), on every `torclm bench` line and in its CSV (a column, `precision`), and named in the prefix cache's root. `--exact` on `serve`, `chat` and `bench` turns them all off ([precision](docs/serving.md#precision)).
- Tensor-core attention for prompt rows (`attention_prefill_mma_flash`): FlashAttention-2's structure on the tensor cores, the four query heads of a key/value head in one block, the softmax weights rounded to BF16 (`attention_p=bf16`, the default). The FP32 kernel stays, under `--exact` ([kernels](docs/kernels.md#tensor-core-prompt-attention-attention_prefill_mma_flash)).
- Fused row kernels (`add_rmsnorm_rows`: the residual add and the RMSNorm after it; `qk_norm_rope_store`: the per-head norms of the queries and keys, RoPE and the KV-cache write, one warp a head), each with the bits of the kernels it replaces, checked bit for bit against them: a decode step of Qwen3-8B makes 10 launches a layer instead of 14 ([kernels](docs/kernels.md#fused-row-kernels-add_rmsnorm_rows-and-qk_norm_rope_store)).
- `torclm bench` prints the kernel launches a decode step, on each decode line and in a CSV column, `launches_per_step`, and the GPU's temperature and SM clock at each workload's start (`nvidia-smi`), on each line and in the last two CSV columns, `gpu_temperature_c` and `sm_clock_mhz` ([measuring speed](docs/bench.md)).
- The default mode's own references: `oracle/generate.py --attention torclm_bf16p` (`oracle/bf16p_attention.py`, the kernel's rounding points) and the `-bf16p` reference sets and tolerances of Qwen3-8B, derived by the usual method before the engine was compared with them; `--exact` keeps the references it had ([checks](docs/checks.md)).

### Changed

- **Replies in the default mode can differ from 0.1.0's.** The prompt rows' attention weights are rounded to BF16 before they multiply the values, so the numbers of a prompt's forward pass, and through them a reply, can change in their last bits; `--exact` computes them in FP32, as 0.1.0 did. Decode rows' attention is unchanged (FP32), and `--reproducible` still makes a reply bit-identical whatever runs beside it, in either mode.
- The q, k and v projections of a layer run as one product, over their weights laid side by side at load (`[6144][4096]` for Qwen3-8B), and gate and up as one (`[24576][4096]`); each output keeps the bits of the separate product. The prompt GEMM's ring is in dynamic shared memory, and a third configuration, `gemm_mma_deep` (256 x 128 tiles, 4 stages, 96 KiB), serves products whose `k` is more than twice their `n` (the down projection) from 1,024 rows; a row gets the same bits from all three configurations ([kernels](docs/kernels.md)).
- The activation workspace holds 6 KiB more a row for Qwen3-8B than in 0.1.0 (about 12 MiB at steps of 2,048 rows; other sizes in proportion to their width and heads): a projection's output before its residual add has its own buffer, so the fused add can write the next norm; the normalized queries and keys are no longer kept (the fused kernel writes the rotated queries and the cache directly).
- Decode attention at short contexts: the split kernel keeps its table entries in shared memory, spreads a short split's scores over its warps, loads eight values at a time, and gives each query head a block of its own when a launch has little work. The outputs are bit-identical; a batch-1 decode step of Qwen3-8B after a short prompt takes 69.4 ms instead of 70.7 ([kernels](docs/kernels.md#fast-attention-attention_prefill_tiled-and-attention_decode_split--attention_decode_merge)). `attention_decode_grid` (GPU checks) times the decode attention with the L2 cache cleared.
- The GPU checks' per-kernel `INFO bench` lines time the device with CUDA events instead of the host's wall time around a launch and a synchronization; short kernels read faster than before.
- The prefix cache's root names the precision configuration (encoding `v2`): blocks computed under `--exact` are never served to the default configuration, nor the other way round.
- The archive's binary needs glibc 2.39 or newer (0.1.0's needed 2.34): it now refers to `pidfd_spawnp` and `pidfd_getpid`, versioned 2.39, through the Rust standard library's process spawning. DGX OS, on Ubuntu 24.04, ships 2.39.
- `torclm bench` runs the prompt workloads before the decode ones, so a long decode does not heat the GPU before a prompt is timed.
- `attention_decode_split`'s pinned shared memory is 16,560 bytes (was 16,420): the kernel keeps its split's 32 table entries in shared memory, and the kernel module now declares dynamic shared memory, so `ptxas` rounds each kernel's static arrays up to its 16-byte alignment.

### Security

- `serde_json` 1.0.157 (was 1.0.154), which fixes RUSTSEC-2026-0649 and RUSTSEC-2026-0650. Release 0.1.0 carries the older version; no 0.1.1 is planned, so upgrading to 0.2.0 is the fix.

### Checked

Measured on a DGX Spark with Qwen3-8B on the release's code (commit `e0a714a` of the release pull request; its later commits change only documentation), no CI job running; receipts in the release pull request:

- `torclm bench`, two more runs of each workload, each in a fresh process: every figure within 1.1 % of the ones above (first token at 4,000 tokens 0.96 s, at 32,000 13.2 s, at 120,000 with YaRN 1.9 min; one request after a short prompt 14.40 tokens/s, four at 1K 55.0, eight at 1K 103.2).
- The GPU checks: 119 pass, none fail, with and without the driver's PTX JIT. In the default mode, against the `-bf16p` references: corpus NLL difference 0.000635 against 0.0014274, YaRN 0.000481 against 0.0029665, the 29,888-token prompt 0.003507 against 0.0062402. The long YaRN set, informative in this mode, is over its limit on its 40,000-token prompt as it was on `main` (NLL difference 0.00399 against 0.00333; set corpus 0.00218 against 0.00183) and passes with the engine's own RoPE table. Under `--exact`, against the original references: 0.000910 against 0.0025825 and YaRN 0.000648 against 0.0024952, as in 0.1.0, and E1 passes. The eleven engine equality tests pass.
- compute-sanitizer (memcheck, racecheck, synccheck) finds no error on the reduced cases of every kernel changed since 0.1.0.
- Qwen3-4B, under `--exact`, against its own references: the oracle comparison passes (corpus NLL difference 0.003521 against the current limit, 0.003800). Its batching check, E1, is above that limit in the default schedules (0.004270 and 0.004891), as on 0.1.0's code (0.004270), and passes in the reproducible ones (0.003711). A diagnosis is open.

### Limits

The limits of 0.1.0 hold, with these changes:

- **Long prompts start faster**: a cold 32,000-token prompt takes about 13 s and a 120,000-token one (YaRN) about 2 minutes, against 45 s and 9 minutes in 0.1.0; the prefix cache still answers a conversation's next turn from the blocks it holds.
- **Decode speed has barely moved**: one request decodes at about 14.4 tokens/s (0.1.0: 14.0), the decode targets of M4a were missed, and the GPU still idles between kernel launches until CUDA graphs (0.5.0).
- **Qwen3-4B**: its batching check (E1) is above the current corpus limit in the default schedules, as on 0.1.0's code; a diagnosis is open. The default mode's BF16 attention weights have references for Qwen3-8B only.

## [0.1.0] - 2026-12-06

The first release (the earlier tags `v0.0.1` and `v0.0.2` are reference points for the book, not releases): `torclm serve` answers OpenAI's Chat Completions with Qwen3-8B, and other Qwen3 sizes, on a DGX Spark, for one person and a few agents at once, with every kernel written in Rust: a prefix cache answers a coding agent's next turn in seconds, and YaRN takes Qwen3-8B to 131,072 positions. Pre-alpha: it works, it is checked, and it is young.

### Runs on

- One NVIDIA GPU of compute capability 12.1 (the DGX Spark's GB10), aarch64 Linux, a driver for CUDA 13.0 or newer (R580). The archive's `torclm` binary carries its kernels, compiled ahead of time for `sm_121a`: nothing is compiled at run time.
- One model family, Qwen3, in BF16: the dense checkpoints with heads of 128, each at the level of checking it has reached ([Qwen3](docs/qwen3.md#the-checkpoints-it-runs) has the revisions and the memory each needs):
  - [`Qwen/Qwen3-8B`](https://huggingface.co/Qwen/Qwen3-8B) at revision `b968826d9c46dd6066d109eabc6255188de91218`: checked against Hugging Face `transformers`, alone and batched; the model the engine is tuned on, and the only one with speed targets.
  - [`Qwen/Qwen3-4B`](https://huggingface.co/Qwen/Qwen3-4B) at revision `1cfa9a7208912126459214e8b04321603b3df60c`: checked against `transformers`, alone and batched, under its own tolerances, looser than 8B's (each model is held to what its own two references measured).
  - `Qwen/Qwen3-0.6B`, `Qwen/Qwen3-1.7B`, `Qwen/Qwen3-4B-Instruct-2507`, `Qwen/Qwen3-14B`, `Qwen/Qwen3-32B`: run (they load, answer plain and streamed, and call tools), without a comparison against a reference.

### Added

- `torclm serve <folder or hub id>` (or `--model`): OpenAI Chat Completions on `http://127.0.0.1:8000/v1/chat/completions`, as one JSON reply or streamed as server-sent events, with `/v1/models`, `GET /v1/models/{model}` (the served model, or a 404 `model_not_found`) and `/health`.
  - Requests share every GPU step (continuous batching, up to 8 running, steps of up to 2,048 rows); a long prompt is cut into chunks of 512 rows while others run, so the others keep talking.
  - A paged KV cache (blocks of 16 tokens, a pool of 18 GiB by default: 131,072 tokens for Qwen3-8B). More work than memory means waiting, or preemption and recompute of the last admitted request, never a refusal for load and never a deadlock.
  - A client that goes away (a tab closed, `curl` killed, a timeout) stops costing anything within one step.
  - Sampling with temperature, top-k, top-p, `presence_penalty`, `frequency_penalty` and a seed, defaulting to the checkpoint's `generation_config.json` (temperature 0.6, top-k 20, top-p 0.95); temperature 0 is greedy. The penalties follow OpenAI's definition as vLLM reads it (subtracted from the logits of the ids already generated in this reply, the prompt not counted), in [−2, 2], 0 by default and then bit for bit without effect; never read from `generation_config.json`.
  - Stop strings (up to 4 of 256 bytes) found on the text wherever the tokens cut it and never shown, even in part; characters split over several tokens (Chinese, emoji) are held back until whole.
  - `--reproducible`: a reply that is bit-identical whatever runs beside it, at a cost of 18 to 21 % of decode speed.
  - **Output cap**: `--override-generation-config '{"max_new_tokens": N}'`, vLLM's option, is the limit of a request that sets none and the most any request gets; a request's limit is the smallest of its `max_completion_tokens` (else `max_tokens`), the cap and the context left, clamped silently, and a reply that reaches it ends `length`. The same option replaces the sampling defaults (`temperature`, `top_p`, `top_k`, `presence_penalty`, `frequency_penalty`); any other key is refused, naming it.
  - A prompt that leaves no position for a reply is refused in OpenAI's form, HTTP 400 with `code: "context_length_exceeded"`, plain or streamed, so clients that compact a conversation and retry on that error (OpenCode, for one) can.
  - Refusals before anything reaches the engine: an OpenAI-shaped 400 naming the field and the numbers for every parameter it cannot honour, 401 without the key when one is set, 403 for a foreign `Host` header, 413 for a body over 2 MiB, 415 for a POST that is not JSON.
- **A prefix cache**, on by default (vLLM's design and flags: `--no-enable-prefix-caching` turns it off): the K and V of a prompt's full blocks of 16 tokens stay in the pool after a request ends, named by a SHA-256 chain over every token before them (its root names the checkpoint, the RoPE settings and the mode), and the next request with the same start takes them instead of computing them again; least recently used blocks are evicted, no extra memory. `usage.prompt_tokens_details.cached_tokens` in every reply, `cached=<tokens>` in the request log line, `prefix cache: on, blocks of 16` at start-up; `torclm chat` uses it too. vLLM's per-request `cache_salt` (a string of at most 128 characters, never logged or echoed) keeps clients' blocks apart. It assumes one tenant: a client can tell from timing or `cached_tokens` whether someone recently sent a prefix.
- **Long contexts with YaRN**: `--hf-overrides` with vLLM's Qwen3 recipe (`rope_parameters` of type `yarn`, a factor in (1, 4], `original_max_position_embeddings` 32768) serves up to 131,072 positions with `--max-model-len 131072`. Off unless asked for, and without it nothing changes, bit for bit; only the RoPE table changes, no kernel. Any other key, a `config.json` that turns YaRN on itself, and checkpoints outside what the checks cover (one that declares more than 40,960 positions natively, a factor of 1.25 or less, another `rope_theta`) are refused with the reason. A `--max-model-len` past 40,960 without it is refused, and the message prints the override to add.
- **vLLM's option names** for `serve`, `chat` and `inspect`, so a command written for `vllm serve` reads the same way: the model as a positional argument or `--model`, `--max-model-len` (`128k` is 128,000, `128K` 131,072; `auto` and `-1` the default), `--kv-cache-memory-bytes` (`18Gi` by default), `--gpu-memory-utilization`, `--max-num-seqs`, `--max-num-batched-tokens`, `--long-prefill-token-threshold`, `--api-key` (beside `TORCLM_API_KEY`), `--hf-overrides`, `--override-generation-config`, the prefix cache's flags. Options that change nothing here (`--enable-auto-tool-choice`, `--tool-call-parser hermes`, `--reasoning-parser qwen3`, `--trust-remote-code`, and `--dtype`, `--tensor-parallel-size`, `--kv-cache-dtype`, `--block-size`, `--enable-chunked-prefill`, `--enforce-eager` at the values TorcLM uses) are accepted with one start-up line saying so, so a pasted command starts; any other value is refused. The default context is the model's served positions (40,960 for Qwen3). The earlier names (`--context`, `--kv-tokens`, `--max-running`, `--step-rows`, `--prefill-cap`, `--model-dir`) are refused.
- **Reasoning and tool calls** parsed from Qwen3's reply, plain and streamed:
  - The reasoning between `<think>` and `</think>` goes to `message.reasoning_content` (`delta.reasoning_content` when streamed), never to `content`; the tags are never shown. A reply cut inside its reasoning keeps it as reasoning; with `chat_template_kwargs.enable_thinking: false` the reply is plain content.
  - When the request has `tools`, each `<tool_call>` whose body is a JSON object with a string `name` and an object `arguments` becomes an entry of `message.tool_calls` (`{"id": "call_…", "type": "function", "function": {"name", "arguments"}}`, the arguments as a JSON string), in the order written; `finish_reason` is `tool_calls` and `content` is `null` when nothing else is left. Streamed, a call is held until its closing tag and sent as one delta carrying the whole call.
  - Nothing constrains what the model writes: a call that is not valid JSON, has the wrong shape or is cut by the end of the reply stays in `content` as the model wrote it, and the reply ends `stop` or `length` as usual.
  - The request's log line gains `tool_calls=<n>`: a count, never a name, an argument or any text.
- **Tied embeddings**: checkpoints whose head is the embedding table (`tie_word_embeddings`, no `lm_head.weight`: Qwen3-0.6B, 1.7B and 4B) load and run; a GPU check with planted faults covers it.
- **Positions capped at 40,960** without YaRN: a checkpoint that declares a longer context (the 2507 variants declare 262,144) loads and is served at most 40,960 positions, and says so at start-up.
- `torclm chat --model <folder or hub id>`: a conversation in the terminal, one turn a line, through the same engine.
- **A model by folder or by Hugging Face hub id** (`torclm serve Qwen/Qwen3-8B`), for `serve`, `chat`, `inspect`, `load` and `tokenize`:
  - The Hugging Face cache comes first, the same folder `hf download` fills (`HF_HUB_CACHE`, `HF_HOME`, `~/.cache/huggingface/hub`), so a model downloaded once is shared with the Hugging Face tools; a complete snapshot is used with no network call at all. `--revision` picks a branch, a tag or a commit.
  - Otherwise TorcLM downloads into that cache itself: only an allow-list of files (the configuration, tokenizer and template files and the top-level `*.safetensors`; never pickles, code or subfolders), the free space checked first, each file checked against the hub's size and, for the large ones, its SHA-256, under the Hugging Face CLI's own locks; an interrupted download resumes and never looks complete.
  - `--offline` (or `HF_HUB_OFFLINE=1`): the cache only, and a clear error naming `hf download` when the model is missing.
  - A gated or private model takes a token from `HF_TOKEN` or the Hugging Face CLI's login file; it goes to the hub's own address only and is never printed or logged.
  - The served name is the hub id (`"model": "Qwen/Qwen3-8B"`; `--served-model-name` overrides it), also for a folder given by path that is a snapshot inside a Hugging Face cache (`.../models--Qwen--Qwen3-8B/snapshots/<commit>`), instead of its commit hash.
- **Logs** on standard error, one line each with a UTC timestamp: start-up progress (the model's resolution, the memory plan, the weights by tenths with their speed, `ready in`), then one line per request with its id, status, token counts (with the prompt tokens taken from the prefix cache), time to first token, duration, decode speed and finish reason. Never a prompt, a reply, a key or an error message. `--log-level error|warn|info|debug|trace` (default `info`); `RUST_LOG`, in the `tracing` filter syntax, wins over it.
- `torclm check`, `torclm inspect`, `torclm load`, `torclm tokenize`: is this machine supported and how fast does it stream memory; what a checkpoint holds and whether it fits; load it and check it against its files; how a conversation is tokenized.
- `torclm --version` prints the release and the commit it was built from.
- Kernels, all in Rust (cuda-oxide): a tensor-core BF16 GEMM for prompts, a GEMV for decode, paged attention for prefill and for decode (split at fixed 512-position boundaries), RMSNorm, RoPE, SwiGLU, embedding, residual add. Each is checked against a float64 CPU reference with planted faults, and the ones with shared memory or `cp.async` pass compute-sanitizer.

### Checked

Measured on a DGX Spark with Qwen3-8B and `torclm serve`'s defaults, median of 5 runs, on the release's code (commit 43bcf35 of the release pull request; since then the release was rebased on #56, which changes only docs, a help text and a unit test, and its last two commits change only figures from these checks and this memory line, in this changelog, the README, the roadmap, the Qwen3 note and the serving note); receipts in the release pull request:

| What | Measured (two passes) | Target |
| --- | --- | --- |
| First token of a 4,000-token prompt, in the engine / over HTTP | 1.55 / 1.55 s, 1.56 / 1.56 s | ≤ 3 s |
| Decode, one request, short prompt | 14.16, 14.14 tokens/s | ≥ 14 |
| Decode, one request, at 4K context | 13.82, 13.82 tokens/s | ≥ 12 |
| Decode, 4 requests at 1K context, in total | 54.43, 54.36 tokens/s | ≥ 45 |
| Decode, 8 requests at 1K context, in total (information) | 102.0, 102.1 tokens/s | |

Decode is measured on the engine core, an upper bound for `torclm serve`; the first token also over HTTP. `--reproducible` costs 18 % of decode speed in this run (18 to 21 % over the release's checks).

Measured over HTTP on `torclm serve`'s request line, on conversations built from public text with 23 tool definitions, thinking off, no CI job running ([serving](docs/serving.md#the-prefix-cache) has the method and the receipts):

| What | Measured |
| --- | --- |
| Prefix cache: first token of a 27,538-token prompt, cold / the next turn with 495 and 998 tokens added (27,520 found in the cache; target ≤ 3 s) | 34.1 s / 1.30 and 2.35 s (median of 5, commit `64fc820`) |
| YaRN, factor 4: first token of a 32,166 / 63,252 / 119,880-token prompt, cold | 45.4 s / 159 s / 545 s (median of 5, of 3, one run; commit `bb61de8`) |
| YaRN: the next turn, about 1,000 tokens added, at those depths | 2.45 / 4.57 / 8.44 s (median of 5) |
| YaRN: decode at a 127,000-token context | 6.3 tokens/s |
| YaRN on short prompts: first token of a 3,982-token prompt, on / off; decode, one request | 1.525 / 1.538 s; 14.2 tokens/s either way |

- Qwen3-8B, the comparison with Hugging Face `transformers` that M2 committed before TorcLM's first forward pass: all 8 prompts pass, alone; corpus NLL difference 0.000910 against a tolerance of 0.0025825. The corpus tolerance is now twice the **standard error** of the difference between the two references, not twice the difference itself (the owner's decision of 6 December 2026: per-prompt differences of opposite signs cancelled in the corpus figure and made one set's limit eight times tighter than its per-prompt spreads). The `-v2` tolerance files apply it to every reference set, each naming the file it supersedes, kept unchanged; for this set the limit got tighter (0.0043854 before); for the YaRN standard set, whose references' per-prompt differences cancelled that way, it got looser (0.00055134 before, a limit the engine had failed); the other four tolerances of every set are unchanged. [Checks](docs/checks.md#the-oracle-comparison-rule-cratestorclm-oracle) has every set's old and new limits.
- The eleven engine equality tests pass (batched against solo, companions, preemption and resume, cancellation, pressure, determinism, and for the prefix cache: a warm request bit for bit its cold run in the reproducible mode, within the rule by default, the pool's accounting after pressure; E1 in both modes, E4 and E9 in the reproducible mode, the others in the default mode). Every run starts from an empty cache.
- With YaRN (factor 4), against references made with the same override and committed before TorcLM ran YaRN: the RoPE table against transformers' value by value (a frequency one FP32 step from the reference's and last-bit `cos`/`sin` differences within CUDA's documented 2-ulp bound are accepted and listed, on the owner's decision; none further), the eight standard prompts (corpus NLL difference 0.000648 against 0.0024952), three prompts of 39,614 to 118,473 tokens (largest top-1 difference 0.0205 against 0.041757; judged on the reference's own RoPE frequencies, the engine's correctly rounded table reported beside it), and the attention kernels at 65,536 and 131,072 keys. Without YaRN, one 29,888-token prompt passes too (corpus 0.000692 against 0.0034708).
- Qwen3-4B, under its own references and tolerances, committed before TorcLM ran it: the comparison passes (corpus NLL difference 0.003521 against 0.0066792) and so do the eight engine equality tests, at commit `b240176`.

### Limits

Honest limits of 0.1.0:

- **Tool calls are parsed, not guaranteed valid**: nothing constrains what the model writes, so a malformed call stays text. `tool_choice: "required"`, a named function and calls valid by construction (grammars) come in M6; until then they are a 400.
- **The prefix cache assumes one tenant**: `cache_salt` keeps clients' blocks apart, nothing more; the latest reply is computed again with the next turn.
- **Long prompts are slow to start until M4**: prefill attention is still a CUDA-core kernel, quadratic in the context, so a cold prompt takes about 45 s at 32,000 tokens and 9 minutes at 120,000; the prefix cache makes the next turns fast (8.4 s for about 1,000 tokens added at 120,000). Decode at 127,000 tokens of context runs at 6.3 tokens/s.
- **One model family**, Qwen3: 8B and 4B checked against `transformers`, the 0.6B, 1.7B, 4B-Instruct-2507, 14B and 32B checkpoints run without a comparison against a reference (a subtle error in their numbers could still pass); only 8B is tuned and has speed targets. Qwen3-4B-Thinking-2507 has not been run.
- **Sampling on the CPU**: no logprobs, no structured output. With top-k off and top-p below 1 a row sorts every id, about 9 ms that every request's step waits for (the GPU sampler comes in M4).
- **Memory**: for Qwen3-8B the defaults (context 40,960 tokens per request; pool 18 GiB, 131,072 tokens; 8 running) need about 36 GB, and so does one request of 131,072 tokens with YaRN (it fills the default pool; a second one waits); `--kv-cache-memory-bytes 6Gi` (43,680 tokens, the pool must hold one request of `--max-model-len`) needs about 23 GB. Qwen3-32B needs about 85 GB with the defaults, about 77 GB with `--kv-cache-memory-bytes 10Gi` (40,960 tokens), about 70 GB with `--max-model-len 16384 --kv-cache-memory-bytes 4Gi`.
- **Exposure**: it listens on `127.0.0.1` unless `--host` says otherwise; an optional bearer key (`TORCLM_API_KEY`); no CORS; prompts and completions are never logged.
- **Server limits**: bodies of at most 2 MiB; at most 128 connections open at once, `/health` included (more wait to be accepted); parsing, rendering and tokenizing for at most one request per CPU thread at once (more wait for a turn); a waiting stream gets an SSE comment every 15 seconds.
- **No per-connection timeouts**: beyond a trusted network, put it behind a reverse proxy with timeouts and TLS.
- **No proxy support for hub downloads**: `HTTPS_PROXY` and the like are ignored; behind a proxy, download with `hf download` and run TorcLM on the cache (`--offline`).
- **No packages**: one archive for aarch64 Linux, `sm_121a`; other machines build from source.

[Unreleased]: https://github.com/torclm/torclm/compare/v0.2.0...HEAD
[0.2.0]: https://github.com/torclm/torclm/compare/v0.1.0...v0.2.0
[0.1.0]: https://github.com/torclm/torclm/releases/tag/v0.1.0
