# Serving

How `torclm serve` turns an HTTP request into tokens: who owns what, how a request lives and ends, how the steps are shared, where the keys and values live, how the next id is chosen, what the API accepts, and who may call it. One section each. The kernels behind a step are in [kernels](kernels.md), the checks that hold all of this to the oracle in [checks](checks.md).

The code, crate by crate: `torclm-server` (HTTP), `torclm-api` (request types, validation, chat template, streaming text, stop strings), `torclm-engine` (engine thread, scheduler, sampler, the loaded model), `torclm-cache` (the block pool and the prefix cache), `torclm-model` (the step batch, the paged KV pool, the shared blocks of a forward pass), `torclm-cli` (`serve.rs`, the command).

## Threads and channels

One process, two worlds.

- **The engine thread** is an ordinary OS thread and the GPU's only owner. `torclm_engine::spawn` starts it, and the device, the weights, the KV pool and the workspace are all opened on it, so nothing CUDA ever crosses a thread. It runs a plain loop: take the messages that arrived, run one step, publish the counters, again. When no request waits or runs it blocks on its channel instead of spinning.
- **The async side** is tokio and axum. It parses and checks requests, renders the chat template and tokenizes (on a blocking task, off the async threads), streams text back, and notices clients that leave. It never touches the GPU.

They talk through channels only (`crates/torclm-engine/src/thread.rs`):

- **The control channel**, bounded (64 messages by default): submissions, cancels, shutdown. A sender that finds it full waits; a burst of requests waits, it is never refused.
- **A fallback channel**, unbounded, for the two messages that must not wait behind a full queue: a cancel and a shutdown. The thread reads it at every turn of its loop and once more before it blocks, and a shutdown also sets a flag first, so a shutdown is never lost whichever channel carried it.
- **One events channel per request**, unbounded, from the engine to that request's reply: `Token` events, then exactly one `Finished` or `Error`, then the channel closes. Sending never blocks a step. A stream that closes without a last event means the engine thread is gone, and the reply treats it as an error.

`EngineHandle` is what the async side holds: `submit` (async) and `blocking_submit` (for `torclm chat`), `cancel`, `shutdown`, `health`, `limits`, `stats`, `join`. A submission is checked twice: by the handle, against the engine's limits, before it is queued, and again by the engine.

The idea of one engine thread fed by a bounded channel from the HTTP runtime is mistral.rs's ([credits](../CREDITS.md)).

## The output cap

A reply's token limit is computed in one place from four numbers: the request's `max_completion_tokens` (else its `max_tokens`), the cap, the served `--max-model-len` and the prompt's length.

> limit = min(the request's value, else the cap; the cap; the context left)

The cap is `--override-generation-config '{"max_new_tokens": N}'`, as in vLLM: the limit of a request that sets none, and the most any request gets. Clamping is silent (a request asking for more than the cap, or than the context leaves, is not refused: harnesses send a fixed `max_tokens` whatever the prompt length), and a reply that reaches the limit ends with `finish_reason: "length"`. There is no cap unless one is set; when there is, start-up prints one line on standard error (`output cap: N tokens per reply`). `torclm chat` keeps its own `--max-tokens`.

A prompt that leaves no position for a reply is refused (a prompt must be shorter than the context) before anything runs, streamed or not, in OpenAI's form, so that clients that compact their conversation and retry on this error (OpenCode, for one) can: HTTP 400 with

```json
{"error": {"message": "This model's maximum context length is 40960 tokens. However, your messages resulted in 41500 tokens. Please reduce the length of the messages.", "type": "invalid_request_error", "param": "messages", "code": "context_length_exceeded"}}
```

## The life of a request

From `curl` to the last token (`crates/torclm-server/src/routes.rs`, `crates/torclm-engine/src/core.rs`):

1. **Checked.** The body (at most 2 MiB) is parsed and validated: every field this engine cannot honour is a 400 naming it, before anything reaches the engine (see [the API](#the-api-and-its-limits)).
2. **Rendered and tokenized**, with the model's own chat template. Parsing, rendering and tokenizing run on blocking threads, at most one request per CPU thread at once; the others wait for a turn, holding only their body, so a burst of large requests cannot make the server hold many expanded copies at once (on the DGX Spark, host memory is also the GPU's).
3. **Submitted.** The handle refuses an empty prompt, or one that leaves no room for a generated token in the context cap (`--max-model-len`, the model's served positions by default: 40,960 for Qwen3) or in the KV pool: a 400 in OpenAI's form, with the numbers ([below](#the-output-cap)). The engine checks again, with the sampling values and the token ids. Otherwise the request joins the back of the waiting queue.
4. **Waiting, then running.** Each step the scheduler decides whether it is admitted and how many of its rows run (next section). Its prompt is prefilled in one step if it is alone and fits the step, otherwise in chunks.
5. **Decoding.** Once its last prompt token has run, every step it is in gives it one row and returns that row's logits; the sampler picks the next id, which goes out at once as a `Token` event and becomes the next row.
6. **Ending**, in one of five ways:
   - a stop id (the checkpoint's end-of-sequence ids, 151643 and 151645 for Qwen3-8B): `stop`;
   - the reply limit reached (the request's `max_tokens`, the output cap, or the context left: see [the output cap](#the-output-cap)): `length`;
   - prompt plus reply fill the request's bound, the context cap or the pool, whichever is smaller: `length` (the usual `max_model_len` convention: prompt + completion ≤ context);
   - a stop string, found by the server on the text, which cancels the request in the engine: `stop`;
   - a cancel: the client went away.

   A request that ends gives its blocks back in the same step.

**A client that goes away** (a tab closed, `curl` killed, a timeout) cancels its request: the SSE stream, or the pending JSON response, owns a guard whose drop sends the engine a cancel, and the engine also ends any request whose events receiver is gone at the start of every step. Waiting, mid-prefill or mid-decode, its blocks are free within one step, and the other requests still pass their comparison with their solo runs under the oracle rule (E6, in the default mode, where a cancelled neighbour changes the step shapes and so may move the others' logits within the rule; bit for bit only under `--reproducible`, [checks](checks.md)).

**A failure** of the GPU step fails the engine: `/health` turns 503 first, then every open request gets an `Error` event (a stream ends with an error event, a JSON reply is a 500), every block is freed, later submissions are refused, and `torclm serve` exits 1. A shutdown (SIGINT or SIGTERM) ends every request with an error event, waits at most 10 seconds for connections to close, and exits 0.

## The scheduler

`crates/torclm-engine/src/scheduler.rs`, about 300 lines with its documentation. It is a pure function of the queue and the block allocator: the same state gives the same plan, and the CPU tests drive it without a GPU.

**One budget, no phases.** A step computes at most 2,048 rows (`--max-num-batched-tokens`), prompt rows and decode rows together. Each request has a count of tokens already in the cache (`computed`); a step gives it its next rows from what is left of the budget:

1. every running request that is decoding gets its one row, in admission order;
2. every running request still prefilling (or recomputing after a preemption) gets its next chunk, in admission order;
3. then waiting requests are admitted, first come first served, while fewer than 8 run (`--max-num-seqs`) and rows are left.

**Chunked prefill.** While any other request runs, a chunk is at most 512 rows (`--long-prefill-token-threshold`), so a 4,000-token prompt arriving beside a conversation costs that conversation a pause of about a quarter of a second a step, not the whole prefill. Alone, a prompt takes the whole budget. The idea is vLLM's `long_prefill_token_threshold`, disabled when only one request is eligible ([credits](../CREDITS.md)).

**Memory is taken on demand.** Blocks are allocated for exactly the rows a step computes. A waiting request is admitted only when its first chunk's blocks are free: admission never preempts. When a running request cannot get its next block, **the last admitted request is preempted by recompute**: its blocks go back to the pool, its `computed` to 0, and it returns to the front of the waiting queue with the ids it has generated, which it recomputes with its prompt when it is readmitted. Recomputed generated tokens keep their kind (`Decode`), so the same kernels see them. A step that preempted admits nobody, so the request just preempted is not readmitted at once to be preempted again (vLLM V1 has the same guard).

**Why the queue always moves.** The first admitted request is preempted only when it is alone, and alone it always fits: the engine stops a request at `min(context cap, pool)` tokens and refuses at submission a prompt that cannot fit. Every step gives it at least one row (the budget is at least the running limit, checked at start-up), so it finishes and the next one becomes first. A lone request that somehow still lacks a block is reported as never fitting and failed with a message, never left to preempt itself forever. More work than memory therefore means waiting, never refusal for load and never a deadlock.

**With the prefix cache** (on by default, [below](#the-prefix-cache)), admission first looks the prompt up and starts the request after its hit; a preempted request's prompt blocks stay cached, so its readmission usually takes them back.

**What is not here yet**: longest-prefix-first ordering, aging, and staggering two waiting requests that share an uncached prefix (first come, first served plus the cache comes first, to be measured), priorities.

## Paged KV

The KV cache is one pool of fixed blocks of 16 token slots (`torclm_cache::BLOCK_SIZE`), allocated once at start-up: 18 GiB by default (`--kv-cache-memory-bytes`, the pool's bytes, rounded down to whole blocks; `18G` and `18Gi` are the same). For Qwen3-8B (36 layers, 8 key/value heads of 128, keys and values, BF16) a token takes 147,456 bytes, so the default is 131,072 tokens, 8,192 blocks, 19.3 GB: the pool the engine had before the option was renamed. The pool does not depend on `--max-model-len`; it must hold one request of that length at least, or the start is refused with both numbers.

- **The pool** (`crates/torclm-cache/src/allocator.rs`) knows which blocks are free, which requests hold each block (a reference count) and, with the prefix cache on, which blocks hold a named prefix; its free list is last in, first out, so the same calls always give the same blocks.
- **A block table** lists a request's blocks in order: position `p` lives in slot `table[p / 16] * 16 + p % 16` of the pool. A request holds exactly the blocks its computed tokens need, plus those of the rows it is about to compute.
- **On the device**, the pool is one key buffer and one value buffer per layer, `[slot][key/value head][128]` in BF16. Each step uploads the step's tables as one padded matrix with the rows' positions, slots and sequences (`crates/torclm-model/src/device_batch.rs`). RoPE writes each row's key and value at its slot; the attention kernels read a row's keys through its table. Every kernel checks the table entries it reads against the pool, on the device as well as on the CPU: a launch contract cannot see device memory.
- **No allocation per step.** The uploads go into two sets of buffers used in turn: a step writes the set the step before last used, so nothing is allocated or freed on the step path (a per-step free had held back the next step's first launches by about 0.7 ms).

**The memory plan.** Before loading, the engine adds the weights (16.38 GB for Qwen3-8B), the pool, the workspace for a step of 2,048 rows and the RoPE table, and compares the total with the smaller of two figures: `MemAvailable` minus a host reserve (8 GiB by default, `TORCLM_HOST_RESERVE_GIB`), and what the CUDA driver actually hands out when asked (a probe allocation, in chunks of 1 GiB, all given back). `cudaMemGetInfo` is never planned from: it misreports free memory on GB10. If it does not fit, `torclm serve` refuses before loading anything and names every figure (exit 2). The defaults need about 36 GB.

## The prefix cache

A conversation's next turn, or an agent's next call, starts with what the last prompt held: the system prompt, the tool definitions, the earlier turns. With the prefix cache on (the default; `--no-enable-prefix-caching` turns it off), the K and V of those tokens stay in the pool after a request ends, and the next request takes them instead of computing them again. The design is vLLM's ([credits](../CREDITS.md)): a hash chain over full blocks and a least-recently-used queue, simpler than a radix tree for the same result.

**What is shared: full blocks computed as prompt rows.** A block of 16 tokens is named by a hash chained over everything before it, `h(i) = SHA-256(h(i−1) ‖ the 16 token ids of block i)`, so two blocks share a name only if their tokens and every token before them are the same. The chain's root, `h(−1)`, names what else changes a token's K and V: the checkpoint (its folder, which for a hub model is the snapshot of its id at a commit, and the SHA-256 of its `config.json`), the RoPE settings, the KV type (BF16), the [precision configuration](#precision) and the reproducible mode. A request's last, partial block is its own, and so is any block holding a generated token: the latest reply is computed again as part of the next prompt. In the reproducible mode a decode row's K and V are not a prompt row's bits, and the chat template often renders the reply differently anyway (it drops the reply's thinking); everything older was a prompt before, and is found.

**Lookup at admission.** A waiting request's full blocks are named once. The lookup walks them from the start and stops at the first block not in the pool, leaving at least one token to compute (its logits choose the next token). The request starts there: its table begins with the blocks found, each one's reference count raised, and only the rest is prefilled, in chunks as usual. Admission counts honestly: a block found that no request held counts as taken, and admission still never preempts.

**Eviction.** Cached blocks live in the same pool, with no extra memory and no new option. A block is free, cached (no request holds it; its K and V are valid and its name findable) or held by one or more requests. An allocation takes a free block first, then evicts the least recently used cached block. A held block is never evicted, and a block written by a step is held by its request alone and has no name (both checked before every step). A request releases its blocks last block first, so its tail, the least likely to be shared, goes first. A preempted request's prompt blocks stay cached, so preemption gets cheap.

**What a client sees.** `usage.prompt_tokens_details.cached_tokens`, OpenAI's field, in the JSON reply and in the streamed usage chunk, always present: the prompt tokens taken from the cache at the request's first admission (0 with the cache off, or for a miss). The request log line says `cached=<tokens>`, and start-up prints `prefix cache: on, blocks of 16`. A name never leaves the engine: no hash is logged, printed or sent. `torclm chat` uses the cache too (one conversation is exactly the case it is for); its timing line adds `(N from the prefix cache)`.

**What it buys, measured.** A harness-shaped conversation, built from public text: a system prompt of about 23,300 tokens (this repository's documentation as reference material) with 23 OpenAI-style tool definitions, 27,538 prompt tokens in all, then a second turn that adds a fixed assistant message and a user message. Each run starts from its own `cache_salt`, so turn 1 is cold. `torclm serve` at its defaults, Qwen3-8B (`b968826d9c46dd6066d109eabc6255188de91218`), thinking off, one token asked for so the reply measures the first token, time from the request's arrival to its first token (the `ttft_ms` of the request line), median of 5 runs after a warm-up, on a DGX Spark with no CI job running, built from `64fc820` (tree manifest `ab3ea424844e841890237ef238c126bb3cbce1cacd11ef82909dc50ee0275060`):

| Turn | Prompt tokens | `cached_tokens` | First token |
| --- | --- | --- | --- |
| 1, cold | 27,538 | 0 | 34.1 s |
| 2, 495 tokens added | 28,033 | 27,520 | 1.30 s |
| 2, 998 tokens added | 28,536 | 27,520 | 2.35 s |

The 27,520 tokens are all but the last 18 of turn 1's prompt (the last, partial block, and the start of the assistant turn that the next prompt renders differently), found; what is computed is those 18 tokens plus what the turn adds, at 2.3 to 2.5 ms a token at this depth. The target, a second turn answered in 3 s or less when it adds up to 1,000 tokens, is met. One request still decodes at 14.2 tokens/s on a short prompt (the request lines' `tok_s`; the cache changes nothing there). Measured through the request log with the client inside the server's container, so the numbers hold no network.

**Answers do not change.** Under `--reproducible` a request that found its prefix in the cache answers bit for bit as it does from an empty cache (E9); by default it is held to the oracle rule against that answer, as batching is (E10), since in the default mode a block's bits depend on the shape of the step that computed it. The pool's accounting is checked after a pressure run (E11), and on the CPU a property test over random workloads checks after every operation that a request reads only K and V computed after its own prefix ([checks](checks.md)).

**One tenant.** TorcLM serves one person and their agents, behind one key, so one request reusing another's blocks is what is wanted. In a server shared by people who must not learn about each other it is not: a client can tell whether someone else recently sent a given prefix by timing its own first token, or by reading `cached_tokens` (cache-timing attacks on shared prefix caches are documented).

**`cache_salt`** (vLLM's request field, the same rule: a non-empty string of at most 128 characters, else a 400 naming the field). A salted request's chain starts from the root salted with it (SHA-256 of a tag, the root and the salt; vLLM mixes the salt into the first block's keys, to the same effect), so requests with different salts, or a salted and an unsalted one, never share a block, and `cached_tokens` counts only the same salt's blocks. Clients that must not share cache state send distinct `cache_salt` values, random and kept from each other (vLLM suggests 256 bits, 43 base64 characters). The salt is never logged or echoed. It does not make TorcLM a multi-tenant server: everything else is still shared (the queue, the steps, the pool's room, so one client's load is visible to another's timings); for full isolation run one server per tenant, or `--no-enable-prefix-caching`.

## Sampling

On the CPU, one row of logits at a time (`crates/torclm-engine/src/sample.rs`).

- **Settings.** Temperature, top-k, top-p, the presence and frequency penalties and a seed. A request's values win; a value it does not give comes from the checkpoint's `generation_config.json` (Qwen3-8B: temperature 0.6, top-k 20, top-p 0.95), so a client that sends nothing gets the sampling the model's authors recommend. Ranges: temperature in [0, 2], top-p in (0, 1], top-k −1 or 0 (off) or a count; a top-k at or past the vocabulary is off.
- **Penalties** (OpenAI's definition, as vLLM's default reads it): `presence_penalty` is subtracted once, and `frequency_penalty` once per occurrence, from the logit of every id already generated in this reply, before temperature, top-k and top-p, and also before the greedy choice at temperature 0. The prompt's ids are not counted. Both are in [−2, 2] (a value outside is a 400 naming the field), default 0, and at 0 the draw is bit for bit what it was without them. A negative value favours repeats. The logprobs a request asks for (none today) and the captured logits stay the model's own. Qwen's model card recommends a `presence_penalty` between 0 and 2 against endless repetition; a server-wide default is set with `--override-generation-config` (a penalty alone leaves a greedy checkpoint greedy). Penalties are never read from `generation_config.json`: they come only from the request or from `--override-generation-config`. The state per request is a map from id to count, kept only when a penalty is on.
- **Temperature 0 is greedy**, the oracle's exact path: the largest logit, ties to the lowest id, a non-finite logit an error naming the position.
- **The draw is keyed.** Every kept token `t` with probability `p_t` gets the time `-ln(u_t) / p_t`, with `u_t` a uniform number from Philox 4x32-10 keyed by (seed, position, token id), and the earliest time wins: an exponential race, which draws `t` with probability `p_t` and needs no cumulative scan. Because the draw depends on nothing but the seed, the position and the logits, a request's sampled reply does not depend on the requests beside it or on being preempted and resumed (in the reproducible mode, where the logits do not either). A request without a seed gets one from the server. Philox is written from the Random123 paper (Salmon et al., 2011), checked against its known answers, because the GPU sampler planned for M4 must compute exactly this function.
- **Top-k in one pass.** For `k` up to 64 the sampler keeps the `k` best ids in one pass over the 151,936 logits; above 64 it falls back to a selection then a sort (a pass costs `n · k` moves, so a large `k` from a client could otherwise stall the engine thread). Same result either way, best first, ties to the lowest id.

## The API and its limits

OpenAI's Chat Completions, as published in OpenAI's API reference (`crates/torclm-api/src/openai.rs`, `crates/torclm-server/`):

- `POST /v1/chat/completions`: one JSON body, or server-sent events with `stream: true` (a first chunk with the role, content deltas, a last chunk with the finish reason, a usage chunk when `stream_options.include_usage` is set, then `[DONE]`). The usage, in either form, holds `prompt_tokens`, `completion_tokens`, `total_tokens` and `prompt_tokens_details.cached_tokens` ([prefix cache](#the-prefix-cache)).
- `GET /v1/models`: the one served model (its name is the hub id or the model folder's, or `--served-model-name`).
- `GET /v1/models/{model}`: OpenAI's "retrieve model": the same model object when `{model}` is the served name (a name with a `/`, such as `Qwen/Qwen3-8B`, is the rest of the path), else a 404 with `code` `model_not_found` and `param` `model`.
- `GET /v1/engine/describe`: what the engine runs, as built at start-up: the model, its modules with their roles (embedding, backbone, head, drafter), each projection's weight format, activations and kernels, the precision, how decode steps launch, the memory plan and the limits. It exposes the machine's memory figures (total, `MemAvailable`, usable, the plan's bytes) and the device's name: it sits behind `--api-key` (`TORCLM_API_KEY`) like every `/v1/` route, and without a key it is as open as `/v1/models`. A strong `ETag` (`If-None-Match` answers 304). Format and JSON Schema: [engine description, version 1](spec/describe/README.md).
- `GET /v1/engine/events` (with `--events`): the live engine event stream, Server-Sent Events carrying CloudEvents: each request admitted, started, at its first token, preempted and finished, each step's rows and time, speculative drafts proposed and verified, the KV pool's blocks. Timings and counts only, never text, token ids, addresses or keys. Off unless `--events`; behind `--api-key` like every `/v1/` route; at most 8 readers at once (`--events-max-readers`, 503 beyond); a reader that falls behind loses events on its own side and is told how many (`stream.gap`), the engine never waits for it. Format, versioning and JSON Schemas: [TorcLM engine events, version 1](spec/events/README.md). `torclm-mock` serves the same routes from scenarios, without a model or a GPU.
- `GET /health`: 200, or 503 once the engine failed.
- `GET /metrics`: counts and timings for Prometheus ([Metrics](#metrics)).

**Honoured**: `messages` (system, user, assistant, tool; content as a string or an array of text parts), `model` (echoed), `max_tokens` and `max_completion_tokens`, `stop` (up to 4 strings of at most 256 bytes; found on the text, wherever the tokens cut it, and never shown even in part), `stream`, `stream_options.include_usage`, `temperature`, `top_p`, `top_k`, `presence_penalty` and `frequency_penalty` (in [−2, 2]), `seed`, `cache_salt` ([prefix cache](#the-prefix-cache)), `tools` and `tool_choice` `auto` or `none` (passed to the chat template; the reply's reasoning and calls are parsed, see [below](#reasoning-and-tool-calls)), `chat_template_kwargs.enable_thinking`. **Accepted because they change nothing**: `n: 1`, `logprobs: false`, `top_logprobs: 0`, `response_format` of type `text`, `user`, `metadata`, `store`, `parallel_tool_calls`, an empty `logit_bias`. **Refused with a 400 naming the field**: anything else, including an unknown field, `n: 2`, `logprobs: true`, a non-empty `logit_bias`, a JSON schema, a forced tool, an image part, a duplicated key. A body over 2 MiB is a 413, a POST that is not `Content-Type: application/json` a 415.

**Text.** Ids are turned into text as they arrive with the `tokenizers` crate's streaming decoder, which decodes only a short window of recent ids, so the cost per id does not grow with the reply. A character split over several ids (Chinese, an emoji) is held back until it is whole: no piece ever shows U+FFFD.

**Honest limits of 0.1:**

- **Reasoning and tool calls are parsed, but a call is not guaranteed valid.** See [Reasoning and tool calls](#reasoning-and-tool-calls). Nothing constrains what the model writes: a malformed call stays text. Grammar-constrained generation (`tool_choice: "required"`, a named function, calls that are valid by construction) comes in M6.
- **The prefix cache assumes one tenant** ([above](#the-prefix-cache)): `cache_salt` keeps clients' cached blocks apart, nothing more. It shares only blocks computed as prompt rows: the latest reply is computed again with the next turn.
- **One model family**: Qwen3 (8B is tuned and checked against transformers; 4B is checked against transformers too, under its own looser tolerances; the 0.6B, 1.7B, 4B-Instruct-2507, 14B and 32B checkpoints, and NVIDIA's 14B and 32B NVFP4 ones, run: they load, answer and call tools, without a comparison against a reference; see [Qwen3](qwen3.md#the-checkpoints-it-runs)).
- **Sampling on the CPU**, no logprobs, no structured output. Its cost is the client's choice and shared: with top-k off (`top_k` 0 or −1) and top-p below 1, every row sorts all 151,936 ids, about 9 ms a row on the engine thread (a top-k above 64 sorts that many ids, so a large one costs nearly as much), which every request's step waits for (about 13 % of a 71 ms decode step for one such client; eight double the step). The checkpoint's defaults (top-k 20) take the one-pass path. The GPU sampler of M4 removes this.

## Reasoning and tool calls

Qwen3 writes its reasoning between `<think>` and `</think>` and each function call as a JSON object between `<tool_call>` and `</tool_call>`. The four tags are ordinary text for the tokenizer, so the server parses the reply's text, after the stop strings have acted on it (`crates/torclm-api/src/reply_parser.rs`):

- **Reasoning** goes to `message.reasoning_content` (plain) or `delta.reasoning_content` (streamed), never to `content`, and the tags are never shown. The reply starts in reasoning when the rendered prompt ends inside an open `<think>` (the Qwen3 2507 Thinking template adds one); otherwise a `<think>` that opens the reply starts it. With `chat_template_kwargs.enable_thinking: false` the template closes the block in the prompt and the reply is plain content. A reply cut inside its reasoning (`max_tokens`, a stop string) keeps what it has as reasoning. Whitespace right after `</think>` is dropped. Reasoning is split out whether or not the request has `tools`, and it counts in `usage.completion_tokens`.
- **Tool calls**, only when the request has `tools`. A `<tool_call>` body that is a JSON object with a string `name` and an object `arguments` becomes one entry of `message.tool_calls`: `{"id": "call_…", "type": "function", "function": {"name", "arguments"}}`, where `id` is `call_` and 24 random letters and digits, and `arguments` is the object serialized as a JSON string (as OpenAI sends it). Calls come in the order written; the reply's `finish_reason` is `tool_calls`; `content` is `null` when only whitespace is left. Without `tools`, `<tool_call>` stays text.
- **What stays text.** A body that is not valid JSON, has the wrong shape, or is cut by the end of the reply stays in `content` exactly as the model wrote it, tags included, and the reply ends `stop` or `length` as usual.
- **Streaming.** Reasoning and content stream as they come. The parser holds back only a tail that could still be the start of a tag (the same idea as the stop-string hold-back), so a tag split over several tokens is still found. A tool call is held until its closing tag, then sent as one delta carrying the whole call (`index`, `id`, `type`, `function.name`, `function.arguments`); arguments are not streamed piece by piece. The last chunk carries the finish reason.
- **The log line** gains `tool_calls=<n>` when the reply holds calls: a count, never a name, an argument, reasoning or content.
- `tool_choice` is unchanged: `auto`, or `none` without `tools`. A forced tool or `"required"` is a 400 until M6.

## Exposure and the key

The calibration's hard rule: a local engine is not a public service by accident.

- **Loopback by default.** `torclm serve` listens on `127.0.0.1:8000` unless `--host` and `--port` say otherwise. The socket is bound before the model loads, so a busy port is refused at once.
- **An optional key.** With `TORCLM_API_KEY` set (better than `--api-key`, which shows in the process list), every `/v1/` route needs `Authorization: Bearer <key>` (RFC 6750), else 401; `/health` and `/metrics` stay open ([Metrics](#metrics)). The server keeps only the SHA-256 digest of its key and compares digests in constant time. Use a long random key.
- **The `Host` header is checked on every route**, against DNS rebinding (a web page whose name is made to resolve to this machine is same-origin with the server, so CORS does not protect it, but its requests still carry its own name): only loopback names and addresses, the `--host` address (any IP literal when listening on all addresses) and names given with `--allowed-host` pass; anything else is a 403.
- **No CORS**, and a POST must be `Content-Type: application/json`, so a web page cannot post to the server without the browser asking first, a question nothing here answers.
- **Limits**: bodies of at most 2 MiB; at most 128 connections open at once (more wait to be accepted until one closes); parsing, rendering and tokenizing for at most one request per CPU thread at once (more wait for a turn); at most 4 stop strings of 256 bytes; the context cap per request; `max_tokens` is clamped to the context and nothing is allocated from it.
- **No per-connection timeouts.** A client may keep a connection open, or send its headers slowly, for as long as it likes; the connection cap bounds how many it holds, but enough slow clients can hold them all, and `/health` shares the same 128 connections: a health probe then waits to be accepted (and its own timeout fires) rather than seeing a 503. On a trusted network that is acceptable; beyond one, put `torclm serve` behind a reverse proxy that has timeouts (and TLS). A stream that waits (queued or preempted) sends an SSE comment every 15 seconds, so a proxy's idle timeout does not cut it.
- **Logs**: one line per request on standard error ([Logs](#logs)). Never a prompt, a completion, a key, or an error message (a message can quote the client's values).

## Long contexts: YaRN

Qwen3 serves 40,960 positions as it is. It reaches 131,072 with YaRN, a change of the RoPE frequencies (Qwen's model card, "Processing Long Texts"). TorcLM turns it on the way vLLM does, with `--hf-overrides` (vLLM no longer takes `--rope-scaling`), and vLLM's own Qwen3 long-context recipe works unchanged:

```
torclm serve Qwen/Qwen3-8B --max-model-len 131072 \
  --hf-overrides '{"rope_parameters": {"rope_type": "yarn", "factor": 4.0, "original_max_position_embeddings": 32768}, "max_position_embeddings": 131072}'
```

- **Off unless asked for.** YaRN is static: it changes every position, short prompts included, so it is never turned on by itself. A `--max-model-len` past 40,960 without it is refused, and the message prints the `--hf-overrides` to add. Without the option nothing changes, bit for bit: the RoPE table, the answers, the device memory (the table built on the host at load takes about 21 MB more while it is built).
- **What is accepted.** `rope_parameters` (or its older name `rope_scaling`, not both) with `rope_type` `"yarn"`, a `factor` in (1, 4] and `original_max_position_embeddings` **32768**, the only original context the checks cover for Qwen3; `rope_theta`, if given, must be the model's; YaRN's tuning keys (`beta_fast`, `beta_slow`, `truncate`, `mscale`, `attention_factor`) only at their defaults (32, 1, true, 1, `0.1 ln(factor) + 1`), the values that are checked. `max_position_embeddings` may be given, at most `original × factor`. Any other key is refused, naming it: forwarding an option the forward pass does not compute would give plausible but wrong text. A `config.json` that turns YaRN on itself is refused with the same pointer. YaRN is also refused, with the reason, where the checks do not reach: a factor that serves no more positions than the 40,960 served without it (1.25 or less), a checkpoint that declares more than 40,960 positions natively (Qwen3-4B 2507: 262,144), and a `rope_theta` other than 1,000,000, the one the table check covers. For those checkpoints the refusal of a long `--max-model-len` proposes no override.
- **The factor is the operator's.** The positions served are `original_max_position_embeddings × factor`, at most an overridden `max_position_embeddings` and 131,072. Qwen's card advises a factor fitted to the context the application needs (2.0 for 65,536 tokens) rather than always 4.0. The start-up line says it: `positions: 131072 with YaRN (factor 4, from 32768 original positions; --hf-overrides)`.
- **What changes.** Only the RoPE table, built on the host at load ([kernels](kernels.md#the-rope-table)): the YaRN frequencies, and every `cos` and `sin` multiplied by YaRN's attention factor. No kernel changes. The table (32 MiB at 131,072 positions) and the decode attention's scratch grow with the positions and are counted by the memory plan; one full-length request's KV is 19.3 GB, which is the whole default pool (18 GiB): a second long request waits, or preempts.
- **The prefix cache.** The RoPE settings name the chain's root, so blocks computed with YaRN, or at another factor, are never shared with blocks computed without it.
- **How it is checked** ([checks](checks.md#long-contexts-and-yarn)): the table against the one transformers computes, value by value; the model's outputs against references made with the same override, on the eight standard prompts and on three prompts of 39,614 to 118,473 tokens; the attention kernels at 65,536 and 131,072 keys.
- **What it costs on short prompts: nothing you can measure.** The table is built once at load and the kernels are the same, so a short prompt costs what it did. Measured on 0.1.0's code (`bb61de8`), YaRN on (factor 4) against off, median of 5 runs after a warm-up: a 3,982-token prompt takes 1.525 s to its first token with YaRN and 1.538 s without; one request on a 26-token prompt decodes 14.2 tokens/s either way (the request line's `tok_s`). What YaRN changes is the answers, a little, on every prompt: Qwen's model card advises adding the YaRN setting only when long contexts are needed, because a static factor applies to every prompt, which is why it stays off unless you need the length ([checks](checks.md#long-contexts-and-yarn) holds the answers to references made with the same override).
- **Memory.** One request of 131,072 tokens holds 19.3 GB (18 GiB) of KV cache, exactly the default pool, so `--kv-cache-memory-bytes` needs no change: the start-up lines say `1 requests at the full context of 131072`. Total at the defaults, weights, pool and workspace, is 33.6 GiB for Qwen3-8B (36.1 GB), against 33.55 GiB at 40,960 positions. A second long conversation waits for the first, or preempts it.
- **Speed, said plainly.** Since 0.2.0, prefill attention runs on the tensor cores by default (`--exact` keeps 0.1.0's CUDA-core kernel); it is still quadratic in the context, so a long prompt that is not in the cache takes time: about 13 s at 32,000 tokens and 1.9 minutes at 120,000 (`torclm bench`, [measuring speed](bench.md#bf16-faster-receipts-of-020s-code-m4a)), against about 45 s and 9 minutes in 0.1.0. The prefix cache is what makes a long conversation usable: a second turn that adds about 1,000 tokens to a cached 120,000-token prefix answers in 8.4 s, and one that adds 7,000 tokens in about a minute. Decode reads the whole KV cache for every token, so at 127,000 tokens of context it runs at 6.3 tokens/s, against 14.2 on a short prompt. Plan long contexts around the cache: keep the start of the conversation identical from turn to turn.

**Measured on 0.1.0's code** (before the tensor-core prompt attention of 0.2.0; the cold times below are 0.1.0's, the warm next turns depend mostly on the cache). Qwen3-8B (`b968826d9c46dd6066d109eabc6255188de91218`), `torclm serve` built from `bb61de8` (tree manifest `d63830ee9cb763fb312b04d08d1f015a270366f1a475ee25b9940da2d311983b`) with `--max-model-len 131072 --hf-overrides '{"rope_parameters":{"rope_type":"yarn","factor":4,"original_max_position_embeddings":32768}}'` and everything else at its default, on a DGX Spark with no CI job running. The conversations are built from public text (this repository's documentation and sources as reference material in the system prompt, with the same 23 tool definitions as the prefix-cache runs); each cold run has its own `cache_salt`; thinking off, one token asked for so the reply measures the first token; time from the request's arrival to its first token (`ttft_ms` of the request line), client in the server's container, no network. A warm turn adds a fixed assistant message and a user message of 855 to 1,006 tokens to the cold turn's prompt.

| Prompt | Cold first token | Runs | Next turn, about 1,000 tokens added (median of 5) | Tokens found in the cache |
| --- | --- | --- | --- | --- |
| 32,166 tokens | 45.4 s | median of 5 | 2.45 s | 32,160 |
| 63,252 tokens | 159 s (2.7 min) | median of 3 | 4.57 s | 63,248 |
| 119,880 tokens | 545 s (9.1 min) | one run | 8.44 s | 119,872 |

At 120,000 tokens, a turn adding 6,500 to 7,100 tokens (prompts of 126,400 to 127,000 tokens) took 60 to 65 s to its first token, then decoded at 6.3 tokens/s (three runs, replies of 128, 60 and 128 tokens). The cold 120,000-token prompt took 9.1 minutes once, not five times, because each run is minutes long; the cold times at 32,000 and 63,000 tokens (spread under 3 %) and the fit through all three (the time per token grows linearly with the depth, about 1.4 ms at 32,000 tokens and 4.5 ms at 120,000) put a cold prompt of the full 131,072 positions at about 11 minutes.

## Options

`torclm serve`, `chat` and `inspect` use vLLM's option names where the meaning is the same, so a command written for `vllm serve` is read the same way. The old names (`--context`, `--kv-tokens`, `--max-running`, `--step-rows`, `--prefill-cap`, `--model-dir`) were renamed before the first release and are refused.

| `torclm serve` option | Default | Meaning |
| --- | --- | --- |
| `<model>` or `--model` | required | a folder or a hub id |
| `--revision`, `--offline` | `main`, off | for a hub id |
| `--host`, `--port` | `127.0.0.1`, 8000 | where to listen (vLLM binds every address by default; TorcLM stays on loopback) |
| `--allowed-host` | none | a host name clients reach the server by (repeatable) |
| `--served-model-name` | the id or the folder's name | the model's name in the API |
| `--api-key` | none | the key; `TORCLM_API_KEY` does the same, and both set to different keys is refused (neither is printed) |
| `--max-model-len` | the model's served positions (40,960 for Qwen3) | tokens one request holds, prompt and reply; `128k` is 128,000 and `128K` is 131,072; `auto` and `-1` mean the default, as in vLLM; a length over the model's positions is refused first |
| `--kv-cache-memory-bytes` | `18Gi` | bytes of the KV pool, `18G` and `18Gi` alike; at least one request of `--max-model-len` must fit. Wins over `--gpu-memory-utilization` (one start-up line says the fraction is ignored), as in vLLM |
| `--gpu-memory-utilization` | not set | a fraction in (0, 1] of the machine's total memory (`MemTotal`) this server may use for weights, KV pool and workspace; the pool is what is left, refused with the numbers when nothing is. Without it and without `--kv-cache-memory-bytes` the pool is a fixed 18 GiB |
| `--hf-overrides` | none | vLLM's option, a JSON object changing the model's configuration; TorcLM implements YaRN only ([long contexts](#long-contexts-yarn)), and any other key is refused, naming it |
| `--override-generation-config` | none | vLLM's option, a JSON object of six keys: `max_new_tokens` (the [output cap](#the-output-cap)), and `temperature`, `top_p`, `top_k`, `presence_penalty`, `frequency_penalty` (in [−2, 2]), which replace the sampling defaults of `generation_config.json` (a request's own values still win). Any other key is refused, naming it; for example `'{"max_new_tokens": 4096, "temperature": 0.7}'` |
| `--max-num-seqs` | 8 | requests running at once |
| `--max-num-batched-tokens` | 2,048 | rows one step computes at most |
| `--long-prefill-token-threshold` | 512 | rows of a prompt chunk while another request runs; alone, a prompt is not cut (vLLM's default is off) |
| `--reproducible` | off | every projection on the tensor-core GEMM |
| `--exact` | off | every lossy [precision](#precision) choice off: `attention_p=f32 kv=bf16 gemm_a=bf16` |
| `--kv-cache-dtype` | `auto` | the KV cache's type, `auto`, `bf16` or `fp8` ([precision](#precision)) |
| `--gemm-a` | `auto` | the GEMM's activations for FP8 and NVFP4 weights, `auto`, `bf16`, `fp8`, `fp8:keep=<projection>` or `fp4` ([precision](#precision)) |
| `--enforce-eager` | off (graphs on) | launch every decode step's kernels one by one from the host instead of replaying a captured CUDA graph of the step ([launch](#launch)), vLLM's option; the answers are the same bit for bit either way |
| `--no-pdl` | off (PDL on) | launch the decode path's kernels without programmatic dependent launch, each starting once the one before it has finished, as in 0.4.0 ([launch](#launch)); the answers are the same bit for bit either way |
| `--enable-prefix-caching`, `--no-enable-prefix-caching` | on | the [prefix cache](#the-prefix-cache), vLLM's flags (the last one given wins) |
| `--speculative-config` | off | [speculative decoding](#speculative-decoding), vLLM's option: `'{"method": "ngram", "num_speculative_tokens": 8}'` |
| `--otlp-endpoint` | off | export traces and metrics over OTLP/HTTP to this collector (`OTEL_EXPORTER_OTLP_ENDPOINT` does the same) ([Observability](observability.md#otlp-export)) |
| `--otlp-content` | off | also export the prompt's and the reply's text ([Observability](observability.md#privacy)) |
| `--log-level` | `info` | accepted anywhere on the line |

`chat` and `inspect` take `--max-model-len` (default 4,096 there, also for `auto` and `-1`), `--hf-overrides`, `--enforce-eager`, `--no-pdl` and the three precision options (`--exact`, `--kv-cache-dtype`, `--gemm-a`; `inspect` plans the KV cache in the type they resolve to); `chat` takes the prefix cache's flags and `--speculative-config` too (the cache on by default).

Some vLLM options are accepted so a pasted command still starts, and one start-up line says they have no effect: `--enable-auto-tool-choice`, `--tool-call-parser hermes`, `--reasoning-parser qwen3` (TorcLM always parses Qwen3's tool calls and reasoning), `--trust-remote-code` (TorcLM never runs code from a checkpoint), and, at the value TorcLM already uses and no other, `--dtype auto|bfloat16`, `--tensor-parallel-size 1`, `--block-size 16`, `--enable-chunked-prefill`, `--no-async-scheduling` (TorcLM plans each step after the previous one ends), and `--async-scheduling`, which has no effect because there is no overlapped loop in this build ([launch](#launch)). Any other option is unknown. (`--enforce-eager` was on that list until 0.5.0; it now turns CUDA graphs off.)

Two differences from vLLM are deliberate. The pool is a fixed 18 GiB when neither option is given, where vLLM defaults `--gpu-memory-utilization` to 0.9: on the GB10 the memory is shared with the system, so most of it is not the server's to take. And every size, from either option, is still judged by the memory plan against `MemAvailable` minus the host reserve, and refused with the numbers when it does not fit.

## The model: a folder or a hub id

The model (an argument or `--model` for `serve` and `chat`; the argument of `inspect`, `load` and `tokenize`) is a folder or a Hugging Face hub id:

```sh
export TORCLM_API_KEY=<a long random key>
torclm serve --model Qwen/Qwen3-8B --host 0.0.0.0 --port 8000
```

- **Folder or id.** A value that names an existing folder is a folder. A value starting with `/`, `./`, `../` or `~` is always a folder (missing: "no such folder", exit 1; `~` is not expanded when the shell did not expand it, as after `--model=`). Otherwise a hub id, under the hub's own rule: `name` or `owner/name`, ASCII letters, digits, `-`, `_`, `.`, no part starting or ending with `.` or `-`, no `--` or `..`, not ending with `.git`, at most 96 characters a part. Anything else is a wrong command line (exit 64).
- **The cache first.** A hub id is looked up in the Hugging Face cache, the same folder the Hugging Face CLI (`hf download`) fills: `HF_HUB_CACHE`, else `HF_HOME/hub`, else `$XDG_CACHE_HOME/huggingface/hub`, else `~/.cache/huggingface/hub`. When the snapshot of the revision holds every file TorcLM reads, it is used with no network call at all. `--revision` picks a branch, a tag or a commit (default `main`).
- **Else a download.** One call lists the repository's files at the revision; only these are taken: `config.json`, `generation_config.json`, `tokenizer.json`, `tokenizer_config.json`, `chat_template.jinja` and `model.safetensors.index.json` when present, and the top-level `*.safetensors`. Never pickles (`*.bin`, `*.pt`, `*.pkl`), never code (`*.py`), never subfolders; a repository without safetensors is refused. The total is logged, the free space of the cache's disk is checked (the download plus 2 GiB, or a refusal with the numbers), then the files come one by one, each written to `blobs/<hash>.incomplete`, checked (its size, and its SHA-256 for the large files), renamed and linked from `snapshots/<commit>/`. `refs/<revision>` is written last, so an interrupted download never looks complete; running again resumes from the files already there (a partial file starts over). Each file is written under the same lock the Hugging Face CLI takes (`.locks/` in the cache), so `hf download` and TorcLM fetching the same model at once wait for each other instead of mixing their bytes. A cached file of the wrong length is downloaded again. A model folder inside the cache that is a link to another disk works for reading, but a download into it is refused (a link out of the cache is treated as planted); download first with `hf download`, or point `HF_HUB_CACHE` at the other disk. Every name the hub gives (a file name, a commit, a hash) is checked before it becomes part of a path: server-given values are never trusted as paths. `HF_ENDPOINT` points at another hub.
- **Offline.** `--offline` (or `HF_HUB_OFFLINE=1`) uses the cache only; a model missing from it is an error that says how to get it (`hf download <id>`).
- **A token** for a gated or private model: `HF_TOKEN`, else the file the Hugging Face CLI's login saves (`HF_HOME/token`). It is sent to the hub's own address only, never to a redirect elsewhere (the file servers get signed addresses), and never printed or logged. A 401 or 403 says a token is needed and how to give one.
- The rest of the engine reads the snapshot folder as any other. The served name is the hub id (`--served-model-name` overrides it), so clients ask for `"model": "Qwen/Qwen3-8B"`; a folder given by path that is a snapshot inside a Hugging Face cache (`.../models--Qwen--Qwen3-8B/snapshots/<commit>`) gets the same name, judged from the path alone, instead of the commit hash.
- HTTPS uses rustls with the operating system's root certificates (on Linux, `SSL_CERT_FILE` and `SSL_CERT_DIR` point at other ones). **Proxies are not supported**: `HTTPS_PROXY` and the like are ignored, so a machine that reaches the internet only through a proxy downloads with `hf download` and runs TorcLM on the cache. `HF_ENDPOINT` must not hold a user name or password (refused), and a token sent to an `http://` endpoint is warned about.

## FP8 checkpoints

Two FP8 checkpoints of Qwen3-8B are served as they are published, with no conversion step: `Qwen/Qwen3-8B-FP8` (128 × 128 block scales) and `nvidia/Qwen3-8B-FP8` (ModelOpt, per-tensor scales). The revisions checked, the formats accepted and refused, and each checkpoint's quality against the BF16 model are in [checkpoints](checkpoints.md#fp8-checkpoints).

```sh
export TORCLM_API_KEY=<a long random key>
torclm serve --model Qwen/Qwen3-8B-FP8 --port 8000
```

- **Offline, the revision.** `hf download Qwen/Qwen3-8B-FP8` (or a first run without `--offline`) records the `main` branch in the cache, and `--offline` then finds it. A snapshot fetched by commit (`hf download Qwen/Qwen3-8B-FP8 --revision <commit>`) has no `main` in the cache: with `--offline` it needs the same `--revision <commit>`, or the start is refused (`Qwen/Qwen3-8B-FP8 at revision main is not in the Hugging Face cache … and downloads are off`). The revisions the checks ran on are `220b46e3b2180893580a4454f21f22d3ebb187d3` (Qwen) and `2cebc4c89e25abc17668c81b01dceaf3d8b914d5` (NVIDIA).
- **The start-up lines** name the format, beside the precision line: `weights fp8 e4m3, 128x128 block scales`, or `weights fp8 e4m3, per-tensor scales` followed by `KV cache scales (k_scale, v_scale per layer) and input_scale recognised, not used: FP8 KV and FP8 activations compute their own scales` for NVIDIA's. The KV cache and the activations follow [the precision options](#precision) (by default FP8 on FP8 weights, from 0.4.0), whatever the checkpoint's `input_scale`, `activation_scheme`, `k_scale` or `v_scale` say: the engine computes its own scales from each row.
- **Memory.** The weights take 8.79 GiB (9.44 GB) instead of 15.26 GiB (16.38 GB). The KV pool is a fixed 18 GiB by default whatever the weights, so the memory freed shows only when the pool is sized from what is left: with `--gpu-memory-utilization 0.3` (36.49 GiB for the server on a 121.63 GiB machine), the pool holds 199,456 tokens with either FP8 checkpoint against 152,368 with the BF16 one, 47,088 tokens more (start-up lines of `torclm serve` on 11 December 2026).
- **Everything else is the BF16 model's**: the same options, `--exact` and `--reproducible` included, the same prefix cache, YaRN with `--hf-overrides`, tool calls and reasoning. A run is, bit for bit, a run of the checkpoint's dequantized BF16 copy ([checks](checks.md)). Speed: [measuring speed](bench.md#receipts-by-release).

## The container image

Each release is also an image, `ghcr.io/torclm/torclm`, built by `.github/workflows/image.yml` from the release's archive, never from source. The workflow checks the archive's SHA-256 against the release's `SHA256SUMS` first, and `docker/Dockerfile` checks it again. The image holds the `torclm` binary in `/usr/local/bin` and the archive's `LICENSE`, `NOTICE` and `THIRD-PARTY-LICENSES.html` in `/usr/share/doc/torclm/`. It runs as uid 65532 and its entry point is `torclm`, with no default command or model. There is no CUDA toolkit in it: the binary loads `libcuda.so.1` from the host's driver (580 or newer), which the NVIDIA Container Toolkit (`--gpus all`) mounts in. DGX OS ships the driver and the Toolkit, set up.

Two flavours, with the same binary:

| Flavour | Base (pinned by digest) | Exact tag | Moving tags, final releases only |
| --- | --- | --- | --- |
| default | `gcr.io/distroless/cc-debian13:nonroot`, no shell | `<version>`, for example `0.8.0` | `<major.minor>` (`0.8`), `latest` |
| Ubuntu | `ubuntu:24.04`, with a shell and the same CA certificates as the default | `<version>-ubuntu24.04` | `<major.minor>-ubuntu24.04`, `latest-ubuntu24.04` |

- An exact tag is never overwritten: the workflow stops if it already exists.
- A prerelease, such as `0.2.0-rc1`, gets its exact tag only. The moving tags never go backwards: `latest` points at the highest final release, and `<major.minor>` at the highest release of its line. A `0.1.6` published after `0.2.0` moves `0.1`, not `latest`. The workflow decides this when it writes the tags, from the releases and from the version each tag carries then, and runs one at a time, so two releases published close together cannot move a tag backwards.
- To pin one build for good, use its digest, `ghcr.io/torclm/torclm@sha256:…`, which the workflow's summary prints.
- Each image carries a signed build-provenance attestation and a signed SBOM (SPDX), both from GitHub's `actions/attest`. The SBOM is generated by Syft, run in a container pinned by digest that gets only the job's read-only registry token (`packages: read`), and nothing that can write or sign. The tags are added only after both attestations exist. To check where an image came from, and that this repository's image workflow signed it:

  ```sh
  gh attestation verify oci://ghcr.io/torclm/torclm:0.8.0 -R torclm/torclm \
    --signer-workflow torclm/torclm/.github/workflows/image.yml
  ```

- The SBOM lists the base image's operating-system packages, not the Rust crates compiled into `torclm`: those, with their licences, are in `/usr/share/doc/torclm/THIRD-PARTY-LICENSES.html`.
- The image's `org.opencontainers.image.revision` label is the commit the release tag names. `torclm --version` names the commit the binary was built from, which can be the release pull request's head: a different commit with the same tree (0.1.0: tag `c51ab31`, binary `f9fadf2`).

The model comes from the Hugging Face cache on the host, mounted read-only. Mount the whole `hub` folder, not one snapshot: a snapshot's files are links into `blobs/`, and they break when the snapshot folder is mounted alone. Point `HF_HUB_CACHE` at the mount and pass `--offline`, since a read-only cache cannot take a download:

```sh
export TORCLM_API_KEY=<a long random key>
docker run --rm --gpus all \
  -e TORCLM_API_KEY -e HF_HUB_CACHE=/hf/hub \
  -v "$HOME/.cache/huggingface/hub:/hf/hub:ro" \
  -p 127.0.0.1:8000:8000 \
  ghcr.io/torclm/torclm:0.8.0 \
  serve --model Qwen/Qwen3-8B --offline --host 0.0.0.0
```

- Mount the `hub` folder rather than all of `HF_HOME`: the login's token lives in `HF_HOME/token` and the server does not need it for a cached model. A gated model is fetched with `hf download` on the host first.
- `--host 0.0.0.0` is needed inside the container. The `-p` mapping decides who reaches it: `127.0.0.1:8000:8000` keeps it on this machine, and `8000:8000` opens it to the network, where the key matters ([Exposure and the key](#exposure-and-the-key)).
- `docker stop` sends SIGTERM, and the server finishes cleanly with exit code 0. Logs go to `docker logs`, under the same rules as [Logs](#logs).
- `torclm check` runs the same way: `docker run --rm --gpus all --network none ghcr.io/torclm/torclm:0.8.0 check`.

## Trying it

With the `kernels` build and the model folder mounted read-only (see [CONTRIBUTING](../CONTRIBUTING.md#trying-torclm-serve)):

```sh
torclm serve --model <snapshot>
```

then, from the same machine:

```sh
curl -sN http://127.0.0.1:8000/v1/chat/completions \
  -H 'Content-Type: application/json' \
  -d '{"messages":[{"role":"user","content":"What is the capital of France?"}],"stream":true}'
```

With a key, add `-H "Authorization: Bearer $TORCLM_API_KEY"`. Any OpenAI client works the same way with its base URL set to `http://127.0.0.1:8000/v1`.

## Logs

`torclm serve`, `chat` and `load` write logs to standard error, one line each: a UTC timestamp (RFC 3339, milliseconds), the level, the message, then `key=value` fields. The facts a command prints on standard output (`listening on http://...`, the memory figures) are not logs and do not change.

```text
2026-12-05T10:15:02.412Z  INFO opening model folder=/models/qwen3-8b
2026-12-05T10:15:03.020Z  INFO memory plan weights_gib=15.26 kv_pool_gib=18.00 workspace_gib=1.52 reserve_gib=8.00 usable_gib=89.10
2026-12-05T10:15:05.331Z  INFO loading weights 10% (1.6 / 16.4 GB)
2026-12-05T10:15:19.874Z  INFO weights loaded in 16.8 s (1.0 GB/s)
2026-12-05T10:15:20.455Z  INFO ready in 18.0 s
2026-12-05T10:15:20.456Z  INFO listening address=127.0.0.1:8000
2026-12-05T10:15:41.002Z  INFO request id=3f9c01ab method=POST path=/v1/chat/completions status=200 stream=true prompt_tokens=24 cached=16 completion_tokens=96 ttft_ms=212 duration_ms=7013 tok_s=14.0 finish=stop
```

- **Start-up**: `opening model`, the memory plan (weights, KV pool, workspace, the memory kept for the system, what is usable), a line at each tenth of the weights, `weights loaded` with its speed, each later step that takes 0.1 s or more (the device memory probe, the kernel modules, the KV pool and workspace), then `ready in` the seconds since the model opened.
- **A model from the hub**, before start-up: `model <id> at <commit> (cache)`, or for a download `looking up <id> at <revision> on <endpoint>`, `<id> at <commit>: <n> files, <size> (<size> to download)`, `downloading <file> (<size>)` (or `<file>: in the cache`), `<file> 30% (1.2 / 3.9 GB)` at each tenth of a file over 100 MiB, then `model <id> at <commit> (downloaded)`, each with the snapshot `folder`.
- **One `request` line when a request ends**: finished, failed, refused or cancelled (its client went away). `id` is the first eight hex digits of the `chatcmpl-` id the reply carries; `status` is the HTTP status (`-` when no response was sent: a client that left a JSON request); `stream` says whether the reply is streamed; `prompt_tokens` and `completion_tokens` count tokens, and `cached` the prompt tokens taken from the [prefix cache](#the-prefix-cache) (absent when the request ended before the engine said); `ttft_ms` is the time from the request's arrival to its first token; `duration_ms` is its whole time; `tok_s` is the tokens after the first per second of decoding (the time after the first token); `finish` is the reply's own `finish_reason` (`stop`, `length`, `tool_calls`), or `cancelled` or `error`. A refused request (400, 401, 403, 404, 413, 415, 503) has no token fields, and a 400 names the field at fault in `param`. A streamed reply's status is the 200 it began with, so one that fails midway says `finish=error`. `/v1/models` is logged like any request, and a retrieve as `path=/v1/models/{model}` (never the name asked for); `/health` and `/metrics` only at `debug`.
- **Never logged**: a prompt, a reply, an error message (it can quote the client's values), a header (so never the key or the `Host`), a query string, or a path or method that is not one of this server's own (those are `other`).
- **Level**: `--log-level error|warn|info|debug|trace` (default `info`), before or after the command. The `RUST_LOG` environment variable, in the standard `tracing` filter syntax (for example `RUST_LOG=torclm_server=debug,info`), wins over the flag when it is set. A filter that names only one crate (`RUST_LOG=torclm_server=debug`) hides every other crate's lines, the start-up ones included: write `RUST_LOG=info,torclm_server=debug` to keep them. Colour is used only when standard error is a terminal.

## Metrics

`GET /metrics` serves the server's counts and timings in the Prometheus text format (`text/plain; version=0.0.4`), or in OpenMetrics text (`application/openmetrics-text; version=1.0.0`) when the scraper's `Accept` prefers it, as Prometheus's does. It is written with `prometheus-client`, the Prometheus project's Rust client (`crates/torclm-server/src/telemetry/`).

**Names** follow the Prometheus conventions (`torclm_` prefix, no `:`, which is kept for recording rules) and take vLLM's metric names and bucket bounds where the meaning is the same:

| Family | Type | What |
| --- | --- | --- |
| `torclm_num_requests_running`, `torclm_num_requests_waiting` | gauge | requests in the engine's batch, and waiting (or preempted), after its last step |
| `torclm_kv_cache_usage_perc` | gauge | the KV pool's blocks held by requests, 0 to 1 (cached blocks no request holds count as free) |
| `torclm_num_preemptions_total` | counter | preemptions |
| `torclm_prompt_tokens_total`, `torclm_generation_tokens_total` | counter | prompt tokens of ended requests the engine admitted; reply tokens as they arrive |
| `torclm_prefix_cache_queries_total`, `torclm_prefix_cache_hits_total` | counter | prompt tokens looked up in the [prefix cache](#the-prefix-cache), and found |
| `torclm_request_success_total{finished_reason}` | counter | requests ended, by `stop`, `length`, `tool_calls`, `error`, `abort` (the client went away) |
| `torclm_time_to_first_token_seconds` | histogram | arrival to first token |
| `torclm_inter_token_latency_seconds` | histogram | between a reply's successive token events |
| `torclm_e2e_request_latency_seconds` | histogram | arrival to end |
| `torclm_request_queue_time_seconds` | histogram | submission to the engine's first step of the request |
| `torclm_request_prefill_time_seconds` | histogram | first step to first token |
| `torclm_request_decode_time_seconds` | histogram | first token to last |
| `torclm_request_inference_time_seconds` | histogram | prefill and decode |
| `torclm_request_prompt_tokens`, `torclm_request_generation_tokens` | histogram | tokens of each request (1-2-5 bounds up to the context) |
| `torclm_iteration_tokens` | histogram | rows computed by each engine step |
| `torclm_spec_draft_tokens_total`, `torclm_spec_accepted_tokens_total` | counter | drafts checked and kept ([speculative decoding](#speculative-decoding)) |
| `torclm_events_readers`, `torclm_events_dropped_total`, `torclm_otlp_dropped_total` | gauge, counter | the event stream (0 until it exists), and the spans the [OTLP export](observability.md#otlp-export) dropped (queue full, or not taken by the collector) |
| `torclm_build_info{version,commit,model,precision}` | gauge | 1; the release, the commit built from, the served name and the precision |

Requests refused before the engine took them (a 400, 401, 413, ...) are in none of them. The engine's own counts are read when Prometheus scrapes; the engine thread records nothing for the metrics but one clock read a request, at its first step.

**Open, as vLLM's.** `/metrics` needs no key, even when `TORCLM_API_KEY` is set, and answers only requests that pass the `Host` check. It holds counts and timings only: no label or value carries a prompt, a reply, a key, a client's address or the name a client asked for (the labels are Rust types with a fixed set of values; `build_info`'s are the operator's own). Load and timing still say something about use, so **when the server is reachable beyond your machine, block `/metrics` at the reverse proxy or firewall** and let Prometheus reach it another way. With nginx, for example:

```nginx
location = /metrics { deny all; }
location / { proxy_pass http://127.0.0.1:8000; }
```

If the proxy in front asks for a token, Prometheus can send one (`authorization: {credentials: ...}` in its scrape config).

```yaml
scrape_configs:
  - job_name: torclm
    static_configs:
      - targets: ["127.0.0.1:8000"]
```

**Porting a vLLM dashboard.** Replace `vllm:` with `torclm_` in the queries, and `vllm:iteration_tokens_total` with `torclm_iteration_tokens` (a histogram, so its name does not end in `_total`). vLLM's per-engine and model-name labels do not exist here: one server serves one model, named in `torclm_build_info`.

**How the timings are measured.** The engine handle reads the clock when a request is submitted and the engine thread reads it again at the request's first step; that queue wait (the control channel's wait included) comes with the first token. Everything else is measured by the server:
- prefill time is the time from submission to first token, minus that queue wait;
- decode time is the time from the first token to the last;
- a preempted request's wait to be readmitted is not queue time: it falls in its prefill or decode time;
- inter-token latency is observed once per token event, not once per engine step, so a burst of accepted speculative tokens shows near-zero gaps;
- generation tokens are counted as they arrive; prompt tokens and the prefix-cache counters are counted when the request ends, and only for requests the engine admitted (one aborted while it waited counts in neither; vLLM counts them per step).

`promtool check metrics` runs on the Prometheus text output in CI and must pass with no warnings.

## Precision

The lossy choices a model is served with are one typed configuration (`torclm_model::PrecisionConfig`, design §5.8), printed at start-up (`precision attention_p=bf16 kv=bf16 gemm_a=bf16`), marked on every [`torclm bench`](bench.md) line, and named in the prefix cache's root, so blocks computed under one configuration are never served under another. `--exact` (on `serve`, `chat`, `bench`, `inspect` and the GPU checks) sets every field to its exact value. It is independent of `--reproducible`, which chooses how projections are routed, not how precisely anything is computed.

Two options choose the 0.4.0 fields, each `auto` (the default), `bf16` or `fp8`, resolved once the checkpoint's weight format is known:

- **`--kv-cache-dtype`**: the KV cache in BF16, or in FP8 e4m3 with an FP32 scale per position and KV head (`amax / 448` of the row's 128 values), 76,032 bytes a token for Qwen3-8B against 147,456, so an 18 GiB pool holds 254,192 tokens instead of 131,072. `auto` follows the weights: FP8 for FP8 checkpoints (both weight formats, with their FP8 activations: each combination passed its references, Qwen's with one diagnosed exception, [checks](checks.md#the-oracle-comparison-rule-cratestorclm-oracle); 0.4.0 K7), FP8 for NVFP4 checkpoints too (0.6.0; its references are made with the FP8 cache), BF16 for BF16 checkpoints. On BF16 weights `fp8` is an opt-in: it runs, and one prompt of its references fails (`03-three-turns`), diagnosed with no engine defect found (below and [checks](checks.md#the-oracle-comparison-rule-cratestorclm-oracle)).
- **`--gemm-a`**: the activations the GEMM route multiplies quantized weights with: BF16 or FP8 on FP8 weights (a scale per row and 128 values, computed each step; W8A8), BF16 (W4A16) or FP4 (W4A4, below) on NVFP4 weights. It applies to every step the GEMM takes (prompts of more than 16 rows, every step under `--reproducible`), never to the GEMV's decode batches. `fp8` needs FP8 weights and `fp4` NVFP4 weights. `fp8:keep=<projection>` (`qkv`, `o`, `gate_up` or `down`) keeps that one projection on BF16 activations and the others on FP8 (`gemm_a=fp8-except-<projection>` on the precision line). `auto` follows the weight format, never a checkpoint's name: BF16 for BF16 weights; `fp8` for FP8 weights with 128 × 128 block scales (`Qwen/Qwen3-8B-FP8`); `fp8:keep=qkv` for FP8 weights with per-tensor scales (`nvidia/Qwen3-8B-FP8`, ModelOpt), where all-FP8 activations missed one of their references and keeping `qkv`, the projection the W8A8 ablation named, passed its own; `bf16` (W4A16, bit for bit the dequantized copy) for NVFP4 weights, where W4A4 is an opt-in. Each is the configuration that passed its references on that format and gave the speed-up (0.4.0).

When `auto` chose, a start-up line says what and why (`auto chose kv=fp8 gemm_a=fp8-except-qkv (FP8 weights: the FP8 KV cache and FP8 activations passed their references for this weight format)` for NVIDIA's per-tensor checkpoint; Qwen's block-scaled one adds `, with one diagnosed exception (03-three-turns, docs/checks.md)`; only what `auto` chose is named), and the next names the pool (`kv cache bf16: 147,456 bytes a token`, or `kv cache fp8 e4m3, an FP32 scale per position and KV head: 76,032 bytes a token`).

- **`--gemm-a fp4`** (0.6.0, W4A4): on NVFP4 weights, the GEMM route multiplies FP4 activations: each step's BF16 input is quantized to NVFP4 (an E4M3 scale per row and 16 values, from the projection's static `input_scale` in the checkpoint, ModelOpt's rule) and multiplied on the FP4 tensor cores, the output scaled by `input_scale · weight_scale_2`. As for W8A8 the route decides, not the kind of row: every step of more than 16 rows (the prompts, and a decode batch of more than 16 rows), every step under `--reproducible`; decode steps of up to 16 rows keep BF16 activations (W4A16) and, since 0.8.0, run on the tensor-core decode kernel as in the default mode (0.7.0 kept them on 0.6.0's GEMV); the W4A4 references were remade on that order, and the start-up line says `decode rows: tc (nvfp4, w4a4)`. So under `--gemm-a fp4` a decode row in a step of more than 16 rows (beside a prompt chunk, or in a decode batch of more than 16) gets FP4 activations too. `--exact` refuses it, and the start-up line says what `auto` chose (`auto chose … gemm_a=…`). W4A4 is a lossy mode with its own references (`docs/checks.md`); its blocks never mix with W4A16's in the prefix cache (the precision is part of the cache's root).

Refused with exit code 64, before anything is allocated: `--exact` with `--kv-cache-dtype fp8` or `--gemm-a fp8` (or `fp8:keep=<projection>`; `--exact` keeps the KV cache and the activations BF16) and any other value, before the model is even fetched; `--gemm-a fp8` on BF16 or NVFP4 weights (FP8 activations need FP8 weights) and `--gemm-a fp4` on weights that are not NVFP4, once the checkpoint's configuration is read. FP8 activations are served from 0.4.0 K6: the session counts the W8A8 scratch in its memory plan (the codes and scales of the step's rows at the widest projection input, 1.6 MB a 128 rows for Qwen3-8B) and refuses them on BF16 weights. The FP8 KV cache is served from 0.4.0 K7: the session plans and allocates the pool in its type.

| Field | Default | Exact | What the default changes |
| --- | --- | --- | --- |
| `attention_p` | `bf16` | `f32` | Prompt rows' attention runs on the tensor cores (`attention_prefill_mma_flash`, FlashAttention-2's structure) with the softmax weights rounded to BF16 before they multiply the values, as FlashAttention and `transformers`' eager attention in BF16 do; `f32` keeps the CUDA-core kernel, weights in FP32 (`attention_prefill_tiled`). Decode rows are unchanged (FP32). A mode that loses some precision: it is held to references made with the same rounding and to tolerances derived from them beforehand by the usual method, `--exact` to the references it always had ([checks](checks.md)). Gain and quality: [kernels](kernels.md#tensor-core-prompt-attention-attention_prefill_mma_flash). |
| `kv` | `auto`: `bf16` on BF16 weights, `fp8` on FP8 and NVFP4 weights | `bf16` | `fp8` stores the keys and values as e4m3 codes with an FP32 scale per position and KV head; each value reads back as `bf16(e4m3 × scale)`, the product in FP32. |
| `gemm_a` | `auto`: `bf16` on BF16 weights, `fp8` on block-scaled FP8, `fp8-except-qkv` on per-tensor FP8, `bf16` (W4A16) on NVFP4 | `bf16` | `fp8` quantizes the GEMM's BF16 input per row and 128 values before the FP8 tensor-core product (W8A8), FP8 weights only; spelled `fp8-except-<projection>` if one projection must stay BF16. `fp4` quantizes it to NVFP4 per row and 16 values with the projection's static `input_scale` before the FP4 tensor-core product (W4A4), NVFP4 weights only. |

## Launch

How a step reaches the GPU is printed at start-up (`launch: graphs (rows 1-16 x splits 1-80, 105.0 MiB), pdl`) and on every [`torclm bench`](bench.md) line and CSV row (`graphs+pdl`). None of it changes a computed bit; each mechanism has a switch, on by default, and all off (`--enforce-eager --no-pdl`) is 0.4.0's plain loop.

- **CUDA graphs** (0.5.0): when the server starts, after the load and the memory plan, it captures one graph a decode-step shape: each row bucket up to `--max-num-seqs` (1, 2, 4, 8 by default), and from 0.7.0 the buckets up to 16 for the verify steps of speculative decoding, with each split bucket of the decode attention (1, 2, 4, ..., 64, 80 at 40,960 positions, up to 256 with YaRN): 40 graphs by default, 45 with YaRN. A step whose rows are all decode rows and fit a bucket is filled to it with padding rows (which write only two KV blocks kept beside the pool, never a request's) and replays its graph: hundreds of kernel launches become one. Any other step (prompt rows, more rows than the top bucket) launches its kernels one by one, as before. The graphs' memory is planned with the rest (`MemoryRequest::graphs`), measured once they are captured and printed on the `launch:` line. A capture the driver refuses, or graphs taking far more memory than planned (past the plan by more than the measurement's noise), turn them off for the server's life, and the line says why: `launch: eager, pdl (graphs off: <why>)`. `--enforce-eager` turns them off. How it works: [the GPU runtime](gpu-runtime.md#cuda-graphs-of-decode-steps).
- **Programmatic dependent launch** (0.5.0): the decode path's kernels (the embedding and the logit gather, the norms, the GEMV of up to 16 rows, the fused norm, RoPE and KV store, the decode attention, SwiGLU, the residual add; `torclm_kernels::pdl::PDL_KERNELS`) are launched so that each may start while the one before it finishes, and wait inside for it before touching the step's data: the launch's latency and the next kernel's ramp hide behind the previous kernel's tail. The tensor-core GEMM (prompt rows, more than 16 rows, the reproducible mode) stays plain. `--no-pdl` (on `serve`, `chat`, `bench`, `inspect` and the GPU checks) launches every kernel plainly. The contract each kernel keeps and the checks that hold it: [kernels](kernels.md#programmatic-dependent-launch).
- **No overlapped scheduling.** The host plans each step after the previous one ends. An overlapped loop (the host planning the next step while the GPU runs this one, vLLM's `--async-scheduling`) was measured before it was built: with graphs and PDL on, the host work it could hide is 0.05 to 0.10 ms a step, under 0.2 % of a decode step, so 0.5.0 does not have one. Most of the host's time at a step's boundary is sampling, which only a sampler on the GPU would let the next step overlap. `--async-scheduling` and `--no-async-scheduling` are accepted and change nothing.

## Speculative decoding

Off unless `--speculative-config` is given (`serve`, `chat`, `bench`). Two methods, as in vLLM: EAGLE-3 draft heads (`eagle3`, [below](#the-eagle-3-drafter)) and n-gram drafts (prompt lookup): `{"method": "ngram", "num_speculative_tokens": k, "prompt_lookup_min": 2, "prompt_lookup_max": 4}`. Before a decode step, the engine looks for the last n ids of the request (n from `prompt_lookup_max` down to `prompt_lookup_min`) at their latest earlier place in the prompt and the reply, and takes the up to k ids that followed there as drafts; the step computes the last id and the drafts as consecutive decode rows of the request (the [verify step](gpu-runtime.md#cuda-graphs-of-decode-steps)), keeps the drafts the model agrees with (its greedy choices, or the rejection sampler's test for a sampled request), and adds the model's next id. A step can so give up to k + 1 ids for about the time of one. Where the reply copies its prompt (editing code, extracting fields) that is a large gain; in free text a match rarely predicts, so after a step whose drafts were all rejected, no draft is made until a match of at least 3 ids.

- **Keys.** `method` (`ngram` or `eagle3`), `model` (`eagle3`: the drafter's folder or hub id, required), `num_speculative_tokens` (1 to 15: k + 1 rows of a request fit the 16 rows the decode kernels take), `draft_weights` (0.8.0, `eagle3` only: `"fp8"`, the default, or `"bf16"`, 0.7.0's drafter; [below](#fp8-drafter-weights)), `prompt_lookup_min` and `prompt_lookup_max` (at least 1, min not above max; defaults 2 and 4, where vLLM defaults both to 5). Any other key, a key of the other method, or a value out of range is refused, naming the key. Nothing is downloaded.
- **Which requests.** Every request, greedy or sampled, alone or several at once, except those that want something per row (log-probabilities, captured logits, forced ids), which decode one id a step beside the others. A greedy reply is the plain decoder's alone, id for id, by construction (each kept draft is the model's own greedy choice). A reply ends where the plain decoder ends (end-of-sequence id, `max_tokens`, a stop string, the context or the pool). Drafts are clamped first so no row reaches a position plain decoding would not compute and no id is emitted past `max_tokens`.
- **Sampled requests** (0.7.0 V8) go through the standard rejection sampler of speculative decoding (Leviathan et al. 2023, Chen et al. 2023): a draft `d` from the drafter's distribution `q` is kept with probability `min(1, p(d) / q(d))`, and at the first rejection the id is drawn from `max(0, p − q)` normalized, which keeps the target's distribution `p` whatever the drafts. `p` at each verify row is exactly what the plain sampler draws from (penalties with the reply's counts as they would be after the drafts before it, then top-k, temperature, top-p), so every sampling setting the API takes is covered. An n-gram draft is a point mass (`q(d) = 1`): it is kept with probability `p(d)`, and the engine realizes that test with the plain sampler's own keyed draw at that position (keep `d` when the draw is `d`, else emit the draw, which then follows the residual). So a seeded sampled request gives the plain reply for that seed, id for id, where the verify rows' logits are the decode rows' (the decode kernels give each row its bits alone), and the same reply every run whatever k or the steps; checked on the CPU against known distributions (a chi-square over 10^6 draws, planted faults caught) and end to end on token frequencies over seeds (`spec_sampled_frequencies`, [checks](checks.md)).
- **Several requests.** A step holds at most 16 decode rows, so every row stays on the decode kernels that give it the bits it gets alone. Each speculating request takes 1 + k rows; when they would pass 16 (with one row for each decoding request that does not speculate), k shrinks: the rows left after one each are shared evenly, the remainder going to the requests whose last verify kept the most drafts, so k shrinks first where drafts are rejected. With k = 8 asked: 1 request 8, 2 requests 7 each, 4 requests 3 each, 8 requests 1 each. A request's drafts never wait on another's: all are verified in the step they were drafted for.
- **Prompts beside speculation.** A step of more than 16 rows leaves those decode kernels, so a speculating request never shares a step with a prompt chunk. While one decodes and a prompt waits or prefills, steps take turns: a decode step (every decoding request, drafts verified, no prompt), then a prompt step (the chunks, the admissions and the requests that do not speculate). A prompt's first token so takes about twice as many steps while others speculate, and speculating requests lose one step in two while a prompt prefills. Without speculation, a decoding request shares steps with prompts as before, and its logits can depend on them (within the oracle rule). A prompt of 16 tokens or fewer is itself computed on the decode kernels when alone and on the GEMM beside others, so its own first token can differ in the last bits.
- **Preemption.** A preempted speculating request recomputes its prompt and kept ids, as any request; its drafts are dropped. By default, recomputed rows run on the GEMM and decode rows on the decode kernels, so the reply after a resume is held to the oracle rule, as without speculation; with `--reproducible` it is the same id for id (`spec_preempted_request_resumes_identically`).
- **What it costs.** Nothing with speculation off. A rejected draft's K and V are written and later overwritten; they are never in a block the prefix cache names (only whole prompt blocks are named).
- **What it reports.** The start-up line `speculative: ngram k=8 (2-4)` (or `speculative: off`); each request's log line ends with `spec_drafted=… spec_accepted=… spec_steps=…` when it speculated. The OpenAI API is unchanged. `torclm bench`'s reply workloads print and record the acceptance ([measuring speed](bench.md#the-workloads)).
- **When it helps, and when it does not.** Speculation pays where the reply repeats something the drafter can see. Measured on one request alone at k 4 and 8 (0.7.0 V6 and V7, each against the same build with speculation off, A-B-B-A, greedy): on NVFP4 weights, editing code 3.21 and 4.21 times the plain speed, extracting fields as JSON 1.81 and 1.92 times; on FP8, 2.96 and 3.43 times, and 1.70 and 1.67 times. Four code-editing requests together, 2.63 times in total (k is capped at 3 by the 16-row budget). **Free text gains nothing with n-gram drafts**: a match rarely predicts the next ids, acceptance sits at 6 to 9 %, and the speed stays within 1 % of plain decoding (the back-off after a rejected step is what holds it there). **Sampled requests gain less**: at Qwen3's default sampling the n-gram drafts were kept 20 % of the time at k 4 on NVFP4 and 18 % on FP8, which gave +6.0 % and +2.9 % on a chat reply (+5.8 % and +0.8 % at k 8; 0.7.0 V8), because a draft is kept only when the plain sampler's own draw equals it. EAGLE-3 is the method for chat and free text ([below](#the-eagle-3-drafter)). A request that sets log-probabilities, captured logits or forced ids decodes without drafts. With speculation off, the scheduler and its steps are unchanged, and V11's check of speed against the build before it (b1 and b8 short prompts and chat, on both checkpoints) found every line within 0.25 %.
- **When a stop string ends the reply.** The server sends the reply as soon as the stop string completes and cancels the request; the engine may already have computed ids past it in the same step. The log line waits for the engine's end of the request and counts the ids the reply kept only: drafts checked and kept at those positions, and the steps that gave one of them (so the kept drafts never exceed the drafts checked, nor the steps the ids). A streamed reply's `[DONE]` is sent first; its connection closes once the counts arrive (one engine step at most). Until 0.7.0 that line carried no `spec_…` counts.

### The EAGLE-3 drafter

`{"method": "eagle3", "model": "<folder or hub id>", "num_speculative_tokens": 3}` drafts with an EAGLE-3 draft head (Li et al. 2025) beside the model: one decoder layer that reads three of the target's hidden rows for each position, so its drafts follow the reply where an n-gram finds nothing to copy (chat, free text). `torclm load <target> --speculative-config '<json>'` checks and loads it alone and prints how far `MemAvailable` fell against the bytes planned.

- **How it drafts.** Every step of the target copies the residual stream entering layers 2, 18 and 33 of each of its rows into a fixed buffer (copy kernels inside the step, graphed with it; nothing else changes, and nothing at all with speculation off). Before the next step, the head runs over the rows the step kept for each speculating request (a prompt chunk, a decode row, a verify step's kept drafts), each with the id that follows it, and writes its own KV cache: the draft prefill is this catch-up over the prompt's chunks. The head's last row gives the first draft; once the step is planned, each further draft is one more row of the head at the next position, fed with the head's own output (the drafter's row instead of the target's, as vLLM's proposer does), k − 1 passes for k drafts, every speculating request in each pass. Greedy drafts (the head's argmax mapped by `d2t`); a sampled request's drafts are point masses for the rejection sampler, as n-gram drafts are, so the target's distribution is kept (the head's own distribution as `q` was tried in 0.8.0 as the drafts' distribution and no variant beat the point mass on both checkpoints, so it is not used). The head runs on the engine's kernels (the BF16 decode kernels for its products, the fast norms and attention), in passes of up to 512 rows. The catch-up passes run eagerly, one host read of the draft ids each. The chain's passes run eagerly too, one host read each; their index lists are staged into fixed buffers instead of fresh uploads, and a pass keeps its rows' outputs with one gather (0.8.0). A graphed chain was built and checked equal to the eager one, id for id (`eagle3_chain_graphed_equals_eager`), but measured slower on Qwen3-8B-FP8 and level on NVFP4 (two graphed passes 6.62 ms against 6.30 eager, and 6.49 against 6.53), so it is off in serving and reserves no memory.
- **Its KV cache** is a pool of its own, BF16 whatever the target's pool (the head's keys take no per-head norm, so the target's fused FP8 store does not apply), with the target pool's slots: a request's block table names its draft slots too, and the catch-up after a verify step overwrites a rejected draft's slots, as the next step overwrites the target's. A prefix-cache hit skips the head's rows too; the drafts after it read the draft KV the first request wrote, whose last position of each block saw that request's next id (the reply cannot change, only how many drafts are kept). This is still so in 0.8.0: recomputing that one row would need the target's aux rows at a cached position, which the target does not compute again (and must not rewrite in a shared block).
- **Memory.** Counted by the start-up plan before anything loads: the head's weights (0.80 GB with the target's embedding table in BF16, 0.40 GB with FP8 projections, the default; below), its KV pool (one BF16 layer set: 1/36 of a BF16 target pool, 1/18 of an FP8 one, at every slot), the aux rows (3 × the step's rows × hidden, BF16: 96 MiB at 4,096 rows) and the head's pass buffers, index inputs and RoPE table (about 140 MiB). The KV pool `--kv-cache-memory-bytes` asks for is the target's; the drafter's comes on top.
- **Speed.** Measured with k 3 on one chat request, speculation off against EAGLE-3 (0.7.0 V11, A-B-B-A, `chat` and `free-text` workloads, 512 ids): Qwen3-8B-FP8 27.74 to 43.26 tokens/s (+56 %) and 27.48 to 44.46 (+62 %), NVFP4 39.53 to 53.60 (+36 %) and 39.72 to 57.34 (+44 %), 2.0 to 2.2 ids a step. The greedy reply is the plain decoder's id for id (`spec_greedy_identical_eagle3`). The head's pass takes 3.2 to 3.5 ms (0.8.0; 3.6 ms in 0.7.0), near the 2.8 to 2.9 ms its 698 MB of BF16 weights take at the streaming ceiling, three passes a step at k 3; lighter weights were the lever left (FP8 drafter weights, [below](#fp8-drafter-weights), halve them, and are the default since 0.8.0).
- **Sampled requests** draft the head's most likely id, taken as a point mass for the rejection sampler (the head's own distribution was tried in 0.8.0 and did not do better on both checkpoints, so it is not used), so the target's distribution is kept and acceptance is lower than for a greedy request.
- **FP8 drafter weights** (0.8.0, the default) <a id="fp8-drafter-weights"></a>: By default (`"draft_weights": "fp8"`) the engine quantizes the head's nine projections (`fc`, q/k/v, o, gate/up/down and the 32,000-row head) at load to FP8 E4M3 with one scale per 128 × 128 block (the block's largest magnitude over 448, rounded to nearest even and saturated; a non-finite weight refuses the drafter, naming the tensor), which takes about 6 s at load. They run on the FP8 tensor-core kernel with BF16 activations; the norms stay BF16 and the embedding table is the target's. The drafter's weights take 0.40 GB instead of 0.80 GB and a draft pass 1.5 to 1.7 ms instead of 3.2 to 3.5. The target's logits are untouched, so a greedy reply keeps its ids, and the tokens a step were the BF16 drafter's within 0.06 on every line measured. It is refused with `method: "ngram"`, and any value other than `"bf16"` or `"fp8"` is refused naming the key (exit 64). It is the default since the 0.8.0 measurement (EAGLE-3 chat against 0.7.0: NVFP4 +19 %, Qwen FP8 +16 %); `"draft_weights": "bf16"` restores 0.7.0's drafter. It is allowed under `--exact` (the drafter never changes the target's bits). Receipts: [measuring speed](bench.md) and the [changelog](../CHANGELOG.md).
- **The draft chain runs eagerly, and its limit** (0.8.0). A graphed chain of draft passes was built and checked equal to the eager one, but it was slower on Qwen3-8B-FP8 and level on NVFP4, so it exists only behind a check-only switch and takes no memory in serving. The drafts after a prefix-cache hit still read the draft KV that the first request wrote at the hit's last block position (acceptance only; the reply cannot change). Recomputing that row would need the target's aux rows at a cached position, which the target does not compute again, so this limit stays in 0.8.0.
- **`--gpu-memory-utilization`** counts the drafter: its weights, aux rows, pass buffers and its KV layer come off the share before the target's pool is sized. With `--kv-cache-memory-bytes`, the drafter's pool comes on top of the bytes asked for.
- **Its own aux layers.** A drafter whose `config.json` names other target layers (`eagle_aux_hidden_state_layer_ids`, vLLM's key, in `eagle_config`, at the top level or in the layer's config) is refused: TorcLM reads `(2, L/2, L-3)`.
- **Which drafter.** From the hub, only [`RedHatAI/Qwen3-8B-speculator.eagle3`](https://huggingface.co/RedHatAI/Qwen3-8B-speculator.eagle3) (Apache-2.0, trained for `Qwen/Qwen3-8B`), always at revision `1bd6def50bb39f63760358017b4ce070929a5fb7` (whatever `--revision` says, which is the target's), its `model.safetensors` held to SHA-256 `ca1fa9bba3eaa6a42848d6f7aede55ec0cc3a72e23381ee58afb8d594917a69a`; only `config.json` and the safetensors file are downloaded, and nothing from the repository is run. Another hub id is refused; another drafter is given as a folder, and its SHA-256 is printed.
- **What is refused**, before anything is allocated, with the reason: a folder holding a pickle file (`*.bin`, `*.pt`, `*.pth`, `*.pkl`) instead of `model.safetensors`, a sharded drafter, the pinned drafter with another SHA-256, a configuration other than speculators' `eagle3` layout (one layer, SiLU, no biases, no RoPE scaling, the norm before the residual), a drafter built for another hidden size or vocabulary, a missing, extra or misshapen tensor (`d2t` included), and a `d2t` that maps a draft id outside the target's vocabulary. Each refusal exits 1, like a failure to open the model; a drafter folder holding a pickle exits 1 as a model folder holding one does (a wrong `--speculative-config` itself is a wrong command line, exit 64).
- **The layout** for Qwen3-8B: `fc` 12,288 → 4,096 over the residual stream entering target layers 2, 18 and 33 (vLLM's `(2, L/2, L-3)`), `q`/`k`/`v` reading 8,192 values (the folded row and the token's embedding), a 32,000-row head and `d2t` mapping it to the target's ids.
- **Memory.** The file is 2.04 GB in BF16, of which 1.24 GB is an embedding table: the target's times a constant (about 0.877 in every row, cosine 0.999997; not the same bits), which the drafter only reads through its input RMSNorm, where a constant scale cancels. So when the target's table is BF16 of the same shape (every Qwen3-8B checkpoint TorcLM serves), the drafter uses it instead and takes 0.80 GB; its normalized inputs then differ from its own table's by BF16 rounding only, which cannot change the target's reply, only how many drafts are kept.

## The reproducible mode

`--reproducible` sends every projection to the tensor-core GEMM, whose bits for a row do not depend on the rows beside it. Then a request gives the same ids and logits alone, beside others, and preempted then resumed, bit for bit (checked by E4). By default, projections of 1 to 16 rows (the step's rows; for `lm_head`, the rows whose logits are wanted) run on the GEMV kernels (one row on `gemv_reference`, 2 to 16 rows on `gemv_rows`, whatever the rows are: decode rows, a short prompt, a small mixed step) and longer steps on the GEMM, which adds in another order; so a request's answer beside others is held to the oracle rule rather than to the bit. The mode costs 18 to 21 % of batch-1 decode speed (measured, [checks](checks.md)).
