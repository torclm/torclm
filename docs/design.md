# TorcLM: design overview

This is the public overview of the design. It says what TorcLM is for, how it is organised and why. Each subsystem gets its own short note in `docs/` as it is built: [GPU runtime](gpu-runtime.md), [checkpoints](checkpoints.md), [tokenizer and template](tokenizer-and-template.md), [checks](checks.md), [kernels](kernels.md), the first model family, [Qwen3](qwen3.md), and [serving](serving.md) exist today. Where this page and a note disagree, the note is newer.

## 1. Intent

TorcLM is an open-source LLM inference engine written in Rust, GPU kernels included, for one kind of machine: the NVIDIA DGX Spark and other GB10 systems. It serves local models of the 8 to 35 billion parameter class to one person and a few agents, through the APIs coding agents already speak.

It is built step by step, in public, by AI agents under a human maintainer's direction. "Designed for humans" is a requirement: a person must be able to read how any part works.

## 2. Goals and non-goals

**Goals**

1. Correct output first, at checkpoint precision, checked against independent references.
2. Speed on GB10: plain decoding at 85 % or more of the measured streaming ceiling of the machine, and drafters on by default.
3. One person plus a few agents: one to about eight concurrent requests, continuous batching, shared prefixes, chunked prefill, fair queueing. Extra requests wait; they are never refused.
4. Adding a model family is a contained piece of work in one folder.
5. Every subsystem can be explained in a few pages, and a readable reference path sits beside each fast one.
6. A premium open-source project from its first public commit.

**Non-goals for 1.0**: other GPUs or architectures than `sm_121`; Windows or WSL2; offloading experts or layers to RAM or SSD; more than one node; vision (planned for 1.1), audio, LoRA, embeddings; serving many users; training.

**Failure, even if it works**: fast but flaky; a black box nobody can explain; lossy shortcuts on by default without a published quality test; numbers without receipts; growth by flags or by mega-files; private information in public.

## 3. Constraints

- **Hardware.** GB10 has compute capability 12.1. Its tensor-core path is warp-level `mma.sync`, with block-scaled forms for FP4 and FP8; there is no `wgmma` and no `tcgen05`. Kernels are built for `sm_121a`. Memory is unified LPDDR5x at about 273 GB/s, so decoding is bound by the bytes it reads.
- **GB10 traps, turned into day-one tests.** A host-to-device copy from pageable memory can report done before the bytes land, so every copy synchronizes before its data is used. `cudaMemGetInfo` misreports free memory, so memory is planned from `/proc/meminfo`.
- **Driver.** The supported driver is R580 (CUDA 13.0) and newer. Some drivers before CUDA 13.1 are reported to corrupt addresses in kernels they compile from PTX on GB10. TorcLM therefore ships kernels compiled ahead of time to cubins and never relies on PTX JIT.
- **Toolchain.** Rust 1.99.1 with `RUSTC_BOOTSTRAP=1` through `cargo-oxide`, a pinned NVIDIA cuda-rust revision, LLVM 21, CUDA 13.5, all in a container image pinned by digest. Expect a cuda-oxide migration with each minor release.
- **Libraries.** axum, Hugging Face `tokenizers`, minijinja, safetensors, `cuda-core`, llguidance. No cuBLAS or CUTLASS at run time; they are benchmark baselines only.
- **No copied code** from other engines. Ideas are credited in [CREDITS.md](../CREDITS.md).

## 4. How a model is expressed

Three approaches were considered:

- **A. A shared core plus one hand-written module per model family (chosen).** Each family writes its forward pass explicitly from shared blocks; a script forbids model names in the core. It is the most readable per model, and a new family is real code.
- **B. Generic blocks assembled from configuration.** Cheap for similar models, but special cases pile up in generic code and files grow very large.
- **C. Models as data, compiled into a plan.** The most general, and a compiler project with a much later first token.

## 5. Architecture

### 5.1 Process model

One OS process. An async HTTP layer (tokio and axum) receives requests, applies the chat template, tokenizes, and sends them over a bounded channel to **one engine thread** that owns the GPU. That thread runs a synchronous **step loop**: schedule, build the step batch, run the forward pass, sample, verify drafts, advance grammars, send tokens back. Detokenizing and streaming happen on the async side.

The first loop is plain and readable. Overlapping CPU planning of the next step with GPU work on the current one comes later, behind one switch, tested against the first.

As built in M3 ([serving](serving.md)): the engine thread (`torclm_engine::spawn`) opens the device and the model itself, so nothing CUDA crosses a thread, and takes messages from a bounded control channel (64) between steps, blocking only when idle; a cancel or a shutdown falls back to an unbounded channel when the control channel is full, so neither is ever lost. Each request has its own unbounded events channel back to its reply. A step is: drop the requests whose client is gone, `schedule`, `build_batch`, upload the batch into preallocated buffers (two sets used in turn, no allocation per step), the forward pass, the logits of the rows that want them back to the host, the next ids sampled on the CPU, the stops. Grammars and drafters are later milestones; the detokenizer, stop strings and streaming are on the async side, as planned.

**Which kernel a projection runs on** is chosen in one place, `blocks::linear`, by the number of rows the projection gets (the step's rows; for `lm_head`, the rows whose logits are wanted) and the mode, never by the kind of row. In the default mode a step of 1 row goes to the decode GEMV (`gemv_reference`), a step of 2 to 16 rows to `gemv_rows`, more rows to the tensor-core GEMM (`gemm_mma`). "Decode batch" is the common case of a 2-to-16-row step, not a condition: a short prompt alone (2 to 16 tokens) and a small mixed step (a few decode rows beside a short chunk) take `gemv_rows` too. `gemv_rows` gives each row exactly the bits `gemv_reference` gives that row alone, so the route moves no row's result between one row and sixteen; the oracle verdict and the equality checks E1 to E8 pass with it (E1 in both modes, E4 in the reproducible mode, the others in the default mode). Under `--reproducible` every projection goes to the tensor-core GEMM, whatever the row count, which is what makes concurrent equal solo bit for bit; that mode is unchanged. The attention kernels, by contrast, are chosen by row kind (prompt rows to the tiled prefill kernel, decode rows to the split decode kernel), never by row count.

### 5.2 Workspace

Names are indicative. Today the workspace holds `torclm-kernels`, `torclm-gpu`, `torclm-gpu-checks`, `torclm-model`, `models/qwen3` and the registry `models/families`, `torclm-engine`, `torclm-api`, `torclm-cli` and `xtask`. Of these, `torclm-gpu-checks` runs the GPU checks, and two library crates hold what the checks compare against: `torclm-reference` (float64 references of the kernels and the one comparator) and `torclm-oracle` (the oracle files and the comparison rule, read through one tolerances reader that refuses tolerances derived for another reference); the rest arrives with its milestone. M3 added `torclm-cache` and `torclm-server`. The last column says what is built as of M3.

| Crate | Holds | Knows models? | Built (M3) |
| --- | --- | --- | --- |
| `torclm-kernels` | Device code, one module per operation (GEMV, GEMM, attention, norms, RoPE, sampling and so on), each with a readable reference kernel and a fast one sharing `#[inline(always)]` cores. One small module wraps the NVFP4 `mma.sync` instructions in inline PTX, the only inline assembly. | No | The streaming probes and the ceiling measurement; reference kernels for embedding, residual add, SwiGLU, RMSNorm, RoPE with the paged KV-cache write, attention, the GEMM and the decode GEMV; the fast kernels: the tensor-core GEMM (`gemm_mma`), the decode GEMV over 2 to 16 rows (`gemv_rows`), tiled prefill attention and split decode attention ([note](kernels.md)) |
| `torclm-gpu` | Runtime over `cuda-core`: device and context, memory budget, arenas, streams, events, CUDA graphs, launch helpers with checked launch contracts | No | Device check, memory plan with the CUDA allocation probe, arena, synchronized and segmented copies, reusable upload buffers, kernel resource read-back; one stream; no graphs yet ([note](gpu-runtime.md)) |
| `torclm-gpu-checks` | The checks that need a GPU, run by `cargo xtask gpu-checks` | No | Copies, loading, every kernel against float64 with planted faults, resource gate, each family's checks, the oracle comparison ([note](checks.md)) |
| `torclm-cache` | One byte pool; per-layer-type state managers (full attention, sliding window, recurrent state); paged blocks; prefix cache; draft slots and rollback | No | The block pool with reference counts and block tables of the paged KV pool ([note](serving.md#paged-kv)); the prefix cache: full blocks named by a SHA-256 chain, an LRU of cached blocks in the same pool, on by default ([note](serving.md#the-prefix-cache)); recurrent state and draft slots later |
| `torclm-model` | The `Family` interface, the step batch, shared forward blocks, safetensors loading | No | Safetensors checkpoints ([note](checkpoints.md)); the `Family` and `Forward` interfaces, the step batch of several requests with their block tables, the paged KV pool, the workspace and the batch upload, the shared blocks and the memory plan |
| `models/<family>` | One folder per family: config, weight map, forward pass, its own fused kernels, its parsers | Yes, only its own | `qwen3` ([note](qwen3.md)), and the registry that picks a family from `config.json` |
| `torclm-engine` | Requests, scheduler, step loop, sampler, speculative decoding, grammar driving | No | The engine thread and its handle, the scheduler (one budget, chunked prefill, preemption by recompute), the keyed CPU sampler, stops and cancellation, the loaded model behind one `Step` interface; M2's single-request loop and teacher-forced scoring for the checks ([note](serving.md)) |
| `torclm-api` | OpenAI Chat Completions and Responses, Anthropic Messages, streaming, tool-call and reasoning parsers | No | Tokenizer and chat template ([note](tokenizer-and-template.md)); OpenAI Chat Completions types and validation, streaming text, stop strings ([note](serving.md#the-api-and-its-limits)) |
| `torclm-cli` | The `torclm` command: `serve`, `chat`, `bench`, `check` | No | `check`, `inspect`, `load`, `tokenize`, `chat` and `serve`; `bench` comes later |
| `torclm-server` | The HTTP layer: axum routes, server-sent events, cancellation on disconnect, the key and `Host` checks, body limits | No | Chat Completions, models, health ([note](serving.md)) |
| `xtask` | Rule checks, oracle generation, benchmark runs and receipts, the resource gate | n/a | `rules` and `gpu-checks`; the resource pins are checked by the GPU checks |

Scripts enforce the layering in CI: no model name outside `models/`; no `unsafe` outside `torclm-kernels` and `torclm-gpu`; no environment-variable reads outside one config module; at most 600 lines per `.rs` file (tests and generated files excepted); kernel names prefixed by their module.

### 5.3 The model family interface

A family declares, at load time: its configuration, its weight layout, **its per-layer state** (full-attention KV, sliding-window KV with its window, recurrent state with its shapes, or none), its draft heads if any, and its parsers. The engine never branches on the family. It allocates what the declaration asks for and calls the family's forward pass with a **step batch**: a list of rows, each tagged with its request, its position and its kind (prompt chunk, decode token, draft row). Batching several conversations and verifying a draft window are the same operation. A test checks that a row's output never depends on the other rows.

A looped model needs one more kind of state: scratch carried across passes within a single step. A family declares it. This is confirmed against the model's reference code when that model is built.

As built in M2 (`crates/torclm-model/src/family.rs`, `batch.rs`): a `Family` gives its `ModelShape`, its `StateSpec` (one entry per layer; Qwen3 declares full-attention KV in every layer), `check_weights` (headers only, before any allocation) and `bind`, which turns the loaded weights into a `Forward`. A `Forward` has three parts, `embed`, `layers` over a range of layers, and `head`, so a check can stop after any layer and a later pipeline split can cut between layers. A step is a `StepBatch` of rows (request, position, token, kind `Prompt` or `Decode`) and the indices of the rows whose logits are wanted, at most 64. The family receives each layer's KV as an opaque handle, so paged blocks (M3) change the cache, not the family. In M2 a batch held one request with consecutive positions; M3 relaxed the batch check: a batch now holds rows of several requests, each with its block table (`StepBatch::with_tables`), each request's rows consecutive. Draft heads, parsers and the batch-isolation test come with the features that need them. The shared `linear` block (M3) puts every projection of more than 16 rows, and under the reproducible mode every projection, on the tensor-core GEMM (§5.1 says which kernel takes which step), which needs each projection's input width (the hidden and intermediate sizes, and the attention output width) to be a multiple of 32; the decode GEMV kernels (one row, and 2 to 16 rows) need a multiple of 8. `check_linear` checks only the 8 (it does not know the route), so a family with a width that is a multiple of 8 but not of 32 gets a `KernelLaunch` refusal on its first prompt; every family so far (Qwen3-8B: 4,096 and 12,288; the tiny check model: 512 and 1,024) meets the 32.

### 5.4 Memory on unified memory

- **Budget at start-up.** Implemented in M1 (`torclm-gpu`, [note](gpu-runtime.md)): the plan reads `MemAvailable`, subtracts a host reserve (8 GiB by default, `TORCLM_HOST_RESERVE_GIB` to change it) and compares the request with what is left; if the model does not fit, it refuses before loading and says what is missing. `cudaMemGetInfo` is printed, labelled unreliable, and never planned from. Added in M3: the plan is made from the smaller of that figure and what the CUDA driver actually hands out, measured by a probe allocation (in chunks of 1 GiB, all given back) before anything loads; the request counts the weights, the KV pool, the workspace for a full step and the RoPE table; `torclm serve` prints the plan at start-up (weights, pool, workspace, total, `MemAvailable`, the reserve, the probe, what is usable). Qwen3-8B at `serve`'s defaults asks about 36 GB. Still to come: prefix-cache snapshots, recurrent state, draft slots and graph workspace in the same budget, and a cap that simulates memory sizes of 32 and 64 GB.
- **Weights** live in device memory. In M1 they are copied at load, in chunks of at most 256 MiB, from the safetensors files into one pinned staging buffer (plain reads, not memory maps), synchronizing after each chunk and telling the kernel it may drop the file's pages behind the copy so RAM never holds them twice.
- **Arenas** are allocated at load, never inside a captured step. M1 has one arena, one allocation, with 256-byte-aligned named regions. All host-to-device copies go through the synchronized copy functions that enforce the GB10 copy rule.
- **Pools** (KV blocks, recurrent-state slots, draft slots) get a fixed capacity at start-up. In M3 the KV pool is one key and one value buffer per layer, in blocks of 16 token slots (18 GiB by default, `--kv-cache-memory-bytes`: 131,072 tokens for Qwen3-8B), handed out by `torclm-cache`'s allocator; the step's block tables are uploaded with its batch, into buffers allocated once and reused ([serving](serving.md#paged-kv)). Kernels reach them through device-side block and slot tables, so captured CUDA graphs stay valid. Resizing happens only between steps and re-captures the graphs.

### 5.5 State and caches

- **Full-attention KV** uses paged blocks.
- **Prefix cache**: a hash chain over full blocks (parent hash, tokens, extra keys such as a cache salt), with an LRU free queue. It is simpler than a radix tree and gives the same results.
- **Recurrent state** (Gated DeltaNet): one running state per request in a slot pool, addressed by a slot table so kernels work in place. For prefix reuse, snapshots are published at fixed block-aligned positions and found by a right-to-left scan; prefill chunks are cut on that grid.
- **After rejected drafts**, hybrid models verify chains only. The first implementation keeps `k+1` state slots for the verify window and continues from the accepted one. A measured alternative records the per-step inputs and folds the accepted prefix in closed form, which uses less memory. Both sit behind one named switch, and the memory cost is budgeted explicitly.
- **Reuse safety**: a test that a reused slot and a restored prefix start recurrent state correctly.

### 5.6 Scheduler

One token budget per step, with no separate prefill and decode phases. Each request has a count of computed tokens. Running requests are served first, then waiting ones. A long prompt advances in capped chunks, unless it is alone. Waiting requests are ordered by longest cached prefix, with aging so none starves, and two waiting requests that share an uncached prefix are staggered so the second hits the cache. When memory runs short, the last admitted request is preempted by recompute and goes back to the front of the queue. Requests beyond capacity wait. The whole scheduler is meant to fit in a few hundred lines.

As built in M3 (`crates/torclm-engine/src/scheduler.rs`, about 300 lines, [serving](serving.md#the-scheduler)): one budget of 2,048 rows a step; decoding requests first, then prefill chunks, each in admission order, then waiting requests admitted first come first served while fewer than 8 run; a chunk is capped at 512 rows while another request runs, uncapped alone; blocks allocated on demand for exactly the rows a step computes; admission never preempts, and a step that preempted admits nobody; the last admitted request is preempted by recompute and goes back to the front of the queue. Since the prefix cache (5 December), admission looks the prompt up first and starts the request after its hit ([serving](serving.md#the-prefix-cache)); the waiting queue stays first come, first served: longest-prefix ordering, aging and staggering are left until measurements ask for them.

### 5.7 Sampling, grammars, drafters

- **Sampling** runs on the GPU: temperature, top-p, top-k, min-p, penalties, seed, logprobs, stop strings. As built in M3 it runs on the CPU, one row of logits at a time, with temperature, top-k, top-p and a seed, defaulting to the checkpoint's `generation_config.json`; temperature 0 is the oracle's greedy path. The draw is an exponential race over Philox 4x32-10 numbers keyed by (seed, position, token id), the shape the GPU sampler (M4) will compute in parallel; top-k up to 64 is kept in one pass, larger `k` by a selection. Stop strings are matched on the text by the server. Random draws are keyed by (seed, position, token id), so that three equalities can be tested: **drafted equals plain, concurrent equals solo, resumed equals fresh**. They hold bit for bit in a named `--reproducible` mode, and on the default exact path they are held to the oracle's tolerances and a looser check (same top-1 except on recorded near-ties). The cost of the reproducible mode is published.
- **Grammars** use llguidance, called from Rust on the engine thread: sample, validate, compute the mask only on a miss, apply it as a GPU bitmask. Constraints start after the reasoning-end token.
- **Drafters**: a DFlash2 block drafter and, for one family, its built-in drafter head. Chains are verified first; a candidate tree is a later, named step for models with full attention only.

### 5.8 Kernels

- Kernels are written in Rust with cuda-oxide and compiled ahead of time to cubins. Inline PTX appears only in the small FP4 module. CUDA C++ is allowed only by documented exception: a missing hardware feature, a blocking compiler bug, or a measured gap of about 5 % on a kernel that matters end to end. It then sits behind the same Rust interface.
- Every kernel ships with: a readable reference kernel or CPU path; a test against a float64 reference, with planted faults that must fail; a micro-benchmark against its roofline; an entry in the resource gate; and a short note.
- Programmatic dependent launch is on by default; CUDA graphs cover decode steps by batch-size bucket, then verify windows.
- Lossy options (FP8 KV cache, FP8 or FP4 prefill math, a lazy output head, block verification and so on) are fields of one typed configuration per model, each with a recorded default and its measured gain and quality change. The active set prints at start-up, benchmarks mark lossy runs, and `--exact` turns them all off.

## 6. Correctness

- **Model oracle** per checkpoint: a fixed prompt set, with greedy continuations and top logprobs from Hugging Face transformers at BF16 (or the reference implementation the model's authors publish), generated offline in a pinned container and stored per checkpoint revision, never overwritten. For a quantized checkpoint, the reference is the same checkpoint dequantized to BF16. Checks are first-token match, top-k logprob overlap and negative log-likelihood, and they are never loosened to pass.
- **Kernel tests** as in 5.8, plus graph capture and replay with changed inputs, and compute-sanitizer before each release.
- **Engine tests**: the three equalities, batch isolation, prefix-cache restore equals recompute, preemption equals uninterrupted, recurrent state reset.
- **Lossy switches** each have a recorded quality bound (top-1 agreement, KL divergence). Only switches that pass the published quality test enter the default profile.
- **Where tests run**: CPU tests on GitHub for every pull request; GPU tests on maintainers' hardware, on a reviewed commit, with results attached to the pull request. There is no self-hosted runner.

## 7. Measurement

Benchmarks support the text; they do not replace it. Every published number has a receipt: commit, container digest, checkpoint revision, exact command, machine state, warm-up, medians with ranges, token hashes. Few-percent claims use A-B-B-A alternation, and every decode number sits beside its bandwidth floor. The "ceiling" for the 85 % target is the best streaming figure the engine's own benchmark measures on the day. Comparisons with other engines give them a fair setup and say what differs.

## 8. Open-source setup

Apache-2.0 with DCO sign-off. A README, `CONTRIBUTING.md` with "what every change must include", `SECURITY.md`, a code of conduct, a short `AGENTS.md`, `CREDITS.md`, this overview and one note per subsystem, a roadmap, and CI (format, lints, CPU tests, the rule scripts, cargo-deny for licences and advisories, a secret scan over the whole history). Releases will be tags with notes and an aarch64 binary carrying its cubins.

## 9. Models and checkpoints

Each model pins one repository and revision at its milestone. The exact path for a quantized checkpoint uses the weights as stored with activations in BF16; FP4 or FP8 activations on the tensor cores are lossy switches with their quality test. Model order is Qwen3-8B, Qwen3.8-27B, Inkling 2 Mini. Drafter weights are not shipped: users download them as they do the model, and each weight's licence is recorded on the model's page.

Two nodes later means pipeline parallelism first: a family's forward pass takes a layer range and a hidden state in and out from the start, so the least invasive form stays open.
