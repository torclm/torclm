<p align="center">
  <img src="docs/assets/torclm-banner.png" width="100%" alt="TorcLM: Tokens On Rust and CUDA, for language models. A blueprint drawing of a field of tiles, one tile lifted out in amber.">
</p>

# TorcLM

**Tokens On Rust and CUDA, for language models.** A Rust and CUDA inference engine for local AI on DGX Spark.

## Status

Pre-alpha. Release 0.4.0 adds an FP8 KV cache and FP8 activations for prompts on Qwen3-8B's FP8 checkpoints; release 0.3.0 was M4's second step, Qwen3-8B with FP8 weights (M4b), release 0.2.0 its first, Qwen3-8B in BF16, faster (M4a), and release 0.1.0 was M3, serving ([changelog](CHANGELOG.md)). `torclm serve` loads Qwen3-8B once and answers OpenAI's Chat Completions API, streamed or not, for one person and a few agents at once: requests share every GPU step (continuous batching), long prompts are cut into chunks so the others keep talking, the KV cache is paged, a client that goes away stops costing anything within one step, and requests beyond capacity wait instead of being refused. Answers are held to the comparison with Hugging Face `transformers` that M2 committed before TorcLM's first forward pass, alone and batched (the default mode to references made with its own rounding, [precision](docs/serving.md#precision)), and a `--reproducible` mode makes a reply bit-identical whatever runs beside it ([checks](docs/checks.md), [serving](docs/serving.md)). Each release is one archive for the DGX Spark (aarch64 Linux, `sm_121a`): the `torclm` binary with its kernels compiled in, `LICENSE`, `NOTICE`, the changelog and the third-party licences, with its `SHA256SUMS`, on the [releases page](https://github.com/torclm/torclm/releases), and a container image (see [Install](#install)).

**Release 0.4.0: an FP8 KV cache and FP8 activations for prompts.** With either FP8 checkpoint, `torclm serve` now stores the KV cache in FP8 (a scale per position and KV head, computed by the engine) and multiplies prompts on the FP8 tensor cores with FP8 activations (W8A8), each held to its own references; the BF16 checkpoint is unchanged, and `--exact` or `--kv-cache-dtype bf16 --gemm-a bf16` give 0.3.0's results line for line ([precision](docs/serving.md#precision)). Measured with `torclm bench` on `main` at `b4f4414` on a DGX Spark on 17 December 2026, CI idle and nothing else on the GPU, A-B-B-A against the 0.3.0 binary, two runs each ([measuring speed](docs/bench.md#fp8-kv-cache-and-fp8-activations-receipts-of-040s-code)):

| What | 0.3.0 (FP8 weights) | 0.4.0 default, `Qwen/Qwen3-8B-FP8` | 0.4.0 default, `nvidia/Qwen3-8B-FP8` | Target |
| --- | --- | --- | --- | --- |
| First token of a 4,000-token prompt | 1.00 s | 0.707 s | 0.740 s | 15 % sooner: met |
| First token of a 32,000-token prompt, cold | 13.6 s | 11.5 s | 11.7 s | 15 % sooner: met on Qwen's (15.5 %), missed on NVIDIA's (13.8 %) |
| Decode, one request, short prompt | 26.0 tokens/s | 25.8 | 25.8 | within 3 %: met |
| Decode, one request, at 32K context | 16.0 tokens/s (0.4.0 with nothing on; 0.3.0 has no such workload) | 18.6 | 18.6 | 10 % faster: met (+16 %) |
| Decode, 8 requests at 4K context, in total | 118-119 tokens/s | 136.9 | 137.0 | |
| KV cache tokens in the default 18 GiB pool | 131,072 | 254,192 | 254,192 | about 254,000: met |

On the release's own code (commit `eb4233d` of the release pull request), on 18 December 2026, one more A-B-B-A round against the 0.3.0 binary put every workload at the defaults within 1.3 % of these figures (0.9954 to 1.0125), and the GPU checks gave the same verdict lines, figure for figure.

NVIDIA's 32K prompt misses the 15 % because the FP8 cache makes prompt attention about 1.5 % slower; with FP8 activations alone it is 15.2 % sooner than with nothing on. One prompt of Qwen's checkpoint's references fails in two checks with these defaults, a diagnosed exception with its figures in [checks](docs/checks.md). On the BF16 checkpoint FP8 KV is an opt-in.

**Release 0.3.0 (M4b): FP8 weights.** `torclm serve` also runs Qwen3-8B from its two FP8 checkpoints as they are published, `Qwen/Qwen3-8B-FP8` (128 × 128 block scales) and `nvidia/Qwen3-8B-FP8` (ModelOpt, one scale per matrix). The weights stay in FP8 in memory, 9.44 GB instead of 16.38, and each is turned back into BF16 inside the kernel, exactly as the references do it, so a run is, bit for bit, a run of the checkpoint's dequantized BF16 copy; the activations and the KV cache stay BF16. Measured with `torclm bench` on `main` at `32444e2` on a DGX Spark on 11 December 2026, CI idle, each round two fresh processes (the prompt workloads, then the decode ones), median of 5 runs (32K: 3; 120K: one run), two runs a checkpoint (the FP8 figure is their mean; both checkpoints within 0.5 % of each other, Qwen's shown); BF16 is the same build on `Qwen/Qwen3-8B` the same evening ([measuring speed](docs/bench.md#fp8-weights-receipts-of-030s-code)):

| What | BF16 | FP8 | Target for M4b |
| --- | --- | --- | --- |
| Decode, one request, short prompt | 14.55 tokens/s (68.7 ms) | 26.47 tokens/s (37.8 ms, 88 % of the memory ceiling) | ≥ 22 tokens/s: met |
| Decode, one request, at 4K context | 14.02 tokens/s | 24.64 tokens/s | |
| Decode, 4 requests at 1K context, in total | 55.0 tokens/s | 95.3 tokens/s | |
| Decode, 8 requests at 1K context, in total | 104.4 tokens/s | 160.9 tokens/s | |
| First token of a 4,000-token prompt | 0.99 s | 1.005 s | ≤ 1.058 s (0.2.0's 0.962 s + 10 %): met |
| First token of a 32,000-token prompt, cold | 13.5 s | 13.7 s | |
| First token of a 120,000-token prompt, cold (YaRN on) | 1.95 min | 1.97 min | |
| Weights in memory | 16.38 GB | 9.44 GB | |

On the release's own code (commit `f111dca` of the release pull request), on the same machine on 12 December 2026, two more runs of each workload on each checkpoint, each in a fresh process, came out no more than 1 % slower than these figures on average, but one request at 4K on NVIDIA's checkpoint (24.54 and 24.00 tokens/s; a third run gave 24.50); the BF16 prompts came out 2 to 3 % faster (0.96 s at 4K, 13.2 s at 32K). The GPU checks gave the same results, figure for figure.

Decode reads about 8.2 GB a token instead of 15.1, so one request is 1.8 times faster; prompts stay bound by the tensor cores, which still multiply BF16 values, and take about 2 % longer than in BF16. With the KV pool sized from what is left (`--gpu-memory-utilization`), the smaller weights hold about 47,000 more tokens of KV cache ([serving](docs/serving.md#fp8-checkpoints)). On the BF16 checkpoint nothing is slower than in 0.2.0 (A-B-B-A against the 0.2.0 release binary, two rounds), and the tokens are the same. Two kernel targets were missed and are stated with their figures in [kernels](docs/kernels.md#fp8-in-030-what-fell-short): the batched FP8 GEMV at 8 and 16 rows, and the FP8 prompt GEMM on the down projection at 1,024 rows. One more shortfall is stated there: the FP8 GEMM on decode batches in `--reproducible` meets its time target (0.86 to 1.03 of the BF16 kernel's time) but reads 37 to 44 % of the ceiling against BF16's 71 to 79 %. Each checkpoint's quality against the BF16 model (top-1 agreement 98.8 and 99.0 % on the oracle prompts) is in [checkpoints](docs/checkpoints.md#fp8-checkpoints).

Speed of 0.2.0 (M4a: tensor-core attention for prompts, fused kernels, a faster decode attention at short contexts), measured with `torclm bench` on a DGX Spark on 8 December 2026: `main` at `2b7bd42`, where Qwen3-8B runs the same kernels as in 0.2.0, against the build before M4a's kernel work (`29ccce1`, 0.1.0's kernels), in A-B-B-A order, each in a fresh process, median of 5 runs (32K: 3; 120K: one run each); decode on the engine core ([measuring speed](docs/bench.md)):

| What | Before M4a | 0.2.0 | Target for M4a |
| --- | --- | --- | --- |
| First token of a 4,000-token prompt | 1.49 s | 0.96 s | ≤ 1.1 s |
| First token of a 32,000-token prompt, cold | 44.3 s | 13.3 s | ≤ 20 s |
| First token of a 120,000-token prompt, cold (YaRN on) | 9.1 min | 1.9 min | ≤ 3 min |
| Decode, one request, short prompt | 14.04 tokens/s (86.6 % of the memory ceiling) | 14.41 tokens/s (90.7 %) | ≥ 93 % of the ceiling |
| Decode, one request, at 4K context | 13.71 tokens/s | 13.88 tokens/s | |
| Decode, 4 requests at 1K context, in total | 53.9 tokens/s | 54.4 tokens/s | ≥ 58 |
| Decode, 8 requests at 1K context, in total | 101.1 tokens/s | 103.0 tokens/s | |
| Prompt projections, share of the tensor cores' peak (4K prompt) | | about 64 % | ≥ 70 % |

On the release's own code (commit `e0a714a` of the release pull request), on the same machine on 8 December 2026, two more runs of each workload, each in a fresh process, stayed within 1.1 % of these figures: 0.96 s to the first token of a 4,000-token prompt, 13.2 s at 32,000 tokens and 1.9 min at 120,000; 14.40 tokens/s for one request after a short prompt; 55.0 tokens/s for four at 1K and 103.2 for eight.

Met: the three time-to-first-token targets. Missed: the prompt projections' share of the peak (about 64 % against 70 %) and the decode targets. A batch-1 decode step reads 15.1 GB of weights, which takes about 62 ms at the day's ceiling; 93 % of the ceiling would be a step of about 66 ms, and the step takes 69.4 ms. Reading the weights is 65.9 ms of it (a profile of the step); the rest is the small kernels and the GPU idling between launches (1.3 ms a step median, 2.5 ms mean); CUDA graphs and programmatic dependent launch, planned for 0.5.0, address the part spent between queued kernels and in launches. Fewer bytes a token (FP8 weights, in 0.3.0, above) is what moves the floor itself. The memory ceiling measured 237 to 246 GB/s from process to process that day. `--exact` keeps 0.1.0's FP32 prompt attention ([precision](docs/serving.md#precision)).

Measured on 0.1.0 and not measured again for 0.2.0, 0.3.0 or 0.4.0, over HTTP on `torclm serve`'s request line, on conversations built from public text (the prefix cache's next turn with 23 tool definitions, thinking off; [serving](docs/serving.md#the-prefix-cache) and [long contexts](docs/serving.md#long-contexts-yarn) have the method and the receipts):

| What | Measured on 0.1.0 |
| --- | --- |
| Prefix cache: first token of a 27,538-token prompt with tool definitions, cold | 34.1 s |
| Prefix cache: the next turn, 495 / 998 tokens added (27,520 tokens found) | 1.30 / 2.35 s |
| Long contexts (YaRN on): the next turn, about 1,000 tokens added, at 32,166 / 63,252 / 119,880 tokens | 2.5 / 4.6 / 8.4 s |
| Long contexts (YaRN on): decode at a 127,000-token context | 6.3 tokens/s |

YaRN is off unless asked for and costs nothing measurable on short prompts. One request decodes at about 69 ms a token, against a floor of about 62 ms set by the 15.1 GB of weights each token reads at the measured streaming ceiling. `--reproducible` cost 18 to 21 % of decode speed in 0.1.0's checks. Timings printed by the commands are information; a number only counts as a claim when it comes with its receipt (see below). The [roadmap](docs/roadmap.md) says what comes next and when each step counts as done.

Honest limits of what is built (the models and how far each is checked are in [Supported models](#supported-models)): reasoning (`reasoning_content`) and tool calls (`tool_calls`) are parsed from the model's text, but nothing constrains what the model writes, so a malformed call stays text, and `tool_choice: "required"` or a named function (calls valid by construction, through grammars) comes in M6; the prefix cache (on by default) reuses a conversation's earlier prompt blocks but assumes one tenant, and recomputes the latest reply with the next turn; one model family, Qwen3 (the sizes and how far each is checked are in [Supported models](#supported-models)); sampling runs on the CPU, with temperature, top-k, top-p, presence and frequency penalties and a seed, and no logprobs.

## Install

Three ways, shortest first. All need a DGX Spark or another GB10 machine (compute capability 12.1, aarch64 Linux) and an NVIDIA driver 580 or newer (CUDA 13.0); DGX OS ships the driver.

**Container image.** The host also needs the NVIDIA Container Toolkit, which DGX OS ships too.

```sh
docker pull ghcr.io/torclm/torclm:0.4.0
```

The image holds the release's binary and nothing else. There are two flavours of it, with the same binary:

| Tag | What it is |
| --- | --- |
| `0.4.0`, `0.4`, `latest` | on a distroless base, no shell |
| `0.4.0-ubuntu24.04`, `0.4-ubuntu24.04`, `latest-ubuntu24.04` | on Ubuntu 24.04, with a shell |

An exact tag such as `0.4.0` is never overwritten. To pin one build, use its digest: `ghcr.io/torclm/torclm@sha256:…`. The tags, the digests and how to check an image's provenance are in [serving](docs/serving.md#the-container-image).

**Release archive.** Download `torclm-0.4.0-aarch64-linux-sm_121a.tar.gz` and `SHA256SUMS` from the [releases page](https://github.com/torclm/torclm/releases/tag/v0.4.0), then:

```sh
sha256sum -c SHA256SUMS
tar xzf torclm-0.4.0-aarch64-linux-sm_121a.tar.gz
./torclm-0.4.0-aarch64-linux-sm_121a/torclm check
```

The archive holds the `torclm` binary (its kernels compiled in for `sm_121a`), `LICENSE`, `NOTICE`, the changelog and the third-party licences. The binary links only the system C libraries (glibc 2.39 or newer, as on DGX OS) and loads the NVIDIA driver at run time. `torclm check` says whether a machine qualifies.

**From source.** [CONTRIBUTING.md](CONTRIBUTING.md#the-torclm-command) says how to build and run it.

## Run

Serve Qwen3-8B, then ask it something. The model comes from the Hugging Face cache (`~/.cache/huggingface/hub`, shared with `hf download`). With the binary, a model that is not there is downloaded into it once, and `--offline` uses the cache only. Download it first with `hf download Qwen/Qwen3-8B` if you like.

**With Docker.** The whole hub folder is mounted, read-only, because a snapshot's files are links into the cache's `blobs/`. A read-only cache cannot take a download, so the model must be there already, and `--offline` keeps the server from trying.

```sh
export TORCLM_API_KEY=<a long random key>
docker run --rm --gpus all \
  -e TORCLM_API_KEY -e HF_HUB_CACHE=/hf/hub \
  -v "$HOME/.cache/huggingface/hub:/hf/hub:ro" \
  -p 127.0.0.1:8000:8000 \
  ghcr.io/torclm/torclm:0.4.0 \
  serve --model Qwen/Qwen3-8B --offline --host 0.0.0.0
```

- `--host 0.0.0.0` listens inside the container, and `-p 127.0.0.1:8000:8000` keeps the port on this machine. Write `-p 8000:8000` to serve a trusted local network.
- `docker stop` ends the server cleanly.

**With the archive's binary.** The server listens on `127.0.0.1` only, unless `--host` says otherwise: add `--host 0.0.0.0` to serve a trusted local network.

```sh
export TORCLM_API_KEY=<a long random key>
./torclm serve --model Qwen/Qwen3-8B --port 8000
```

**Ask it something.** Once `serve` says it is listening:

```sh
curl -sN http://127.0.0.1:8000/v1/chat/completions \
  -H "Authorization: Bearer $TORCLM_API_KEY" \
  -H 'Content-Type: application/json' \
  -d '{"messages":[{"role":"user","content":"What is the capital of France?"}],"stream":true}'
```

**Connect a client.** Any OpenAI-compatible client, such as OpenCode, works with the base URL `http://127.0.0.1:8000/v1`, the key in `TORCLM_API_KEY` and the model name `Qwen/Qwen3-8B`.

**The other commands.** `torclm` also checks a machine (`torclm check`), inspects and loads a checkpoint (`torclm inspect`, `torclm load`), shows how a conversation is tokenized (`torclm tokenize`) and talks with a model in the terminal (`torclm chat --model <folder or hub id>`: one turn a line, the reply streamed; `--no-think`, `--max-model-len`, `--max-tokens`, `--temperature`, `--seed`). With Docker, `torclm check` runs as `docker run --rm --gpus all --network none ghcr.io/torclm/torclm:0.4.0 check`.

**Options.** `--model` takes a folder or a hub id, see [serving](docs/serving.md#the-model-a-folder-or-a-hub-id). `--override-generation-config '{"max_new_tokens": N}'` caps every reply, see [the output cap](docs/serving.md#the-output-cap). The server has no per-connection timeouts, so beyond a trusted network put it behind a reverse proxy, see [exposure and the key](docs/serving.md#exposure-and-the-key). [docs/serving.md](docs/serving.md) has every option, [long contexts with YaRN](docs/serving.md#long-contexts-yarn) and [the prefix cache](docs/serving.md#the-prefix-cache), and says how a request travels through the server and the engine.

## Supported models

Only the Qwen3 family is supported in 0.4.0, with Qwen3-8B's two FP8 checkpoints since 0.3.0 (the next models are listed in [What it will be](#what-it-will-be)). Two levels: **checked against `transformers`** means the output matches Hugging Face `transformers`, alone and batched, under tolerances committed before the check (8B and 4B); **runs** means it loads, answers and calls tools, with no comparison yet. [Qwen3](docs/qwen3.md#the-checkpoints-it-runs) has the revisions, the memory and what each level means. Decode is information: one request, a 200-token reply, `torclm serve` at commit `b240176` (0.1.0's kernels), measured once, so 8B shows 13.8 here against the 14.41 of 0.2.0 in the speed table in [Status](#status), which comes with a receipt (the FP8 rows: the same request on `main` at `32444e2`, 11 December 2026).

| Checkpoint | Level of checking | Decode, one request |
| --- | --- | --- |
| Qwen3-8B | checked against `transformers`, alone and batched; the model the engine is tuned on | 13.8 tokens/s |
| Qwen3-8B-FP8 (`Qwen/` and `nvidia/`), from 0.3.0 | checked against `transformers`, alone and batched: with BF16 activations against their dequantized BF16 copy's references, bit for bit that copy (one diagnosed batching line on NVIDIA's); by default, with FP8 activations (W8A8, from 0.4.0), against their own W8A8 references ([checks](docs/checks.md)) | 26.3, 26.2 tokens/s |
| Qwen3-4B | checked against `transformers`, alone and batched, under its own tolerances: under `--exact` the comparison passes (corpus NLL difference 0.002398 against 0.0026507) and so does the batching check E1 (0.001780 and 0.002329) | 25 tokens/s |
| Qwen3-0.6B, 1.7B | runs: loads, answers, calls tools | 119, 54 tokens/s |
| Qwen3-4B-Instruct-2507 | runs: loads, answers, calls tools | 25 tokens/s |
| Qwen3-14B, 32B | runs: loads, answers, calls tools | 7.8, 3.4 tokens/s |


Qwen3-8B also serves long contexts with YaRN, turned on with `--hf-overrides`: see [long contexts](docs/serving.md#long-contexts-yarn) for the option, the cost and the measurements.

## What it will be

An engine that runs a language model on one machine, kernels included, written in Rust first (CUDA C++ only by documented exception). It is meant for one person and a few coding agents: one to about eight requests at a time, with extra requests waiting rather than refused.

- The whole model lives in unified memory. No offloading of layers or experts to the CPU or to SSD.
- Models come one at a time, in this order: Qwen3-8B, Qwen3.8-27B, Inkling 2 Mini. More after 1.0.
- The APIs agents already speak: OpenAI Chat Completions and Responses, Anthropic Messages, with streaming, tool calls and structured output.
- Every model has an exact path at checkpoint precision. Each lossy shortcut is a named switch with a measured quality cost, and `--exact` turns them all off.

The plan is in [docs/design.md](docs/design.md).

## How it is built

AI agents write the code. A human maintainer directs the work and reviews it. "Designed for humans" is a requirement, not a slogan: each subsystem has a short note in plain words ([GPU runtime](docs/gpu-runtime.md), [checkpoints](docs/checkpoints.md), [tokenizer and template](docs/tokenizer-and-template.md), [checks](docs/checks.md), [kernels](docs/kernels.md), [Qwen3](docs/qwen3.md), [serving](docs/serving.md), [measuring speed](docs/bench.md)), each milestone ends with a walkthrough a person can follow, and a slower, readable reference path stays beside every fast kernel.

Agents working in this repository follow [AGENTS.md](AGENTS.md). Contributors, human or not, follow [CONTRIBUTING.md](CONTRIBUTING.md).

## How it is checked

These are the rules, and they apply from the first kernel on. Every kernel must be tested against a float64 reference, with a planted fault that makes the test fail. A model counts as done only when its output matches an independent reference implementation, and tolerances are never loosened to pass. Rules that a script can check are checked by a script (`cargo xtask rules`, already in CI). A published number must come with its receipt: the commit, the toolchain image, the checkpoint revision, the exact command and the state of the machine.

## Hardware

Any machine with compute capability 12.1, on Linux, with driver R580 (CUDA 13.0) or newer.

- **DGX Spark and other GB10 systems**: supported and tested.
- **RTX Spark desktops**, built on the GB10 too (compute capability 12.1): best effort, untested. They are not RTX Blackwell graphics cards, whose compute capability is 12.0: those are not supported.
- **Memory size** does not matter to the code. Before loading a model, the engine works out what the machine can hold and says so if the model does not fit.

Nothing else is a target: no other GPUs, no Windows, no WSL2.

Kernels are compiled ahead of time for `sm_121a`. Nothing is compiled from PTX on your machine.

## Toolchain

The kernels are written in Rust with NVIDIA's [cuda-oxide](https://github.com/NVIDIA/cuda-rust), which depends on unstable compiler internals. That is why the build sets `RUSTC_BOOTSTRAP=1`: it lets a stable Rust compiler use features that are normally nightly-only. It is not a fully supported way to build Rust, and a compiler update can break it.

So the compiler is pinned (`rust-toolchain.toml`), the cuda-oxide revision is pinned, and the whole toolchain (CUDA, LLVM, Rust) is pinned in a container image, `toolchain/Dockerfile`, so a build is reproducible. Moving to a newer compiler or cuda-oxide is deliberate, planned work.

## Licence

Apache-2.0, see [LICENSE](LICENSE) and [NOTICE](NOTICE). Contributions are under the [DCO](CONTRIBUTING.md#sign-off). Ideas taken from other engines are credited in [CREDITS.md](CREDITS.md); no code is copied from them.
