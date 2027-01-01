<p align="center">
  <img src="docs/assets/torclm-banner.png" width="100%" alt="TorcLM: Tokens On Rust and CUDA, for language models. A blueprint drawing of a field of tiles, one tile lifted out in amber.">
</p>

<h1 align="center">TorcLM</h1>

<p align="center">
  <strong>Tokens On Rust and CUDA, for language models.</strong><br>
  A Rust and CUDA inference engine for local AI on DGX Spark.
</p>

<p align="center">
  <a href="https://github.com/torclm/torclm/releases/latest"><img src="https://img.shields.io/github/v/release/torclm/torclm?label=release" alt="Latest release"></a>
  <a href="https://github.com/torclm/torclm/actions/workflows/ci.yml?query=branch%3Amain"><img src="https://img.shields.io/github/actions/workflow/status/torclm/torclm/ci.yml?branch=main&amp;label=CI" alt="CI status on main"></a>
  <a href="LICENSE"><img src="https://img.shields.io/github/license/torclm/torclm?label=licence" alt="Licence: Apache-2.0"></a>
</p>

<p align="center">
  <a href="#quick-start">Quick start</a> ·
  <a href="#speed">Speed</a> ·
  <a href="#supported-models">Models</a> ·
  <a href="#documentation">Docs</a> ·
  <a href="#roadmap">Roadmap</a> ·
  <a href="CHANGELOG.md">Changelog</a>
</p>

## What it is

TorcLM runs a language model on one NVIDIA DGX Spark (or another GB10 machine), kernels included, and serves it to one person and a few coding agents through OpenAI's Chat Completions API. It is written in Rust, GPU kernels too, and it is pre-alpha: release 0.8.0 serves the Qwen3 family, tuned on Qwen3-8B.

What 0.8.0 gives today:

- **A server for coding agents.** `torclm serve` answers OpenAI's Chat Completions, streamed or not, with reasoning and tool calls parsed from the model's text; OpenCode and other OpenAI-compatible clients connect to it.
- **Several requests at once.** Requests share every GPU step (continuous batching), long prompts are cut into chunks so the others keep talking, the KV cache is paged, requests beyond capacity wait instead of being refused, and a prefix cache reuses a conversation's earlier turns.
- **Qwen3-8B in BF16 and in its two FP8 checkpoints**, `Qwen/Qwen3-8B-FP8` and `nvidia/Qwen3-8B-FP8`, served as published. On the FP8 checkpoints the KV cache and the prompts' activations are FP8 by default (W8A8); `--exact` turns every lossy mode off.
- **Qwen3-8B with NVFP4 weights**, `nvidia/Qwen3-8B-NVFP4`: 4-bit weights turned back into BF16 in the kernels by default (W4A16, a run bit for bit its dequantized BF16 copy), or 4-bit activations on the FP4 tensor cores for prompts with `--gemm-a fp4` (W4A4). The 14B and 32B NVFP4 checkpoints, NVIDIA's and Red Hat's, run.
- **Speculative decoding, opt-in** (`--speculative-config`): n-gram drafts from the prompt and the reply, or an EAGLE-3 head (`RedHatAI/Qwen3-8B-speculator.eagle3`, its projections in FP8 by default, `"draft_weights": "bf16"` for the checkpoint's own); a greedy reply keeps the plain decoder's ids, and sampled requests speculate too ([serving](docs/serving.md#speculative-decoding)).
- **Long contexts**: up to 131,072 positions with YaRN, off unless asked for.
- **Kernels in Rust**, compiled ahead of time for `sm_121a`, each with a slower reference beside it. Decode steps replay a CUDA graph and launch their kernels with programmatic dependent launch, both checked to give the same bits as launching kernels one by one.
- **Checked against Hugging Face `transformers`**, alone and batched, under tolerances committed before the engine first ran; `--reproducible` makes a reply bit-identical whatever runs beside it.

## Speed

Release 0.8.0 on a DGX Spark, measured with `torclm bench` on 31 December 2026 and 1 January 2027 on `6b1a5b5` (the code of 0.8.0 but the EAGLE-3 default, which the last line sets by hand), CI idle and nothing else on the GPU, A-B-B-A against the 0.7.0 build.

| Workload | `nvidia/Qwen3-8B-NVFP4` | `Qwen/Qwen3-8B-FP8` | `nvidia/Qwen3-8B-FP8` | `Qwen/Qwen3-8B`, BF16 |
| --- | --- | --- | --- | --- |
| First token of a 4,000-token prompt | 1.154 s | 0.729 s | 0.767 s | 0.939 s |
| First token of a 32,000-token prompt, cold | 15.08 s | 11.61 s | 11.93 s | 13.19 s |
| Decode, one request, short prompt | 40.3 tokens/s | 28.1 tokens/s | 28.1 tokens/s | 14.69 tokens/s |
| Decode, one request, at 32K context | 25.2 tokens/s | 19.8 tokens/s | 19.7 tokens/s | 10.92 tokens/s |
| Decode, 8 requests, short prompt, in total | 306.5 tokens/s | 212.3 tokens/s | 212.0 tokens/s | 113.0 tokens/s |
| Decode, 8 requests at 4K context, in total | 202.7 tokens/s | 158.4 tokens/s | 157.0 tokens/s | 86.5 tokens/s |
| One code edit, n-gram speculation (k 8) | 164.4 tokens/s | 118.6 tokens/s | 117.1 tokens/s | 63.7 tokens/s |
| One chat reply, EAGLE-3 speculation (k 3), FP8 drafter | 63.8 tokens/s (0.7.0: 53.7) | 50.2 tokens/s (43.3) | 48.6 tokens/s (42.5) | 28.8 tokens/s (25.8) |
| KV cache tokens in the default 18 GiB pool | 254,192 | 254,192 | 254,192 | 131,072 |
| Weights in memory | 6.41 GB | 9.44 GB | 9.44 GB | 16.38 GB |

Every column runs at its checkpoint's defaults (W4A16 and an FP8 KV cache for NVFP4; FP8 KV cache and FP8 activations for FP8, where NVIDIA's `qkv` projection keeps BF16 activations), with CUDA graphs and programmatic dependent launch on; the speculation lines add `--speculative-config`, with the same ids as without. With speculation off, no line is faster or slower than 0.7.0 beyond its noise: 0.8.0 does not change that path. What changes:

- **EAGLE-3 is 8 to 20 % faster than in 0.7.0** on every reply measured, greedy or sampled, because the drafter's projections now run in FP8 by default (half the bytes a draft pass reads) and keep as many tokens a step as the BF16 drafter, within 0.1. `"draft_weights": "bf16"` gives 0.7.0's drafter back.
- **W4A4 batches** (`--gemm-a fp4`, opt-in) decode 34 % faster at four requests and 62 % at eight (118.5 → 158.9 and 189.8 → 307.4 tokens/s on NVFP4), level with the default W4A16; a warm 4K prompt's first token 0.065 → 0.037 s.

n-gram speculation helps most where the reply repeats its prompt (4.2 to 4.4× on a code edit, as in 0.7.0) and changes nothing on free text. NVFP4's first token is still slower than the FP8 checkpoints' ([measuring speed](docs/bench.md#080s-code)).

Every workload, each option alone, the method and vLLM on the same machine for information: [measuring speed](docs/bench.md). Each release's receipts: [measuring speed](docs/bench.md#receipts-by-release), the [changelog](CHANGELOG.md) and the [roadmap](docs/roadmap.md).

## Quick start

TorcLM needs a DGX Spark or another GB10 machine (compute capability 12.1, aarch64 Linux) and an NVIDIA driver 580 or newer (CUDA 13.0); DGX OS ships the driver. The container image also needs the NVIDIA Container Toolkit, which DGX OS ships too.

**1. Pull the image.**

```sh
docker pull ghcr.io/torclm/torclm:0.8.0
```

The image holds the release's binary and nothing else. There are two flavours of it, with the same binary:

| Tag | What it is |
| --- | --- |
| `0.8.0`, `0.8`, `latest` | on a distroless base, no shell |
| `0.8.0-ubuntu24.04`, `0.8-ubuntu24.04`, `latest-ubuntu24.04` | on Ubuntu 24.04, with a shell |

An exact tag such as `0.8.0` is never overwritten. To pin one build, use its digest: `ghcr.io/torclm/torclm@sha256:…`. The tags, the digests and how to check an image's provenance are in [serving](docs/serving.md#the-container-image).

**2. Serve Qwen3-8B.** The model comes from the Hugging Face cache (`~/.cache/huggingface/hub`): download it first with `hf download Qwen/Qwen3-8B`. The whole hub folder is mounted, read-only, because a snapshot's files are links into the cache's `blobs/`. A read-only cache cannot take a download, so the model must be there already, and `--offline` keeps the server from trying.

```sh
export TORCLM_API_KEY=<a long random key>
docker run --rm --gpus all \
  -e TORCLM_API_KEY -e HF_HUB_CACHE=/hf/hub \
  -v "$HOME/.cache/huggingface/hub:/hf/hub:ro" \
  -p 127.0.0.1:8000:8000 \
  ghcr.io/torclm/torclm:0.8.0 \
  serve --model Qwen/Qwen3-8B --offline --host 0.0.0.0
```

`--host 0.0.0.0` listens inside the container, and `-p 127.0.0.1:8000:8000` keeps the port on this machine; write `-p 8000:8000` to serve a trusted local network. `docker stop` ends the server cleanly. For an FP8 checkpoint, download `Qwen/Qwen3-8B-FP8` or `nvidia/Qwen3-8B-FP8` and use that name instead.

**3. Ask it something.** Once `serve` says it is listening:

```sh
curl -sN http://127.0.0.1:8000/v1/chat/completions \
  -H "Authorization: Bearer $TORCLM_API_KEY" \
  -H 'Content-Type: application/json' \
  -d '{"messages":[{"role":"user","content":"What is the capital of France?"}],"stream":true}'
```

**4. Connect a client.** Any OpenAI-compatible client, such as OpenCode, works with the base URL `http://127.0.0.1:8000/v1`, the key in `TORCLM_API_KEY` and the model name `Qwen/Qwen3-8B`.

### Other ways to install

**Release archive.** Download `torclm-0.8.0-aarch64-linux-sm_121a.tar.gz` and `SHA256SUMS` from the [releases page](https://github.com/torclm/torclm/releases/tag/v0.8.0), then:

```sh
sha256sum -c SHA256SUMS
tar xzf torclm-0.8.0-aarch64-linux-sm_121a.tar.gz
./torclm-0.8.0-aarch64-linux-sm_121a/torclm check
```

The archive holds the `torclm` binary (its kernels compiled in for `sm_121a`), `LICENSE`, `NOTICE`, the changelog and the third-party licences. The binary links only the system C libraries (glibc 2.39 or newer, as on DGX OS) and loads the NVIDIA driver at run time; `torclm check` says whether a machine qualifies. It serves with `./torclm serve --model Qwen/Qwen3-8B --port 8000`, `TORCLM_API_KEY` set, and listens on `127.0.0.1` only unless `--host` says otherwise. A model that is not in the cache is downloaded into it once; `--offline` uses the cache only.

**From source.** [CONTRIBUTING.md](CONTRIBUTING.md#the-torclm-command) says how to build and run it.

### Commands and options

`torclm` also checks a machine (`torclm check`), inspects and loads a checkpoint (`torclm inspect`, `torclm load`), shows how a conversation is tokenized (`torclm tokenize`), talks with a model in the terminal (`torclm chat --model <folder or hub id>`) and measures speed (`torclm bench`). With Docker, `torclm check` runs as `docker run --rm --gpus all --network none ghcr.io/torclm/torclm:0.8.0 check`.

`--model` takes a folder or a hub id ([serving](docs/serving.md#the-model-a-folder-or-a-hub-id)); `--override-generation-config '{"max_new_tokens": N}'` caps every reply ([the output cap](docs/serving.md#the-output-cap)); `--exact` turns the lossy modes off, and `--kv-cache-dtype` and `--gemm-a` choose them one by one ([precision](docs/serving.md#precision)). The server has no per-connection timeouts, so beyond a trusted network put it behind a reverse proxy ([exposure and the key](docs/serving.md#exposure-and-the-key)). [Serving](docs/serving.md) has every option, [long contexts with YaRN](docs/serving.md#long-contexts-yarn) and [the prefix cache](docs/serving.md#the-prefix-cache).

## Supported models

Only the Qwen3 family, at two levels. **Checked against `transformers`** means the output matches Hugging Face `transformers`, alone and batched, under tolerances committed before the check. **Runs** means it loads, answers and calls tools, with no comparison yet. [Qwen3](docs/qwen3.md#the-checkpoints-it-runs) has the revisions, the memory each needs and what each level means.

| Checkpoint | Level of checking | Decode, one request |
| --- | --- | --- |
| `Qwen/Qwen3-8B` | checked against `transformers`; the model the engine is tuned on | 14.69 tokens/s (receipts of 0.8.0) |
| `Qwen/Qwen3-8B-FP8`, `nvidia/Qwen3-8B-FP8` | checked against `transformers`: by default against references made with their FP8 KV cache and FP8 activations, and under `--exact` bit for bit their dequantized BF16 copy; the two E1 exceptions of earlier releases pass on the tensor-core decode route and stand only on the GEMV routes (`--exact`, opt-in configurations), stated in [checks](docs/checks.md) | 28.1, 28.1 tokens/s (receipts of 0.8.0) |
| `nvidia/Qwen3-8B-NVFP4` | checked against `transformers`: W4A16 (the default) bit for bit its dequantized BF16 copy, W4A4 (`--gemm-a fp4`) against its own references | 40.3 tokens/s (receipts of 0.8.0) |
| `Qwen/Qwen3-4B` | checked against `transformers` under `--exact`, with its own, looser tolerances | 25 tokens/s ² |
| `Qwen/Qwen3-0.6B`, `Qwen/Qwen3-1.7B` | runs | 119, 54 tokens/s ² |
| `Qwen/Qwen3-4B-Instruct-2507` | runs (40,960 of its 262,144 positions) | 25 tokens/s ² |
| `Qwen/Qwen3-14B`, `Qwen/Qwen3-32B` | runs | 7.8, 3.4 tokens/s ² |
| `nvidia/Qwen3-14B-NVFP4`, `nvidia/Qwen3-32B-NVFP4` | runs | 22, 10.5 tokens/s ³ |
| `RedHatAI/Qwen3-8B-NVFP4`, `RedHatAI/Qwen3-14B-NVFP4` | W4A16 only: the 8B bit for bit its dequantized BF16 copy, the 14B runs | 39, 22 tokens/s (information: [Qwen3](docs/qwen3.md#the-checkpoints-it-runs)) |

² Information, not a receipt: measured once on 0.1.0's code (commit `b240176`), one request through `torclm serve`, a 200-token reply. Only Qwen3-8B is tuned and has speed targets.

³ Information, not a receipt: measured once on the code of 22 December 2026 (commit `44741de`), one request through `torclm serve`, a 200-token reply.

## Limits

- One model family, Qwen3.
- Reasoning (`reasoning_content`) and tool calls (`tool_calls`) are parsed from the model's text, but nothing constrains what the model writes, so a malformed call stays text; `tool_choice: "required"` or a named function (calls valid by construction, through grammars) comes in M6.
- The prefix cache (on by default) assumes one tenant, and recomputes the latest reply with the next turn ([the prefix cache](docs/serving.md#the-prefix-cache)).
- Sampling runs on the CPU, with temperature, top-k, top-p, presence and frequency penalties and a seed; no logprobs.
- Steps with prompt rows are never graphed, and there is no overlapped scheduling: the host plans each step after the previous one ends.

## Documentation

| Page | What it covers |
| --- | --- |
| [Design](docs/design.md) | What TorcLM is for, how it is organised and why |
| [Roadmap](docs/roadmap.md) | The milestones, what makes each one done, and each release's receipts |
| [Serving](docs/serving.md) | How `torclm serve` turns a request into tokens: scheduler, paged KV, prefix cache, YaRN, every option, precision, the container image |
| [Measuring speed](docs/bench.md) | `torclm bench`, its workloads and yardsticks, receipts by release, vLLM for information |
| [Qwen3](docs/qwen3.md) | The model family: the checkpoints it runs, FP8 and NVFP4 weights, the forward pass and its checks |
| [Kernels](docs/kernels.md) | Every GPU kernel, how each is checked, and what fell short |
| [Checks](docs/checks.md) | The repository's rules, the GPU checks, the oracle comparison rule, compute-sanitizer |
| [Checkpoints](docs/checkpoints.md) | Reading and checking safetensors checkpoints, the FP8 checkpoints' quality against BF16, and the NVFP4 checkpoints |
| [GPU runtime](docs/gpu-runtime.md) | Opening the GPU, planning memory before anything is allocated, loading files into device memory |
| [Tokenizer and template](docs/tokenizer-and-template.md) | From a conversation to token ids, and back |
| [Changelog](CHANGELOG.md) | Every release, with what was checked and its limits |
| [Contributing](CONTRIBUTING.md) | How to build, test and send a change |

## Roadmap

Released:

- **0.1.0** (M3): `torclm serve` with continuous batching, paged KV, streaming, the prefix cache and YaRN long contexts; reasoning and tool calls parsed.
- **0.2.0** (M4a): Qwen3-8B in BF16, faster: tensor-core attention for prompts, fused kernels, and `torclm bench`.
- **0.3.0** (M4b): FP8 weights, `Qwen/Qwen3-8B-FP8` and `nvidia/Qwen3-8B-FP8` served as published.
- **0.4.0**: an FP8 KV cache and FP8 activations for prompts, by default on the FP8 checkpoints.
- **0.5.0**: CUDA graphs and programmatic dependent launch for decode steps.
- **0.6.0**: NVFP4 weights, `nvidia/Qwen3-8B-NVFP4` checked, the 14B and 32B ones running; W4A16 by default and W4A4 behind `--gemm-a fp4`.
- **0.7.0**: faster decode for small batches on NVFP4 and FP8 weights (a tensor-core kernel for 1 to 16 rows; BF16 keeps its GEMV), and speculative decoding, n-gram and EAGLE-3 (`--speculative-config`, [serving](docs/serving.md#speculative-decoding)).
- **0.8.0**: faster W4A4 batches (its decode rows on the tensor-core kernel), and a faster EAGLE-3 drafter, its projections in FP8 by default ([serving](docs/serving.md#fp8-drafter-weights)).

Next: Qwen3.8-27B (M5), drafters and the agent APIs (M6) and Inkling 2 Mini (M7) on the way to 1.0. The [roadmap](docs/roadmap.md) says when each step counts as done.

## What it will be

An engine that runs a language model on one machine, kernels included, written in Rust first (CUDA C++ only by documented exception). It is meant for one person and a few coding agents: one to about eight requests at a time, with extra requests waiting rather than refused.

- The whole model lives in unified memory. No offloading of layers or experts to the CPU or to SSD.
- Models come one at a time, in this order: Qwen3-8B, Qwen3.8-27B, Inkling 2 Mini. More after 1.0.
- The APIs agents already speak: OpenAI Chat Completions and Responses, Anthropic Messages, with streaming, tool calls and structured output.
- Every model has an exact path at checkpoint precision. Each lossy shortcut is a named switch with a measured quality cost, and `--exact` turns them all off.

The plan is in [docs/design.md](docs/design.md).

## How it is built

"Designed for humans" is a requirement, not a slogan: each subsystem has a short note in plain words ([GPU runtime](docs/gpu-runtime.md), [checkpoints](docs/checkpoints.md), [tokenizer and template](docs/tokenizer-and-template.md), [checks](docs/checks.md), [kernels](docs/kernels.md), [Qwen3](docs/qwen3.md), [serving](docs/serving.md), [measuring speed](docs/bench.md)), each milestone ends with a walkthrough a person can follow, and a slower, readable reference path stays beside every fast kernel.

Agents working in this repository follow [AGENTS.md](AGENTS.md). Contributors, human or not, follow [CONTRIBUTING.md](CONTRIBUTING.md).

## How it is checked

These are the rules, and they apply from the first kernel on. Every kernel must be tested against a float64 reference, with a planted fault that makes the test fail. A model counts as done only when its output matches an independent reference implementation, and tolerances are never loosened to pass. Rules that a script can check are checked by a script (`cargo xtask rules`, in CI). A published number must come with its receipt: the commit, the toolchain image, the checkpoint revision, the exact command and the state of the machine. Timings the commands print are information; a number counts as a claim only with its receipt.

## Hardware

Any machine with compute capability 12.1, on Linux, with driver R580 (CUDA 13.0) or newer.

- **DGX Spark and other GB10 systems**: supported and tested.
- **RTX Spark desktops**, built on the GB10 too (compute capability 12.1): best effort, untested. They are not RTX Blackwell graphics cards, whose compute capability is 12.0: those are not supported.
- **Memory size** does not matter to the code. Before loading a model, the engine works out what the machine can hold and says so if the model does not fit.

Nothing else is a target: no other GPUs, no Windows, no WSL2. Kernels are compiled ahead of time for `sm_121a`; nothing is compiled from PTX on your machine.

## Toolchain

The kernels are written in Rust with NVIDIA's [cuda-oxide](https://github.com/NVIDIA/cuda-rust), which depends on unstable compiler internals. That is why the build sets `RUSTC_BOOTSTRAP=1`: it lets a stable Rust compiler use features that are normally nightly-only. It is not a fully supported way to build Rust, and a compiler update can break it.

So the compiler is pinned (`rust-toolchain.toml`), the cuda-oxide revision is pinned, and the whole toolchain (CUDA, LLVM, Rust) is pinned in a container image, `toolchain/Dockerfile`, so a build is reproducible. Moving to a newer compiler or cuda-oxide is deliberate, planned work.

## Licence

Apache-2.0, see [LICENSE](LICENSE) and [NOTICE](NOTICE). Contributions are under the [DCO](CONTRIBUTING.md#sign-off). Ideas taken from other engines are credited in [CREDITS.md](CREDITS.md); no code is copied from them.
