<p align="center">
  <img src="docs/assets/torclm-banner.png" width="100%" alt="TorcLM: Tokens On Rust and CUDA, for language models. A blueprint drawing of a field of tiles, one tile lifted out in amber.">
</p>

# TorcLM

**Tokens On Rust and CUDA, for language models.** A Rust and CUDA inference engine for local AI on DGX Spark. Built by AIs, designed for humans.

## Status

Pre-alpha. Milestone M2 is done (receipts in its pull requests), and M3, serving, is under way. Today Qwen3-8B runs on one request at a time, in BF16, with greedy decoding, and its output matches Hugging Face `transformers` under a comparison rule and tolerances committed before TorcLM's first forward pass ([checks](docs/checks.md), [Qwen3](docs/qwen3.md)). What works is a conversation in the terminal, `torclm chat`. **Nothing serves yet** (no server, no batching), and there is nothing to install: you build it from source.

Speed, honestly: decode takes about 70 ms a token, about 14 tokens per second for Qwen3-8B, against a floor of about 60 ms at the best streaming rate measured (the 15.1 GB of weights a token reads, at a streaming ceiling of about 250 GB/s measured over 256 MiB; over 1 GiB the machine streams a few percent slower); it runs on readable reference kernels. Prefill also runs on the reference GEMM, on CUDA cores, so a long prompt takes seconds before the first token (about 12 s for 1,143 tokens); a tensor-core kernel for prefill is part of M3. Timings are printed by the commands as information, and a number only counts as a claim when it comes with its receipt (see below). The [roadmap](docs/roadmap.md) says what comes next and when each step counts as done.

## What it will be

An engine that runs a language model on one machine, kernels included, written in Rust first (CUDA C++ only by documented exception). It is meant for one person and a few coding agents: one to about eight requests at a time, with extra requests waiting rather than refused.

- The whole model lives in unified memory. No offloading of layers or experts to the CPU or to SSD.
- Models come one at a time, in this order: Qwen3-8B, Qwen3.8-27B, Inkling 2 Mini. More after 1.0.
- The APIs agents already speak: OpenAI Chat Completions and Responses, Anthropic Messages, with streaming, tool calls and structured output.
- Every model has an exact path at checkpoint precision. Each lossy shortcut is a named switch with a measured quality cost, and `--exact` turns them all off.

The plan is in [docs/design.md](docs/design.md).

## The command

`torclm` checks a machine (`torclm check`), inspects and loads a checkpoint (`torclm inspect`, `torclm load`) shows how a conversation is tokenized (`torclm tokenize`) and talks with a model (`torclm chat --model-dir <folder>`: one turn a line, the reply streamed, `--no-think`, `--context`, `--max-tokens`). How to build and run it is in [CONTRIBUTING.md](CONTRIBUTING.md#the-torclm-command).

## How it is built

AI agents write the code. A human maintainer directs the work and reviews it. "Designed for humans" is a requirement, not a slogan: each subsystem has a short note in plain words ([GPU runtime](docs/gpu-runtime.md), [checkpoints](docs/checkpoints.md), [tokenizer and template](docs/tokenizer-and-template.md), [checks](docs/checks.md), [kernels](docs/kernels.md), [Qwen3](docs/qwen3.md)), each milestone ends with a walkthrough a person can follow, and a slower, readable reference path stays beside every fast kernel.

Agents working in this repository follow [AGENTS.md](AGENTS.md). Contributors, human or not, follow [CONTRIBUTING.md](CONTRIBUTING.md).

## How it is checked

These are the rules, and they apply from the first kernel on. Every kernel must be tested against a float64 reference, with a planted fault that makes the test fail. A model counts as done only when its output matches an independent reference implementation, and tolerances are never loosened to pass. Rules that a script can check are checked by a script (`cargo xtask rules`, already in CI). A published number must come with its receipt: the commit, the toolchain image, the checkpoint revision, the exact command and the state of the machine.

## Hardware

Any machine with compute capability 12.1, on Linux, with driver R580 (CUDA 13.0) or newer.

- **DGX Spark and other GB10 systems**: supported and tested.
- **RTX Spark desktops**: best effort, untested.
- **Memory size** does not matter to the code. Before loading a model, the engine works out what the machine can hold and says so if the model does not fit.

Nothing else is a target: no other GPUs, no Windows, no WSL2.

Kernels are compiled ahead of time for `sm_121a`. Nothing is compiled from PTX on your machine.

## Toolchain honesty

The kernels are written in Rust with NVIDIA's [cuda-oxide](https://github.com/NVIDIA/cuda-rust), which depends on unstable compiler internals. That is why the build sets `RUSTC_BOOTSTRAP=1`: it lets a stable Rust compiler use features that are normally nightly-only. It is not a fully supported way to build Rust, and a compiler update can break it.

So the compiler is pinned (`rust-toolchain.toml`), the cuda-oxide revision is pinned, and the whole toolchain (CUDA, LLVM, Rust) is pinned in a container image, `toolchain/Dockerfile`, so a build is reproducible. Moving to a newer compiler or cuda-oxide is deliberate, planned work.

## Licence

Apache-2.0, see [LICENSE](LICENSE) and [NOTICE](NOTICE). Contributions are under the [DCO](CONTRIBUTING.md#sign-off). Ideas taken from other engines are credited in [CREDITS.md](CREDITS.md); no code is copied from them.
