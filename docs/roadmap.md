# Roadmap

Each milestone ends with its tests and receipts, and a walkthrough a person can follow. M0 was a private spike that settled the toolchain; the public history starts at M1. There are no dates: the project moves at the pace of its review.

Current: pre-alpha. M3 is built, awaiting the owner's review (receipts in the pull requests); release 0.1 comes after it. M3: `torclm serve` answers OpenAI's Chat Completions for several requests at once, batched step by step, and every answer still passes the comparison rule M2 fixed in advance.

| # | Milestone | Done when |
| --- | --- | --- |
| M0 | Toolchain spike (private, throwaway) | In the pinned container on a GB10 machine: the streaming read ceiling measured with a plain read kernel; a BF16 decode GEMV, an NVFP4 GEMM, and a decode attention kernel, each in Rust and as a CUDA C++ baseline; cubins built with CUDA 13.5's `ptxas` run on the stock R580 driver; Nsight Systems, Nsight Compute and compute-sanitizer work; weight-loading options measured. The outcome was a go for Rust kernels. Done |
| M1 | Public repository and foundations | Workspace, rule scripts and CI; the `torclm-gpu` memory budget and arenas; safetensors loading; tokenizer and chat template; oracle generation for Qwen3-8B. Done |
| M2 | Qwen3-8B, correct | One request, BF16, greedy output matches the oracle; `torclm chat` works. On all eight oracle prompts, the free run and the teacher-forced run pass the rule and tolerances committed before the first forward pass, and the corpus NLL differs by 0.000238 against a tolerance of 0.0044 ([checks](checks.md#the-oracle-comparison-rule-cratestorclm-oracle)). Speed was not M2's goal: decode takes about 70 ms a token (about 14 tokens per second) against a bandwidth floor of about 60 ms at the best streaming rate measured, and prefill still runs on the reference GEMM. Done |
| M3 | Serving | Engine thread, scheduler, paged KV, chunked prefill, continuous batching, streaming OpenAI Chat API, cancellation; a tensor-core BF16 matrix kernel for prompt processing, so that 0.1 processes prompts at usable speed; the engine equality tests pass. First release, 0.1. Built, awaiting the owner's review: all of it is in, the oracle comparison and the eight engine equality tests pass (E1 in both modes, E4 in the reproducible mode, the others in the default mode), and the owner's speed targets are met (1.54 s to the first token of a 4,000-token prompt against 3; 14.3 and 14.0 tokens/s for one request at a short and a 4K context against 14 and 12; 55 tokens/s for four requests at 1K against 45; [serving](serving.md), [checks](checks.md)) |
| M4 | Qwen3-8B, fast | NVFP4 path, CUDA graphs and PDL, prefix cache, full sampling, `torclm bench`; at vLLM's level on a GB10 machine |
| M5 | Qwen3.8-27B | Gated DeltaNet (sequential reference and chunked prefill), recurrent state pool and snapshots, the model's attention specifics, FP8 GEMMs for its FP8 layers; plain decoding at 85 % or more of the measured streaming ceiling |
| M6 | Drafters and the agent APIs | DFlash2 with state rollback and adaptive length; llguidance grammars, tool calls, reasoning, stateless Responses and Anthropic Messages; faster than SGLang on every line of the benchmark table published with M6 |
| M7 | Inkling 2 Mini | MoE NVFP4 grouped GEMM, the loop with per-pass caches, sliding windows, the drafter head; optionally an exact-preserving lazy output head |
| M8 | 1.0 | Quality test published, default profile fixed, 32 and 64 GB memory profiles checked by simulation, one-command install, metrics, complete docs; a comparison against a frozen version of the closest Spark-specific engine |

After 1.0: vision (1.1), an SSD prefix cache behind a flag (off by default), further models, and two nodes.
