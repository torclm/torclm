# Credits

TorcLM's code is its own. These are the ideas it took from reading other open-source engines, with the exact commit and file where each was read. Nothing was copied.

Format: `repo@sha:path`, the repository, the commit that was read, and the file.

| Idea | Where it was read |
| --- | --- |
| One token budget per step, no separate prefill and decode phases; preemption by recompute | `vllm-project/vllm@62d4bc3c7e33b1b6c906e233e6af2d3506c482ca:vllm/v1/core/sched/scheduler.py` |
| Capping one prompt chunk per step so a long prefill cannot starve the others, and lifting the cap when only one request is eligible (`long_prefill_token_threshold`) | `vllm-project/vllm@62d4bc3c7e33b1b6c906e233e6af2d3506c482ca:vllm/v1/core/sched/scheduler.py` (lines 770-786) |
| The two hub routes a model download needs (a repository's files at a revision, one file's bytes at a commit) and the Hugging Face cache's layout (`blobs/`, `snapshots/<commit>/` of relative links, `refs/<revision>`) | `huggingface/hf-hub@b86d34cbddb4468eb50eb5d2977eddd0a28d2a44:src/api/sync.rs`, `src/lib.rs` |
| A block manager and a two-queue scheduler with preemption by recompute, small enough to read in one sitting | `GeeeekExplorer/nano-vllm@bb823b3e06983d71485a8e1f23715ebd87d98ef8:nanovllm/engine/block_manager.py`, `nanovllm/engine/scheduler.py` |
| One engine thread that owns the model, fed by a bounded channel from the HTTP runtime | `EricLBuehler/mistral.rs@21da642fdd2210c30ca4028e1eabdd28e9c602fd:mistralrs-core/src/lib.rs` |
| Matrix tiles whose reduction order depends only on the weight's shape, so a row's result does not depend on its batch companions (BF16 `mma.sync` with `ldmatrix` and `cp.async` stages on GB10) | `ashhart/TensorFold@f38491ee6bc12b856d409917e5fc4a8b2ca1f3a0:zig/kernels/cuda/common/qmm_frag.cuh` |
| The Philox 4x32-10 counter-based generator, written from its specification and checked against Random123's known-answer vectors | Salmon, Moraes, Dror and Shaw, "Parallel random numbers: as easy as 1, 2, 3", SC 2011 (the Random123 paper) |
| Hash-chain prefix cache: hash of parent, tokens and extra keys, LRU free queue, full blocks only | `vllm-project/vllm@62d4bc3c7e33b1b6c906e233e6af2d3506c482ca:docs/design/prefix_caching.md` |
| A prefix-cache block pool: reference counts, a hit block taken out of the eviction queue before new blocks are allocated, a request's blocks freed last first so its tail is evicted first, a SHA-256 chain whose root names what else changes K and V, and a hit capped so the last token is computed | `vllm-project/vllm@281bfa5e317d9d821582b712efc3c2cb8959caaa:vllm/v1/core/block_pool.py`, `vllm/v1/core/kv_cache_manager.py`, `vllm/v1/core/kv_cache_utils.py`, `docs/design/prefix_caching.md` |
| The request field `cache_salt` (a non-empty string of at most 128 characters) mixed into a request's block names, so different salts share no block | `vllm-project/vllm@281bfa5e317d9d821582b712efc3c2cb8959caaa:vllm/v1/core/kv_cache_utils.py` (`generate_block_hash_extra_keys`), `vllm/entrypoints/openai/chat_completion/protocol.py`, `vllm/entrypoints/generate/base/protocol.py` (`validate_cache_salt`) |
| Prefix-cache snapshots of recurrent state at block-aligned positions, found by a right-to-left scan | `vllm-project/vllm@62d4bc3c7e33b1b6c906e233e6af2d3506c482ca:vllm/v1/core/single_type_kv_cache_manager.py` |
| Rolling back recurrent state after rejected drafts by choosing a state slot | `vllm-project/vllm@62d4bc3c7e33b1b6c906e233e6af2d3506c482ca:vllm/v1/attention/backends/gdn_attn.py` |
| Aging beside longest-prefix-match scheduling, and staggering requests that share an uncached prefix | `sgl-project/sglang@297e54fd105e974cdf401e5b4d20253a22c16f90:python/sglang/srt/managers/schedule_policy.py` |
| A pool of recurrent-state slots addressed by a per-batch slot table, with snapshots for prefix reuse | `EricLBuehler/mistral.rs@21da642fdd2210c30ca4028e1eabdd28e9c602fd:mistralrs-core/src/kv_cache/hybrid_cache/recurrent_pool.rs` |
| A float64-referenced kernel contract with planted controls that must fail | `ashhart/TensorFold@f38491ee6bc12b856d409917e5fc4a8b2ca1f3a0:docs/kernel-contract.md` |
| Sampling noise keyed by (seed, position, token id), so a drafted reply equals a plain one | `MiaAI-Lab/Inkling-2-Mini-DGX-Spark-TensorFold@3c1c460cc9e0d1aeee97060f99c76ea45c8de92d:patches/0008-mini-lazy-head.patch` |
| Oracle vectors per checkpoint: fixed prompts, greedy continuations, top logprobs | `antirez/ds4@b3f50180ec2c7324892be1f50bc83555ccb8d5e7:tests/test-vectors/README.md` |
| Comparing a candidate with a reference by top-k log-probability overlap, tolerant of near-ties, instead of exact text | `vllm-project/vllm@62d4bc3c7e33b1b6c906e233e6af2d3506c482ca:tests/models/utils.py` (`check_logprobs_close`) |
| Kernel-test hygiene: float64 CPU reference, output canaries, compute-sanitizer as a release step | `antirez/ds4@b3f50180ec2c7324892be1f50bc83555ccb8d5e7:QA_BEFORE_RELEASES.md` |
| A written "what every change must include" checklist | `jesdga95/basalt@584bf07c217abd88571b939c795c22b1d0a345de:CONTRIBUTING.md` |
| Mechanical rules as scripts that fail CI | `jesdga95/basalt@584bf07c217abd88571b939c795c22b1d0a345de:tools/check_model_layering.sh` |
| A short agent rules file | `jesdga95/basalt@584bf07c217abd88571b939c795c22b1d0a345de:AGENTS.md` |
| The reference implementation the oracles are generated with, and whose Qwen3 conventions (RoPE table and rotation, attention, RMSNorm and where each result is rounded) the engine mirrors | `huggingface/transformers@52b080b6416a7897e2af90febeb4dfad22b84d19:src/transformers/models/qwen3/modeling_qwen3.py` |
| YaRN's RoPE frequencies (the correction range from `beta_fast` and `beta_slow`, the linear ramp, the blend of interpolated and extrapolated frequencies, in FP32) and its attention factor `0.1 ln(factor) + 1`, which the engine's YaRN table mirrors operation for operation | `huggingface/transformers@52b080b6416a7897e2af90febeb4dfad22b84d19:src/transformers/modeling_rope_utils.py` (`_compute_yarn_parameters`) |
| `--hf-overrides` as the way to turn YaRN on (a JSON object over the model's configuration, `rope_parameters` with `rope_type` `yarn`), and the Qwen3 long-context recipe it serves unchanged | `vllm-project/vllm@281bfa5e317d9d821582b712efc3c2cb8959caaa:vllm/config/model.py` (`hf_overrides`), `docs/features/context_extension.md`, `recipes/models/Qwen/Qwen3-8B.yaml` |
| Launch contracts that make the host prove buffer lengths before a kernel runs | `midagedev/bloomery@78a44bd5423ef9a3bcaa423c2403950f0314c4b2:docs/cuda-oxide.md` |
| ReplaySSM: record the accepted inputs and fold them into recurrent state in closed form | `Neroued/ninfer@22c225b6017d228ed21c9bf1464d3d9ff24b46de:docs/maintainer/speculative-decoding.md` |
| Reading Qwen3's reasoning split: the `<think>`/`</think>` delimiters, whitespace after the closing tag dropped, and where the reply starts decided from the prompt | `vllm-project/vllm@2503f10dbfcebf17e3234bab4c2928d9655344f2:rust/src/parser/src/reasoning/qwen3.rs` |
| Reading the Hermes tool-call format (`<tool_call>` JSON bodies) and holding back a suffix that could be a partial tag while streaming | `vllm-project/vllm@2503f10dbfcebf17e3234bab4c2928d9655344f2:vllm/tool_parsers/hermes_tool_parser.py` |
| Reading the Qwen2.5 tool-call detector: the same `<tool_call>` format, parsed whole once its closing tag arrives, a body that is not JSON skipped | `sgl-project/sglang@4d2b0aea4af1b3d2b7e90c10a46c6e07382c3a4d:python/sglang/srt/function_call/qwen25_detector.py` |
| Presence and frequency penalties, OpenAI's definition: the logit loses the frequency penalty times the count of each id generated in the reply and the presence penalty once, prompt ids not counted, applied before the sampling choice (greedy included), logprobs left raw by default | `vllm-project/vllm@b338d2085f78c39e0085b80daf79ba70f7021fc0:vllm/v1/worker/gpu/sample/penalties.py`, `vllm/v1/worker/gpu/sample/sampler.py`, `vllm/model_executor/layers/utils.py` (`apply_penalties`) |

Thanks to the people behind these projects, and to NVIDIA for [cuda-oxide](https://github.com/NVIDIA/cuda-rust), on which the kernels are built.
