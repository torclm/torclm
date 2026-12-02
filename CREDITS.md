# Credits

TorcLM's code is its own. These are the ideas it took from reading other open-source engines, with the exact commit and file where each was read. Nothing was copied.

Format: `repo@sha:path`, the repository, the commit that was read, and the file.

| Idea | Where it was read |
| --- | --- |
| One token budget per step, no separate prefill and decode phases; preemption by recompute | `vllm-project/vllm@62d4bc3:vllm/v1/core/sched/scheduler.py` |
| Hash-chain prefix cache: hash of parent, tokens and extra keys, LRU free queue, full blocks only | `vllm-project/vllm@62d4bc3:docs/design/prefix_caching.md` |
| Prefix-cache snapshots of recurrent state at block-aligned positions, found by a right-to-left scan | `vllm-project/vllm@62d4bc3:vllm/v1/core/single_type_kv_cache_manager.py` |
| Rolling back recurrent state after rejected drafts by choosing a state slot | `vllm-project/vllm@62d4bc3:vllm/v1/attention/backends/gdn_attn.py` |
| Aging beside longest-prefix-match scheduling, and staggering requests that share an uncached prefix | `sgl-project/sglang@297e54f:python/sglang/srt/managers/schedule_policy.py` |
| A pool of recurrent-state slots addressed by a per-batch slot table, with snapshots for prefix reuse | `EricLBuehler/mistral.rs@21da642:mistralrs-core/src/kv_cache/hybrid_cache/recurrent_pool.rs` |
| A float64-referenced kernel contract with planted controls that must fail | `ashhart/TensorFold@f38491e:docs/kernel-contract.md` |
| Sampling noise keyed by (seed, position, token id), so a drafted reply equals a plain one | `MiaAI-Lab/Inkling-2-Mini-DGX-Spark-TensorFold@3c1c460:patches/0008` |
| Oracle vectors per checkpoint: fixed prompts, greedy continuations, top logprobs | `antirez/ds4@b3f5018:tests/test-vectors/README.md` |
| Kernel-test hygiene: float64 CPU reference, output canaries, compute-sanitizer as a release step | `antirez/ds4@b3f5018:QA_BEFORE_RELEASES.md` |
| A written "what every change must include" checklist | `jesdga95/basalt@584bf07:CONTRIBUTING.md` |
| Mechanical rules as scripts that fail CI | `jesdga95/basalt@584bf07:tools/check_model_layering.sh` |
| A short agent rules file | `jesdga95/basalt@584bf07:AGENTS.md` |
| Launch contracts that make the host prove buffer lengths before a kernel runs | `midagedev/bloomery@78a44bd:docs/cuda-oxide.md` |
| ReplaySSM: record the accepted inputs and fold them into recurrent state in closed form | `Neroued/ninfer@22c225b:docs/maintainer/speculative-decoding.md` |

Thanks to the people behind these projects, and to NVIDIA for [cuda-oxide](https://github.com/NVIDIA/cuda-rust), on which the kernels are built.
