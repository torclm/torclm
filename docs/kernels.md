# Kernels

Every GPU kernel in TorcLM is written in Rust (cuda-oxide), lives in `crates/torclm-kernels/src/<module>.rs`, and is checked the same way. This page explains the kit those checks are made of, the bounds a result is held to, and how to read a kernel. Each kernel gets its own short section below, added by the change that adds the kernel.

## Precision

Weights are BF16 as stored, activations are BF16 between kernels, and everything inside a kernel is FP32. The roundings to BF16 that the kernels mirror, and the float64 references reproduce, are: the RMSNorm output before the weight multiply, the RoPE cos/sin table (FP32, then BF16), the SiLU output before the multiply by `up`, every residual add, and the logits out of the final projection. Attention keeps scores and probabilities in FP32.

## The kit, for every kernel

1. **A readable reference kernel**, kept forever beside the fast one, so a person can read what the fast kernel must compute.
2. **A float64 CPU reference** in `crates/torclm-reference` (`ops`: `embed`, `add`, `swiglu`, `rms_norm`, `rope`, `attention`, `matmul_t`). It takes BF16-exact inputs, computes in float64, and rounds to BF16 at the mirrored points, nowhere else. It runs over the shapes the engine serves and the edge sizes.
3. **One comparator** (`torclm_reference::compare::compare`) with a bound per element. It reports the first element outside its bound; a non-finite result beside a finite reference always fails.
4. **A planted fault** that must make the same comparator fail at the planted place (`expect_planted` in `crates/torclm-gpu-checks/src/kit.rs`). A check that cannot fail proves nothing.
5. **Pinned resources** in `crates/torclm-kernels/resources.toml`: registers, local and shared memory. `local_bytes` is always 0: local memory means a spill or a stack frame.
6. **An `INFO` micro-benchmark** (`bench` in the kit): microseconds, GB/s and TFLOP/s, and the share of the day's measured streaming ceiling. Information, never a verdict.
7. **A section in this page.**

The kit's pieces for a check: `random_bf16` and `small_integers` (reproducible BF16-exact inputs, the second for the exact-input case), `upload` and `download` (BF16 buffers, synchronized), `expect_pass`, `expect_planted` and `bench`.

## The bounds

Bounds are derived from the arithmetic, never tuned, and a test is never made to pass by loosening one (`torclm_reference::compare::bounds`). Each function documents its derivation in one line.

| Bound | Meaning |
| --- | --- |
| `exact()` | Zero: a gather or a copy must not change a value. |
| `add(want)` | One BF16 step: the kernel's FP32 sum can only flip the BF16 rounding of a near-tie. |
| `swiglu(want)`, `rms_norm(want)` | Three steps. Both round twice (SiLU, or the normalized value, to BF16, then the product): an FP32 `expf`, `rsqrt` or sum of squares can land the intermediate on the other side of a BF16 rounding boundary (up to two steps of the product), and the final rounding can flip once more. |
| `rope(want, sum_abs)` | Two products and a subtraction in FP32 (depth 2) on the shared BF16 table values: `dot_output(want, 2, \|a c\| + \|b s\|)`. |
| `dot(depth, sum_abs)` | Higham's `gamma_depth * sum_abs`, `gamma_h = h u / (1 - h u)`, `u = 2^-24`, valid for any summation order. `depth` is the longest chain of rounded operations the kernel performs from a product to the result: the multiply, the terms one thread adds in sequence, and the levels of the reduction tree. Each kernel states its depth. A serial depth of `K` hides a dropped term at large `K` (at `K = 12288` one dropped term is smaller than the bound), a tree's depth of a few dozen does not. |
| `dot_output(want, depth, sum_abs)` | A dot product rounded to BF16: `ulp(\|want\| + d) + d` with `d = dot(depth, sum_abs)`; the `ulp` at the largest reachable value covers an error that carries the result into the next binade. |
| `attention(want, max_abs_v, max_abs_score_terms, context)` | One step plus `2 * max\|v\| * (dot(128, score terms) + (context + 2) * 2^-24)`: the score error (worst case, a serial 128-term sum) through the softmax, and the error of summing the probabilities. `ops::attention` returns `max_abs_v` and `max_abs_score_terms` for each `(token, head)`; the score terms include the softmax scale. It assumes an FP32 `expf` within a few ulps. |

A BF16 step is the spacing of BF16 values at `|x|`, `2^-133` at zero. Rounding to BF16 in the references goes straight from float64 (ties to even), never through `f32`, which would round twice.

### The exact-input case

Random inputs cannot tell a correct kernel from one that drops a single term: the bounds above are loose enough to hide it. So every kernel with a dot product or a sum also runs the exact-input case of the kit: `small_integers(seed, n, max_abs)` gives integers up to 256, which are BF16 values, and while `exact_in_fp32(k, max_abs)` holds (`k * max_abs^2 < 2^24`) every product and every partial sum, in any order, is an integer FP32 holds exactly. A correct kernel must then equal `round(exact result)` with `bounds::exact()` (zero): any difference is a bug, not rounding.

### The RoPE table

`ops::rope_table(head_dim, theta, positions)` is the one definition of the cos/sin table (for the references now and the engine later), built the way the Hugging Face rotary embedding builds it: FP32 `inv_freq`, one FP32 product with the position, FP32 `cos` and `sin`, then BF16. Source: `huggingface/transformers@52b080b6416a7897e2af90febeb4dfad22b84d19:src/transformers/models/qwen3/modeling_qwen3.py` (v5.23.0): `compute_default_rope_parameters` (about lines 103-119) for `inv_freq`, and the rotary module's `forward` (about lines 123-129) for the angle (an elementwise FP32 product `position_ids.float() * inv_freq.float()`, no matrix product and no autocast block in this version), `cos`, `sin` and the final `.to(x.dtype)`. `attention_scaling` is 1.0 for the default rope type (Qwen3-8B has `rope_scaling` null). Not run against torch here; the M2 oracle comparison checks it end to end. A table built in float64 differs on some entries at large positions, so the order is part of the definition; `ops::rope` takes the table as an input.

## How to read a kernel

- The file starts with what the module does in plain words. Every `#[kernel]` function is named `<module>_<what>` and has a short doc comment saying what each thread or block computes.
- The launch contract (`requires = (...)`) lists what the host guarantees about sizes. Every `get_unchecked` has a `// SAFETY:` line that follows either from that contract or from a bound check in the kernel itself. Device-side indices (token ids, positions) are bounds-checked in the kernel as well as on the CPU: a launch contract cannot see device memory.
- The readable reference kernel comes first, the fast one after it, and both give the same results.

## The gate

Every kernel module lists itself in `crates/torclm-kernels/src/registry.rs` (`ModuleInfo` in `MODULES`, a field of `Kernels`). Unit tests of `torclm-gpu-checks`, which CI runs, walk `crates/torclm-kernels/src/` recursively (a file belongs to the module named by its first path component, as the prefix rule reads it) and fail if a `#[kernel]` function is missing from the registry, if a file holding a `#[cuda_module]` is not registered, if a pin in `resources.toml` names no kernel, or if a kernel has no pin. The GPU check `resources_match_pins` compares the registers, local and shared memory `ptxas` gave each kernel with its pin. It always runs, even with `--only`.

## Kernels

None beyond the two probe kernels yet (`probe.rs`): they read a large buffer once and measure the streaming bandwidth that every decode kernel is held against.
