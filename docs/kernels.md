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

The kit's pieces for a check: `random_bf16` (reproducible BF16-exact inputs), `upload` and `download` (BF16 buffers, synchronized), `expect_pass`, `expect_planted` and `bench`.

## The bounds

Bounds are derived from the arithmetic, never tuned, and a test is never made to pass by loosening one (`torclm_reference::compare::bounds`):

| Bound | Meaning |
| --- | --- |
| `ulps(n, want)` | `n` BF16 steps at the size of the expected value, for operations with one rounding (add, SwiGLU, copies). |
| `dot(k, sum_abs)` | `k * 2^-24 * sum_abs`: the error of a length-`k` dot product accumulated in FP32 in any order, where `sum_abs` is the sum of the magnitudes of the products. |
| `dot_output(want, k, sum_abs)` | One BF16 step at the result plus `dot`: a matrix-vector product rounded to BF16. |
| `attention(want, max_abs_v, max_abs_score_terms, context)` | One step plus `2 * max|v| * (dot(128, score terms) + (context + 2) * 2^-24)`: the score error through the softmax, and the error of summing the probabilities. |

A BF16 step is the spacing of BF16 values at `|x|`, `2^-133` at zero. Rounding to BF16 in the references goes straight from float64 (ties to even), never through `f32`, which would round twice.

## How to read a kernel

- The file starts with what the module does in plain words. Every `#[kernel]` function is named `<module>_<what>` and has a short doc comment saying what each thread or block computes.
- The launch contract (`requires = (...)`) lists what the host guarantees about sizes. Every `get_unchecked` has a `// SAFETY:` line that follows either from that contract or from a bound check in the kernel itself. Device-side indices (token ids, positions) are bounds-checked in the kernel as well as on the CPU: a launch contract cannot see device memory.
- The readable reference kernel comes first, the fast one after it, and both give the same results.

## The gate

Every kernel module lists itself in `crates/torclm-kernels/src/registry.rs` (`ModuleInfo` in `MODULES`, a field of `Kernels`). Unit tests of `torclm-gpu-checks`, which CI runs, fail if a `#[kernel]` function is missing from the registry, if a file holding a `#[cuda_module]` is not registered, if a pin in `resources.toml` names no kernel, or if a kernel has no pin. The GPU check `resources_match_pins` compares the registers, local and shared memory `ptxas` gave each kernel with its pin. It always runs, even with `--only`.

## Kernels

None beyond the two probe kernels yet (`probe.rs`): they read a large buffer once and measure the streaming bandwidth that every decode kernel is held against.
