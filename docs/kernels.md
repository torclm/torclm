# Kernels

Every GPU kernel in TorcLM is written in Rust (cuda-oxide), lives in `crates/torclm-kernels/src/<module>.rs`, and is checked the same way. This page explains the kit those checks are made of, the bounds a result is held to, and how to read a kernel. Each kernel gets its own short section below, added by the change that adds the kernel.

## Precision

Weights are BF16 as stored, activations are BF16 between kernels, and everything inside a kernel is FP32. The roundings to BF16 that the kernels mirror, and the float64 references reproduce, are: the RMSNorm output before the weight multiply, the RoPE cos/sin table (FP32, then BF16) and the two products and the sum of the rotation, the SiLU output before the multiply by `up`, every residual add, and the logits out of the final projection. Attention keeps scores and probabilities in FP32.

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
| `rope()` | Zero. RoPE rounds like the model: each of the two products to BF16, then their sum (three roundings). A product of two BF16 values is exact in FP32, and so is the sum of two BF16 values whose exponents differ by at most 16; past that the smaller one cannot move the BF16 result. The kernel therefore equals the float64 reference bit for bit. |
| `dot(depth, sum_abs)` | Higham's `gamma_depth * sum_abs`, `gamma_h = h u / (1 - h u)`, `u = 2^-24`, valid for any summation order. `depth` is the longest chain of rounded operations the kernel performs from a product to the result: the multiply, the terms one thread adds in sequence, and the levels of the reduction tree. Each kernel states its depth. A serial depth of `K` hides a dropped term at large `K` (at `K = 12288` one dropped term is smaller than the bound), a tree's depth of a few dozen does not. |
| `dot_output(want, depth, sum_abs)` | A dot product rounded to BF16: `ulp(\|want\| + d) + d` with `d = dot(depth, sum_abs)`; the `ulp` at the largest reachable value covers an error that carries the result into the next binade. |
| `attention(want, max_abs_v, max_abs_score_terms, score_depth, context)` | One step plus `2 * max\|v\| * (dot(score_depth, score terms) + (context + 2) * 2^-24)`: the score error through the softmax (which can double it), and the error of summing the probabilities and the weighted values serially over the context. `score_depth` is the kernel's own, the longest chain of rounded operations in one score (`attention::SCORE_DEPTH`, 10), not a serial worst case over 128 terms. `ops::attention` returns `max_abs_v` and `max_abs_score_terms` for each `(token, head)`; the score terms include the softmax scale. It assumes an FP32 `expf` within a few ulps. |

A BF16 step is the spacing of BF16 values at `|x|`, `2^-133` at zero. Rounding to BF16 in the references goes straight from float64 (ties to even), never through `f32`, which would round twice.

### The exact-input case

Random inputs cannot tell a correct kernel from one that drops a single term: the bounds above are loose enough to hide it. So every kernel with a dot product or a sum also runs the exact-input case of the kit: `small_integers(seed, n, max_abs)` gives integers up to 256, which are BF16 values, and while `exact_in_fp32(k, max_abs)` holds (`k * max_abs^2 < 2^24`) every product and every partial sum, in any order, is an integer FP32 holds exactly. A correct kernel must then equal `round(exact result)` with `bounds::exact()` (zero): any difference is a bug, not rounding.

### The RoPE table

`ops::rope_table(head_dim, theta, positions)` is the one definition of the cos/sin table (for the references now and the engine later), built the way the Hugging Face rotary embedding builds it: FP32 `inv_freq`, one FP32 product with the position, FP32 `cos` and `sin`, then BF16. Source: `huggingface/transformers@52b080b6416a7897e2af90febeb4dfad22b84d19:src/transformers/models/qwen3/modeling_qwen3.py` (v5.23.0): `compute_default_rope_parameters` (about lines 103-119) for `inv_freq`, and the rotary module's `forward` (about lines 123-129) for the angle (an elementwise FP32 product `position_ids.float() * inv_freq.float()`, no matrix product and no autocast block in this version), `cos`, `sin` and the final `.to(x.dtype)`. `attention_scaling` is 1.0 for the default rope type (Qwen3-8B has `rope_scaling` null). Not run against torch here; the M2 oracle comparison checks it end to end. A table built in float64 differs on some entries at large positions, so the order is part of the definition; `ops::rope` takes the table as an input, and so does the kernel: the table is built once on the CPU by this function and uploaded, and the device never computes a `cos` or a `sin`, so kernel and reference read the same BF16 values by construction (nothing to prove equal).

## How to read a kernel

- The file starts with what the module does in plain words. Every `#[kernel]` function is named `<module>_<what>` and has a short doc comment saying what each thread or block computes.
- The launch contract (`requires = (...)`) lists what the host guarantees about sizes. Every `get_unchecked` has a `// SAFETY:` line that follows either from that contract or from a bound check in the kernel itself. Device-side indices (token ids, positions) are bounds-checked in the kernel as well as on the CPU: a launch contract cannot see device memory.
- The readable reference kernel comes first, the fast one after it, and both give the same results.

## The gate

Every kernel module lists itself in `crates/torclm-kernels/src/registry.rs` (`ModuleInfo` in `MODULES`, a field of `Kernels`). Unit tests of `torclm-gpu-checks`, which CI runs, walk `crates/torclm-kernels/src/` recursively (a file belongs to the module named by its first path component, as the prefix rule reads it) and fail if a `#[kernel]` function is missing from the registry, if a file holding a `#[cuda_module]` is not registered, if a pin in `resources.toml` names no kernel, or if a kernel has no pin. The GPU check `resources_match_pins` compares the registers, local and shared memory `ptxas` gave each kernel with its pin. It always runs, even with `--only`.

## Kernels

The two probe kernels (`probe.rs`) read a large buffer once and measure the streaming bandwidth that every decode kernel is held against. The first four kernels below are the row kernels of the forward pass: each works on rows of BF16 values, reads and writes BF16, and computes in FP32. Their checks are in `crates/torclm-gpu-checks/src/kernels_rows/`; resources are pinned in `resources.toml`. Each kernel is its own readable reference (a gather, an add and a pointwise function have no faster variant yet whose result would need comparing with a simpler one), and the float64 reference is `torclm_reference::ops`. Device buffers are passed as `&DeviceBuffer<Bf16>`, which is also what `Arena::view_as` gives, so weights in an arena region need no copy. The `Bf16` wrapper (`#[repr(transparent)]` over `u16`) is accepted by cuda-oxide as a kernel parameter element, `&[Bf16]` and `DisjointSlice<Bf16>`; `Bf16::from_f32` (round to nearest, ties to even) is the one rounding the kernels use.

### `embed_gather_rows`: embedding lookup

What it computes: `out[r] = table[ids[r]]` for every row `r`, rows of `width` values. It serves the embedding lookup and the choice of the logit rows. One thread per output value, on a grid of (`ceil(width / 256)` blocks across, one block row per output row, at most 65,535 rows): the thread at column `c` of row `r` copies value `c` of row `ids[r]`. The output is a `DisjointSlice` indexed by (row, column) with the row width bound by the host, so the write is the safe `get_mut`. An id at or past `rows_in_table` writes nothing, and the output row stays as it was: the CPU refuses such ids before the launch, and the kernel does not trust it, since a launch contract cannot see device memory. No rounding, no accumulation. Bound: `exact()`.

Checks: `embed_matches_cpu` (width 4096, the 151,936-row table; one id at each end of the table, then 17 and 1,143 rows with a repeat), `embed_out_of_range_id_writes_nothing` (the id equal to the row count, one far past it, between valid ids; the rows of the bad ids keep their old contents). Planted fault: one table value changed after the reference was made; the comparator's first mismatch must be that column of the first row using that id, and the check also requires every row using the id to differ there. Resources: 14 registers, no local memory, no shared memory.

### `add_apply`: residual add

What it computes: `out[i] = round(a[i] + b[i])`, the sum in FP32 and one rounding to BF16, as the model rounds every residual add. One thread per element, no accumulation (depth 1: a single addition). Bound: `add(want)`, one BF16 step (the FP32 rounding of the sum can only flip the BF16 rounding of a near-tie).

Checks: `add_matches_cpu` (n = 4096 × 1, 17, 1,143; pairs that cancel exactly and addends too small to move the sum), the exact-input case (integers up to 256, bound zero), and the planted fault (one `a` value moved by 16, caught at that index). Resources: 12 registers, no local, no shared.

### `swiglu_apply`: SwiGLU

What it computes: `out[i] = round(round(silu(gate[i])) * up[i])` with `silu(g) = g / (1 + exp(-g))` in FP32. The two roundings are the model's: SiLU is rounded to BF16 before the multiply by `up`, then the product. One thread per element. `exp` is the CUDA math library's `expf` (a couple of ulps), which is why the bound is the three steps of `swiglu(want)`: an FP32 result can sit on the other side of a BF16 rounding boundary than the float64 one. Large negative gates are safe: `exp` overflows only past 88.7, and `g / inf` is a signed zero.

Checks: `swiglu_matches_cpu` (width 12,288; rows 1, 17, 1,143, 4,096; every row starts with the gates ±20, ±88, ±30, ±60, 0, ±1, 0.5). The exact-input case uses integer gates from 20 to 256 and zeros, where `round(silu(g)) == g` in FP32 and float64 alike (SiLU differs from `g` by 2e-9 of itself, far below half a BF16 step), and small-integer `up`: bound zero. Planted fault: one `up` value negated at an element whose result is large. Resources: 20 registers, no local, no shared.

### `rmsnorm_rows`: RMSNorm

What it computes, per row of `width` values: `inv = 1 / sqrt(mean(x^2) + eps)`, then `out = round(round(x * inv) * weight)`. The normalized value is rounded to BF16 before the weight multiply, as the model does. One block of 256 threads per row. Each thread adds the squares of its values (`t`, `t + 256`, ...) in order, a butterfly adds the 32 lanes of each warp, the eight warp sums go to shared memory (32 bytes) and every thread adds them in order. The square root and the divide are correctly rounded and happen once per row (the design note says `rsqrt`; `1 / sqrt` is the same function but not the same value, since the `rsqrt` instruction is approximate, and it is exact at the powers of four the exact-input case uses). The row is read twice, the second time from cache.

Accumulation depth, stated in `rmsnorm::sum_depth(width)`: the square (1), the terms one thread adds (`ceil(width / 256)`: 16 at width 4,096, 1 at 128), the 5 butterfly levels and the 7 additions across the warps: 29 at width 4,096 and 14 at 128. The four roundings of the inverse after the sum (divide by the width, add `eps`, square root, `1 /`) are not counted: they are negligible against the sixteenth-of-a-step margin below. All terms are positive, so Higham's relative error of the sum is `gamma(depth)`, about `1.7e-6` at width 4,096; the inverse takes half of it. A unit test requires that to stay under a sixteenth of a BF16 step, which is what the three steps of `bounds::rms_norm(want)` assume (a flip of the intermediate rounding, up to two steps of the product, then the final rounding). `eps` must be finite and at least zero (the model's is 1e-6); with `eps = 0`, an all-zero row divides by zero, as in PyTorch.

Checks: `rmsnorm_matches_cpu` (widths 4,096 and 128; rows 1, 17, 1,143, 4,096; an all-zero row and a row of values up to 6e4 in every case from 17 rows). The exact-input case is a row set whose mean square is exactly 4 with `eps = 0` (twos, fours and one sixteen per row, signs random, integer weights): the sum of squares is exact in any order and `rsqrt(4) = 0.5`, so the bound is zero, and dropping the big term or a warp changes the result. `rmsnorm_weight_from_arena_view`: the weight comes from an arena region off offset zero through `view_as`. Planted fault: one weight value negated; every row's value at that column differs, the first mismatch is that column of row 0. Resources: 26 registers, no local, 32 bytes of shared memory.

### `rope_apply_and_store`: RoPE and the KV-cache write

The next two kernels decide which positions the model reads and what it may see, so they are checked at the positions the engine serves; their checks are in `crates/torclm-gpu-checks/src/kernels_attention/`.

What it computes: for each token (a row) at position `p`, the query and key heads are rotated by the angle of `p`, and the key and the value are written to the cache slot of `p` (`[position][kv_head][head_dim]`); the rotated query goes to its own buffer, in the order of the batch. Q has 32 heads and K 8, of 128 values. The pairing is rotate-half: element `i` with element `i + 64`, not neighbours. One thread per pair of one head of one row (the key thread also copies the two values of the same pair of V), 256 threads a block.

The rounding mirrors the model, which applies `(x * cos) + (rotate_half(x) * sin)` on BF16 tensors: `round(round(a * cos) + round(-b * sin))` for the first half and `round(round(b * cos) + round(a * sin))` for the second, three roundings each. The products of two BF16 values are exact in FP32, so the only choices are where to round, and they are the model's. The table is the single `rope_table` definition (FP32 as Hugging Face builds it, then BF16), built once on the CPU and uploaded as one BF16 buffer of `capacity * head_dim` values; the kernel does not compute `cos` or `sin`. A position at or past `capacity` writes nothing for its row, neither the caches nor Q: the CPU refuses it first, and the kernel checks it too. Rows of one launch must have distinct positions (two rows would write one slot).

Depth: none to speak of, no accumulation; each output is one FP32 sum of two BF16 values. Bound: `rope()`, zero.

Checks: `rope_matches_cpu` (positions 0, 1, 1,206 and 4,095, then 17 positions across the powers of two and the last slots, capacity 4,096; all of Q, of the K cache and of the V cache are compared, so a stray write anywhere fails; also integers up to 200 as inputs). The rotate-half pairing and the three roundings are held by tests of `ops::rope` itself (position 1 with a non-trivial table tells the pairings apart; the three roundings differ from one rounding on some inputs). Planted fault: the device is given position 1,207 for the row at 1,206; the first mismatch of Q is that row, and the first of the K cache is slot 1,206. `rope_refuses_past_capacity`: position 4,096 with capacity 4,096 leaves Q and both caches bit for bit as they were; positions 4,096 and `u32::MAX` between valid ones leave their rows alone and the valid rows right. `rope_refuses_bad_launches`: short buffers, a wrong count of positions, an odd or zero head size, zero heads. Resources: 30 registers, no local memory, no shared memory.

### `attention_reference`: causal grouped-query attention

What it computes, for the token at position `p` and query head `h`: with the key/value head `g = h / (heads / kv_heads)` (four query heads share one of the eight), the score of each position `j <= p` is `s[j] = (q . k[j]) * scale`, and the output is `sum_j exp(s[j] - m) * v[j] / sum_j exp(s[j] - m)` with `m` the largest score. That is the usual softmax, written in two passes. Pass 1 computes every score and keeps the maximum. Pass 2 computes every score again, and adds up the weights `exp(s - m)` and the weighted values. Subtracting the maximum keeps `exp` from overflowing whatever a score is (the weight of the best key is exactly 1, and the weight of a key 100 below it underflows to 0, which is right). The scores are not stored: they are computed twice, which costs a second pass over the keys and in return needs a few bytes of shared memory at any context length. The causal mask is the loop bound: the row at position `p` reads positions `0..=p` and nothing else, so prefill (many rows) and decode (one row) are the same kernel, and a chunk of a prompt that starts at position 1,000 needs nothing more than its positions.

One block per (row, head) with 128 threads: thread `d` owns value `d` of the head, so each thread multiplies one pair per score and the block adds them (a butterfly in each warp, then the four warp sums in order, so that every thread gets the same score), and then keeps its own sum of `weight * v[j][d]`. The output is divided by the sum of the weights and rounded to BF16 once.

Scores, weights and sums stay in FP32. The model's eager attention rounds the scores (and the probabilities) to BF16; TorcLM does not copy that rounding (the design note, section 3: our attention keeps them in FP32, as every fused attention kernel to come will), so the comparison against the oracle sees a difference of the size of a BF16 step of the scores, which the tolerances of the oracle comparison account for.

Depth: a score is the product (1), the 5 levels of the butterfly, 3 additions of the warp sums and the scale (1): `SCORE_DEPTH` = 10. The weights and the weighted values are summed serially over the context, which `bounds::attention` counts as `context + 2` roundings. Bound: `attention(want, max_abs_v, max_abs_score_terms, SCORE_DEPTH, context)` with the reference's two numbers for each (row, head).

Exactness: softmax is not exact in general, because `exp` of an arbitrary score is not a number FP32 holds. It is exact when every score is the same, since `exp(0)` is exactly 1: `attention_exact_inputs` gives each key/value head the same key at every position, small-integer queries and values, a power-of-two context, and a scale of one half; the result is the exact mean of the visible values, bound zero. It catches a wrong mask, a wrong head group and a dropped or doubled value; the dot product and the weights of real softmax are held by the random cases and the bound.

Checks: `attention_matches_cpu` (heads 32 over 8, head size 128, scale `1 / sqrt(128)`, a cache of 4,096; decode rows at a context of 1, 2, 31, 1,207 and 4,096; prefills of 31 and 1,207 rows; a prefill of 40 rows from position 1,000). Planted faults: one row of a 31-row prefill is given a position one too high, so it sees a key from the future, and the first mismatch is in that row; the same in a decode at 1,206. `attention_survives_a_huge_score`: a score of about 9,000 on one key of a context of 31: the output is finite, within the bound, and exactly that key's value. `attention_refuses_bad_launches`: short buffers, a wrong count of positions, a head size other than 128, heads that are not a multiple of the key/value heads, zero heads, a NaN scale; positions at or past the capacity are ignored, not refused, and leave the output as it was. Resources: 40 registers, no local memory, 32 bytes of shared memory (the warp sums, twice, so one barrier per score is enough).

Speed: this is the reference kernel, written to be read, not to be fast: a block per (row, head) with a barrier per key and every key's dot product done twice. On the day it was written, decode at a context of 4,096 took 1.3 ms and a 1,207-row prefill 38 ms (see the `INFO bench` lines). The faster attention kernels (a tiled prefill, a split-K decode) are later work and are checked against this one.

### What the benchmarks say

The `INFO bench` lines (median of 20 runs, at the largest served shape) set each kernel against the day's measured streaming ceiling: information, not a verdict. All four row kernels move one 2-byte value per thread access and sit between 80% and 97% of the ceiling on the day they were written; a vectorised access would be the first thing to try if one of them ever shows up in a profile.
