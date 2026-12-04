# Kernels

Every GPU kernel in TorcLM is written in Rust (cuda-oxide), lives in `crates/torclm-kernels/src/<module>.rs`, and is checked the same way. This page explains the kit those checks are made of, the bounds a result is held to, and how to read a kernel; then a table gives every kernel at a glance, and each has its own section below.

## Precision

Weights are BF16 as stored, activations are BF16 between kernels, and everything inside a kernel is FP32. The roundings to BF16 that the kernels mirror, and the float64 references reproduce, are: the RMSNorm output before the weight multiply, the RoPE cos/sin table (FP32, then BF16) and the two products and the sum of the rotation, the SiLU output before the multiply by `up`, every residual add, and the logits out of the final projection. Attention keeps scores and probabilities in FP32.

## The kit, for every kernel

1. **A readable reference kernel**, kept forever beside the fast one, so a person can read what the fast kernel must compute.
2. **A float64 CPU reference** in `crates/torclm-reference` (`ops`: `embed`, `add`, `swiglu`, `rms_norm`, `rope`, `attention`, `matmul_t`). It takes BF16-exact inputs, computes in float64, and rounds to BF16 at the mirrored points, nowhere else. It runs over the shapes the engine serves and the edge sizes.
3. **One comparator** (`torclm_reference::compare::compare`) with a bound per element. It reports the first element outside its bound; a non-finite result beside a finite reference always fails.
4. **A planted fault** that must make the same comparator fail at the planted place (`expect_planted` in `crates/torclm-gpu-checks/src/kit.rs`). A check that cannot fail proves nothing.
5. **Pinned resources** in `crates/torclm-kernels/resources.toml`: registers, local and shared memory. `local_bytes` is always 0: local memory means a spill or a stack frame.
6. **An `INFO` micro-benchmark** (`bench` in the kit): microseconds, GB/s and TFLOP/s, and the share of the day's measured streaming ceiling. Information, never a verdict. The day's ceiling has one definition, `bandwidth::CEILING_METHOD`, shared with `torclm check`, following the rule that the ceiling is the best streaming figure measured on the day: the streaming probes at three grid sizes and the decode GEMV, each reading 256 MiB per run, 2 warm-up runs then 10 timed runs, and the ceiling is the fastest run of any of them. The checks measure it once per run and print it (`INFO the day's streaming ceiling`), so a percentage in an `INFO bench` line is against the figure `torclm check` prints on the same machine. Why 256 MiB and not 1 GiB: on a GB10 the same kernels stream a few percent faster over 256 MiB (in one recorded run of the checks, the probe benchmark read 247.6 GB/s over 256 MiB while a ceiling measured over 1 GiB came out at 238.4 GB/s; the manifest digest of that run is in the M2 notes pull request), and the kernels' benchmarks read working sets of at most 256 MiB. Why the smaller buffer reads faster is not known: it is not the L2 cache (24 MiB); TLB reach or page placement in unified memory are untested guesses. During M2 the checks used 256 MiB and `torclm check` 1 GiB, two figures under one name; now both use the one method. A decode step streams about 15 GB, closer to the large-buffer regime, so a decode floor computed from this ceiling is the floor at the best measured rate. Both `torclm check` and the checks therefore print the same measurement over 1 GiB (`bandwidth::LARGE_BUFFER_METHOD`) next to the ceiling, as information; the probe check's `INFO probe_read_*` lines give medians over 1 GiB too.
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
| `attention(want, max_abs_v, max_abs_score_terms, score_depth, context)` | One step plus `2 * max\|v\| * (d + 2u(t + d) + 2u * EXPF_MAX_ULP + (context + 2) * u)`, with `u = 2^-24`, `t = max_abs_score_terms` and `d = dot(score_depth, t)`: the score error (through the softmax, which moves the output by at most the relative error of a weight times the spread of the values, `2 max\|v\|`), the rounding of `s - max`, the `expf` error, and the serial sums of the probabilities and the weighted values over the context. `score_depth` is the kernel's own, the longest chain of rounded operations in one score (`attention::SCORE_DEPTH`, 10), not a serial worst case over 128 terms. `ops::attention` returns `max_abs_v` and `max_abs_score_terms` for each `(token, head)`; the score terms include the softmax scale. Derivation: see the attention section. |
| `dot_mma(k, sum_abs)` | The tensor-core dot product (`mma.sync`, FP32 accumulation): `gamma'_k * sum_abs`, `gamma'_h = h u' / (1 - h u')` with `u' = 2^-23`, one full FP32 ulp per operation (`gamma_truncating`). `dot` does not apply: tensor cores align and truncate instead of rounding to nearest. The serial depth `k` holds whatever block size the hardware adds at once; derivation below, in [Tensor cores on sm_121](#tensor-cores-on-sm_121-what-was-proven). |
| `dot_mma_output(want, k, sum_abs)` | A tensor-core dot product rounded to BF16: `ulp(\|want\| + d) + d` with `d = dot_mma(k, sum_abs)`, the shape of `dot_output`. |

A BF16 step is the spacing of BF16 values at `|x|`, `2^-133` at zero. Rounding to BF16 in the references goes straight from float64 (ties to even), never through `f32`, which would round twice.

### The exact-input case

Random inputs cannot tell a correct kernel from one that drops a single term: the bounds above are loose enough to hide it. So every kernel with a dot product or a sum also runs the exact-input case of the kit: `small_integers(seed, n, max_abs)` gives integers up to 256, which are BF16 values, and while `exact_in_fp32(k, max_abs)` holds (`k * max_abs^2 < 2^24`) every product and every partial sum, in any order, is an integer FP32 holds exactly. A correct kernel must then equal `round(exact result)` with `bounds::exact()` (zero): any difference is a bug, not rounding.

### The RoPE table

`ops::rope_table(head_dim, theta, positions)` is the one definition of the cos/sin table (for the references and for the engine, whose `torclm_model::rope::rope_table` calls it and converts the BF16-exact values to `Bf16`: there is no second implementation), built the way the Hugging Face rotary embedding builds it: FP32 `inv_freq`, one FP32 product with the position, FP32 `cos` and `sin`, then BF16. Source: `huggingface/transformers@52b080b6416a7897e2af90febeb4dfad22b84d19:src/transformers/models/qwen3/modeling_qwen3.py` (v5.23.0): `compute_default_rope_parameters` (about lines 103-119) for `inv_freq`, and the rotary module's `forward` (about lines 123-129) for the angle (an elementwise FP32 product `position_ids.float() * inv_freq.float()`, no matrix product and no autocast block in this version), `cos`, `sin` and the final `.to(x.dtype)`. `attention_scaling` is 1.0 for the default rope type (Qwen3-8B has `rope_scaling` null). Not run against torch here; the M2 oracle comparison checks it end to end. A table built in float64 differs on some entries at large positions, so the order is part of the definition; `ops::rope` takes the table as an input, and so does the kernel: the table is built once on the CPU by this function and uploaded, and the device never computes a `cos` or a `sin`, so kernel and reference read the same BF16 values by construction (nothing to prove equal).

## How to read a kernel

- The file starts with what the module does in plain words. Every `#[kernel]` function is named `<module>_<what>` and has a short doc comment saying what each thread or block computes.
- The launch contract (`requires = (...)`) lists what the host guarantees about sizes. Every `get_unchecked` has a `// SAFETY:` line that follows either from that contract or from a bound check in the kernel itself. Device-side indices (token ids, positions) are bounds-checked in the kernel as well as on the CPU: a launch contract cannot see device memory.
- The readable reference kernel comes first, the fast one after it, and both give the same results.

## The gate

Every kernel module lists itself in `crates/torclm-kernels/src/registry.rs` (`ModuleInfo` in `MODULES`, a field of `Kernels`). Unit tests of `torclm-gpu-checks`, which CI runs, walk `crates/torclm-kernels/src/` recursively (a file belongs to the module named by its first path component, as the prefix rule reads it) and fail if a `#[kernel]` function is missing from the registry, if a file holding a `#[cuda_module]` is not registered, if a pin in `resources.toml` names no kernel, or if a kernel has no pin. The GPU check `resources_match_pins` compares the registers, local and shared memory `ptxas` gave each kernel with its pin. It always runs, even with `--only`.

## Kernels

The two probe kernels (`probe.rs`) read a large buffer once and measure the streaming bandwidth that every decode kernel is held against; the decode GEMV (`gemv_reference`) joins them in that measurement, over the same bytes, so the day's ceiling is the best run of the three and may come from the GEMV itself (the checks print which kernel set it). The first four kernels below are the row kernels of the forward pass: each works on rows of BF16 values, reads and writes BF16, and computes in FP32. Their checks are in `crates/torclm-gpu-checks/src/kernels_rows/`; resources are pinned in `resources.toml`. Each kernel is its own readable reference (a gather, an add and a pointwise function have no faster variant yet whose result would need comparing with a simpler one), and the float64 reference is `torclm_reference::ops`. Device buffers are passed as `&DeviceBuffer<Bf16>`, which is also what `Arena::view_as` gives, so weights in an arena region need no copy. The `Bf16` wrapper (`#[repr(transparent)]` over `u16`) is accepted by cuda-oxide as a kernel parameter element, `&[Bf16]` and `DisjointSlice<Bf16>`; `Bf16::from_f32` (round to nearest, ties to even) is the one rounding the kernels use.

### At a glance

Resources are the pins of `resources.toml`. Speeds are the `INFO bench` lines of the M2 receipts run (first pass), against that run's ceiling of 251.5 GB/s; information, not claims. The receipt is the run's manifest digest, `12cd2a694c7360109e3c0be2f94946744207854ed6c43ccc90024113caa5211b`, with the command in the M2 notes pull request.

| Kernel | What | Registers | Shared | Bound | Speed at the largest served shape |
| --- | --- | --- | --- | --- | --- |
| `probe_read_all`, `probe_read_unrolled` | Streaming read, for the ceiling | 18, 34 | 0 | CPU fold, exact | 245.3 GB/s (unrolled, 256 MiB), 97.5% |
| `embed_gather_rows` | Embedding lookup, logit-row gather | 14 | 0 | `exact()` | 4,096 x 4,096: 333 us, 201.5 GB/s, 80.1% |
| `add_apply` | Residual add | 12 | 0 | `add`, one step | 4,096 x 4,096: 425 us, 237.0 GB/s, 94.3% |
| `swiglu_apply` | SwiGLU | 20 | 0 | `swiglu`, three steps | 4,096 x 12,288: 1,274 us, 237.1 GB/s, 94.3% |
| `rmsnorm_rows` | RMSNorm (also per head) | 26 | 32 B | `rms_norm`, three steps | 4,096 x 4,096: 316 us, 212.3 GB/s, 84.4% |
| `rope_apply_and_store` | RoPE, KV-cache write by slot | 30 | 0 | `rope()`, zero | 1,207 rows: 130 us, 228.3 GB/s, 90.8% |
| `attention_reference` | Causal GQA attention, through the block tables | 40 | 32 B | `attention` | decode at 4,096: 1.29 ms; 1,207-row prefill: 37.6 ms |
| `gemm_reference` | Prefill projections, `lm_head` | 35 | 2,176 B | `dot_output`, depth `k` | m = 1,143: 1.47 to 1.59 TFLOP/s |
| `gemv_reference` | Decode projections, `lm_head` | 36 | 0 | `dot_output`; bit-exact to the CPU order | 89.0 to 96.5% of the ceiling (table below) |
| `view_copy_words` | Test kernel for arena views | 8 | 0 | exact | — |
| `mma_probe_fragment` | Tensor-core probe: one 16 x 8 tile through `cp.async`, `ldmatrix`, `mma.sync` | 54 | 768 B | `dot_mma_output`; zero on exact inputs | — (one warp) |
| `mma_probe_peak` | Tensor-core peak: MMAs from registers | 44 | 0 | — | 116.2 TFLOP/s dense BF16 |
| `gemm_mma_small`, `gemm_mma_large` | Every multi-row projection and `lm_head` (tensor cores) | 54, 124 | 12 KiB, 48 KiB | `dot_mma_output`, depth `k`; zero on exact inputs; rows bit-invariant | `m` 4,096, 12,288 x 4,096: 75.8 TFLOP/s (65.2% of the peak); `m` 2 to 16: 58 to 82% of the ceiling |

No kernel uses local memory (`local_bytes = 0` for all).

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

Checks: `rmsnorm_matches_cpu` (widths 4,096, 128 and 300, which is not a multiple of the 256 threads of a block; rows 1, 17, 1,143, 4,096; an all-zero row and a row of values up to 6e4 in every case from 17 rows). The exact-input case is a row set whose mean square is exactly 4 with `eps = 0` (twos, fours and one sixteen per row, signs random, integer weights): the sum of squares is exact in any order and `rsqrt(4) = 0.5`, so the bound is zero, and dropping the big term or a warp changes the result. `rmsnorm_weight_from_arena_view`: the weight comes from an arena region off offset zero through `view_as`. Planted fault: one weight value negated; every row's value at that column differs, the first mismatch is that column of row 0. Resources: 26 registers, no local, 32 bytes of shared memory.

### The paged KV pool: where a token's keys live

The KV cache is a pool of blocks of 16 token slots, per layer one K and one V buffer `[slot][kv_head][head_dim]`, shared by every request (`torclm-cache` hands the blocks out). A request's block table lists its blocks in order: its position `p` is in slot `table[p / 16] * 16 + p % 16`. The block size is defined once on the host (`torclm_cache::BLOCK_SIZE`); the kernels keep a copy for device code (`torclm_kernels::paged::BLOCK_SIZE`), and a CPU test asserts the two are equal.

A step's batch is resolved on the CPU (`BatchLayout::of`, a pure function with CPU tests): each row's sequence (its request's row in the table matrix) and slot, the tables as one `[sequence][width]` matrix (shorter ones padded with `u32::MAX`, never a block), and the rows by kind. A batch of one request (`StepBatch::new`) has the identity table, blocks `0..capacity / 16` in order, so position `p` is slot `p` exactly as in M2's contiguous cache, and nothing in the arithmetic changes: the oracle lines are bit-identical. Two checked types carry the layout to the kernels, built on the CPU and refusing with the row named: `RopeRows` (positions and slots; no slot twice, which is what makes the RoPE store's writes disjoint, and it holds because no block is in two tables, which the batch refuses first) and `PagedRows` (positions, sequences, tables; every entry a row reads is a block of the pool). The kernels check every index again, since a launch contract cannot see device memory.

The next two kernels decide which positions the model reads and what it may see, so they are checked at the positions the engine serves and through tables scattered over the pool; their checks are in `crates/torclm-gpu-checks/src/kernels_attention/`.

What it computes: for each token (a row) at position `p` and slot `s`, the query and key heads are rotated by the angle of `p`, and the key and the value are written to slot `s` of the pool (`[slot][kv_head][head_dim]`); the rotated query goes to its own buffer, in the order of the batch. Two rows of different requests may share a position, never a slot. Q has 32 heads and K 8, of 128 values. The pairing is rotate-half: element `i` with element `i + 64`, not neighbours. One thread per pair of one head of one row (the key thread also copies the two values of the same pair of V), 256 threads a block.

The rounding mirrors the model, which applies `(x * cos) + (rotate_half(x) * sin)` on BF16 tensors: `round(round(a * cos) + round(-b * sin))` for the first half and `round(round(b * cos) + round(a * sin))` for the second, three roundings each. The products of two BF16 values are exact in FP32, so the only choices are where to round, and they are the model's. The table is the single `rope_table` definition (FP32 as Hugging Face builds it, then BF16), built once on the CPU and uploaded as one BF16 buffer of `max_positions * head_dim` values, whatever the pool's size; the kernel does not compute `cos` or `sin`. The rows come as a `RopeRows`, built on the CPU from the positions, the slots, the table's positions and the pool's slots: it refuses a position past the table, a slot past the pool and a slot used twice (two rows would write one cache slot from two threads, a data race), naming the row, and it owns the uploaded buffers; the launcher takes nothing else. A position or a slot out of range still writes nothing for its row, neither the caches nor Q, because the kernel checks both too.

Depth: none to speak of, no accumulation; each output is one FP32 sum of two BF16 values. Bound: `rope()`, zero, for three reasons: a product of two BF16 values is exact in FP32; the sum of two BF16 values with exponents at most 16 apart is exact in FP32; and beyond that the double rounding FP32 then BF16 is innocuous because 24 >= 2 * 8 + 1 (Figueroa, "When is double rounding innocuous?", 1995). The caveat: an FP32 subnormal product, or a multiply lowered with flush-to-zero, would break the first reason; real activations and table values do not reach that range.

Checks: `rope_matches_cpu` (positions 0, 1, 1,206 and 4,095, then 17 positions across the powers of two and the last slots, a table and a cache of 4,096 at the identity slots; all of Q, of the K cache and of the V cache are compared, so a stray write anywhere fails; also a second input distribution, integers up to 200, which is not an exactness case since cos and sin are not integers). The rotate-half pairing and the three roundings are held by tests of `ops::rope` itself (position 1 with a non-trivial table tells the pairings apart; the three roundings differ from one rounding on some inputs). Planted fault: the device is given position and slot 1,207 for the row at 1,206; the first mismatch of Q is that row, and the first of the K cache is slot 1,206. `rope_writes_by_slot`: three requests with tables scattered over a pool of 1,024 blocks (a chunk at 0 to 39, a decode row at 1,206, a chunk at 30 to 34 that shares positions with the first), Q and K at bound zero and V exact over the whole pool; planted: the row with the lowest slot is given the pool's free last slot, and both cache comparisons fail first at that row's own slot. `rope_refuses_past_capacity`: a lone row whose position is the table's end leaves everything as it was; a position past the table, a slot past the pool and both at `u32::MAX`, between valid rows, leave their rows alone and the valid rows right. `rope_refuses_a_slot_twice`: a slot twice, a slot at the pool's end, a position at the table's end, `u32::MAX` and unequal lengths are refused naming the row; two requests at one position in different slots are accepted. `rope_refuses_bad_launches`: short buffers, a table or caches shorter than the rows were checked against, a wrong count of rows, an odd or zero head size, zero heads. Resources: 30 registers, no local memory, no shared memory.

### `attention_reference`: causal grouped-query attention

What it computes, for the token at position `p` and query head `h`: with the key/value head `g = h / (heads / kv_heads)` (four query heads share one of the eight), the score of each position `j <= p` is `s[j] = (q . k[j]) * scale`, and the output is `sum_j exp(s[j] - m) * v[j] / sum_j exp(s[j] - m)` with `m` the largest score. That is the usual softmax, written in two passes. Pass 1 computes every score and keeps the maximum. Pass 2 computes every score again, and adds up the weights `exp(s - m)` and the weighted values. Subtracting the maximum keeps `exp` from overflowing whatever a score is (the weight of the best key is exactly 1, and the weight of a key 100 below it underflows to 0, which is right). The scores are not stored: they are computed twice, which costs a second pass over the keys and in return needs a few bytes of shared memory at any context length. The causal mask is the loop bound: the row at position `p` reads positions `0..=p` of its own request and nothing else, so prefill (many rows) and decode (one row) are the same kernel, and a chunk of a prompt that starts at position 1,000 needs nothing more than its positions. Each key is found through the request's block table (`slot = tables[seq][j / 16] * 16 + j % 16`); where a key lives changes the address, not the arithmetic, so the identity table and a scattered one give the same bits (`attention_layout_invariance`). A row whose sequence has no table, whose position is past its table's width or whose table has an entry outside the pool writes nothing; all of it is checked before the two passes, by every thread of the block alike, so they all leave together, before any barrier. Checking the entries inside the loop instead (a first version) gave the same addresses but not M2's bits: the compiler is free to fuse a multiply and an add into one FMA (contraction is on for the kernels), and the extra branch in the loop body changed which it fused, so the scores and the oracle's teacher-forced numbers moved by FP32 roundings. Keeping the loop body M2's keeps M2's code generation; `attention_layout_invariance` and the bit-identical oracle lines hold it.

One block per (row, head) with 128 threads: thread `d` owns value `d` of the head, so each thread multiplies one pair per score and the block adds them (a butterfly in each warp, then the four warp sums in order, so that every thread gets the same score), and then keeps its own sum of `weight * v[j][d]`. The output is divided by the sum of the weights and rounded to BF16 once.

Scores, weights and sums stay in FP32. The model's eager attention rounds the scores (and the probabilities) to BF16; TorcLM does not copy that rounding (the design note, section 3: our attention keeps them in FP32, as every fused attention kernel to come will), so the comparison against the oracle sees a difference of the size of a BF16 step of the scores, which the tolerances of the oracle comparison account for.

Depth: a score is the product (1), the 5 levels of the butterfly, 3 additions of the warp sums and the scale (1): `SCORE_DEPTH` = 10. The weights and the weighted values are summed serially over the context, which `bounds::attention` counts as `context + 2` roundings. Bound: `attention(want, max_abs_v, max_abs_score_terms, SCORE_DEPTH, context)` with the reference's two numbers for each (row, head).

Derivation of the bound's terms. A weight is `w_p = expf(fl(s_p - max))` over the computed scores, and the output is `sum w_p v_p / sum w_p`. A common factor in every weight (the effect of an error in `max`) cancels in the division, so what counts is the relative error `eps` each weight carries on its own: (1) the error `d = dot(SCORE_DEPTH, t)` of its score `s_p` (`exp` turns an absolute error of the argument into the same relative error of the weight; `t` is the sum of the magnitudes of the scaled score products, so `|s_p| <= t`); (2) the rounding of the subtraction `s_p - max`, one FP32 rounding of a value of magnitude at most `|s_p| + |max| <= 2 (t + d)`, which is `2u(t + d)` as a relative error of the weight; (3) the `expf` itself, assumed within `EXPF_MAX_ULP` = 2 ulp (the CUDA math library's documented bound for `expf`, not measured here), at most `2 * 2^-23 = 4u` relative. With every weight off by at most `eps`, the output moves by at most `eps` times the spread of the values around the output, `|v_p - out| <= 2 max|v|`. The serial sums add `(context + 2) u`. The M2 version of the bound left out (2) and (3) as negligible; the prefill check at 1,207 rows then reached 99.9% of its bound, so they are counted, as terms and not as a widening factor.

Exactness: softmax is not exact in general, because `exp` of an arbitrary score is not a number FP32 holds. It is exact when every score is the same, since `exp(0)` is exactly 1: `attention_exact_inputs` gives each key/value head the same key at every position, small-integer queries and values, a power-of-two context, and a scale of one half on both sides; the result is the exact mean of the visible values, bound zero. It catches a wrong mask, a wrong head group and a dropped or doubled value; the dot product and the weights of real softmax are held by the random cases and the bound.

Checks: `attention_matches_cpu`, one launch of eleven requests with their own keys and tables scattered over a pool of 1,024 blocks (heads 32 over 8, head size 128, scale `1 / sqrt(128)` as an `f32`, which the float64 reference receives as `f64::from` of the same value): decode rows at a context of 1, 15, 16, 17, 511, 512, 513 and 4,096 (around the first block and the 512-position split of the decode kernel to come); prefills of 31 and 1,207 rows; 40 rows from position 1,000; each request is also reported on its own line. Planted faults: one table entry of the 1,207-row prefill (positions 640 to 655) points at the pool's free block, so the rows from 640 on read other keys, and the first mismatch is in the row at 640; a decode row given one position too many sees a key from its future, and its row fails. `attention_layout_invariance`: four requests (a 1,207-row prefill, decodes at 4,096 and 513, 17 rows from 16) at the identity layout and at scattered blocks give bit-identical outputs. `attention_exact_inputs` and `attention_survives_a_huge_score` (a score of about 9,000 on one key of a context of 31: the output is finite, within the bound, and exactly that key's value) run at the identity table. `attention_refuses_bad_launches`: short buffers, a pool larger than the cache, a wrong count of rows, a head size other than 128, heads that are not a multiple of the key/value heads, zero heads, a NaN scale. `attention_ignores_bad_tables`: a table entry outside the pool, a sequence without a table and a position past its table's width, between valid rows, leave their rows of the output as they were and the valid rows right (and `PagedRows::new` refuses them, naming the row). Resources: 40 registers, no local memory, 32 bytes of shared memory (the warp sums, twice, so one barrier per score is enough).

Speed: this is the reference kernel, written to be read, not to be fast: a block per (row, head) with a barrier per key and every key's dot product done twice. On the day it was written, decode at a context of 4,096 took 1.3 ms and a 1,207-row prefill 38 ms (see the `INFO bench` lines). The faster attention kernels (a tiled prefill, a split-K decode) are later work and are checked against this one.

### `gemm_reference`: the prefill matrix product

What it computes: `y = x . w^T` with `x` of `m x k` activations, `w` of `n x k` (a weight stored `[out, in]`, row-major, as the checkpoint holds it, so a row of `w` is one output's weights) and `y` of `m x n`: each output is the dot product of a row of `x` with a row of `w`, accumulated in FP32 and rounded to BF16 once. It is the shape of every projection of a layer and of `lm_head`. Buffers are `&DeviceBuffer<Bf16>`, so a weight in an arena region is passed as it is.

How it is built (`crates/torclm-kernels/src/gemm.rs`): a block of 16 x 16 threads computes a 16 x 16 tile of `y`, a thread one output. The loop walks `k` in steps of 16; at each step every thread loads one value of the `x` tile and one of the `w` tile into shared memory (a value read from global memory once per tile instead of once per thread), the block waits, each thread adds 16 products to its accumulator, the block waits again. A load past the end of a row (`k` not a multiple of 16) or past the last row (`m` or `n` not a multiple of 16) stores zero, which adds an exact zero; all threads reach every barrier whatever their output, and only the final write is guarded (`index_2d_runtime`, with the output's row width bound to `n` by the host). The tiles hold FP32 with a row of 17 values, not 16, so the threads that read the `w` tile down a column fall in different shared-memory banks; that is the only tuning, and it costs one line. This is the kernel to read, not the fast one: one output per thread, no register tiling, no vector loads, no tensor cores. The tensor-core GEMM (`gemm_mma`, below) replaced it on the serving path in M3; it stays as the readable reference, still checked.

Contract: `k` must be a multiple of 8 and non-zero (refused otherwise with `KernelLaunch`; the reference does not need it, a kernel that loads 16 bytes of a row will, so the contract is the one that stays), `m` at most 1,048,560 (65,535 grid rows of 16), `n` below 2^32, buffers at least `m * k`, `n * k` and `m * n` values long. An empty product (`m` or `n` zero) launches nothing.

Depth: each thread adds its `k` products one after the other into one accumulator and nothing is added across threads, so the longest chain is `k` (`gemm::accumulation_depth`): a serial sum, the loosest order `bounds::dot` allows. A product of two BF16 values is exact in FP32 (barring underflow) and the padded zeros add exactly, so nothing else rounds. Bound: `dot_output(want, k, sum_abs)` with `sum_abs` from `ops::matmul_t`. At `k` = 12,288 the bound is about 7e-4 of the sum of magnitudes, which a dropped tile of 16 products can stay under with random inputs, so the exact-input case below is the check that catches it.

Exactness: `gemm_exact_inputs` uses integers up to 32 at `k` = 12,288 (40 x 200 outputs), where every product and partial sum is below 2^24 and FP32 adds them without a rounding in any order, so the output must equal the BF16 rounding of the exact sum: bound zero. A K tile that is dropped or added twice moves every sum by 16 products. The same at `k` = 4,104 and 8.

Checks: `gemm_matches_cpu` runs the four projections (`n` x `k` of 4,096 x 4,096, 1,024 x 4,096, 12,288 x 4,096 and 4,096 x 12,288) at `m` of 1, 17, 1,143 and 4,096; `lm_head` (151,936 x 4,096) at `m` of 1 (full: all 151,936 columns, the weight streamed), 17 and 64 (sampled); and edges (17 x 33 x 4,104, 5 x 7 x 8, 1 x 1 x 8, 16 x 16 x 16, 31 x 15 x 24). Each is compared in full against float64 when `m * n * k` is at most 2^31 and the weight at most 2^27 values; otherwise on 4,096 sampled outputs, rows 0 and `m - 1` and 30 evenly spaced, columns 0 and `n - 1` and 126 evenly spaced, each a full float64 dot product (only those rows of `x` and rows of `w` are kept in float64, so `lm_head` never is held whole; `lm_head` at `m` = 1 is nevertheless checked in full, every column: its weight is generated in chunks and each chunk is multiplied by the single row of `x` in float64 before it is dropped). Planted fault: after the reference is made, the weight is re-uploaded with one value changed (row 777, position 2,053) and the same comparator must stop in that output column. `gemm_refuses_k_not_multiple_of_8`: `k` of 4,100 gives `KernelLaunch` and the output keeps its values; `gemm_refuses_bad_shapes`: `k` zero, a short `x`, `w` or `y`, too many rows and `n * k` overflowing and more than the maximum rows. Resources: 35 registers, no local memory, 2,176 bytes of shared memory (two 16 x 17 FP32 tiles).

Speed: on the day it was written, 1.5 to 1.6 TFLOP/s at `m` = 1,143 for each projection and for `lm_head` at 64 rows (see the `INFO bench` lines; the percentage of the streaming ceiling means little for a product that is bound by arithmetic and shared memory, not by DRAM). A layer's prefill of 1,143 tokens is then about 0.3 s of GEMM. The tensor-core version is [`gemm_mma`](#gemm_mma-the-tensor-core-gemm).

### `gemv_reference`: the decode matrix-vector product

What it computes: `y = w . x` for one row of activations: `w` of `n x k` (a weight stored `[out,
in]`, row-major, so a row of `w` is one output's weights), `x` of `k` values, `y` of `n`, BF16 in,
FP32 accumulation, BF16 out, one rounding per output. It is every projection of a layer and
`lm_head` at decode, where a token reads each weight once and does almost nothing with it: this is
the kernel that sets decode speed, and it is held against the streaming ceiling, not a FLOP rate.
Buffers are `&DeviceBuffer<Bf16>`, so a weight in an arena region is passed as it is.

How it is built (`crates/torclm-kernels/src/gemv.rs`): one warp per output row, eight rows per
256-thread block. Lane `l` reads the row in 16-byte words (eight BF16 values), words `l`, `l + 32`,
`l + 64`, ..., one word at a time, and adds the eight products of each to its own accumulator one
after the other (a BF16 widens to FP32 by moving its bits to the top half; the product of two is
exact in FP32, so only the additions round). The 32 lane sums are added by a butterfly (xor 16, 8,
4, 2, 1) and lane 0 rounds the result to BF16 and writes it. `lane_order_sum` in the checks is the
same order on the CPU, in FP32, and the kernel must equal it bit for bit: FP32 addition is not
associative, so the order of the additions is part of what the kernel computes, and a later kernel
that keeps this order (a faster load pattern) will be bit-identical to this one, while one that
changes it (a second reduction level, a split of `k` across blocks) is held to float64 only, with
its own depth.

Contract: `k` must be a multiple of 8 and non-zero, `x` and `w` must start on a 16-byte boundary
(the kernel reads 16-byte words; arena regions are 256-byte aligned, but a hand-built `Region`
viewed as BF16 can start on any 2-byte boundary, so the launcher checks the address, and
`gemv_refuses_bad_shapes` views regions at offsets 2 and 8 for `x` and for `w` and expects the
refusal), buffers at least `k`, `n * k` and `n` values long; refused otherwise with `KernelLaunch`.
`n` zero launches nothing.

Depth: a lane adds at most `ceil(k / 8 / 32) * 8` products one after the other and the butterfly
adds five more times (`gemv::accumulation_depth`: 133 at `k` = 4,096, 389 at 12,288). Bound:
`dot_output(want, depth, sum_abs)`.

Checks: `gemv_matches_cpu` compares every output of the five served shapes (`n` x `k` of 4,096 x
4,096, 1,024 x 4,096, 12,288 x 4,096, 4,096 x 12,288 and `lm_head` 151,936 x 4,096) and the edges (1
x 4,096, 33 x 4,096, 33 x 4,104, 5 x 8, 7 x 24) with float64; the weight of `lm_head` is generated
in chunks of rows and each chunk is multiplied by `x` in float64 before it is dropped.
`gemv_equals_the_cpu_order`: bound zero against `lane_order_sum` on every output of those shapes (a
CPU test shows that order differs from a serial sum on most rows, so the check is not vacuous).
`gemv_exact_inputs` uses integers up to 32 at `k` = 12,288 (200 outputs), 4,104 and 8, where every
sum is exact in any order and the output must equal the BF16 rounding of the exact sum, bound zero:
one 16-byte word dropped or counted twice moves a sum by 8 products, which the random bound at this
`k` would hide (a CPU test checks that this case sees a dropped or doubled word at the first, the
last and an interior word). Planted fault: after the reference is made, one weight is overwritten
(row 777, a position past 2,053 where `x` is large) and the same comparator must stop at that
output. `gemv_refuses_bad_shapes`: `k` zero or 12, short `x`, `w`, `y`, `n * k` overflowing and a
misaligned `x` or `w` give `KernelLaunch` and the output keeps its values.
`gemv_measurement_refuses_a_small_weight`: the bandwidth measurement over a weight smaller than
one row of 4,096 values is refused with `LaunchConfig` (a configuration error, not a failed
launch). Resources: 36 registers,
no local and no shared memory.

Speed (`gemv_bench`, `INFO bench` lines): the time of one launch, median of 20 batches of 8 launches after 2 warm-up batches, the weight rotated through copies totalling at least 256 MiB so each launch reads it from memory as decode does; bytes are the weight, `x` and `y`. From the M2 receipts run (first pass), against the day's ceiling of 251.5 GB/s (set by `probe_read_all` at 32 blocks a multiprocessor, by the one method `torclm check` also uses; on the same machine that day `torclm check` printed 247.8 GB/s):

| `n` x `k` | time | GB/s | of the ceiling |
| --- | --- | --- | --- |
| 4,096 x 4,096 | 141.2 us | 237.7 | 94.5% |
| 1,024 x 4,096 | 37.5 us | 223.8 | 89.0% |
| 12,288 x 4,096 | 414.8 us | 242.8 | 96.5% |
| 4,096 x 12,288 | 415.7 us | 242.3 | 96.3% |
| 151,936 x 4,096 | 5,234.3 us | 237.8 | 94.6% |

From these figures the seven projections of a layer take about 1.6 ms, so the weights alone bound a decode step of 36 layers to about 63 ms (36 x 1.6 ms, plus 5.2 ms for `lm_head`); measured end to end, a decode step takes 69 to 71 ms at short contexts. At the ceiling, the bytes of each shape would take 33.4 us (1,024 x 4,096), 133.5 us (4,096 x 4,096), 400.4 us (12,288 x 4,096 and 4,096 x 12,288) and 4,950 us (`lm_head`); the measured times exceed that by 4.1 us (12%) on the shortest shape, and by 7.7, 14.4, 15.3 and 284 us (5.8, 3.6, 3.8 and 5.7%) on the large ones. A fixed cost per launch and a proportional loss cannot be separated from these five points, so no model is claimed. As an estimate, merging the K and V weights into one 2,048 x 4,096 launch would recover part of the excess of the shortest shape (about 0.3 ms a token over 36 layers), a change for later.

Why M2 has no fast GEMV: the plan asked for a second kernel, with the same order of additions and
four 16-byte loads in flight per lane (hence bit-identical), kept only if faster on every shape. It
was written and measured, and it was not: against the reference's figures of its day it was 0 to 0.7% ahead on four
shapes and 2% ahead on 1,024 x 4,096 in one run, level in others, and once 0.14% behind, over 15
timings, which is noise, so it was dropped, and the rule was not loosened to keep it. The streaming
probes say the same: the one-load-at-a-time probe and the four-loads-in-flight probe both read 1 GiB
at 232 to 233 GB/s. The reference is kept as it is written, with a cast of the `&[Bf16]` it is given
to 16-byte words, a host check of the 16-byte alignment and a SAFETY line; a typed `U32x4` view of
the buffer was considered instead and rejected for M2 (it needs `AnyBitPattern` on a foreign type,
and every caller would have to re-type its buffers). The likely reading (not profiled): the
reference, which asks for a word at a time in the source, already keeps enough requests in flight,
because many warps are resident on each multiprocessor and the compiler overlaps loads itself (36
registers: it holds more than one word). A batched decode (several sequences at once, M3/M4) turns
the product into a small matrix-matrix one that reuses each weight word, and may justify a faster
kernel then, checked against this one.

### Tensor cores on sm_121: what was proven

The prompt GEMM of M3 runs on tensor cores through cuda-oxide's typed intrinsics, never used on this machine before; M0 had reached the tensor cores only through inline PTX (`ptx_asm!`) for NVFP4. So the path was proven alone first, on a probe, before any GEMM was built on it (`crates/torclm-kernels/src/mma_tile.rs`, `mma_probe.rs`; checks in `crates/torclm-gpu-checks/src/kernels_mma.rs`).

**The path.** One step of 16 along `k`, for one warp: `cp_async_cg_16` copies the `16 x 16` piece of `A` (rows of `x`) and the `8 x 16` piece of `B` (rows of a weight stored `[out][in]`) from global to shared memory, 16 bytes a thread; `cp_async_commit_group`, `cp_async_wait_group(0)` and a barrier make them visible; `ldmatrix_x4` and `ldmatrix_x2` (the `_shared_u32` forms, with `cvta_generic_to_shared_u32`) hand each lane its fragments; `mma_m16n8k16_f32_bf16` (`mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32`) adds `A · B` to the lane's four FP32 accumulators; a second barrier ends the reads before the next copy. The store places accumulator `j` of lane `l` with cuda-oxide's `mma_frag::acc_coords`. No operand is transposed: `x` is the row-major `A`, and a weight `[out][in]` row-major is the column-major `B` of `.row.col` as it is. The helpers of `mma_tile` are the GEMM's own, so the probe's checks test the GEMM's fragment code.

**Observed on the GB10** (compute capability 12.1, driver CUDA 13.0, cubins built ahead of time for `sm_121a` by CUDA 13.5; both runs of the checks, the second with `CUDA_DISABLE_PTX_JIT=1` so the cubin runs on the host driver with nothing compiled at load):

- The typed path builds for `sm_121a`, loads and runs with no fallback: no `ptx_asm!`, no C++. No local memory (`local_bytes = 0`): 54 registers and 768 bytes of shared memory for the probe, 44 registers for the peak loop.
- **Fragment layout**, as PTX documents it and `ldmatrix` delivers it (lane `l`, `g = l / 4`, `t = l % 4`; each register holds two BF16 values, the lower `k` in the low half): `a[0]` row `g`, `k` `2t, 2t+1`; `a[1]` row `g + 8`, same `k`; `a[2]` row `g`, `k` `2t+8, 2t+9`; `a[3]` row `g + 8`, same `k`. `b[0]` output column `g`, `k` `2t, 2t+1`; `b[1]` column `g`, `k` `2t+8, 2t+9`. `d[0], d[1]` row `g`, columns `2t, 2t+1`; `d[2], d[3]` row `g + 8`, same columns. For `ldmatrix_x4`, lane `l` supplies row `l % 16`, values `8 (l / 16)` on; for `ldmatrix_x2`, row `l % 8`, values `8 ((l / 8) % 2)` on. `mma_fragment_layout` checks every `(row, k)` of `A` and every `(column, k)` of `B` landing where the layout says, with a bound of zero, and prints the table of where each value went if one does not.
- **Rounding**: the GB10's tensor cores do not round to nearest. They align the terms to the largest and truncate toward zero (sign and magnitude: `-1 - 15 · 2^-25` gives `-1 - 3 · 2^-23`, the mirror of the positive case), keeping 2 or 3 bits below FP32's 24 at the alignment (of the models tried), and truncate the normalised sum. `1 + 15 · 2^-25` gives `1 + 3 · 2^-23` (round to nearest would give `1 + 4 · 2^-23`, truncation with no extra bits `1`); `1 + 15 · 2^-26` gives `1`. Of the models `mma_rounding_mode` tries, these match every case: 2 extra bits with blocks of 16, 8 or 4 products, or 3 extra bits with blocks of 4. The same holds across MMAs (the accumulator is aligned like any term). This is the model the bound assumes, with margin: 26 or 27 bits are kept where the bound needs 24. `mma_rounding_mode` makes that premise a verdict: every case within `dot_mma` of its exact sum, and one of the aligned models matching them all, or it fails.
- **Error, measured** (`mma_fragment_matches_cpu`, random inputs in `[-1, 1]`): the FP32 result against the exact sum used at most 3.6% of `dot_mma` at `k` = 16, 0.6% at 64, and less than 0.1% at 4,096; against the BF16-rounded reference, 15% to 50% of `dot_mma_output`, almost all of it the BF16 step. On integers in `[-63, 63]` at `k` = 4,096 (`4096 · 63^2 < 2^24`) the result is exact, as it must be.
- **Planted faults**, through the same comparator: the two `B` fragment registers swapped fails exactly at the first output the swap moves past its bound (computed on the CPU from a model of the fault), at `k` = 16, 64 and 4,096; the last step of 16 skipped fails at output 0 on the exact inputs.
- **Peak**: 116.2 TFLOP/s dense BF16 with FP32 accumulation (`mma_peak`: 48 SMs x 32 warps, each with 8 independent MMAs in flight from registers, 1,024 rounds, median of 20 after 2 warm-ups; 4,096 FLOP an MMA). This is the roofline the tensor-core GEMM is judged against.
- **Shared memory per block**: 101,376 bytes (99 KiB) with opt-in (`DeviceInfo::max_shared_per_block_optin`, printed on the `INFO device` line): what a GEMM's pipeline stages are sized against.
- compute-sanitizer `memcheck`, `racecheck` and `synccheck` on the fragment checks: 0 errors each (see [checks](checks.md#compute-sanitizer)).

**The bound, and why.** M2's `dot` is Higham's `gamma_k` with `u = 2^-24`, which assumes each FP32 addition rounds to nearest; tensor cores truncate (Fasi, Higham, Mikaitis, Pranesh, "Numerical behavior of NVIDIA tensor cores", PeerJ Computer Science, 2021, for V100, T4 and A100; the GB10 behaves the same way, above). So the tensor-core kernels get their own bound, `dot_mma(k, sum_abs) = gamma'_k · sum_abs` with `u' = 2^-23`, committed with the probe before the GEMM exists, and never loosened. Derivation: take one block of the hardware that adds `b >= 2` exact products to the accumulator; let `M` be the largest magnitude among its `b + 1` terms, `2^e <= M < 2^(e+1)`, and `P` the sum of the magnitudes of all products so far (`M <= P` to first order). The alignment keeps every term down to `2^(e-23) <= u' M`, so each of the `b` other terms loses less than `u' M`. The aligned sum is a multiple of `2^(e-23)`, so without extra bits it is an FP32 value unless it reaches `2^(e+1)`; then normalising loses less than `u'` of it, but `2^(e-23)` is at most half of `u'` times the sum, which halves the alignment losses. Extra alignment bits shrink those losses the same way and may add the normalisation loss. A block therefore loses at most `max(b, b/2 + 1) u' P = b u' P`. Over the `k / b` blocks of a dot product, with `P <= sum_abs`, the error is at most `k u' sum_abs` to first order; the `1 / (1 - k u')` covers the second order, as in Higham's `gamma`. The block size cancels, so the bound needs to know nothing about the hardware's internal tree; it is the serial depth `k`, the loosest order, which is why a dropped step can hide inside it at large `k` and the exact-input case is what catches one. Not covered: values below the FP32 normal range, which a tensor core may flush; the checks stay far from it.

### `gemm_mma`: the tensor-core GEMM

What it computes: what `gemm_reference` computes, `y = x . w^T` with `x` of `m x k`, `w` of `n x k` (`[out, in]`) and `y` of `m x n`, BF16 in, FP32 accumulation, one rounding to BF16 per output, but on the tensor cores, through the path proven above (`crates/torclm-kernels/src/gemm_mma.rs`, the tiling arithmetic in `gemm_mma/tiling.rs`). It is the kernel of every projection with more than one row, prompts and decode batches alike, and of `lm_head`.

**Routing.** `blocks::linear` is the one place that chooses. `Kernels::linear_route` is `LinearRoute::GemvForOneRow` by default: one row goes to the decode GEMV, more rows to `gemm_mma`. `LinearRoute::MmaAlways`, the reproducible mode, sends every row to `gemm_mma`, because the GEMV adds in another order and a row decoded alone would otherwise not give the bits it gives in a batch. `gemm_reference` is off the serving path.

**Two configurations of one module**, chosen by `m` alone:

- `gemm_mma_small` (`m <= 16`, a decode batch): one 16-row MMA tile covers every row; a block of 4 warps computes 32 columns of `y`, each warp 8 columns (one `m16n8k16` tile, `ldmatrix_x4` for `A` and `ldmatrix_x2` for `B`). There is almost no arithmetic: the weight, read once, is the cost, so the kernel keeps 4 stages of `cp.async` in flight (12 KiB of shared memory) and is judged in GB/s.
- `gemm_mma_large` (`m > 16`, a prompt): a block of 8 warps computes a 128 x 128 tile of `y`. The warps are arranged 2 x 4, each owning a 64 x 32 piece: 4 x 4 MMA tiles, 64 FP32 accumulators a thread. For each step of 16 a warp loads 4 `A` fragments (`ldmatrix_x4`) and 2 `B` pairs (`ldmatrix_x4` on 16 rows of `w` gives the fragments of two 8-column tiles: registers 0 and 2, then 1 and 3) and issues 16 MMAs. Blocks are numbered in groups of 8 row tiles, the row tile moving fastest, so the blocks running at once share their rows of `x` and of `w` in the L2 instead of streaming them again.

**The pipeline.** `k` advances 32 values at a time. A stage holds 32 values of each row of the block's `x` rows and `w` rows; the large configuration keeps a ring of 3 stages (2 x 128 rows x 64 bytes x 3 = 48 KiB, exactly what a block may take without opting in, so no dynamic shared memory is needed), the small one 4. Every thread copies its own 16-byte chunks with `cp.async.cg` and commits one group per tile (an empty group past the last tile, so the count stays one a tile). At tile `t`: `cp.async.wait_group` until only the stages ahead remain in flight (tile `t` has landed, for this thread's copies), a barrier (every thread's copies are now visible, and every warp has finished reading tile `t - 1`'s stage), the copies of tile `t + 2` (small: `t + 3`) into that freed stage, then the MMAs of tile `t`. So one barrier a tile both publishes a stage and frees the next.

**Shared-memory layout.** A stage row is 64 bytes, four 16-byte chunks. Chunk `q` of row `r` is stored at chunk `q ^ ((r / 2) % 4)` of its row: an XOR swizzle. An `ldmatrix` phase reads one chunk from each of eight consecutive rows; without the swizzle, rows `r` and `r + 2` would sit in the same four banks (a four-way conflict); with it the eight rows fall in eight different groups of four banks (`the_swizzle_spreads_eight_rows_over_the_banks`, a CPU test). The swizzle costs no padding, which is what keeps the ring at 48 KiB.

Where the ideas come from (ideas, not code; nothing was copied): the grouped block order is the "L2 cache optimizations" grouping of OpenAI Triton's matrix-multiplication tutorial (`GROUP_SIZE_M`); the XOR-swizzled shared-memory layout that keeps `ldmatrix` free of bank conflicts is the usual tensor-core GEMM layout, as in NVIDIA CUTLASS's swizzled shared-memory layouts; the multi-stage `cp.async` ring is the Ampere-era software pipeline described in NVIDIA's CUDA programming guide (asynchronous copies). They were taken from general knowledge of those projects, not from a reading of a pinned commit, so they are credited here rather than in `CREDITS.md`, whose rows name the file and commit read.

**Edges.** A row of `x` past `m`, or a row of `w` past `n`, is filled with zeros by `cp.async` itself (`cp_async_cg_zfill_16` with a source size of 0): nothing is read past a buffer, and the zero rows only feed outputs that are not written. `k` has no edge: it must be a multiple of 32.

**No split-K, and what it buys.** Every output is one FP32 accumulator, starting at zero, to which the MMAs add `k` in steps of 16, in increasing order, in both configurations. A tensor core's result for an output depends only on that output's accumulator and its 16 products (the alignment is per output), so an output's bits depend only on its row of `x` and its row of `w`: not on `m`, not on the tile or the configuration the row fell in, not on the rows beside it. That is what lets a request give the same tokens whatever it is batched with, and what `gemm_mma_rows_are_invariant` checks bit for bit. Splitting `k` across warps or blocks would fill the machine better for a short prompt and lose exactly this, so it is not done.

Contract: `k` a non-zero multiple of 32; `m` at most 1,048,560 (the reference GEMM's limit, so `linear` can use either); buffers at least `m * k`, `n * k` and `m * n` values long; `x` and `w` starting on a 16-byte boundary (the kernels copy 16-byte chunks; the check is the GEMV's `misaligned`, shared); the grid within 32 bits. Otherwise `KernelLaunch`, with nothing launched. An empty product launches nothing.

Bound: `dot_mma_output(want, k, sum_abs)`, the tensor-core bound committed with the probe before this kernel ran ([above](#tensor-cores-on-sm_121-what-was-proven)), unchanged. Its depth is `k` whatever the hardware adds at once.

Checks (`crates/torclm-gpu-checks/src/kernels_gemm_mma.rs`):

- `gemm_mma_matches_cpu`: the four projections at `m` of 1, 2, 7, 16, 17, 128, 1,143 and 2,048; `lm_head` at 1 (every column, the weight streamed), 8 and 64; edges 17 x 200 x 4,096, 17 x 1 x 4,096, 7 x 200 x 4,096, 2 x 1 x 32, 16 x 33 x 32, 130 x 33 x 64 and 300 x 260 x 96 (columns off the 8-, 32- and 128-column tiles, rows off the 16- and 128-row tiles). Every output when `m · n · k <= 2^31` (and the weight fits in float64), else the reference GEMM's 4,096 sampled outputs. The largest share of the bound used was 50.3% (random inputs in `[-1, 1]`), the BF16 step being most of it.
- `gemm_mma_planted_weight`: at 7 rows and 17, a weight value changed after the reference; the same comparator stops in that column.
- `gemm_mma_exact_small_integers`: integers in `[-36, 36]` at `k` = 12,288 (`12288 · 36² = 15,925,248 < 2^24`), 200 columns, at 7, 17 and 1,143 rows: bound zero, and the difference is zero. Then one `x` value of row 0 in the last step of 16 is moved to the other end of the range after the reference: row 0 fails. Under the random bound at this `k`, a dropped last step could pass.
- `gemm_mma_rows_are_invariant`: seven fixed rows at the top of batches of 1, 2, 7, 16, 17, 128, 1,143, 2,048 and 4,096 rows (the others random), for each projection, and of 1 to 64 rows for `lm_head`: the outputs of the fixed rows have the same bits in every batch, and again when the seven rows sit at row 9 (the second half of a 16-row MMA tile: fragment registers `a1` and `a3`) or row 133 (the second 128-row tile) of a batch of 300.
- `gemm_mma_refuses_bad_k` (`k` 4,104) and `gemm_mma_refuses_misaligned` (`x` or `w` 2 bytes past a 16-byte boundary), in both configurations: `KernelLaunch`, the output untouched; `k` 4,096 and a 16-byte boundary are accepted.
- compute-sanitizer `memcheck`, `racecheck` and `synccheck` on `--only gemm_mma_exact` (both configurations): 0 errors each.

Resources: `gemm_mma_small` 54 registers, 12,288 bytes of shared memory; `gemm_mma_large` 124 registers, 49,152 bytes; no local memory in either.

**The measured roofline** (`gemm_mma_bench`: one launch's time on the device, median of 20 batches of 8 launches after 2 warm-up batches; prompts against the 116.2 TFLOP/s measured by `mma_peak`, decode batches against the day's streaming ceiling, their weights rotated through 256 MiB of copies so each launch reads its weight from memory):

| Projection `n` x `k` | `m` = 512 | 2,048 | 4,096 |
| --- | --- | --- | --- |
| 4,096 x 4,096 | 58.8 TFLOP/s (50.6%) | 74.3 TFLOP/s (64.0%) | 74.4 TFLOP/s (64.1%) |
| 1,024 x 4,096 | 44.5 TFLOP/s (38.3%) | 65.0 TFLOP/s (55.9%) | 67.5 TFLOP/s (58.1%) |
| 12,288 x 4,096 | 66.5 TFLOP/s (57.3%) | 74.7 TFLOP/s (64.3%) | 75.8 TFLOP/s (65.2%) |
| 4,096 x 12,288 | 60.5 TFLOP/s (52.0%) | 68.9 TFLOP/s (59.3%) | 66.2 TFLOP/s (57.0%) |
| `lm_head` 151,936 x 4,096 | at `m` = 64: 11.9 TFLOP/s (10.2%), bound by the weight | | |

| Projection `n` x `k` | `m` = 2 | 4 | 8 | 16 |
| --- | --- | --- | --- | --- |
| 4,096 x 4,096 | 195.3 GB/s (79.5%) | 197.4 GB/s (80.4%) | 196.2 GB/s (79.9%) | 197.6 GB/s (80.4%) |
| 1,024 x 4,096 | 148.2 GB/s (60.4%) | 147.9 GB/s (60.2%) | 151.0 GB/s (61.5%) | 141.8 GB/s (57.7%) |
| 12,288 x 4,096 | 187.8 GB/s (76.4%) | 194.2 GB/s (79.1%) | 196.6 GB/s (80.0%) | 194.3 GB/s (79.1%) |
| 4,096 x 12,288 | 200.0 GB/s (81.4%) | 198.1 GB/s (80.6%) | 199.2 GB/s (81.1%) | 201.0 GB/s (81.8%) |
| `lm_head` 151,936 x 4,096 | 193.0 GB/s (78.6%) | 192.5 GB/s (78.4%) | 191.6 GB/s (78.0%) | 189.7 GB/s (77.2%) |

Prompts reach 51 to 65% of the measured peak on the large projections (59 to 76 TFLOP/s), about twice the 30 TFLOP/s the design's 3-second budget for a 4,000-token prompt assumed. The short ones lose to their grid: 1,024 columns at 512 rows is 32 tiles of 128 x 128 for 48 multiprocessors. `lm_head` at 64 rows is bound by its 1.2 GB weight, not by arithmetic. Decode batches stream the weight at 76 to 82% of the day's 245.6 GB/s ceiling, flat from 2 to 16 rows (the rows cost nothing next to the weight), except 1,024 x 4,096 at 58 to 62%: 32 blocks of 32 columns for 48 multiprocessors. The decode GEMV streams at 89 to 97% for one row; closing that gap for batches (more blocks for the narrow projections, deeper rings) is later tuning, checked against these numbers.

In the model, with `linear` routing every prompt to `gemm_mma`: the 1,143-token oracle prompt prefills in 1.53 s, against 12.38 s on the reference GEMM in M2 (the reference attention is now most of what is left), and the oracle verdict still passes under the unchanged rule and tolerances (corpus NLL difference 0.000216 against 0.0044; M2's was 0.000238).

### What the benchmarks say

The `INFO bench` lines (median of 20 runs, at the largest served shape) set each kernel against the day's measured streaming ceiling: information, not a verdict. All four row kernels move one 2-byte value per thread access and sit between 80% and 95% of the ceiling in the M2 receipts run; a vectorised access would be the first thing to try if one of them ever shows up in a profile.
