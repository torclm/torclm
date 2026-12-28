"""The engine's tensor-core decode order for transformers: the default-mode third reference of the
tc route (`generate.py --decode-route tc`, 0.7.0).

From 0.7.0 the default mode runs every decode row (a projection call of 1 to 16 rows) of an
NVFP4 checkpoint on the tensor-core kernel `gemv_tc_nvfp4` (`crates/torclm-kernels/src/
gemv_tc.rs`), from 0.7.0 V9 of an FP8 checkpoint on `gemv_tc_fp8`, and from 0.7.0 V12 of a BF16
checkpoint, and every checkpoint's `lm_head`, on `gemv_tc_bf16`, whose order is not the GEMV's.
The three kernels share one order on the (dequantized) BF16 weights (the engine's checks
`gemv_tc_fp8_equals_nvfp4_order`, `gemv_tc_bf16_equals_nvfp4_on_dequantized` and
`gemv_tc_bf16_equals_fp8_on_dequantized`), so this module models all three; FP8's `--gemm-a fp8`
larger calls are routed on top of it (`w8a8.py`), and its calls of 16 rows or fewer fall through
to it. The third reference of a default set, the one that computes as the GPU does, takes that
order for those calls, `lm_head`'s included (at its own shape's split count); prompt calls (17
rows and more) stay on the GEMM order (`gemm_route.py`).

The order, for one output (`gemv_tc.rs`, "The order"; the CPU's `gemv_tc_order_reference` in
`crates/torclm-gpu-checks/src/kernels_gemv_tc/order.rs`):
- `k` is cut into super-chunks of 128 values; with `S` blocks a tile (`splits`, a property of
  the weight's shape alone), warp `v` of the `8 S` takes super-chunks `v, v + 8 S, ...` in
  ascending order into one FP32 accumulator starting at `+0`.
- A super-chunk is two halves of four `m16n8k16` MMA steps (16 products each, the hardware's
  own rounding inside a step): step `s` of half `h` takes the values `32 t + 16 h + 4 s + j`
  (`t`, `j` in 0..4) of the super-chunk.
- The warps' partials of block rank `r` (warps `8 r .. 8 r + 8`) are added in FP32 in warp
  order from `+0`, then the ranks' sums in rank order from `+0`, and the total is rounded once
  to BF16 (to nearest, ties to even).

The split count comes from the weight as the engine launches it: q, k and v as one fused
`6,144 x 4,096` weight, gate and up as one `24,576 x 4,096` (`SPLITS`).

`tc_order` is that order written plainly in PyTorch with each warp's partial in float64 (the
readable model; it is the kernel's result bit for bit when every MMA step and every partial is
exact, as the CPU reference is); `gemv_tc_route_linear` runs the order as a Triton kernel that
issues one 16-deep `tl.dot` per MMA step, as `gemm_route.py` does for the GEMM, so the steps'
own rounding is the hardware's. `test_gemv_tc_route.py` checks the two agree where the model is
exact, and the hand-built cases where only the order decides the bits.
"""
import torch

try:
    import triton
    import triton.language as tl
except ImportError:  # the CPU tests use `tc_order` only
    triton = None

WARPS, SUPER_VALUES, STEP = 8, 128, 16
TILE_ROWS = 16
MIN_K = WARPS * SUPER_VALUES
GEMV_MAX_ROWS = 16
# Outputs a Triton program computes for its rows of `x`.
BLOCK_N = 64
BLOCK_M = 16

# The fused weights the engine launches, by module name: (n, k) of the launch.
FUSED = {
    "q_proj": (6144, 4096), "k_proj": (6144, 4096), "v_proj": (6144, 4096),
    "o_proj": (4096, 4096),
    "gate_proj": (24576, 4096), "up_proj": (24576, 4096),
    "down_proj": (4096, 12288),
}


def accepts(n, k):
    """`gemv_tc::accepts`: `n` a multiple of 16, `k` of 128 and at least 1,024."""
    return n > 0 and n % TILE_ROWS == 0 and k % SUPER_VALUES == 0 and k >= MIN_K


def splits(n, k):
    """`gemv_tc::splits`: 4 for at most 4,096 rows when every warp of four blocks gets a
    super-chunk, 2 when every warp of two does, else 1. Never a function of the rows of `x`."""
    chunks = k // SUPER_VALUES
    if n <= 4096 and chunks >= 4 * WARPS:
        return 4
    if chunks >= 2 * WARPS:
        return 2
    return 1


def step_columns(chunk, h, s):
    """The 16 values of `k` MMA step `s` of half `h` of super-chunk `chunk` adds, as lane order
    `(t, j)`: `128 chunk + 32 t + 16 h + 4 s + j`."""
    return [SUPER_VALUES * chunk + 32 * t + 16 * h + 4 * s + j for t in range(4) for j in range(4)]


def _sum_partials(partial, sp):
    """`partial` FP32 [8 sp, ...]: each rank's warps in order from +0, then the ranks in order
    from +0, in FP32; rounded once to BF16."""
    total = torch.zeros_like(partial[0])
    for r in range(sp):
        rank = torch.zeros_like(partial[0])
        for w in range(WARPS):
            rank = rank + partial[r * WARPS + w]
        total = total + rank
    return total.to(torch.bfloat16)


def tc_order(x, weight, sp):
    """`x . weight^T` in the tensor-core kernel's order at `sp` blocks a tile, each warp's
    partial taken in float64 then converted to FP32: BF16 `x` [..., k] and `weight` [n, k].
    Returns BF16 [..., n]."""
    assert x.dtype == weight.dtype == torch.bfloat16 and x.shape[-1] == weight.shape[1]
    k, n = weight.shape[1], weight.shape[0]
    assert k % SUPER_VALUES == 0
    x2 = x.reshape(-1, k).double()
    w = weight.double()
    chains = WARPS * sp
    partial = torch.zeros(chains, x2.shape[0], n, dtype=torch.float64, device=x.device)
    for c in range(k // SUPER_VALUES):
        cols = slice(c * SUPER_VALUES, (c + 1) * SUPER_VALUES)
        partial[c % chains] += x2[:, cols] @ w[:, cols].T
    return _sum_partials(partial.float(), sp).reshape(*x.shape[:-1], n)


if triton is not None:
    @triton.jit
    def _tc_kernel(x, w, part, m, n, k, chains, BM: tl.constexpr, BN: tl.constexpr):
        rows = tl.program_id(0) * BM + tl.arange(0, BM)
        cols = tl.program_id(1) * BN + tl.arange(0, BN)
        v = tl.program_id(2)
        q = tl.arange(0, 16)
        lane = 32 * (q // 4) + (q % 4)  # (t, j) of the step's 16 values
        acc = tl.zeros((BM, BN), dtype=tl.float32)
        for c in range(v, k // 128, chains):
            for h in tl.static_range(2):
                for s in tl.static_range(4):
                    idx = c * 128 + 16 * h + 4 * s + lane
                    a = tl.load(x + rows[:, None] * k + idx[None, :], mask=rows[:, None] < m,
                                other=0.0)
                    b = tl.load(w + cols[None, :] * k + idx[:, None], mask=cols[None, :] < n,
                                other=0.0)
                    acc = tl.dot(a, b, acc)  # one MMA step: 16 products of each output
        out = part + v * m * n + rows[:, None] * n + cols[None, :]
        tl.store(out, acc, mask=(rows[:, None] < m) & (cols[None, :] < n))


def gemv_tc_route_linear(x, weight, sp):
    """`x . weight^T` as the engine's tensor-core decode kernel computes it at `sp` blocks a
    tile (the launch's `splits`), on the GPU with Triton: BF16 `x` [..., k] and `weight` [n, k].
    Returns BF16 [..., n]."""
    assert triton is not None, "gemv_tc_route_linear needs Triton (tc_order is the CPU model)"
    assert x.dtype == weight.dtype == torch.bfloat16 and x.shape[-1] == weight.shape[1]
    k, n = weight.shape[1], weight.shape[0]
    assert k % SUPER_VALUES == 0 and k // SUPER_VALUES >= WARPS * sp
    x2 = x.reshape(-1, k).contiguous()
    w = weight.contiguous()
    m = x2.shape[0]
    chains = WARPS * sp
    part = torch.empty(chains, m, n, dtype=torch.float32, device=x.device)
    grid = (triton.cdiv(m, BLOCK_M), triton.cdiv(n, BLOCK_N), chains)
    _tc_kernel[grid](x2, w, part, m, n, k, chains, BM=BLOCK_M, BN=BLOCK_N)
    return _sum_partials(part, sp).reshape(*x.shape[:-1], n)


def splits_of(name, weight):
    """The split count of a module's launch: its fused weight's, by the module's name."""
    leaf = name.rsplit(".", 1)[-1]
    n, k = FUSED[leaf]
    assert weight.shape[1] == k, f"{name}: k {weight.shape[1]}, the fused launch's {k}"
    assert accepts(n, k)
    return splits(n, k)


def route_small_calls(model, linear=None, lm_head_linear=None):
    """Sends every call of 16 rows or fewer of each projection of `model` (q, k, v, o, gate,
    up, down) to `linear` (default `gemv_tc_route_linear` at its fused launch's split count),
    and of `lm_head` to `lm_head_linear` (default: `linear` at the head's own split count, the
    engine's `gemv_tc_bf16` from 0.7.0 V12), on top of each module's current forward, which
    keeps the larger calls. Returns how many modules were routed."""
    linear = linear or gemv_tc_route_linear
    if lm_head_linear is None:
        def lm_head_linear(x, w):
            n, k = w.shape
            assert accepts(n, k), f"lm_head {n} x {k}: not a shape the tc kernel takes"
            return linear(x, w, splits(n, k))
    routed = 0
    for name, module in model.named_modules():
        if not isinstance(module, torch.nn.Linear):
            continue
        assert module.bias is None, "a projection with a bias is not the engine's"
        previous = module.forward
        if name.rsplit(".", 1)[-1] in FUSED:
            sp = splits_of(name, module.weight)

            def small(x, w, sp=sp):
                return linear(x, w, sp)
        else:
            assert name.endswith("lm_head"), f"{name}: not a projection the engine has"

            def small(x, w):
                return lm_head_linear(x, w)

        def forward(x, w=module.weight, previous=previous, small=small):
            rows = x.numel() // x.shape[-1]
            return small(x, w) if rows <= GEMV_MAX_ROWS else previous(x)

        module.forward = forward
        routed += 1
    return routed
