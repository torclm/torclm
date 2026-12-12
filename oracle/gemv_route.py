"""The engine's decode GEMV order for transformers: the route nudge (`generate.py --nudge-route`).

The owner's decision of 11 December 2026 adds a kernel-route nudge to the sensitivity method: the
same input with decode rows taken on the GEMV instead of the tensor-core GEMM, measured on the
reference that computes as the GPU does. The third reference of a set (`torclm_gemm`,
`torclm_gemm_bf16p`) takes every projection on the GEMM order (`gemm_route.py`); with
`--nudge-route` a projection call of 16 rows or fewer (a decode row, a short prompt: the rows the
engine runs on its GEMV, `blocks::linear_kernel`) takes this order instead, `lm_head` included,
and nothing else changes.

The order is `gemv_reference`'s (`crates/torclm-kernels/src/gemv.rs`), which `gemv_rows` keeps
for each row: for one output, the 32 lanes of a warp each take the 8-value groups (16-byte words)
`l`, `l + 32`, `l + 64`, ... of the row, and add the eight products of each group, in value order,
to their own FP32 accumulator, starting at zero (a BF16 x BF16 product is exact in FP32); the 32
accumulators are then added by a butterfly, `xor 16, 8, 4, 2, 1` (lane `l` adds lane `l ^ m`),
and lane 0's sum is rounded once to BF16 (to nearest, ties to even).

`gemv_order` is that order written plainly in PyTorch (the readable model, any device);
`gemv_route_linear` runs it as a Triton kernel, as `gemm_route.py` does for the GEMM, and
`test_gemv_route.py` checks the two give the same bits.
"""
import torch

try:
    import triton
    import triton.language as tl
except ImportError:  # the CPU tests use `gemv_order` only
    triton = None

LANES, WORD = 32, 8
GEMV_MAX_ROWS = 16
# Outputs a Triton program computes for one row of `x`.
BLOCK_N = 64


def _butterfly(lanes):
    """Lane 0's value after `v += shfl_xor(v, m)` for m = 16, 8, 4, 2, 1 over the last
    dimension (32 lanes): at each step lane `l < m` adds lane `l + m`."""
    m = LANES // 2
    while m >= 1:
        lanes = lanes[..., :m] + lanes[..., m:2 * m]
        m //= 2
    return lanes[..., 0]


def gemv_order(x, weight):
    """`x . weight^T` in `gemv_reference`'s order, plainly: BF16 `x` [..., k] and `weight`
    [n, k], `k` a multiple of 8. Returns BF16 [..., n]."""
    assert x.dtype == weight.dtype == torch.bfloat16 and x.shape[-1] == weight.shape[1]
    k, n = weight.shape[1], weight.shape[0]
    assert k % WORD == 0, "the GEMV reads k in words of 8 values"
    x2 = x.reshape(-1, k).float()
    w = weight.float()
    words = k // WORD
    acc = torch.zeros(x2.shape[0], n, LANES, dtype=torch.float32, device=x.device)
    for first in range(0, words, LANES):
        live = min(LANES, words - first)  # lanes with a word in this round
        for j in range(WORD):
            idx = (torch.arange(first, first + live, device=x.device) * WORD + j)
            # One product per lane, exact in FP32, added to that lane's accumulator.
            acc[:, :, :live] += x2[:, None, idx] * w[None, :, idx]
    return _butterfly(acc).to(torch.bfloat16).reshape(*x.shape[:-1], n)


if triton is not None:
    @triton.jit
    def _gemv_kernel(x, w, y, n, k, BN: tl.constexpr):
        row = tl.program_id(0)
        cols = tl.program_id(1) * BN + tl.arange(0, BN)
        lanes = tl.arange(0, 32)
        words = k // 8
        acc = tl.zeros((BN, 32), dtype=tl.float32)
        for first in range(0, words, 32):
            word = first + lanes
            live = word < words
            for j in tl.static_range(8):
                idx = word * 8 + j
                xv = tl.load(x + row * k + idx, mask=live, other=0.0).to(tl.float32)
                wv = tl.load(w + cols[:, None] * k + idx[None, :],
                             mask=(cols[:, None] < n) & live[None, :], other=0.0).to(tl.float32)
                acc += wv * xv[None, :]  # exact products, one FP32 rounding per add
        # The butterfly: lanes l and l + m, for m = 16, 8, 4, 2, 1.
        a = tl.split(tl.permute(tl.reshape(acc, (BN, 2, 16)), (0, 2, 1)))
        s = a[0] + a[1]
        a = tl.split(tl.permute(tl.reshape(s, (BN, 2, 8)), (0, 2, 1)))
        s = a[0] + a[1]
        a = tl.split(tl.permute(tl.reshape(s, (BN, 2, 4)), (0, 2, 1)))
        s = a[0] + a[1]
        a = tl.split(tl.permute(tl.reshape(s, (BN, 2, 2)), (0, 2, 1)))
        s = a[0] + a[1]
        a = tl.split(tl.permute(tl.reshape(s, (BN, 2, 1)), (0, 2, 1)))
        s = tl.reshape(a[0] + a[1], (BN,))
        tl.store(y + row * n + cols, s.to(tl.bfloat16), mask=cols < n)


def gemv_route_linear(x, weight):
    """`x . weight^T` as the engine's decode GEMV computes it (the order above), on the GPU with
    Triton: BF16 `x` [..., k] and `weight` [n, k], `k` a multiple of 8. Returns BF16 [..., n]."""
    assert triton is not None, "gemv_route_linear needs Triton (gemv_order is the CPU model)"
    assert x.dtype == weight.dtype == torch.bfloat16 and x.shape[-1] == weight.shape[1]
    k, n = weight.shape[1], weight.shape[0]
    assert k % WORD == 0, "the GEMV reads k in words of 8 values"
    x2 = x.reshape(-1, k).contiguous()
    w = weight.contiguous()
    m = x2.shape[0]
    y = torch.empty(m, n, dtype=torch.bfloat16, device=x.device)
    _gemv_kernel[(m, triton.cdiv(n, BLOCK_N))](x2, w, y, n, k, BN=BLOCK_N)
    return y.reshape(*x.shape[:-1], n)


def route_small_calls(model, linear=None):
    """Sends every call of 16 rows or fewer of each `nn.Linear` of `model` (the projections and
    `lm_head`) to `linear` (default `gemv_route_linear`), on top of the module's current forward,
    which keeps the larger calls. Returns how many modules were routed."""
    linear = linear or gemv_route_linear
    routed = 0
    for module in model.modules():
        if isinstance(module, torch.nn.Linear):
            assert module.bias is None, "a projection with a bias is not the engine's"
            previous = module.forward

            def forward(x, w=module.weight, previous=previous):
                rows = x.numel() // x.shape[-1]
                return linear(x, w) if rows <= GEMV_MAX_ROWS else previous(x)

            module.forward = forward
            routed += 1
    return routed
