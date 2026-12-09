"""The `--exact` engine's arithmetic for transformers: the third reference (`--attention torclm_gemm`).

The owner's decision of 8 December 2026: the `--exact` limits take a third reference that computes
as the engine's tensor-core GEMM route does, beside the eager and sdpa references. Two things
change in the model `generate.py` loads, nothing else (embeddings, norms, RoPE, SiLU, residual
adds stay transformers' own, which are the engine's rounding points already):

1. Every projection (q, k, v, o, gate, up, down, lm_head) is `gemm_route_linear`, the arithmetic
   of the engine's `gemm_mma` (`crates/torclm-kernels/src/gemm_mma.rs`):
     - inputs BF16, as stored; each product exact (a BF16 x BF16 product fits in FP32);
     - one FP32 accumulator per output, starting at zero, to which the tensor cores add `k` in
       steps of 16 in increasing order (`mma.sync` m16n8k16, FP32 accumulation, the hardware's
       own rounding inside a step), no split of `k`;
     - one rounding of the accumulator to BF16 (to nearest, ties to even).
   A Triton kernel issues those same instructions: one `tl.dot` of 16 values of `k` at a time
   into the FP32 accumulator. An output's bits then depend on its row of `x` and of `w` only, as
   the engine's do. cuBLAS (`F.linear`, what the eager reference runs) picks kernels by shape,
   some of which split `k` or reduce in BF16, so it is not used here.
2. Attention is `exact_attention`, the `--exact` path (`attention_prefill_tiled`,
   `attention_decode_split`): scores of the BF16 queries and keys in FP32 times the scale, softmax
   in FP32, the weighted sum of the FP32 weights in FP32, the output rounded to BF16 once. Every
   product runs in FP32 with TF32 off (`generate.py` refuses to run otherwise).

The match with the engine's `gemm_mma` was measured on real rows of Qwen3-4B and Qwen3-8B before
any reference was made (TorcLM knowledge records; the pull request that added this file gives the
figures).
"""
import torch
import triton
import triton.language as tl

# Tile of the Triton kernel: rows and columns of `y` a program computes, and the `k` step (16:
# one MMA a step, as the engine's GEMM adds them).
BLOCK_M, BLOCK_N, BLOCK_K = 16, 64, 16


@triton.jit
def _gemm_kernel(x, w, y, m, n, k, BM: tl.constexpr, BN: tl.constexpr, BK: tl.constexpr):
    rows = tl.program_id(0) * BM + tl.arange(0, BM)
    cols = tl.program_id(1) * BN + tl.arange(0, BN)
    ks = tl.arange(0, BK)
    acc = tl.zeros((BM, BN), dtype=tl.float32)
    for k0 in range(0, k, BK):
        a = tl.load(x + rows[:, None] * k + (k0 + ks)[None, :], mask=rows[:, None] < m, other=0.0)
        b = tl.load(w + cols[None, :] * k + (k0 + ks)[:, None], mask=cols[None, :] < n, other=0.0)
        acc = tl.dot(a, b, acc)  # acc += a . b: 16 products of each output added, FP32
    out = y + rows[:, None] * n + cols[None, :]
    tl.store(out, acc.to(tl.bfloat16), mask=(rows[:, None] < m) & (cols[None, :] < n))


def gemm_route_linear(x, weight):
    """`x . weight^T` as the engine's tensor-core GEMM computes it: BF16 `x` [..., k] and
    `weight` [n, k], `k` a multiple of 16; FP32 accumulation over `k` ascending in steps of 16,
    one rounding to BF16 per output. Returns BF16 [..., n]."""
    assert x.dtype == weight.dtype == torch.bfloat16 and x.shape[-1] == weight.shape[1]
    k, n = weight.shape[1], weight.shape[0]
    assert k % BLOCK_K == 0, "the engine's GEMM takes k in steps of 16"
    x2 = x.reshape(-1, k).contiguous()
    w = weight.contiguous()
    m = x2.shape[0]
    y = torch.empty(m, n, dtype=torch.bfloat16, device=x.device)
    grid = (triton.cdiv(m, BLOCK_M), triton.cdiv(n, BLOCK_N))
    _gemm_kernel[grid](x2, w, y, m, n, k, BM=BLOCK_M, BN=BLOCK_N, BK=BLOCK_K)
    return y.reshape(*x.shape[:-1], n)


def exact_attention(module, query, key, value, attention_mask, scaling, dropout=0.0, **kwargs):
    """transformers' attention interface, the `--exact` engine's maths: query [1, heads, rows, d]
    and key, value [1, kv_heads, keys, d] (BF16); causal, the query rows the last of the keys;
    scores, softmax and the weighted sum in FP32, the output rounded to BF16 once. Returns
    ([1, rows, heads, d] BF16, None). Batch of one, no dropout, no sliding window, no padding."""
    assert query.shape[0] == 1, "batch of one only"
    assert dropout == 0.0 and kwargs.get("sliding_window") is None
    heads, rows = query.shape[1], query.shape[2]
    keys = key.shape[2]
    groups = heads // key.shape[1]
    k = key[0].float().repeat_interleave(groups, dim=0)
    v = value[0].float().repeat_interleave(groups, dim=0)
    s = torch.matmul(query[0].float(), k.transpose(-1, -2)).mul_(scaling)
    position = torch.arange(keys - rows, keys, device=query.device)[:, None]
    s.masked_fill_(torch.arange(keys, device=query.device)[None, :] > position, float("-inf"))
    out = torch.matmul(torch.softmax(s, dim=-1), v)
    return out.to(torch.bfloat16).transpose(0, 1).unsqueeze(0).contiguous(), None


def register():
    """Makes `attn_implementation="torclm_gemm"` available to transformers."""
    from transformers import AttentionInterface
    AttentionInterface.register("torclm_gemm", exact_attention)


def route_linears(model):
    """Routes every `nn.Linear` of a loaded model through `gemm_route_linear` (none of Qwen3's
    projections has a bias). Returns how many were routed."""
    routed = 0
    for module in model.modules():
        if isinstance(module, torch.nn.Linear):
            assert module.bias is None, "a projection with a bias is not the engine's"
            module.forward = lambda x, w=module.weight: gemm_route_linear(x, w)
            routed += 1
    return routed
