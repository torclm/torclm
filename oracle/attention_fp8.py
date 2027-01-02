"""The opt-in FP8-arithmetic prompt attention (TorcLM 0.9.0, `--prompt-attention fp8`) for
transformers: `generate.py --attention torclm_fp8attn | torclm_gemm_fp8attn`.

The mode runs both products of the prompt rows' attention on the FP8 tensor cores (e4m3 x e4m3,
`mma.sync.m16n8k32`, FP32 accumulation) over the FP8 KV cache's own codes, so it needs
`--kv-cache-dtype fp8`. Decode rows (one query row a call) are unchanged: the FP32 weights of
`attention_decode_split` over the pool read back to BF16 (`bf16p_attention.py`'s one-row path).
The scheme, for prompt row `r`, query head `h`, key `j` of KV head `h / groups`:

  1. `Qc[r], sQ[r] = quantize(q[r])`: one e4m3 code per value and one FP32 scale per row and head,
     by the row rule of the pool (`fp8_rows.py`: `amax / 448`, `x / s` to nearest e4m3).
  2. `c[r] = sQ[r] * scale_log2` (FP32), `scale_log2 = f32(scaling * LOG2E)` rounded once from
     float64: the softmax runs in base 2 in this mode only.
  3. `S = Qc . Kc` over the 128 dimensions (four MMAs chained from zero), `t = S * sK[j]` (FP32),
     `x = fma(t, c[r], lv[j])` with `lv[j] = log2(sV[j])` (FP32): the V scale is folded into the
     exponent, so `exp2(x - m) * Vc[j]` is the true weighted value and P keeps a fixed range.
     A key past the row's position is `-inf`.
  4. Key tiles of 64 at absolute positions; `m_t` the running maximum of `x` after tile `t`;
     `alpha = exp2(m_old - m_new)` (1 when the maximum stays); `p = exp2(x - m_t)` in FP32, in
     `[0, 1]`.
  5. `Pc = e4m3_rne(256 * p)` (`P_SCALE`: a power of two, at most 256 < 448, no saturation).
  6. `l = fma(l, alpha, sum of p * rV[j])`, `rV[j] = 1 / sV[j]` (FP32), from the FP32 `p`.
  7. `O = O * alpha`, then `O += Pc . Vc` (two MMAs of 32 keys, chained through the accumulator).
  8. The output `bf16_rne((O * 2^-8) / l)`.

Two orders (the set's references, as `w8a8.py`'s):

- `fake` (`torclm_fp8attn`, the first reference and its nudge): every rounding point of the
  scheme (the Q, K, V and P codes, `t`, `x`, `p`), each product's result the exact dot product
  of its codes (float64, exact: e4m3 products and sums of 128 of them fit float64's 53 bits)
  rounded once to FP32, the tiles combined by `exp2(m_t - m_final)` and the output in float64,
  rounded once to BF16.
- `blocked` (`torclm_gemm_fp8attn`, the third reference): the kernel's order. Each product
  through the FP8 MMA's accumulation model (`w8a8.parse_accumulation`; the GB10's
  `truncated:26`, K5a's probe), the tiles walked in order with `O`, `l` and `m` carried in FP32
  as step 7 says. The kernel's `ex2.approx`/`lg2.approx` and its order of the weight sum differ
  from this at the FP32 level (the kit's bound covers them).

A row's value depends on its own query, position and visible keys only (per-row Q scale, per-key
K and V scales, tiles at absolute positions), so it does not depend on where its chunk starts.

`Fp8CodesCache` is `fp8_kv.Fp8RoundedCache` (the same read-back values, bit for bit) that also
keeps each layer's codes and scales, which this attention reads (the read-back BF16 values
cannot give the codes back). Batch of one, no dropout, no sliding window, no padding.
"""
import torch
from transformers import DynamicCache

import bf16p_attention
import fp8_kv
import fp8_rows
import w8a8

KEY_TILE = 64
ROW_BLOCK = 64
P_SCALE = 256.0
LOG2E = 1.4426950408889634  # log2(e), the float64 nearest
ORDERS = ("fake", "blocked")

# The cache of the forward pass being computed (the latest `Fp8CodesCache` built).
ACTIVE = None


class Fp8CodesCache(fp8_kv.Fp8RoundedCache):
    """`Fp8RoundedCache` keeping the codes and scales it rounds: `codes[layer]` is
    `(key codes, key scales, value codes, value scales)`, `[1, kv_heads, keys, 128]` e4m3 and
    `[1, kv_heads, keys, 1]` FP32. Building one makes it the cache the attention reads."""

    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self.codes = {}
        global ACTIVE
        ACTIVE = self

    def update(self, key_states, value_states, layer_idx, *args, **kwargs):
        if key_states.shape[-1] != fp8_rows.GROUP or value_states.shape[-1] != fp8_rows.GROUP:
            raise ValueError(f"the engine's FP8 pool rounds rows of {fp8_rows.GROUP} values")
        if key_states.dtype != torch.bfloat16 or value_states.dtype != torch.bfloat16:
            raise ValueError("BF16 rows are rounded")
        new = fp8_rows.quantize(key_states) + fp8_rows.quantize(value_states)
        old = self.codes.get(layer_idx)
        self.codes[layer_idx] = new if old is None else tuple(
            torch.cat([a, b], dim=-2) for a, b in zip(old, new))
        kc, ks, vc, vs = new
        return DynamicCache.update(self, fp8_rows.kv_read(kc, ks), fp8_rows.kv_read(vc, vs),
                                   layer_idx, *args, **kwargs)


def scale_log2(scaling):
    """`f32(scaling * LOG2E)`, the product in float64 rounded once."""
    return torch.tensor(float(scaling) * LOG2E, dtype=torch.float64).float()


def _rn32(x):
    """float64 holding an exact value, rounded once to FP32 (to nearest, ties to even)."""
    return x.float()


def _fma32(a, b, c):
    """`rn32(a * b + c)` of FP32 tensors, one rounding (`a * b` is exact in float64)."""
    return w8a8.rn32_add(a.double() * b.double(), c.double()).float()


def _chain(c, a, w, accumulation):
    """`c` [m, n] (FP32) plus `a` [m, k] . `w` [n, k]^T (e4m3 values, float64) through FP8 MMAs of
    32 values along `k`, chained through the accumulator, under `accumulation`
    (`w8a8.parse_accumulation`'s `(kind, bits)`). Returns FP32 [m, n]."""
    kind, bits = accumulation
    m, k = a.shape
    n = w.shape[0]
    if (w8a8.FAST and kind == "truncated" and w8a8.triton is not None and a.is_cuda):
        # The fast path takes one 128-wide block (four MMAs); zero codes in the padding are
        # MMAs that leave the accumulator as it is (C alone, 24 bits, is below the 26 kept).
        pad = w8a8.BLOCK - k
        ap = torch.nn.functional.pad(a, (0, pad)) if pad else a
        wp = torch.nn.functional.pad(w, (0, pad)) if pad else w
        return w8a8._truncated_block_fast(w8a8._e4m3_parts(ap.contiguous()),
                                          w8a8._e4m3_parts(wp.contiguous()), 0, bits, m, n,
                                          w8a8.BLOCK, c0=c.float().contiguous()).float()
    d = c.double()
    for q in range(0, k, w8a8.MMA_K):
        d = w8a8._mma(d, a[:, q:q + w8a8.MMA_K], w[:, q:q + w8a8.MMA_K], kind, bits)
    return d.float()


def prompt_rows(q, kc, ks, vc, vs, first, scaling, order, accumulation=None):
    """The mode's output for prompt rows: `q` [heads, rows, 128] BF16 (row `i` at absolute
    position `first + i`), the pool's codes `kc`, `vc` [kv_heads, keys, 128] (e4m3) and scales
    `ks`, `vs` [kv_heads, keys] (FP32), `keys >= first + rows`. Returns [heads, rows, 128] BF16."""
    if order not in ORDERS:
        raise ValueError(f"order {order!r}: one of {ORDERS}")
    if order == "blocked" and accumulation is None:
        raise ValueError("the blocked order needs the MMA's accumulation model")
    heads, rows, dim = q.shape
    kv_heads, keys = kc.shape[0], kc.shape[1]
    if dim != fp8_rows.GROUP or heads % kv_heads or keys < first + rows:
        raise ValueError(f"shapes q {list(q.shape)}, k {list(kc.shape)}, first {first}")
    groups = heads // kv_heads
    dev = q.device
    qc, qs = fp8_rows.quantize(q)  # [heads, rows, 128], [heads, rows, 1]
    c = qs[..., 0] * scale_log2(scaling).to(dev)  # FP32 x FP32, [heads, rows]
    padded = -(-keys // KEY_TILE) * KEY_TILE
    kd = torch.zeros(kv_heads, padded, dim, dtype=torch.float64, device=dev)
    kd[:, :keys] = kc.double()
    vd = torch.zeros(kv_heads, padded, dim, dtype=torch.float64, device=dev)
    vd[:, :keys] = vc.double()
    sk = torch.ones(kv_heads, padded, dtype=torch.float32, device=dev)
    sk[:, :keys] = ks
    sv = torch.ones(kv_heads, padded, dtype=torch.float32, device=dev)
    sv[:, :keys] = vs
    lv = torch.log2(sv)
    rv = torch.ones_like(sv) / sv
    out = torch.empty(heads, rows, dim, dtype=torch.bfloat16, device=dev)
    for g in range(kv_heads):
        hs = slice(g * groups, (g + 1) * groups)
        for r0 in range(0, rows, ROW_BLOCK):
            r1 = min(rows, r0 + ROW_BLOCK)
            n_rows = r1 - r0
            tiles = -(-(first + r1) // KEY_TILE)
            width = tiles * KEY_TILE
            a = qc[hs, r0:r1].double().reshape(groups * n_rows, dim)  # heads of the group stacked
            if order == "fake":
                s = _rn32(a @ kd[g, :width].T)
            else:
                zero = torch.zeros(a.shape[0], width, dtype=torch.float32, device=dev)
                s = _chain(zero, a, kd[g, :width], accumulation)
            t = s * sk[g, :width]
            cr = c[hs, r0:r1].reshape(-1, 1).expand(-1, width)
            x = _fma32(t, cr, lv[g, :width].expand_as(t))
            pos = (first + torch.arange(r0, r1, device=dev)).repeat(groups)[:, None]
            x.masked_fill_(torch.arange(width, device=dev)[None, :] > pos, float("-inf"))
            if order == "fake":
                o = _fake_tiles(x, vd[g, :width], rv[g, :width], tiles)
            else:
                o = _blocked_tiles(x, vd[g, :width], rv[g, :width], tiles, accumulation)
            out[hs, r0:r1] = o.reshape(groups, n_rows, dim)
    return out


def _fake_tiles(x, v, rv, tiles):
    """The `fake` order's softmax and weighted sum over the tiles of `x` [m, width]; BF16 [m, d]."""
    m = x.shape[0]
    x4 = x.view(m, tiles, KEY_TILE)
    running = torch.cummax(x4.amax(dim=-1), dim=-1).values  # m_t, FP32
    p = torch.exp2(x4 - running.unsqueeze(-1))  # FP32, 0 for a masked key
    factor = torch.exp2(running.double() - running[..., -1:].double())  # float64
    l = ((p * rv.view(tiles, KEY_TILE)).double().sum(dim=-1) * factor).sum(dim=-1)
    pc = (p * P_SCALE).to(torch.float8_e4m3fn).double()
    pv = _rn32(torch.einsum("mtk,tkd->mtd", pc, v.view(tiles, KEY_TILE, -1))).double()
    o = (pv * factor.unsqueeze(-1)).sum(dim=1)
    return w8a8.bf16_from_f64((o * 2.0 ** -8) / l.unsqueeze(-1))


def _blocked_tiles(x, v, rv, tiles, accumulation):
    """The kernel's order: tiles in turn, `m`, `l`, `O` in FP32; BF16 [m, d]."""
    m, dev = x.shape[0], x.device
    top_m = torch.full((m,), float("-inf"), dtype=torch.float32, device=dev)
    l = torch.zeros(m, dtype=torch.float32, device=dev)
    o = torch.zeros(m, v.shape[1], dtype=torch.float32, device=dev)
    one = torch.ones(m, dtype=torch.float32, device=dev)
    for t in range(tiles):
        keys = slice(t * KEY_TILE, (t + 1) * KEY_TILE)
        xt = x[:, keys]
        top = xt.amax(dim=-1)
        grows = top > top_m
        m_new = torch.where(grows, top, top_m)
        alpha = torch.where(grows, torch.exp2(top_m - m_new), one)
        p = torch.exp2(xt - m_new.unsqueeze(-1))
        p = torch.where(torch.isneginf(xt), torch.zeros_like(p), p)
        l = _fma32(l, alpha, (p * rv[keys]).sum(dim=-1))
        top_m = m_new
        o = o * alpha.unsqueeze(-1)
        pc = (p * P_SCALE).to(torch.float8_e4m3fn).double()
        o = _chain(o, pc, v[keys].T.contiguous(), accumulation)
    return ((o * 2.0 ** -8) / l.unsqueeze(-1)).to(torch.bfloat16)


def check_fast_path(accumulation, device="cuda"):
    """The blocked order on `device` with `w8a8`'s fast path against the readable model, on a
    case with both products, a chained accumulator and padded tiles: the same bits, or
    RuntimeError. `generate.py` runs it before a `torclm_gemm_fp8attn` reference."""
    g = torch.Generator().manual_seed(0)
    q = (torch.randn(8, 70, 128, generator=g) * 2).to(torch.bfloat16)
    rows = [fp8_rows.quantize((torch.randn(2, 130, 128, generator=g) * 2).to(torch.bfloat16))
            for _ in range(2)]
    (kc, ks), (vc, vs) = [(c, s_[..., 0]) for c, s_ in rows]
    args = (kc, ks, vc, vs, 60, 128 ** -0.5, "blocked", accumulation)
    fast = prompt_rows(q.to(device), *[a.to(device) for a in args[:4]], *args[4:]).cpu()
    saved, w8a8.FAST = w8a8.FAST, False
    try:
        slow = prompt_rows(q.to(device), *[a.to(device) for a in args[:4]], *args[4:]).cpu()
    finally:
        w8a8.FAST = saved
    if not torch.equal(fast, slow):
        raise RuntimeError("attention_fp8: the fast path differs from the readable model")


def _attention(order, accumulation):
    def attention(module, query, key, value, attention_mask, scaling, dropout=0.0, **kwargs):
        """transformers' attention interface, as `bf16p_attention.bf16p_attention`."""
        assert query.shape[0] == 1, "batch of one only"
        assert dropout == 0.0 and kwargs.get("sliding_window") is None
        rows, keys = query.shape[2], key.shape[2]
        if rows == 1:  # a decode row: the decode kernel, unchanged by the mode
            return bf16p_attention.bf16p_attention(module, query, key, value, attention_mask,
                                                   scaling, dropout, **kwargs)
        if ACTIVE is None or module.layer_idx not in ACTIVE.codes:
            raise RuntimeError("the FP8 prompt attention reads the pool's codes: it needs "
                               "Fp8CodesCache (--kv-cache-dtype fp8)")
        kc, ks, vc, vs = ACTIVE.codes[module.layer_idx]
        if kc.shape[2] != keys:
            raise RuntimeError(f"layer {module.layer_idx}: {kc.shape[2]} codes, {keys} keys")
        out = prompt_rows(query[0], kc[0], ks[0, ..., 0], vc[0], vs[0, ..., 0], keys - rows,
                          scaling, order, accumulation)
        return out.transpose(0, 1).unsqueeze(0).contiguous(), None
    return attention


def register(name, accumulation=None):
    """Makes `attn_implementation=name` available to transformers: `torclm_fp8attn` (the `fake`
    order) or `torclm_gemm_fp8attn` (the `blocked` order under `accumulation`, a
    `w8a8.parse_accumulation` result)."""
    from transformers import AttentionInterface
    order = {"torclm_fp8attn": "fake", "torclm_gemm_fp8attn": "blocked"}[name]
    AttentionInterface.register(name, _attention(order, accumulation))
