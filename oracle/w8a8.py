"""FP8 activations on the engine's GEMM route (W8A8, TorcLM 0.4.0) for transformers:
`generate.py --gemm-a fp8`.

The engine runs a projection of an FP8 checkpoint on its tensor-core GEMM when the step has more
than 16 rows (`blocks::linear_kernel`); 16 rows or fewer (a decode row, a short prompt) run on
the GEMV with BF16 activations and the weights dequantized to BF16 (W8A16). With `gemm_a=fp8`
the GEMM route quantizes its BF16 input, per row and per 128 values along `k`, by the rounding
of `fp8_rows.py`, and multiplies the codes with the checkpoint's own e4m3 weights. Its output
`y[r][c]`, for activation codes `a` with scales `a_s[r][kb]` and weight codes `w` with the
checkpoint's FP32 scale grid `g[c / 128][kb]` (one cell per 128 x 128 block; a per-tensor scale
fills the grid):

    y[r][c] = sum over the 128-wide blocks kb of  P[r][c][kb] * a_s[r][kb] * g[c / 128][kb],
    P[r][c][kb] = sum over the 128 values j of block kb of  a[r][j] * w[c][j]

`route_linears` puts the q, k, v, o, gate, up and down projections of a loaded model on that
formula for every call of **more than 16 rows**, and leaves the calls of 16 rows or fewer, and
`lm_head` (BF16 in every checkpoint), to the module's current forward (the BF16 dequantized
weight). Two orders:

- `fake` (the first and second references of a set): the formula's value computed in float64
  (each `P` exactly, since e4m3 products and sums of 128 of them fit float64's 53 bits; then the
  scaling and the sum over blocks in float64), rounded once to BF16.
- `blocked` (the third reference, which computes as the GPU does): the kernel's order. For each
  block `kb` in ascending order: the block's partial `p` from four FP8 MMAs (`m16n8k32`, 32 values
  each) as the hardware accumulates them (`--mma-accumulation`, K5a's probe); `t = p * a_s` in
  FP32; `acc = fma(t, g, acc)` in FP32 (one rounding), `acc` starting at 0; `y = bf16_rne(acc)`.

The accumulation models (`parse_accumulation`), one FP8 MMA computing `D = C + sum of its 32
products` (each product of two e4m3 values is exact in FP32):

- `wider`: `D = rn32(C + the exact sum)`, one rounding per MMA; the block's four MMAs are chained
  through `C` from zero (the kernel's `PerBlock`).
- `fp32-rn`: the products added to `C` one at a time, in `k` order, each sum rounded to FP32;
  chained as `wider`.
- `narrower:<b>`: the terms (`C` and the 32 products) truncated toward zero to `b` bits below the
  largest term's leading bit (to multiples of `2^(e + 1 - b)`, `2^e <= |largest term| < 2^(e+1)`),
  summed exactly, rounded to FP32. Each MMA starts from zero and the block's partial is the four
  results added in FP32, in order (the kernel's `PerMma`: promoted every MMA).
- `truncated:<b>`: what the GB10 does, with `b` = 26 (K5a's probe). The terms are aligned to the
  largest *exponent* among `C`'s and the products', a product's exponent being the sum of its
  operands' (`floor(log2 |a|) + floor(log2 |w|)`, one less than the product's own when the
  significands multiply to 2 or more): each term truncated toward zero to a multiple of
  `2^(E + 1 - b)`, `E` that largest exponent, the terms summed exactly, the sum truncated toward
  zero to FP32. Chained as `wider` (the kernel's `PerBlock`).

**A fast path for `truncated:<b>`** (`FAST`, on by default, CUDA only): `_mma` above is the
readable model, and computes each MMA by materialising its terms in float64 (`[rows, n, 33]`),
which on the GPU takes over an hour a prompt. `_truncated_block_fast` computes the same model
with other arithmetic, in a Triton kernel: each e4m3 value is an integer `M x 2^s` (`|M| <= 15`),
so each product is `Ma Mw x 2^(sa + sw)` with its alignment exponent `ea + ew`; each term
truncated to the quantum `2^(E + 1 - b)` is an exact integer count of quanta (below 2^27), their
sum is exact in int64, and the sum times the quantum is truncated toward zero to FP32 by
integer shifts. Nothing else changes (`t`, `acc` and the output are computed as above).
`test_w8a8.py` checks the two give the same bits (the probe's kinds of cases, and random inputs
of Qwen3-8B's projection shapes with zeros, negatives, subnormal e4m3 values and wide exponent
spreads).

The weights are the checkpoint's codes and scales as stored (`load_fp8`), never the dequantized
BF16 copy, which rounds `code x scale` to BF16. `check_codes` ties them to the loaded model: the
codes, dequantized by `fp8_dequantize.py`'s rule, give the model's BF16 weights bit for bit.
"""
import torch

import fp8_rows

try:
    import triton
    import triton.language as tl
except ImportError:  # the CPU tests use the readable model only
    triton = None

BLOCK = 128
MMA_K = 32
GEMV_MAX_ROWS = 16
ORDERS = ("fake", "blocked")
# A layer's projections and the engine's names for them (`torclm_model::Projection`).
PROJECTIONS = {"q_proj": "qkv", "k_proj": "qkv", "v_proj": "qkv", "o_proj": "o",
               "gate_proj": "gate_up", "up_proj": "gate_up", "down_proj": "down"}
KEEP = ("qkv", "o", "gate_up", "down")
# Elements of the largest intermediate tensor (rows x outputs x terms) computed at once.
BUDGET = 1 << 25


# Whether `truncated:<b>` takes the fast path on CUDA (`_truncated_block_fast`).
FAST = True
# The alignment exponent given to a zero e4m3 value: below any real product's or C's.
ZERO_EXP = -1000
# Outputs (rows x columns) a Triton program computes in the fast path (8 x 8: 2.5 times faster
# than 16 x 16 on GB10, wider tiles spill; the tile does not change the arithmetic).
FAST_BM, FAST_BN = 8, 8


# The bits each kind with a parameter takes.
BITS = {"narrower": (1, 23), "truncated": (1, 32)}


def parse_accumulation(text):
    """`wider`, `fp32-rn`, `narrower:<b>` (1 <= b <= 23) or `truncated:<b>` (1 <= b <= 32) to
    `(kind, b)`; ValueError otherwise."""
    if text in ("wider", "fp32-rn"):
        return text, None
    kind, _, bits = text.partition(":")
    if (kind in BITS and bits.isdigit() and bits == str(int(bits))
            and BITS[kind][0] <= int(bits) <= BITS[kind][1]):
        return kind, int(bits)
    raise ValueError(f"{text!r}: the accumulation models are wider, fp32-rn, narrower:<bits> "
                     "(1 to 23 bits) and truncated:<bits> (1 to 32)")


def rz32(x):
    """float64 `x` rounded toward zero to FP32, as float64."""
    r = x.float()
    toward_zero = torch.nextafter(r, torch.zeros_like(r))
    return torch.where(r.double().abs() > x.abs(), toward_zero, r).double()


def _exponent(x):
    """`floor(log2 |x|)` of float64 `x`, as float64, and -inf where `x` is 0."""
    _, e = torch.frexp(x)  # 2^(e-1) <= |x| < 2^e
    return torch.where(x != 0, (e - 1).double(), torch.full_like(x, float("-inf")))


def bf16_from_f64(x):
    """float64 `x` rounded once to BF16 (to nearest, ties to even): through FP32 rounded to odd,
    which keeps the information a second rounding needs (FP32 has 16 more bits than BF16)."""
    r = x.float()
    r64 = r.double()
    inexact = r64 != x
    toward_zero = torch.nextafter(r, torch.zeros_like(r))
    truncated = torch.where(inexact & (r64.abs() > x.abs()), toward_zero, r)
    bits = truncated.view(torch.int32)
    odd = torch.where(inexact, bits | 1, bits).view(torch.float32)
    return odd.to(torch.bfloat16)


def rn32_add(a, b):
    """`rn32(a + b)` for float64 `a`, `b` holding exact values (the sum taken exactly, rounded
    once to FP32, ties to even), as float64. The float64 sum `s` is corrected by its exact error
    `e` (TwoSum): rounding `s` to FP32 is right except when `s` sits exactly between two FP32
    values, where the sign of `e` decides."""
    s = a + b
    bb = s - a
    e = (a - (s - bb)) + (b - bb)
    r = s.float()
    r64 = r.double()
    away = torch.where(s > r64, torch.full_like(r, float("inf")), torch.full_like(r, float("-inf")))
    other = torch.nextafter(r, away)
    middle = (r64 + other.double()) * 0.5
    past = (e != 0) & (s != r64) & (s == middle) & ((e > 0) == (s > r64))
    return torch.where(past, other, r).double()


def _mma(c, a, w, kind, bits):
    """One FP8 MMA under an accumulation model: `c` [m, n] (FP32 values, float64) plus the
    products of `a` [m, 32] and `w` [n, 32] (e4m3 values, float64). Returns [m, n] float64."""
    if kind == "wider":
        return rn32_add(c, a @ w.T)  # the 32-term sum is exact in float64
    if kind == "fp32-rn":
        d = c.float()
        a32, w32 = a.float(), w.float()
        for j in range(a.shape[1]):
            d = d + a32[:, j:j + 1] * w32[None, :, j]  # an exact product, one FP32 rounding
        return d.double()
    terms = torch.cat([c.unsqueeze(-1), a[:, None, :] * w[None, :, :]], dim=-1)
    if kind == "truncated":
        products = _exponent(a)[:, None, :] + _exponent(w)[None, :, :]  # -inf for a zero product
        lead = torch.maximum(products.amax(dim=-1), _exponent(c)).unsqueeze(-1)
        lead = torch.where(torch.isinf(lead), torch.zeros_like(lead), lead)  # every term zero
        quantum = torch.exp2(lead + 1 - bits)  # a power of two, exactly
        return rz32((torch.trunc(terms / quantum) * quantum).sum(dim=-1))
    _, e = torch.frexp(terms.abs().amax(dim=-1, keepdim=True))  # 2^(e-1) <= largest < 2^e
    quantum = torch.exp2((e - bits).to(torch.float64))  # a power of two, exactly
    return (torch.trunc(terms / quantum) * quantum).sum(dim=-1).float().double()


def _block_partial(a, w, kind, bits):
    """The partial of one 128-wide block: `a` [m, 128] and `w` [n, 128] e4m3 values (float64),
    four MMAs of 32 values in order. Returns [m, n] float64 holding FP32 values."""
    zero = torch.zeros(a.shape[0], w.shape[0], dtype=torch.float64, device=a.device)
    if kind == "narrower":  # each MMA from zero, the four results added in FP32 (PerMma)
        partial = zero
        for q in range(0, BLOCK, MMA_K):
            partial = rn32_add(partial, _mma(zero, a[:, q:q + MMA_K], w[:, q:q + MMA_K], kind, bits))
        return partial
    d = zero  # chained through C (PerBlock)
    for q in range(0, BLOCK, MMA_K):
        d = _mma(d, a[:, q:q + MMA_K], w[:, q:q + MMA_K], kind, bits)
    return d


def _e4m3_parts(v):
    """e4m3 values `v` (float64) as `(M, s, e)`, int32 each: `v = M x 2^s` with `M` an integer
    (`|M| <= 15`, the sign in `M`), and `e = floor(log2 |v|)` (`ZERO_EXP` for zero), the exponent
    `truncated` aligns on."""
    av = v.abs()
    _, fe = torch.frexp(av)
    e = torch.where(av != 0, fe - 1, torch.full_like(fe, ZERO_EXP))
    s = torch.clamp(e - 3, min=-9)  # normal: 1.mmm x 2^e = M x 2^(e - 3); subnormal: m x 2^-9
    mant = (av * torch.exp2(-s.double())).to(torch.int32)
    return (torch.where(v < 0, -mant, mant).contiguous(), s.to(torch.int32).contiguous(),
            e.to(torch.int32).contiguous())


if triton is not None:
    @triton.jit
    def _quanta(mag, shift):
        """`mag x 2^shift` truncated toward zero, for `mag >= 0` (int32) and any int32 `shift`."""
        left = tl.minimum(tl.maximum(shift, 0), 30)
        right = tl.minimum(tl.maximum(-shift, 0), 31)
        return (mag << left) >> right

    @triton.jit
    def _truncated_block_kernel(am, asx, ae, wm, wsx, we, c0, out, m, n, k, kb,
                                BITS: tl.constexpr, HAS_C0: tl.constexpr, BM: tl.constexpr,
                                BN: tl.constexpr):
        rows = tl.program_id(0) * BM + tl.arange(0, BM)
        cols = tl.program_id(1) * BN + tl.arange(0, BN)
        rmask, cmask = rows < m, cols < n
        if HAS_C0:
            c = tl.load(c0 + rows[:, None] * n + cols[None, :],
                        mask=rmask[:, None] & cmask[None, :], other=0.0)
        else:
            c = tl.zeros((BM, BN), dtype=tl.float32)
        for q in tl.static_range(4):
            j = kb * 128 + q * 32 + tl.arange(0, 32)
            ai = rows[:, None] * k + j[None, :]
            wi = cols[:, None] * k + j[None, :]
            a_m = tl.load(am + ai, mask=rmask[:, None], other=0)
            a_s = tl.load(asx + ai, mask=rmask[:, None], other=0)
            a_e = tl.load(ae + ai, mask=rmask[:, None], other=-1000)
            w_m = tl.load(wm + wi, mask=cmask[:, None], other=0)
            w_s = tl.load(wsx + wi, mask=cmask[:, None], other=0)
            w_e = tl.load(we + wi, mask=cmask[:, None], other=-1000)
            prod = a_m[:, None, :] * w_m[None, :, :]  # exact, |prod| <= 225
            p_s = a_s[:, None, :] + w_s[None, :, :]
            p_e = a_e[:, None, :] + w_e[None, :, :]
            # C (an FP32 value) as Mc x 2^cs, and its exponent.
            cb = c.to(tl.int32, bitcast=True)
            c_neg = cb < 0
            c_exp = (cb >> 23) & 0xFF
            c_frac = cb & 0x7FFFFF
            sub = c_exp == 0
            c_mag = tl.where(sub, c_frac, c_frac | 0x800000)
            c_s = tl.where(sub, -149, c_exp - 150)
            frac_log = ((c_frac.to(tl.float32).to(tl.int32, bitcast=True) >> 23) & 0xFF) - 127
            c_e = tl.where(sub, tl.where(c_frac == 0, -1000, frac_log - 149), c_exp - 127)
            big_e = tl.maximum(tl.max(p_e, axis=2), c_e)
            big_e = tl.where(big_e < -500, 0, big_e)  # every term zero
            base = big_e + 1 - BITS  # the quantum is 2^base
            t_p = _quanta(tl.abs(prod), p_s - base[:, :, None])
            t_p = tl.where(prod < 0, -t_p, t_p)
            t_c = _quanta(c_mag, c_s - base)
            t_c = tl.where(c_neg, -t_c, t_c)
            total = tl.sum(t_p.to(tl.int64), axis=2) + t_c.to(tl.int64)
            # total x 2^base truncated toward zero to FP32 (24 bits, or 2^-149 below 2^-126).
            mag = tl.abs(total)
            bits64 = mag.to(tl.float64).to(tl.int64, bitcast=True)  # exact: mag < 2^34
            length = tl.where(mag == 0, 0, ((bits64 >> 52) & 0x7FF) - 1022).to(tl.int32)
            drop = tl.maximum(tl.maximum(length - 24, -149 - base), 0)
            drop64 = tl.minimum(drop, 62).to(tl.int64)
            kept = (mag >> drop64) << drop64
            scale = ((base + 1023).to(tl.int64) << 52).to(tl.float64, bitcast=True)
            value = (kept.to(tl.float64) * scale).to(tl.float32)  # exact
            value = tl.where(length - 1 + base >= 128, 3.4028234663852886e38, value)
            c = tl.where(total < 0, -value, value)
        tl.store(out + rows[:, None] * n + cols[None, :], c,
                 mask=rmask[:, None] & cmask[None, :])


def _truncated_block_fast(a_parts, w_parts, kb, bits, m, n, k, c0=None):
    """The block partial of `_block_partial(..., "truncated", bits)` for block `kb` of every row
    and output, from `_e4m3_parts` of the activations and the weights; [m, n] float64. `c0`
    (FP32 [m, n], for the tests) is the first MMA's C instead of zero."""
    out = torch.empty(m, n, dtype=torch.float32, device=a_parts[0].device)
    grid = (triton.cdiv(m, FAST_BM), triton.cdiv(n, FAST_BN))
    _truncated_block_kernel[grid](*a_parts, *w_parts, out if c0 is None else c0.contiguous(),
                                  out, m, n, k, kb, BITS=bits, HAS_C0=c0 is not None,
                                  BM=FAST_BM, BN=FAST_BN)
    return out.double()


def _rows_at_once(m, n, terms):
    return max(1, min(m, BUDGET // max(1, n * terms)))


def w8a8_matmul(x2, codes, grid, order, accumulation=None):
    """The W8A8 output of BF16 `x2` [m, k] with e4m3 `codes` [n, k] and the FP32 `grid`
    [n / 128, k / 128], in `order` (`fake` or `blocked`, the latter under `accumulation`, a
    `parse_accumulation` result). Returns BF16 [m, n]."""
    m, k = x2.shape
    n = codes.shape[0]
    if codes.shape[1] != k or k % BLOCK or n % BLOCK or tuple(grid.shape) != (n // BLOCK, k // BLOCK):
        raise ValueError(f"shapes x {list(x2.shape)}, w {list(codes.shape)}, grid "
                         f"{list(grid.shape)}: k and n must be multiples of {BLOCK}, the grid "
                         "one cell per block")
    if order not in ORDERS:
        raise ValueError(f"order {order!r}: one of {ORDERS}")
    a_codes, a_scales = fp8_rows.quantize(x2)
    a_all, s_all = a_codes.double(), a_scales.double()
    g = grid.double().repeat_interleave(BLOCK, dim=0)  # [n, k / 128]: each output's row of cells
    kind, bits = accumulation if order == "blocked" else (None, None)
    terms = MMA_K + 1 if kind in ("narrower", "truncated") else 1
    out = torch.empty(m, n, dtype=torch.bfloat16, device=x2.device)
    fast = (FAST and kind == "truncated" and triton is not None and x2.is_cuda)
    if fast:
        w_parts = _e4m3_parts(codes.double())
        terms = 1  # no [rows, n, 33] tensor
    step = _rows_at_once(m, n, terms)
    for r0 in range(0, m, step):
        a_rows, s_rows = a_all[r0:r0 + step], s_all[r0:r0 + step]
        if fast:
            a_parts = _e4m3_parts(a_rows)
        acc = torch.zeros(a_rows.shape[0], n, dtype=torch.float64, device=x2.device)
        for kb in range(k // BLOCK):
            cols = slice(kb * BLOCK, (kb + 1) * BLOCK)
            w = codes[:, cols].double()
            if order == "fake":
                acc += (a_rows[:, cols] @ w.T) * (s_rows[:, kb:kb + 1] * g[None, :, kb])
                continue
            if fast:
                p = _truncated_block_fast(a_parts, w_parts, kb, bits, a_rows.shape[0], n, k)
            else:
                p = _block_partial(a_rows[:, cols], w, kind, bits)
            t = (p * s_rows[:, kb:kb + 1]).float().double()  # an exact product, rounded to FP32
            acc = rn32_add(t * g[None, :, kb], acc)  # fma: t x g is exact in float64
        out[r0:r0 + step] = bf16_from_f64(acc) if order == "fake" else acc.float().to(torch.bfloat16)
    return out


def load_fp8(snapshot):
    """{weight name: (e4m3 codes [n, k], FP32 grid [n / 128, k / 128])} for every projection of
    an FP8 checkpoint, as stored: the block checkpoint's `weight_scale_inv` widened to FP32
    (exact), the per-tensor checkpoint's `weight_scale` filling the grid. The checkpoint must be
    one `fp8_dequantize.py` reads (it is read the same way)."""
    import json
    from pathlib import Path
    from safetensors import safe_open
    import fp8_dequantize as fd
    config = json.loads((Path(snapshot) / "config.json").read_text(encoding="utf-8"))
    kind = fd.scheme(config["quantization_config"])
    where, out = fd._tensors(snapshot), {}
    for name, path in sorted(where.items()):
        if not fd.PROJECTION.search(name):
            continue
        with safe_open(str(path), framework="pt") as f:
            codes = f.get_tensor(name)
        scale_name = name[: -len(".weight")] + fd.SCALE_SUFFIX[kind]
        with safe_open(str(where[scale_name]), framework="pt") as f:
            scale = f.get_tensor(scale_name).float()
        n, k = codes.shape
        if n % BLOCK or k % BLOCK:
            raise ValueError(f"{name}: [{n}, {k}] is not whole 128 x 128 blocks")
        grid = scale if kind == "block" else torch.full((n // BLOCK, k // BLOCK), scale.item())
        out[name] = (codes, grid.contiguous())
    if not out:
        raise ValueError(f"{snapshot}: no FP8 projection")
    return out


def check_codes(model, fp8):
    """Refuses codes that are not the loaded model's weights: each, dequantized by
    `fp8_dequantize.py`'s rule with its grid, must give the model's BF16 weight bit for bit.
    Returns the number checked."""
    import fp8_dequantize as fd
    params = dict(model.named_parameters())
    for name, (codes, grid) in fp8.items():
        # A grid of one value per block is the block rule; a per-tensor grid repeats its one
        # FP32 value, which the block rule multiplies the same way.
        want = fd.dequantize_weight(name, codes.cpu(), grid.cpu(), "block")
        have = params[name].detach().cpu()
        if not torch.equal(want.view(torch.int16), have.view(torch.int16)):
            raise ValueError(f"{name}: the checkpoint's codes do not give the loaded weight")
    return len(fp8)


def route_linears(model, order, accumulation=None, fp8=None, keep=None):
    """Routes each projection of `model` (the seven of every layer, named as transformers names
    them) through `w8a8_matmul` for calls of more than 16 rows, with its codes and grid from
    `fp8` (`load_fp8`, moved to the model's device), in `order`; `keep` (an engine projection
    name: `qkv`, `o`, `gate_up`, `down`) stays on its current forward. Calls of 16 rows or fewer
    always take the current forward. Returns how many modules were routed."""
    if order not in ORDERS:
        raise ValueError(f"order {order!r}: one of {ORDERS}")
    if order == "blocked" and accumulation is None:
        raise ValueError("the blocked order needs the MMA's accumulation model")
    if keep is not None and keep not in KEEP:
        raise ValueError(f"keep {keep!r}: one of {KEEP}")
    routed = 0
    for name, module in model.named_modules():
        projection = PROJECTIONS.get(name.rsplit(".", 1)[-1])
        if projection is None or not isinstance(module, torch.nn.Linear) or projection == keep:
            continue
        assert module.bias is None, "a projection with a bias is not the engine's"
        codes, grid = fp8[name + ".weight"]
        codes = codes.to(module.weight.device)
        grid = grid.to(module.weight.device)
        previous = module.forward

        def forward(x, codes=codes, grid=grid, previous=previous):
            k = x.shape[-1]
            if x.numel() // k <= GEMV_MAX_ROWS:
                return previous(x)
            y = w8a8_matmul(x.reshape(-1, k), codes, grid, order, accumulation)
            return y.reshape(*x.shape[:-1], codes.shape[0])

        module.forward = forward
        routed += 1
    return routed
