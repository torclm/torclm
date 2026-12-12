"""The two FP8 roundings of TorcLM 0.4.0, in PyTorch: the rule the FP8 KV cache and the FP8
activations of the GEMM route (W8A8) share with the engine's kernels and its CPU reference
(`crates/torclm-reference/src/fp8_rows.rs`). The committed vectors
(`crates/torclm-reference/tests/data/fp8_rows_vectors.json`) pin the bits; `test_fp8_rows.py`
checks this file against them.

*Quantize a row* of 128 values `x`, each a BF16 value widened exactly to FP32: `amax = max |x|`;
`s = amax / 448` (an FP32 division, no flush to zero), or `s = 1` when `amax` is 0; each code is
`x / s` (a division per value, not a multiplication by `1 / s`) rounded to the nearest e4m3
value, ties to even, saturated to ±448 (`cvt.rn.satfinite.e4m3`). `x / s` can exceed 448 by the
rounding of `s`, and saturates to 448.

*Read a code* `c` with its scale `s`: `bf16_rne(e4m3_to_f32(c) * s)`, the product rounded to FP32
first, then once to BF16.

PyTorch's conversion to `float8_e4m3fn` rounds to nearest even but gives NaN past ±448 (e4m3fn
has no infinity), so the quotient is clamped to ±448 first, which is the saturation; the clamp
keeps the sign of zero (`-0.0` is code `0x80`). Every division here is a tensor by a tensor of
the same type: PyTorch may compute a division by a Python number as a multiplication by its
reciprocal, which is not the rule.
"""
import torch

GROUP = 128
E4M3_MAX = 448.0


def quantize(x):
    """`x` `[..., k]` (BF16, or FP32 holding BF16 values), `k` a multiple of 128: the e4m3 codes
    (`float8_e4m3fn`, `[..., k]`) and the FP32 scales (`[..., k / 128]`), one per group of 128
    values along the last dimension, by the rule above."""
    k = x.shape[-1]
    if k % GROUP:
        raise ValueError(f"the last dimension ({k}) is not a multiple of {GROUP}")
    v = x.float().reshape(*x.shape[:-1], k // GROUP, GROUP)
    amax = v.abs().amax(dim=-1)
    scales = torch.where(amax == 0, torch.ones_like(amax),
                         amax / torch.full_like(amax, E4M3_MAX))
    q = (v / scales.unsqueeze(-1)).clamp_(-E4M3_MAX, E4M3_MAX)
    return q.to(torch.float8_e4m3fn).reshape(x.shape), scales


def kv_read(codes, scales):
    """The BF16 values codes `[..., k]` with their scales `[..., k / 128]` read as:
    `bf16_rne(e4m3(code) * s)`, the product in FP32."""
    k = codes.shape[-1]
    v = codes.float().reshape(*codes.shape[:-1], k // GROUP, GROUP) * scales.unsqueeze(-1)
    return v.reshape(codes.shape).to(torch.bfloat16)


def round_trip(x):
    """What BF16 rows `x` `[..., k]` read back as once rounded: `kv_read(*quantize(x))`."""
    if x.dtype != torch.bfloat16:
        raise ValueError(f"BF16 rows are rounded, not {x.dtype}")
    return kv_read(*quantize(x))
