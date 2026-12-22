"""FP4 activations on the engine's GEMM route (W4A4, TorcLM 0.6.0) for transformers:
`generate.py --dequantize-nvfp4 --gemm-a fp4`.

The engine runs a projection on its tensor-core GEMM when the step has more than 16 rows; 16 rows
or fewer (a decode row, a short prompt) run on the GEMV with BF16 activations and the weights
dequantized to BF16 (W4A16) in both modes. With `gemm_a=fp4` on an NVFP4 checkpoint the GEMM
route quantizes its BF16 input to NVFP4 and multiplies E2M1 codes on both sides, the makers'
arrangement (TensorRT-LLM, vLLM): the static `input_scale` of the projection (one per fused
region), 16-value E4M3 block scales per row, and the FP32 output multiplied once by
`alpha = fp32(input_scale * weight_scale_2)`.

**The activation rounding** (`quantize_rows`) is ModelOpt's `NVFP4QTensor.quantize` with
`weights_scaling_factor_2 = input_scale` (Model-Optimizer `3f0dba668941`), step by step, for a
row's block `x` of 16 BF16 values:

- `amax = fp32(max |x|)`; `s = amax / fp32(6 * input_scale)` (an FP32 division); `s = 1` where
  it is 0; clamped to `[2^-9, 448]` and rounded to E4M3 (to nearest, ties to even);
- `inv = 1 / fp32(fp32(s_e4m3) * input_scale)` (the correctly rounded FP32 reciprocal, clamped
  to FP32's largest value), each `x * inv` in FP32;
- each scaled value to E2M1 by ModelOpt's `_cast_fp4`: to nearest, ties to the even code,
  saturated at 6, the sign kept (so -0 is code 8, which reads as 0).

`test_w4a4.py` checks it against ModelOpt's own `quantize` executed from the pinned file when it
is given (`TORCLM_MODELOPT_NVFP4`), and on the cases written out by hand.

**The product.** With activation values `a = e2m1 * s_e4m3` and weight values `w = e2m1 *
weight_scale_e4m3` (each exact in FP32: at most 6 significant bits), the output is
`y[r][c] = alpha * sum over k of a[r][k] * w[c][k]`. Two orders:

- `fake` (the first and second references of a set): the sum in float64 (each product exact),
  times alpha in float64, rounded once to BF16;
- `mma64` (the third, which computes as the GPU does): the `mxf4nvf4` MMA takes `k` in steps of
  64; for each step in ascending order its 64 scaled products are summed in float64, which is
  exact: every operand `e2m1 * e4m3` is a multiple of 2^-10 below 2688, so every product is a
  multiple of 2^-20 below 2^23, and a sum of 64 of them is a whole number of 2^-20 below 2^49,
  within float64's 53 bits (`mma64` asserts the bound), and added to an FP32 accumulator with
  one rounding: to nearest (`wider`, `rn32(C + sum)`) or toward zero (`rz`, `rz32(C + sum)`,
  what the GB10 measured), then `y = bf16(fp32(acc * alpha))`. The engine's GPU check `fp4mma_accumulation` measures which
  model the hardware's FP4 MMA follows from zero before the references are made; `generate.py
  --fp4-mma-accumulation` passes its answer, and the manifest records whether `wider` was measured
  or, the probe matching no model, assumed (`accumulation_field`).

The weights are the checkpoint's codes and scales as stored (`nvfp4_dequantize.load_nvfp4`),
never the dequantized BF16 copy. `check_codes` ties them to the loaded model: dequantized by
`nvfp4_dequantize.py`'s rule they give the model's BF16 weights bit for bit.
"""
import torch

import nvfp4_dequantize as nd
from w8a8 import bf16_from_f64, rn32_add, rz32

GROUP = 16
MMA_K = 64
GEMV_MAX_ROWS = 16
E2M1_MAX, E4M3_MAX = 6.0, 448.0
ORDERS = ("fake", "mma64")
# The accumulation models `mma64` reproduces, by the name the engine's `fp4mma_accumulation`
# GPU check prints (`FP4_ACCUMULATION=<model>`); `undetermined` (the probe matched none) keeps
# `wider`, assumed.
MODELS = {
    "wider": "wider: rn32(C + the exact sum of one MMA's 64 scaled products)",
    "rz": "rz: rz32(C + the exact sum of one MMA's 64 scaled products), truncated toward zero",
}
PROBED = ("wider", "rz", "undetermined")


def model_of(probed):
    """The model `mma64` runs for the probe's answer `probed`."""
    if probed not in PROBED:
        raise ValueError(f"FP4 MMA accumulation {probed!r}: mma64 reproduces {PROBED}; another "
                         "model needs its own order here first")
    return "wider" if probed == "undetermined" else probed


def accumulation_field(probed):
    """The manifest's `fp4_mma_accumulation` for the probe's answer `probed`."""
    model = model_of(probed)
    how = ("assumed: fp4mma_accumulation matched no model" if probed == "undetermined" else
           "measured by fp4mma_accumulation from a zero accumulator; the accumulator carried "
           "between MMAs taken as one more term of the same sum")
    return f"{MODELS[model]} ({how})"


def rz32_add(a, b):
    """`rz32(a + b)` for float64 `a`, `b` holding exact values: the sum taken exactly and truncated
    toward zero to FP32, as float64. The float64 sum `s` with its exact error `e` (TwoSum): when
    `s` is itself an FP32 value and `e` points toward zero, the exact sum lies just inside it."""
    s = a + b
    bb = s - a
    e = (a - (s - bb)) + (b - bb)
    r = rz32(s)
    inside = (r == s) & (e != 0) & (torch.sign(e) == -torch.sign(s))
    step = torch.nextafter(r.float(), torch.zeros_like(r.float())).double()
    return torch.where(inside, step, r)
# ModelOpt's `e2m1_bounds`: the midpoints between E2M1 magnitudes.
BOUNDS = (0.25, 0.75, 1.25, 1.75, 2.5, 3.5, 5.0)
PROJECTIONS = ("q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj")


def cast_fp4(x):
    """FP32 `x` to E2M1 codes (uint8, 0-15) as ModelOpt's `_cast_fp4`: the magnitude's index by
    `searchsorted` over the midpoints, one more at the odd midpoints (0.75, 1.75, 3.5) so ties go
    to the even code, the sign as bit 3; magnitudes above 6 saturate to 6."""
    bounds = torch.tensor(BOUNDS, dtype=torch.float32, device=x.device)
    sign = torch.signbit(x).to(torch.uint8)
    mag = x.abs()
    order = torch.searchsorted(bounds, mag, out_int32=True).to(torch.uint8)
    tie_up = torch.any(mag.unsqueeze(-1) == bounds[[1, 3, 5]], dim=-1).to(torch.uint8)
    return (sign << 3) + order + tie_up


def quantize_rows(x2, input_scale):
    """BF16 `x2` [m, k] to `(codes uint8 [m, k], block scales float8_e4m3fn [m, k / 16])` by the
    activation rounding above, with the 0-d FP32 `input_scale`."""
    m, k = x2.shape
    if k % GROUP:
        raise ValueError(f"k {k} is not a multiple of {GROUP}")
    s2 = input_scale.to(device=x2.device, dtype=torch.float32).reshape(())
    blocks = x2.reshape(m, k // GROUP, GROUP)
    amax = blocks.abs().amax(dim=-1).float()
    s = amax / (E2M1_MAX * s2)
    s = torch.where(s == 0, 1.0, s)
    s8 = s.clamp(min=2.0 ** -9, max=E4M3_MAX).to(torch.float8_e4m3fn)
    inv = (s8.to(torch.float32) * s2).reciprocal().clamp(max=torch.finfo(torch.float32).max)
    scaled = blocks * inv.unsqueeze(-1)  # BF16 x FP32: computed in FP32
    return cast_fp4(scaled.reshape(m, k)), s8


def values(codes, scales):
    """E2M1 `codes` [r, k] times their E4M3 block `scales` [r, k / 16], as float64 (exact)."""
    r, k = codes.shape
    v = nd.e2m1_table(codes.device)[codes.long()].double().view(r, k // GROUP, GROUP)
    return (v * scales.double().unsqueeze(-1)).view(r, k)


def w4a4_matmul(x2, packed, w_scale, w_global, input_scale, order, accumulation="wider"):
    """The W4A4 output of BF16 `x2` [m, k] with the checkpoint's `packed` [n, k / 2], `w_scale`
    [n, k / 16] (E4M3), `w_global` and `input_scale` (0-d FP32), in `order`. BF16 [m, n]."""
    if order not in ORDERS:
        raise ValueError(f"order {order!r}: one of {ORDERS}")
    if accumulation not in MODELS:
        raise ValueError(f"accumulation {accumulation!r}: one of {tuple(MODELS)}")
    m, k = x2.shape
    n = packed.shape[0]
    if packed.shape[1] * 2 != k or tuple(w_scale.shape) != (n, k // GROUP) or k % MMA_K:
        raise ValueError(f"shapes x {list(x2.shape)}, packed {list(packed.shape)}, scales "
                         f"{list(w_scale.shape)}")
    codes = torch.stack((packed & 0x0F, packed >> 4), dim=-1).reshape(n, k)
    w = values(codes, w_scale)  # [n, k] float64
    a_codes, a_scales = quantize_rows(x2, input_scale)
    a = values(a_codes, a_scales)
    alpha32 = (input_scale.float().reshape(()) * w_global.float().reshape(())).to(x2.device)
    if order == "fake":
        return bf16_from_f64((a @ w.T) * alpha32.double())
    acc = torch.zeros(m, n, dtype=torch.float64, device=x2.device)
    for k0 in range(0, k, MMA_K):
        part = a[:, k0:k0 + MMA_K] @ w[:, k0:k0 + MMA_K].T
        assert float(part.abs().max()) < 2.0 ** 29, "a step's sum outside float64's exact range"
        acc = rn32_add(part, acc) if accumulation == "wider" else rz32_add(acc, part)
    return (acc.float() * alpha32).to(torch.bfloat16)


def check_codes(model, nvfp4):
    """Refuses codes that are not the loaded model's weights: each, dequantized by
    `nvfp4_dequantize.py`'s rule, must give the model's BF16 weight bit for bit. Returns the
    number checked."""
    params = dict(model.named_parameters())
    for name, (packed, scale, g, _) in nvfp4.items():
        want = nd.dequantize_weight(name, packed.cpu(), scale.cpu(), g.cpu())
        have = params[name].detach().cpu()
        if not torch.equal(want.view(torch.int16), have.view(torch.int16)):
            raise ValueError(f"{name}: the checkpoint's codes do not give the loaded weight")
    return len(nvfp4)


def route_linears(model, order, nvfp4, accumulation="wider"):
    """Routes each projection of `model` (the seven of every layer) through `w4a4_matmul` for
    calls of more than 16 rows, with its codes and scales from `nvfp4` (`load_nvfp4`, moved to the
    model's device), in `order`. Calls of 16 rows or fewer, and `lm_head`, keep their current
    forward. Returns how many modules were routed."""
    if order not in ORDERS:
        raise ValueError(f"order {order!r}: one of {ORDERS}")
    routed = 0
    for name, module in model.named_modules():
        if name.rsplit(".", 1)[-1] not in PROJECTIONS or not isinstance(module, torch.nn.Linear):
            continue
        assert module.bias is None, "a projection with a bias is not the engine's"
        packed, scale, g, a_s = (t.to(module.weight.device) for t in nvfp4[name + ".weight"])
        previous = module.forward

        def forward(x, packed=packed, scale=scale, g=g, a_s=a_s, previous=previous):
            k = x.shape[-1]
            if x.numel() // k <= GEMV_MAX_ROWS:
                return previous(x)
            y = w4a4_matmul(x.reshape(-1, k), packed, scale, g, a_s, order, accumulation)
            return y.reshape(*x.shape[:-1], packed.shape[0])

        module.forward = forward
        routed += 1
    return routed
