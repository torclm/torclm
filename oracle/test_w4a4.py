"""w4a4.py on the CPU (needs torch; skipped without it): the E2M1 rounding on hand cases, the
activation rounding against ModelOpt's own `quantize` (when `TORCLM_MODELOPT_NVFP4` names its
`nvfp4_tensor.py` at the pin) and against the rule written out by hand, both orders of the
product against exact arithmetic, the 16-row rule, and a tiny synthetic checkpoint's codes tied to
its dequantized weights. `python3 -m unittest discover -s oracle`.
"""
import os, struct, tempfile, unittest
from fractions import Fraction

try:
    import torch
    import safetensors  # noqa: F401
except ImportError:
    torch = None

if torch is not None:
    import nvfp4_dequantize as nd
    import w4a4

MODELOPT = os.environ.get("TORCLM_MODELOPT_NVFP4")


def f32(x):
    return struct.unpack("<f", struct.pack("<f", float(x)))[0]


def e2m1_rne(v):
    """The E2M1 code of float `v` by hand: nearest magnitude, ties to the even code, saturated."""
    mags = (0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0)
    a = min(abs(v), 6.0)
    best = min(range(8), key=lambda i: (abs(mags[i] - a), i % 2))
    return best | (8 if struct.unpack("<I", struct.pack("<f", v))[0] >> 31 else 0)


@unittest.skipIf(torch is None, "needs torch")
class Rounding(unittest.TestCase):
    def test_cast_fp4_hand_cases(self):
        xs = [0.0, -0.0, 0.25, 0.2500001, 0.75, 1.25, 1.75, 2.5, 3.5, 5.0, 5.0001, 6.0, 7.0, 1e9,
              -0.75, -5.0, -100.0, 0.1, 2.9, 4.4]
        got = w4a4.cast_fp4(torch.tensor(xs, dtype=torch.float32)).tolist()
        self.assertEqual(got, [e2m1_rne(f32(x)) for x in xs])

    def test_quantize_rows_by_hand(self):
        gen = torch.Generator().manual_seed(3)
        x = (torch.randn(5, 64, generator=gen) * 3).bfloat16()
        x[1, :16] = 0  # a zero block: scale 1 after the zero guard
        x[2, 16:32] = 1e4  # saturates the block scale at 448
        s2 = torch.tensor(0.0123, dtype=torch.float32)
        codes, scales = w4a4.quantize_rows(x, s2)
        for r in range(5):
            for b in range(4):
                blk = [float(v) for v in x[r, 16 * b:16 * b + 16].float()]
                amax = f32(max(abs(v) for v in blk))
                s = f32(amax / f32(6.0 * float(s2)))
                s = 1.0 if s == 0 else min(max(s, 2.0 ** -9), 448.0)
                s8 = torch.tensor(s).to(torch.float8_e4m3fn)
                self.assertEqual(scales[r, b].view(torch.uint8), s8.view(torch.uint8))
                inv = f32(1.0 / f32(float(s8.float()) * float(s2)))
                want = [e2m1_rne(f32(v * inv)) for v in blk]
                self.assertEqual(codes[r, 16 * b:16 * b + 16].tolist(), want, (r, b))

    @unittest.skipUnless(MODELOPT, "TORCLM_MODELOPT_NVFP4 names ModelOpt's nvfp4_tensor.py")
    def test_quantize_rows_is_modelopt(self):
        """ModelOpt's own `NVFP4QTensor.quantize` with `weights_scaling_factor_2 = input_scale`:
        the block-amax helper is given its plain meaning (the largest |x| of each block of 16),
        the padding helper the identity (k is a multiple of 16)."""
        helpers = {"reduce_block_amax": lambda t, block_sizes: t.view(
                       *t.shape[:-1], -1, block_sizes[-1]).abs().amax(-1),
                   "reduce_block_padding": lambda t, block_sizes: t}
        module = nd.modelopt_module(MODELOPT, helpers)
        gen = torch.Generator().manual_seed(5)
        x = (torch.randn(33, 4096, generator=gen) * torch.rand(33, 1, generator=gen) * 20).bfloat16()
        x[0, :32] = 0
        for s2 in (2.3e-4, 0.0123, 0.5):
            s2 = torch.tensor(s2, dtype=torch.float32)
            q, scale, _ = module.NVFP4QTensor.quantize(x.clone(), 16, None, s2)
            packed = q._quantized_data
            codes, s8 = w4a4.quantize_rows(x, s2)
            ours = (codes[:, 1::2] << 4) | codes[:, 0::2]
            self.assertTrue(torch.equal(scale.view(torch.uint8), s8.view(torch.uint8)))
            self.assertTrue(torch.equal(packed, ours))


def rz_f32(fr):
    """The FP32 value nearest `fr` toward zero (as float)."""
    import math
    if fr == 0:
        return 0.0
    sign = -1 if fr < 0 else 1
    a = abs(fr)
    e = math.floor(math.log2(a))
    while Fraction(2) ** e > a:
        e -= 1
    while Fraction(2) ** (e + 1) <= a:
        e += 1
    q = Fraction(2) ** (e - 23)
    return sign * float(math.floor(a / q) * q)


def exact_output(x2, packed, w_scale, w_global, input_scale):
    """The W4A4 formula in exact rational arithmetic, times alpha (FP32), as Fractions."""
    codes, s8 = w4a4.quantize_rows(x2, input_scale)
    a = w4a4.values(codes, s8)
    n, k = packed.shape[0], packed.shape[1] * 2
    wc = torch.stack((packed & 0x0F, packed >> 4), dim=-1).reshape(n, k)
    w = w4a4.values(wc, w_scale)
    alpha = Fraction(f32(float(input_scale) * float(w_global)))
    return [[alpha * sum(Fraction(float(a[r, j])) * Fraction(float(w[c, j])) for j in range(k))
             for c in range(n)] for r in range(a.shape[0])]


def bf16_of(fr):
    """BF16 (as float) nearest to Fraction `fr`, ties to even."""
    import math
    if fr == 0:
        return 0.0
    sign = -1 if fr < 0 else 1
    a = abs(fr)
    e = math.floor(math.log2(a))
    while Fraction(2) ** e > a:
        e -= 1
    while Fraction(2) ** (e + 1) <= a:
        e += 1
    q = a / Fraction(2) ** (e - 7)  # 8 significant bits
    lo = math.floor(q)
    rest = q - lo
    if rest > Fraction(1, 2) or (rest == Fraction(1, 2) and lo % 2):
        lo += 1
    return sign * float(Fraction(lo) * Fraction(2) ** (e - 7))


@unittest.skipIf(torch is None, "needs torch")
class Product(unittest.TestCase):
    def setUp(self):
        gen = torch.Generator().manual_seed(11)
        self.x = (torch.randn(20, 128, generator=gen) * 2).bfloat16()
        self.packed = torch.randint(0, 256, (8, 64), generator=gen, dtype=torch.uint8)
        self.scale = torch.randint(0x28, 0x48, (8, 8), generator=gen,
                                   dtype=torch.uint8).view(torch.float8_e4m3fn)
        self.g = torch.tensor(1.7e-3, dtype=torch.float32)
        self.a = torch.tensor(0.021, dtype=torch.float32)

    def test_fake_is_the_formula_rounded_once(self):
        got = w4a4.w4a4_matmul(self.x, self.packed, self.scale, self.g, self.a, "fake")
        want = exact_output(self.x, self.packed, self.scale, self.g, self.a)
        self.assertEqual(got.float().tolist(), [[bf16_of(v) for v in row] for row in want])

    def test_mma64_is_close_and_rounds_through_fp32(self):
        fake = w4a4.w4a4_matmul(self.x, self.packed, self.scale, self.g, self.a, "fake").float()
        mma = w4a4.w4a4_matmul(self.x, self.packed, self.scale, self.g, self.a, "mma64").float()
        self.assertTrue(torch.allclose(fake, mma, rtol=2 ** -7, atol=0))
        # Written out: two steps of 64, each rounded to FP32 into the accumulator.
        codes, s8 = w4a4.quantize_rows(self.x, self.a)
        av = w4a4.values(codes, s8)
        wc = torch.stack((self.packed & 0x0F, self.packed >> 4), dim=-1).reshape(8, 128)
        wv = w4a4.values(wc, self.scale)
        acc = (av[:, :64] @ wv[:, :64].T).float()
        acc = (acc.double() + av[:, 64:] @ wv[:, 64:].T).float()
        alpha = self.a * self.g
        self.assertTrue(torch.equal(mma, (acc * alpha).bfloat16().float()))

    def test_mma64_rz_truncates_each_step(self):
        """`rz`: each 64-value step's exact sum added to the accumulator, truncated toward zero."""
        mma = w4a4.w4a4_matmul(self.x, self.packed, self.scale, self.g, self.a, "mma64",
                               "rz").float()
        codes, s8 = w4a4.quantize_rows(self.x, self.a)
        av = w4a4.values(codes, s8)
        wc = torch.stack((self.packed & 0x0F, self.packed >> 4), dim=-1).reshape(8, 128)
        wv = w4a4.values(wc, self.scale)
        acc = [[Fraction(0)] * 8 for _ in range(20)]
        for k0 in (0, 64):
            part = av[:, k0:k0 + 64] @ wv[:, k0:k0 + 64].T
            for r in range(20):
                for c in range(8):
                    acc[r][c] = Fraction(rz_f32(acc[r][c] + Fraction(float(part[r, c]))))
        alpha = (self.a * self.g)
        want = (torch.tensor([[float(v) for v in row] for row in acc]).float() * alpha)
        self.assertTrue(torch.equal(mma, want.bfloat16().float()))

    def test_rz32_add_is_exact_truncation(self):
        a = torch.tensor([16.0, -16.0, 1.0, 3.0], dtype=torch.float64)
        b = torch.tensor([2.0 ** -40, -(2.0 ** -40), -(2.0 ** -60), 2.0 ** -30], dtype=torch.float64)
        got = w4a4.rz32_add(a, b).tolist()
        want = [rz_f32(Fraction(x) + Fraction(y)) for x, y in zip(a.tolist(), b.tolist())]
        self.assertEqual(got, want)

    def test_sixteen_rows_or_fewer_keep_the_bf16_forward(self):
        lin = torch.nn.Linear(128, 8, bias=False).bfloat16()
        with torch.no_grad():
            lin.weight.copy_(nd.dequantize_weight("w", self.packed, self.scale, self.g))

        class M(torch.nn.Module):
            def __init__(self):
                super().__init__()
                self.q_proj = lin

        m = M()
        before = lin(self.x[:16])
        routed = w4a4.route_linears(m, "fake", {"q_proj.weight": (
            self.packed, self.scale, self.g, self.a)})
        self.assertEqual(routed, 1)
        self.assertTrue(torch.equal(m.q_proj(self.x[:16]), before))
        self.assertTrue(torch.equal(
            m.q_proj(self.x), w4a4.w4a4_matmul(self.x, self.packed, self.scale, self.g, self.a,
                                               "fake")))

    def test_check_codes_ties_codes_to_weights(self):
        from test_nvfp4_dequantize import write_checkpoint
        with tempfile.TemporaryDirectory() as d:
            write_checkpoint(d)
            _, state, _ = nd.dequantize_with_names(d)
            stored = nd.load_nvfp4(d)

            class P(torch.nn.Module):
                def __init__(self, state):
                    super().__init__()
                    for k, v in state.items():
                        self.register_parameter(k.replace(".", "_"), torch.nn.Parameter(v))
                    self.map = {k: k.replace(".", "_") for k in state}

                def named_parameters(self, *a, **kw):
                    return [(k, getattr(self, v)) for k, v in self.map.items()]

            self.assertEqual(w4a4.check_codes(P(state), stored), 7)
            name = sorted(stored)[0]
            packed, scale, g, a = stored[name]
            stored[name] = (packed ^ 0x01, scale, g, a)  # one code moved in every byte
            with self.assertRaisesRegex(ValueError, "do not give"):
                w4a4.check_codes(P(state), stored)


if __name__ == "__main__":
    unittest.main()
