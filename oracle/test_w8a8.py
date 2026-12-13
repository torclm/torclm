"""w8a8.py on the CPU (needs torch; the tiny-checkpoint case also transformers): the roundings
against exact arithmetic, the accumulation models, the two orders, the engine's row rule, the
kept projection, and a tiny synthetic FP8 checkpoint routed end to end.
`python3 -m unittest discover -s oracle`.
"""
import math, random, tempfile, unittest
from fractions import Fraction
from pathlib import Path

try:
    import torch
except ImportError:  # the argument tests run without torch; these need it
    torch = None

if torch is not None:
    import fp8_rows, w8a8


def rne(v, precision, emin):
    """The exact value `v` (a Fraction) rounded to nearest, ties to even, in a binary format of
    `precision` significant bits and smallest normal exponent `emin`; a float."""
    if v == 0:
        return 0.0
    e = max(math.floor(math.log2(abs(v))), emin)
    while Fraction(2) ** e > abs(v) and e > emin:  # log2 of a Fraction can be off by one
        e -= 1
    while Fraction(2) ** (e + 1) <= abs(v):
        e += 1
    ulp = Fraction(2) ** (e - precision + 1)
    return float(round(v / ulp) * ulp)  # round() on a Fraction is to nearest, ties to even


def rn32(v):
    return rne(v, 24, -126)


def rn_bf16(v):
    return rne(v, 8, -126)


def e4m3_values(seed, shape, low=-6, high=8):
    """Random e4m3 values (as float32): 1.m x 2^e with three mantissa bits."""
    g = torch.Generator().manual_seed(seed)
    mant = 1 + torch.randint(0, 8, shape, generator=g).float() / 8
    exp = torch.randint(low, high + 1, shape, generator=g).float()
    sign = torch.randint(0, 2, shape, generator=g).float() * 2 - 1
    return sign * mant * torch.exp2(exp)


def exact_formula(x2, codes, grid, r, c):
    """The W8A8 formula for output (r, c) in exact arithmetic."""
    a, s = fp8_rows.quantize(x2[r:r + 1])
    a, s = a[0].float().tolist(), s[0].tolist()
    w = codes[c].float().tolist()
    total = Fraction(0)
    for kb in range(len(s)):
        p = sum(Fraction(a[j]) * Fraction(w[j]) for j in range(kb * 128, kb * 128 + 128))
        total += p * Fraction(s[kb]) * Fraction(grid[c // 128, kb].item())
    return total


def bf16_bits(t):
    return t.view(torch.int16)


@unittest.skipIf(torch is None, "needs torch")
class Roundings(unittest.TestCase):
    def test_bf16_from_f64_is_one_rounding(self):
        rng = random.Random(1)
        values = [rng.uniform(-1, 1) * 2.0 ** rng.randint(-30, 30) for _ in range(3000)]
        # Doubles just past a BF16 midpoint, where rounding through FP32 to nearest goes wrong.
        for m in (1.0, 1.5, -3.25, 2.0 ** -20):
            mid = m * (1 + 2.0 ** -8)
            values += [mid + abs(mid) * 2.0 ** -40, mid - abs(mid) * 2.0 ** -40, mid]
        got = w8a8.bf16_from_f64(torch.tensor(values, dtype=torch.float64)).float().tolist()
        for v, g in zip(values, got):
            self.assertEqual(g, rn_bf16(Fraction(v)), v)

    def test_rn32_add_is_one_rounding(self):
        rng = random.Random(2)
        pairs = [(rng.uniform(-1, 1) * 2.0 ** rng.randint(-20, 20),
                  float(torch.tensor(rng.uniform(-1, 1) * 2.0 ** rng.randint(-60, 20),
                                     dtype=torch.float32)))
                 for _ in range(3000)]
        # FP32 midpoints with a tail beyond float64's reach: 1 + 2^-24 + 2^-80 and its mirror.
        pairs += [(1.0 + 2.0 ** -24, 2.0 ** -80), (1.0 + 2.0 ** -24, -(2.0 ** -80)),
                  (1.0 + 3 * 2.0 ** -24, -(2.0 ** -80)), (1.0 + 2.0 ** -24, 0.0)]
        a = torch.tensor([p[0] for p in pairs], dtype=torch.float64)
        b = torch.tensor([p[1] for p in pairs], dtype=torch.float64)
        got = w8a8.rn32_add(a, b).tolist()
        for (x, y), g in zip(pairs, got):
            self.assertEqual(g, rn32(Fraction(x) + Fraction(y)), (x, y))

    def test_accumulation_models_differ(self):
        # One MMA: 256 x 256 = 2^16, then 2^-4 x 2^-4 = 2^-8 twice; FP32's step at 2^16 is 2^-7.
        a = torch.zeros(1, 32, dtype=torch.float64)
        w = torch.zeros(1, 32, dtype=torch.float64)
        a[0, :3] = torch.tensor([256.0, 2.0 ** -4, 2.0 ** -4])
        w[0, :3] = torch.tensor([256.0, 2.0 ** -4, 2.0 ** -4])
        zero = torch.zeros(1, 1, dtype=torch.float64)
        self.assertEqual(w8a8._mma(zero, a, w, "wider", None).item(), 2.0 ** 16 + 2.0 ** -7)
        self.assertEqual(w8a8._mma(zero, a, w, "fp32-rn", None).item(), 2.0 ** 16)  # ties to even
        self.assertEqual(w8a8._mma(zero, a, w, "narrower", 24).item(), 2.0 ** 16)  # truncated
        self.assertEqual(w8a8._mma(zero, a, w, "narrower", 25).item(), 2.0 ** 16 + 2.0 ** -7)

    def test_truncated_differs_from_wider_and_fp32_rn(self):
        # The GB10's model (K5a), on one output: 256 x 256 = 2^16, then (1.5 x 2^-4) x 2^-3 =
        # 1.5 x 2^-7, halfway between the FP32 values 2^16 + 2^-7 and 2^16 + 2^-6. `wider` and
        # `fp32-rn` round the tie to even, 2^16 + 2^-6; `truncated:26` keeps the term (quantum
        # 2^(16 + 1 - 26) = 2^-9) and truncates the sum, 2^16 + 2^-7.
        a = torch.zeros(1, 32, dtype=torch.float64)
        w = torch.zeros(1, 32, dtype=torch.float64)
        a[0, :2] = torch.tensor([256.0, 1.5 * 2.0 ** -4])
        w[0, :2] = torch.tensor([256.0, 2.0 ** -3])
        zero = torch.zeros(1, 1, dtype=torch.float64)
        tie_even, truncated = 2.0 ** 16 + 2.0 ** -6, 2.0 ** 16 + 2.0 ** -7
        self.assertEqual(w8a8._mma(zero, a, w, "wider", None).item(), tie_even)
        self.assertEqual(w8a8._mma(zero, a, w, "fp32-rn", None).item(), tie_even)
        self.assertEqual(w8a8._mma(zero, a, w, "truncated", 26).item(), truncated)
        # The alignment follows the operands' exponents, not the product's: 1.5 x 1.5 = 2.25 has
        # exponent 1, its operands' sum is 0. With 2 bits the quantum is then 2^(0 + 1 - 2) =
        # 0.5: 2.25 truncates to 2.0 and 0.75 to 0.5, 2.5 in all (aligned on the product's own
        # exponent the quantum would be 1, giving 2.0 + 0 = 2.0).
        a[0, :3] = torch.tensor([1.5, 0.75, 0.0])
        w[0, :3] = torch.tensor([1.5, 1.0, 0.0])
        self.assertEqual(w8a8._mma(zero, a, w, "truncated", 2).item(), 2.5)
        # A negative term is truncated toward zero, and the sum toward zero too: -(2^16 + 3 x
        # 2^-8) truncates to -(2^16 + 2^-7) (round to nearest would give -(2^16 + 2^-6)).
        a[0, :3] = torch.tensor([-256.0, -1.5 * 2.0 ** -4, 0.0])
        w[0, :3] = torch.tensor([256.0, 2.0 ** -3, 0.0])
        self.assertEqual(w8a8._mma(zero, a, w, "truncated", 26).item(), -truncated)
        self.assertEqual(w8a8._mma(zero, a, w, "wider", None).item(), -tie_even)
        # C takes part in the alignment with its own exponent: C = 2^20 moves the quantum to
        # 2^(20 + 1 - 26) = 2^-5, which drops the 1.5 x 2^-7 term.
        c = torch.full((1, 1), 2.0 ** 20, dtype=torch.float64)
        a[0, :3] = torch.tensor([256.0, 1.5 * 2.0 ** -4, 0.0])
        self.assertEqual(w8a8._mma(c, a, w, "truncated", 26).item(), 2.0 ** 20 + 2.0 ** 16)

    def test_parse_accumulation(self):
        self.assertEqual(w8a8.parse_accumulation("wider"), ("wider", None))
        self.assertEqual(w8a8.parse_accumulation("fp32-rn"), ("fp32-rn", None))
        self.assertEqual(w8a8.parse_accumulation("narrower:13"), ("narrower", 13))
        self.assertEqual(w8a8.parse_accumulation("truncated:26"), ("truncated", 26))
        for bad in ("narrow", "narrower:0", "narrower:24", "narrower:x", "fp32", "truncated",
                    "truncated:0", "truncated:33", "truncated:026"):
            with self.assertRaises(ValueError):
                w8a8.parse_accumulation(bad)


def exact_case(m, n, k, seed):
    """Inputs on which every step of either order is exact, whatever the accumulation model:
    each group's amax is 448 x 2^j (a power-of-two scale, so the codes are the values) and meets
    a zero weight; the other values are e4m3 values from 1 to 7.5 (products multiples of 2^-6
    below 2^6, block partials below 2^13: exact in FP32 and in a 12-bit MMA); scales and grid
    cells are 1 or 2, so every scaled partial and their sum stay within FP32's 24 bits."""
    g = torch.Generator().manual_seed(seed)
    vals = e4m3_values(seed, (m, k), low=0, high=2).reshape(m, k // 128, 128)
    vals[:, :, 0] = 448.0
    scale = torch.exp2(torch.randint(0, 2, (m, k // 128), generator=g).float())
    x2 = (vals * scale.unsqueeze(-1)).reshape(m, k).to(torch.bfloat16)
    w = e4m3_values(seed + 1, (n, k), low=0, high=2)
    w[:, ::128] = 0.0
    grid = torch.exp2(torch.randint(0, 2, (n // 128, k // 128), generator=g).float())
    return x2, w.to(torch.float8_e4m3fn), grid


def all_codes():
    """The 254 finite e4m3 values (every byte but the two NaNs), as float64."""
    b = torch.arange(256, dtype=torch.uint8)
    b = b[(b & 0x7F) != 0x7F]
    return b.view(torch.float8_e4m3fn).double()


def random_codes(seed, shape, device="cpu"):
    """Random e4m3 values over every finite code: zeros, both signs, subnormals, all exponents."""
    codes = all_codes()
    g = torch.Generator().manual_seed(seed)
    return codes[torch.randint(0, codes.numel(), shape, generator=g)].to(device)


def probe_like_cases():
    """(a [16, 128], w [8, 128], c0 [16, 8] FP32 values as float64) of the kinds K5a's probe
    (`mma_probe_fp8_accumulation`) measured: a large term with one small term 1 to 33 bits below
    (both signs, two significant bits), many equal small terms before or after a large one,
    cancellation of the large terms, a large C and a C near 2^24, chained MMAs with the large term
    in the first or the last, exact integers, and random values with a random C."""
    cases = []
    z = lambda: (torch.zeros(16, 128, dtype=torch.float64), torch.zeros(8, 128, dtype=torch.float64),
                 torch.zeros(16, 8, dtype=torch.float64))
    a, w, c = z()  # the ladder: 2^8 = 16 x 16, and (1.5 x 2^-i) x 1 in the same MMA
    for r in range(16):
        for col in range(8):
            i = 2 * r + col % 2 + 1  # 1 to 33 bits below
            a[r, 0], w[col, 0] = 16.0, 16.0
            a[r, 1] = (1.5 if col < 4 else -1.25) * 2.0 ** (8 - i) if 8 - i >= -9 else 2.0 ** -9
            w[col, 1] = 1.0 if col % 4 < 2 else 2.0 ** -(r % 8)
    cases.append((a, w, c))
    a, w, c = z()  # 2^8 then 31 equal small terms, and the reverse order, in each MMA
    a[:, 0::32], w[:, 0::32] = 16.0, 16.0
    a[:, 1:32], w[:, 1:32] = 2.0 ** -6, 2.0 ** -3
    a[8:] = a[8:].flip(1)
    cases.append((a, w, c))
    a, w, c = z()  # cancellation: 2^8 - 2^8, small terms of both signs
    a[:, 0], a[:, 31], w[:, 0], w[:, 31] = 16.0, -16.0, 16.0, 16.0
    a[:, 1:31] = random_codes(5, (16, 30)).clamp(-0.5, 0.5)
    w[:, 1:31] = random_codes(6, (8, 30)).clamp(-0.5, 0.5)
    cases.append((a, w, c))
    for cval in (2.0 ** 20, -(2.0 ** 24 - 1), 2.0 ** 24 - 8, 1.5 * 2.0 ** -140):  # large, near 2^24, subnormal C
        a, w, c = z()
        a[:, :32] = random_codes(7, (16, 32)).clamp(-2, 2)
        w[:, :32] = torch.ones(8, 32, dtype=torch.float64)
        c[:] = cval
        cases.append((a, w, c))
    a, w, c = z()  # chained: 2^8 in the first MMA, one small term in each of the others
    a[:, 0], w[:, 0] = 16.0, 16.0
    for q in (1, 2, 3):
        a[:, 32 * q], w[:, 32 * q] = 2.0 ** -9 * 3, 2.0 ** -(q + 2)
    cases.append((a, w, c))
    a, w, c = z()  # chained: small terms in three MMAs, 2^8 in the last
    a[:, 0:96], w[:, 0:96] = 2.0 ** -7, 2.0 ** -5
    a[:, 96], w[:, 96] = 16.0, -16.0
    cases.append((a, w, c))
    a, w, c = z()  # exact: integers
    a[:] = torch.randint(-8, 9, (16, 128), generator=torch.Generator().manual_seed(8)).double()
    w[:] = torch.randint(-8, 9, (8, 128), generator=torch.Generator().manual_seed(9)).double()
    cases.append((a, w, c))
    for seed in range(4):  # random, with a random C of any exponent and sign
        g = torch.Generator().manual_seed(100 + seed)
        c = (torch.randn(16, 8, generator=g) * torch.exp2(torch.randint(-30, 30, (16, 8), generator=g).float()))
        cases.append((random_codes(200 + seed, (16, 128)), random_codes(300 + seed, (8, 128)),
                      c.double()))
    e4m3 = lambda t: t.float().to(torch.float8_e4m3fn).double()  # the operands are e4m3 values
    return [(e4m3(a), e4m3(w), c) for a, w, c in cases]


@unittest.skipIf(torch is None, "needs torch")
class FastTruncated(unittest.TestCase):
    """The fast path of `truncated:<b>` (a Triton kernel, integer arithmetic) against the
    readable model `_mma`: the same bits."""

    def test_e4m3_parts(self):
        v = all_codes()
        m, s, e = w8a8._e4m3_parts(v)
        self.assertTrue(torch.equal(m.double() * torch.exp2(s.double()), v))
        self.assertTrue(int(m.abs().max()) <= 15)
        nz = v != 0
        self.assertTrue(torch.equal(e[nz].double(), w8a8._exponent(v[nz])))
        self.assertTrue(bool((e[~nz] == w8a8.ZERO_EXP).all()))

    @unittest.skipUnless(torch is not None and torch.cuda.is_available() and w8a8.triton is not None,
                         "needs a GPU and Triton")
    def test_fast_equals_the_model_on_probe_like_cases(self):
        for bits in (26, 24, 12, 2):
            for i, (a, w, c0) in enumerate(probe_like_cases()):
                c32 = c0.float()
                want = c32.double()
                for q in range(0, 128, 32):
                    want = w8a8._mma(want, a[:, q:q + 32], w[:, q:q + 32], "truncated", bits)
                got = w8a8._truncated_block_fast(
                    w8a8._e4m3_parts(a.cuda()), w8a8._e4m3_parts(w.cuda()), 0, bits, 16, 8, 128,
                    c0=c32.cuda()).cpu()
                self.assertTrue(torch.equal(got.float().view(torch.int32),
                                            want.float().view(torch.int32)), (bits, i))

    @unittest.skipUnless(torch is not None and torch.cuda.is_available() and w8a8.triton is not None,
                         "needs a GPU and Triton")
    def test_fast_equals_the_model_on_qwen3_8b_shapes(self):
        # w8a8_matmul with and without the fast path, on the GPU, at 17 to 64 rows of every
        # projection shape of Qwen3-8B: activations of widely spread exponents with zero rows and
        # zero values, codes over every finite e4m3 value (subnormals and both signs), random grid.
        shapes = [(4096, 4096), (1024, 4096), (12288, 4096), (4096, 12288)]
        model = w8a8.parse_accumulation("truncated:26")
        for i, (n, k) in enumerate(shapes):
            for m in (17, 33, 64):
                g = torch.Generator().manual_seed(1000 + 10 * i + m)
                x = torch.randn(m, k, generator=g) * torch.exp2(
                    torch.randint(-24, 24, (m, k), generator=g).float())
                x[torch.rand(m, k, generator=g) < 0.05] = 0.0
                x[m // 2] = 0.0
                x[:, :128] *= 2.0 ** 40  # one block dominated by huge values
                x2 = x.to(torch.bfloat16).cuda()
                codes = random_codes(2000 + i, (n, k)).to(torch.float8_e4m3fn).cuda()
                grid = (torch.rand(n // 128, k // 128, generator=g) * 2.0 ** -6 + 2.0 ** -12).cuda()
                w8a8.FAST = False
                try:
                    want = w8a8.w8a8_matmul(x2, codes, grid, "blocked", model)
                finally:
                    w8a8.FAST = True
                got = w8a8.w8a8_matmul(x2, codes, grid, "blocked", model)
                self.assertTrue(torch.equal(bf16_bits(got), bf16_bits(want)), (n, k, m))


@unittest.skipIf(torch is None, "needs torch")
class Orders(unittest.TestCase):
    def test_fake_is_the_formula(self):
        x2 = (torch.randn(3, 256, generator=torch.Generator().manual_seed(3)) * 3).to(torch.bfloat16)
        codes = e4m3_values(4, (256, 256)).to(torch.float8_e4m3fn)
        grid = torch.rand(2, 2, generator=torch.Generator().manual_seed(5)) * 1e-3 + 1e-4
        y = w8a8.w8a8_matmul(x2, codes, grid, "fake")
        for r, c in [(0, 0), (1, 130), (2, 255), (2, 7)]:
            self.assertEqual(y[r, c].item(), rn_bf16(exact_formula(x2, codes, grid, r, c)), (r, c))

    def test_blocked_equals_fake_on_exact_inputs(self):
        x2, codes, grid = exact_case(20, 256, 384, 7)
        fake = w8a8.w8a8_matmul(x2, codes, grid, "fake")
        for model in ("wider", "fp32-rn", "narrower:12", "truncated:26"):
            got = w8a8.w8a8_matmul(x2, codes, grid, "blocked", w8a8.parse_accumulation(model))
            self.assertTrue(torch.equal(bf16_bits(got), bf16_bits(fake)), model)
        self.assertGreater((fake.float() != 0).float().mean().item(), 0.9)

    def test_blocked_follows_the_kernel_order(self):
        # One output by hand in the kernel's order (wider: four chained MMAs a block), on
        # general inputs where FP32 rounds along the way.
        x2 = (torch.randn(2, 256, generator=torch.Generator().manual_seed(8)) * 5).to(torch.bfloat16)
        codes = e4m3_values(9, (128, 256)).to(torch.float8_e4m3fn)
        grid = torch.rand(1, 2, generator=torch.Generator().manual_seed(10)) * 1e-2 + 1e-3
        y = w8a8.w8a8_matmul(x2, codes, grid, "blocked", ("wider", None))
        a, s = fp8_rows.quantize(x2)
        for r, c in [(0, 0), (1, 77)]:
            acc = 0.0
            for kb in range(2):
                d = 0.0
                for q in range(kb * 128, kb * 128 + 128, 32):
                    d = rn32(Fraction(d) + sum(Fraction(a[r, j].item()) * Fraction(codes[c, j].float().item())
                                               for j in range(q, q + 32)))
                t = rn32(Fraction(d) * Fraction(s[r, kb].item()))
                acc = rn32(Fraction(t) * Fraction(grid[0, kb].item()) + Fraction(acc))
            self.assertEqual(y[r, c].item(), rn_bf16(Fraction(acc)), (r, c))

    def test_blocked_narrower_follows_the_kernel_order(self):
        # `narrower:<b>` by hand on general inputs where truncation and FP32 both round: each MMA
        # from zero, its 32 products truncated toward zero to b bits below the largest one's
        # leading bit, summed exactly, rounded to FP32; the four results added in FP32 (PerMma);
        # then the epilogue of the `wider` case.
        bits = 10
        x2 = (torch.randn(2, 256, generator=torch.Generator().manual_seed(14)) * 5).to(torch.bfloat16)
        codes = e4m3_values(15, (128, 256)).to(torch.float8_e4m3fn)
        grid = torch.rand(1, 2, generator=torch.Generator().manual_seed(16)) * 1e-2 + 1e-3
        y = w8a8.w8a8_matmul(x2, codes, grid, "blocked", ("narrower", bits))
        wider = w8a8.w8a8_matmul(x2, codes, grid, "blocked", ("wider", None))
        a, s = fp8_rows.quantize(x2)
        truncated = 0
        for r, c in [(0, 0), (0, 31), (1, 77), (1, 127)]:
            acc = Fraction(0)
            for kb in range(2):
                partial = Fraction(0)
                for q in range(kb * 128, kb * 128 + 128, 32):
                    terms = [Fraction(a[r, j].float().item()) * Fraction(codes[c, j].float().item())
                             for j in range(q, q + 32)]
                    largest = max(abs(t) for t in terms)
                    e = math.floor(math.log2(largest)) if largest else 0
                    while largest and Fraction(2) ** e > largest:
                        e -= 1
                    while largest and Fraction(2) ** (e + 1) <= largest:
                        e += 1
                    quantum = Fraction(2) ** (e + 1 - bits)
                    kept = [math.trunc(t / quantum) * quantum for t in terms]
                    truncated += sum(k != t for k, t in zip(kept, terms))
                    partial = Fraction(rn32(partial + Fraction(rn32(sum(kept)))))
                t = rn32(partial * Fraction(s[r, kb].item()))
                acc = Fraction(rn32(Fraction(t) * Fraction(grid[0, kb].item()) + acc))
            self.assertEqual(y[r, c].item(), rn_bf16(acc), (r, c))
        self.assertGreater(truncated, 0, "the inputs must make the MMA truncate")
        self.assertFalse(torch.equal(bf16_bits(y), bf16_bits(wider)), "narrower must show")

    @unittest.skipUnless(torch is not None and torch.cuda.is_available(), "needs a GPU")
    def test_the_gpu_gives_the_cpu_bits(self):
        # The references run on the GPU: each order and model gives the CPU's bits there, on
        # general inputs (rounding at every step), rows past one slice of `narrower` included.
        x2 = (torch.randn(40, 384, generator=torch.Generator().manual_seed(11)) * 4).to(torch.bfloat16)
        codes = e4m3_values(12, (256, 384)).to(torch.float8_e4m3fn)
        grid = torch.rand(2, 3, generator=torch.Generator().manual_seed(13)) * 1e-2 + 1e-3
        cases = [("fake", None)] + [("blocked", w8a8.parse_accumulation(m))
                                    for m in ("wider", "fp32-rn", "narrower:13", "truncated:26")]
        budget = w8a8.BUDGET
        w8a8.BUDGET = 256 * 33 * 7  # seven rows a slice for `narrower`
        try:
            for order, model in cases:
                cpu = w8a8.w8a8_matmul(x2, codes, grid, order, model)
                gpu = w8a8.w8a8_matmul(x2.cuda(), codes.cuda(), grid.cuda(), order, model).cpu()
                self.assertTrue(torch.equal(bf16_bits(cpu), bf16_bits(gpu)), (order, model))
        finally:
            w8a8.BUDGET = budget

    def test_refusals(self):
        x2, codes, grid = exact_case(2, 256, 256, 1)
        with self.assertRaises(ValueError):
            w8a8.w8a8_matmul(x2, codes, grid[:1], "fake")
        with self.assertRaises(ValueError):
            w8a8.w8a8_matmul(x2, codes, grid, "exact")


class Layer(torch.nn.Module if torch is not None else object):
    """Named as transformers names a decoder layer's projections."""

    def __init__(self, fp8):
        super().__init__()
        self.self_attn = torch.nn.Module()
        self.mlp = torch.nn.Module()
        for name, (codes, grid) in fp8.items():
            part, proj = name.split(".")[-3:-1]
            n, k = codes.shape
            lin = torch.nn.Linear(k, n, bias=False, dtype=torch.bfloat16)
            cells = grid.repeat_interleave(128, 0).repeat_interleave(128, 1)
            lin.weight.data = (codes.float() * cells).to(torch.bfloat16)
            setattr(getattr(self, part), proj, lin)


def layer_weights():
    shapes = {"self_attn.q_proj": (256, 128), "self_attn.k_proj": (128, 128),
              "self_attn.v_proj": (128, 128), "self_attn.o_proj": (128, 256),
              "mlp.gate_proj": (256, 128), "mlp.up_proj": (256, 128), "mlp.down_proj": (128, 256)}
    out = {}
    for i, (name, (n, k)) in enumerate(shapes.items()):
        codes = e4m3_values(20 + i, (n, k)).to(torch.float8_e4m3fn)
        grid = torch.rand(n // 128, k // 128, generator=torch.Generator().manual_seed(40 + i)) * 1e-2
        out[f"{name}.weight"] = (codes, grid + 1e-3)
    return out


@unittest.skipIf(torch is None, "needs torch")
class Routing(unittest.TestCase):
    def setUp(self):
        self.fp8 = layer_weights()
        self.layer = Layer(self.fp8)
        self.plain = {name: m.forward for name, m in self.layer.named_modules()}

    def test_w8a8_row_rule_follows_the_engine(self):
        # More than 16 rows: the W8A8 formula; 16 or fewer: the BF16 dequantized weight, as the
        # engine's GEMV route computes them (W8A16).
        self.assertEqual(w8a8.route_linears(self.layer, "fake", fp8=self.fp8), 7)
        down = self.layer.mlp.down_proj
        codes, grid = self.fp8["mlp.down_proj.weight"]
        for rows in (17, 16, 1):
            x = (torch.randn(1, rows, 256, generator=torch.Generator().manual_seed(rows))).to(torch.bfloat16)
            got = down(x)
            w8 = w8a8.w8a8_matmul(x.reshape(rows, 256), codes, grid, "fake").reshape(1, rows, 128)
            bf16 = torch.nn.functional.linear(x, down.weight)
            want = w8 if rows > 16 else bf16
            self.assertTrue(torch.equal(bf16_bits(got), bf16_bits(want)), rows)
            self.assertFalse(torch.equal(bf16_bits(w8), bf16_bits(bf16)), "the two must differ")

    def test_keep_projection(self):
        self.assertEqual(w8a8.route_linears(self.layer, "fake", fp8=self.fp8, keep="down"), 6)
        x = torch.randn(1, 20, 256, generator=torch.Generator().manual_seed(1)).to(torch.bfloat16)
        down = self.layer.mlp.down_proj
        self.assertTrue(torch.equal(bf16_bits(down(x)),
                                    bf16_bits(torch.nn.functional.linear(x, down.weight))))
        up = self.layer.mlp.up_proj
        xu = x[..., :128]
        codes, grid = self.fp8["mlp.up_proj.weight"]
        self.assertTrue(torch.equal(bf16_bits(up(xu)), bf16_bits(
            w8a8.w8a8_matmul(xu.reshape(20, 128), codes, grid, "fake").reshape(1, 20, 256))))
        with self.assertRaises(ValueError):
            w8a8.route_linears(self.layer, "fake", fp8=self.fp8, keep="gate")
        with self.assertRaises(ValueError):
            w8a8.route_linears(self.layer, "blocked", fp8=self.fp8)  # no accumulation model


def have_transformers():
    try:
        import transformers  # noqa: F401
        return torch is not None
    except ImportError:
        return False


@unittest.skipUnless(have_transformers(), "needs torch and transformers")
class TinyCheckpoint(unittest.TestCase):
    """A tiny synthetic FP8 checkpoint (`test_fp8_dequantize.write_snapshot`), loaded as
    `generate.py --dequantize-fp8` loads it: its codes are the loaded weights, and every
    projection of every layer is routed."""

    def test_codes_and_routing(self):
        import generate
        from test_fp8_dequantize import write_snapshot
        with tempfile.TemporaryDirectory() as tmp:
            for kind in ("block", "tensor"):
                folder = Path(tmp) / kind
                write_snapshot(folder, kind, layers=2)
                model, _ = generate.load_model(torch, folder, None, "eager", dequantize_fp8=True)
                fp8 = w8a8.load_fp8(folder)
                self.assertEqual(len(fp8), 14)
                self.assertEqual(w8a8.check_codes(model, fp8), 14)
                bad = dict(fp8)
                name = "model.layers.1.mlp.up_proj.weight"
                bad[name] = (fp8[name][0], fp8[name][1] * 2)
                with self.assertRaises(ValueError):
                    w8a8.check_codes(model, bad)
                ids = torch.arange(3, 23).unsqueeze(0)
                with torch.no_grad():
                    before = model(input_ids=ids).logits
                    short_before = model(input_ids=ids[:, :16]).logits
                    self.assertEqual(w8a8.route_linears(model, "blocked", ("wider", None), fp8), 14)
                    after = model(input_ids=ids).logits
                    short = model(input_ids=ids[:, :16]).logits
                self.assertFalse(torch.equal(before, after), kind)
                # 16 rows or fewer: every projection on the BF16 weight, as before routing.
                self.assertTrue(torch.equal(short_before, short), kind)


if __name__ == "__main__":
    unittest.main()
