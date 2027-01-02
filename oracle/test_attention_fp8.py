"""attention_fp8 (the FP8 prompt attention's references, 0.9.0 W10) against a hand-computed tile,
its two orders against each other, and the properties the scheme promises. Runs on the CPU:
python3 -m unittest discover -s oracle (needs torch and transformers).
"""
import unittest

try:
    import torch
    import transformers  # noqa: F401  (the cache is transformers' DynamicCache)
except ImportError:  # the argument tests run without torch; these need it
    torch = None

ACC = ("truncated", 26)  # the GB10's FP8 MMA (K5a's probe)


def rows_of(values):
    """BF16 rows of 128 values, one row per value given."""
    return torch.tensor(values, dtype=torch.float32)[:, None].expand(-1, 128).to(torch.bfloat16)


def pool(x):
    """The pool's codes and scales of BF16 rows [kv_heads, keys, 128]."""
    import fp8_rows
    codes, scales = fp8_rows.quantize(x)
    return codes, scales[..., 0]


@unittest.skipIf(torch is None, "needs torch and transformers")
class Scheme(unittest.TestCase):
    def test_attention_fp8_matches_scheme(self):
        """One head, two rows, two keys, every value hand-computed. Queries all 1.0, keys all 0.5
        (codes 448, scales 1/448 and 0.5/448), values 0.25 and 0.75 (codes 448, scales
        sV0 = 0.25/448, sV1 = 0.75/448). Both keys score alike (S = 128 x 448^2, exact).
        Row 0 sees key 0: p = 1, Pc = 256, O = 256 x 448, l = 1 / sV0 = 1792: 448 / 1792 = 0.25.
        Row 1 sees both: x1 - x0 = log2(sV1 / sV0) = log2 3, so p1 = 1 (Pc 256) and p0 = 1/3,
        256/3 = 85.3 rounds to the e4m3 value 88; O / 256 = (88 + 256) x 448 / 256 = 602,
        l = (1/3) x 1792 + 1792/3 = 1194.67; 602 / 1194.67 = 0.503906, BF16 0.50390625 (the
        exact attention gives 0.5: the P code's rounding, 88 for 85.3, is the mode's loss)."""
        import attention_fp8
        q = rows_of([1.0, 1.0])[None]  # [1 head, 2 rows, 128]
        kc, ks = pool(rows_of([0.5, 0.5])[None])
        vc, vs = pool(rows_of([0.25, 0.75])[None])
        self.assertEqual(kc.float().unique().tolist(), [448.0])
        for order, acc in (("fake", None), ("blocked", ACC)):
            out = attention_fp8.prompt_rows(q, kc, ks, vc, vs, 0, 0.0883883476, order, acc)
            self.assertEqual(out[0, 0].float().unique().tolist(), [0.25], order)
            self.assertEqual(out[0, 1].float().unique().tolist(), [0.50390625], order)

    def _case(self, seed=0, heads=8, kv_heads=2, rows=70, first=60, spread=6.0):
        """Random rows; the scores' spread is about `spread` (times the 1/sqrt(128) scale)."""
        g = torch.Generator().manual_seed(seed)
        keys = first + rows
        q = (torch.randn(heads, rows, 128, generator=g) * 2).to(torch.bfloat16)
        k = (torch.randn(kv_heads, keys, 128, generator=g) * spread / 2).to(torch.bfloat16)
        v = (torch.randn(kv_heads, keys, 128, generator=g)
             * torch.rand(kv_heads, keys, 1, generator=g) * 4).to(torch.bfloat16)
        return q, pool(k), pool(v), first

    def test_orders_agree(self):
        """The two orders differ only by the MMA's truncation and FP32 orders: a P code can move
        one e4m3 step at a near tie, nothing more. Measured on this case: every value within
        two BF16 steps of the other order's."""
        import attention_fp8
        q, (kc, ks), (vc, vs), first = self._case()
        a = attention_fp8.prompt_rows(q, kc, ks, vc, vs, first, 128 ** -0.5, "fake").float()
        b = attention_fp8.prompt_rows(q, kc, ks, vc, vs, first, 128 ** -0.5, "blocked",
                                      ACC).float()
        step = torch.exp2(torch.floor(torch.log2(a.abs().clamp_min(2 ** -20))) - 7)
        self.assertLessEqual(((a - b).abs() / step).max().item(), 2.0)

    def test_close_to_exact_attention(self):
        """Against FP32 attention on the read-back pool, with scores spread as a trained model's
        (about 1.5), the mode's error is the FP8 roundings': under 12 % of the largest output of
        every row (measured: 9.5 % at most, 3.6 % the median row). With much sharper scores
        (spread 6) a Q or K code's rounding can change which key dominates a row: that loss is
        what the references measure."""
        import attention_fp8, fp8_rows
        q, (kc, ks), (vc, vs), first = self._case(seed=1, spread=1.5)
        out = attention_fp8.prompt_rows(q, kc, ks, vc, vs, first, 128 ** -0.5, "fake").float()
        k = fp8_rows.kv_read(kc, ks[..., None]).float().repeat_interleave(4, dim=0)
        v = fp8_rows.kv_read(vc, vs[..., None]).float().repeat_interleave(4, dim=0)
        s = q.float() @ k.transpose(-1, -2) * 128 ** -0.5
        pos = first + torch.arange(q.shape[1])[:, None]
        s.masked_fill_(torch.arange(k.shape[1])[None, :] > pos, float("-inf"))
        exact = torch.softmax(s, dim=-1) @ v
        err = (out - exact).abs().amax(dim=-1) / exact.abs().amax(dim=-1)
        self.assertLess(err.max().item(), 0.12)

    def test_chunk_start_invariance(self):
        """A row's bits do not depend on where its chunk starts (per-row Q scales, tiles at
        absolute positions): rows 60-69 then 70-129 give the bits of rows 60-129 at once."""
        import attention_fp8
        q, (kc, ks), (vc, vs), first = self._case(seed=2)
        for order, acc in (("fake", None), ("blocked", ACC)):
            whole = attention_fp8.prompt_rows(q, kc, ks, vc, vs, first, 0.125, order, acc)
            cut = 10
            a = attention_fp8.prompt_rows(q[:, :cut], kc[:, :first + cut], ks[:, :first + cut],
                                          vc[:, :first + cut], vs[:, :first + cut], first,
                                          0.125, order, acc)
            b = attention_fp8.prompt_rows(q[:, cut:], kc, ks, vc, vs, first + cut, 0.125, order,
                                          acc)
            self.assertTrue(torch.equal(torch.cat([a, b], dim=1), whole), order)

    def test_refusals(self):
        import attention_fp8
        q, (kc, ks), (vc, vs), first = self._case(rows=3, first=1)
        with self.assertRaises(ValueError):
            attention_fp8.prompt_rows(q, kc, ks, vc, vs, first, 0.1, "blocked")  # no model
        with self.assertRaises(ValueError):
            attention_fp8.prompt_rows(q, kc, ks, vc, vs, first, 0.1, "other")
        with self.assertRaises(ValueError):
            attention_fp8.prompt_rows(q, kc, ks, vc, vs, first + 1, 0.1, "fake")  # keys short


@unittest.skipIf(torch is None or not torch.cuda.is_available(), "needs CUDA")
class FastPath(unittest.TestCase):
    def test_fast_path_gives_the_readable_models_bits(self):
        import attention_fp8
        attention_fp8.check_fast_path(ACC)


@unittest.skipIf(torch is None, "needs torch and transformers")
class Cache(unittest.TestCase):
    def test_codes_cache_reads_back_as_rounded_cache(self):
        """Fp8CodesCache returns Fp8RoundedCache's values, bit for bit, and keeps the codes of
        every row written, in order."""
        import attention_fp8, fp8_kv, fp8_rows
        from transformers import DynamicCache
        g = torch.Generator().manual_seed(3)
        a, b = attention_fp8.Fp8CodesCache(), fp8_kv.Fp8RoundedCache()
        for step in (5, 1, 1):
            k = torch.randn(1, 2, step, 128, generator=g).to(torch.bfloat16)
            v = torch.randn(1, 2, step, 128, generator=g).to(torch.bfloat16)
            ka, va = a.update(k, v, 0)
            kb, vb = b.update(k, v, 0)
            self.assertTrue(torch.equal(ka, kb) and torch.equal(va, vb))
        kc, ks, vc, vs = a.codes[0]
        self.assertEqual(kc.shape[2], 7)
        self.assertTrue(torch.equal(fp8_rows.kv_read(kc, ks), ka))
        self.assertTrue(torch.equal(fp8_rows.kv_read(vc, vs), va))
        self.assertIs(attention_fp8.ACTIVE, a)
        self.assertIsInstance(a, DynamicCache)

    def test_decode_rows_keep_the_decode_path(self):
        """A one-row call is the decode kernel's FP32 attention, as in the default mode."""
        import attention_fp8, bf16p_attention
        g = torch.Generator().manual_seed(4)
        q = torch.randn(1, 8, 1, 128, generator=g).to(torch.bfloat16)
        k = torch.randn(1, 2, 9, 128, generator=g).to(torch.bfloat16)
        v = torch.randn(1, 2, 9, 128, generator=g).to(torch.bfloat16)
        mod = type("M", (), {"layer_idx": 0})()
        fn = attention_fp8._attention("fake", None)
        self.assertTrue(torch.equal(fn(mod, q, k, v, None, 0.1)[0],
                                    bf16p_attention.bf16p_attention(mod, q, k, v, None, 0.1)[0]))

    def test_prompt_rows_need_the_codes_cache(self):
        import attention_fp8
        attention_fp8.ACTIVE = None
        q = torch.zeros(1, 8, 3, 128, dtype=torch.bfloat16)
        k = torch.zeros(1, 2, 3, 128, dtype=torch.bfloat16)
        mod = type("M", (), {"layer_idx": 0})()
        with self.assertRaises(RuntimeError):
            attention_fp8._attention("fake", None)(mod, q, k, k, None, 0.1)


if __name__ == "__main__":
    unittest.main()
