"""fp8_kv.py on the CPU (needs torch and transformers; skipped without them): each row rounded
once, when written, whatever the chunking. `python3 -m unittest discover -s oracle`.
"""
import unittest

try:
    import torch
    import transformers  # noqa: F401
except ImportError:  # the argument tests run without them; these need both
    torch = None

if torch is not None:
    import fp8_kv, fp8_rows


def rows(seed, positions, heads=2, dim=128):
    """BF16 keys or values `[1, heads, positions, dim]` with a spread of magnitudes."""
    g = torch.Generator().manual_seed(seed)
    x = torch.randn(1, heads, positions, dim, generator=g)
    x = x * torch.exp2(torch.randint(-6, 7, (1, heads, positions, 1), generator=g).float())
    return x.to(torch.bfloat16)


def bits(t):
    return t.view(torch.int16)


@unittest.skipIf(torch is None, "needs torch and transformers")
class RoundedCache(unittest.TestCase):
    def test_cache_rounds_each_row_once(self):
        # A row written, then read back by two later updates: the stored values are the row
        # rounded once, and only the new rows of each update go through the rounding (the
        # rounding is idempotent on the rows tried, so the count is what shows "once").
        rounded = []
        real = fp8_rows.round_trip

        def counting(x):
            rounded.append(x.shape[2] * x.shape[1])  # rows: positions x KV heads
            return real(x)

        first, later = rows(1, 1), rows(2, 2)
        once = real(first)
        self.assertFalse(torch.equal(bits(once), bits(first)), "the test row must round")
        cache = fp8_kv.Fp8RoundedCache()
        fp8_kv.fp8_rows.round_trip = counting
        try:
            k, v = cache.update(first, first.flip(-1), 0)
            self.assertTrue(torch.equal(bits(k), bits(once)))
            for step in range(2):
                k, v = cache.update(later[:, :, step:step + 1], later[:, :, step:step + 1], 0)
                self.assertTrue(torch.equal(bits(k[:, :, :1]), bits(once)))
                self.assertTrue(torch.equal(bits(v[:, :, :1]), bits(real(first.flip(-1)))))
        finally:
            fp8_kv.fp8_rows.round_trip = real
        self.assertEqual(k.shape[2], 3)
        # Three updates of one position, two KV heads, keys and values: 12 rows, each once.
        self.assertEqual(rounded, [2] * 6)
        # The attention of the update's own call reads the new rows rounded too.
        self.assertTrue(torch.equal(bits(k[:, :, 1:]), bits(real(later))))

    def test_a_prefill_equals_single_row_updates(self):
        # 40 rows in one call (a whole prompt) and in 40 calls of one row (chunked prefill, or a
        # prefix-cache hit followed by its remaining rows): the same stored bits, per layer.
        k, v = rows(3, 40), rows(4, 40)
        whole, single = fp8_kv.Fp8RoundedCache(), fp8_kv.Fp8RoundedCache()
        for layer in range(2):
            wk, wv = whole.update(k, v, layer)
            for p in range(40):
                sk, sv = single.update(k[:, :, p:p + 1], v[:, :, p:p + 1], layer)
            self.assertTrue(torch.equal(bits(wk), bits(sk)))
            self.assertTrue(torch.equal(bits(wv), bits(sv)))
            self.assertTrue(torch.equal(bits(wk), bits(fp8_rows.round_trip(k))))
            # Something was rounded: the cache does not store the input as it is.
            self.assertFalse(torch.equal(bits(wk), bits(k)))
        self.assertEqual(whole.get_seq_length(), 40)

    @unittest.skipUnless(torch is not None and torch.cuda.is_available(), "needs a GPU")
    def test_the_gpu_stores_the_cpu_bits(self):
        k = rows(5, 40)
        cpu, gpu = fp8_kv.Fp8RoundedCache(), fp8_kv.Fp8RoundedCache()
        want, _ = cpu.update(k, k, 0)
        got, _ = gpu.update(k.cuda(), k.cuda(), 0)
        self.assertTrue(torch.equal(bits(want), bits(got.cpu())))

    def test_rows_of_another_width_are_refused(self):
        cache = fp8_kv.Fp8RoundedCache()
        x = torch.zeros(1, 2, 3, 64, dtype=torch.bfloat16)
        with self.assertRaises(ValueError):
            cache.update(x, x, 0)


@unittest.skipIf(torch is None, "needs torch and transformers")
class ThroughGenerate(unittest.TestCase):
    """`generate.py`'s free and teacher-forced runs on a tiny synthetic checkpoint
    (`test_fp8_dequantize.write_snapshot`) with the cache factory `--kv-cache-dtype fp8` passes."""

    def test_both_runs_read_rounded_rows(self):
        import tempfile
        from pathlib import Path
        import generate
        from test_fp8_dequantize import write_snapshot
        with tempfile.TemporaryDirectory() as tmp:
            folder = Path(tmp) / "s"
            write_snapshot(folder, "block", layers=2)
            model, _ = generate.load_model(torch, folder, None, "eager", dequantize_fp8=True)
        model.eval()
        written = []

        class Counting(fp8_kv.Fp8RoundedCache):
            def update(self, k, v, layer_idx, *args, **kwargs):
                if layer_idx == 0:
                    written.append(k.shape[2])
                return super().update(k, v, layer_idx, *args, **kwargs)

        cache = lambda: Counting(config=model.config)
        ids = torch.arange(3, 23).unsqueeze(0)
        plain_ids, plain_top = generate.free_run(torch, model, ids)
        new, top = generate.free_run(torch, model, ids, cache)
        self.assertNotEqual(plain_top, top)  # the rounded rows reached the attention
        self.assertEqual(written[0], 20)  # the prompt, then one row a step
        self.assertTrue(all(n == 1 for n in written[1:]))
        written.clear()
        forced = generate.teacher_forced(torch, model, ids, {"greedy_ids": new, "top_logprobs": top},
                                         cache)
        self.assertEqual(written[0], 20)
        self.assertTrue(all(n == 1 for n in written[1:]))
        # The same shapes, the same rounding: the forced run gives the free run's scores.
        self.assertEqual(forced["top_logprobs"], top)


if __name__ == "__main__":
    unittest.main()
