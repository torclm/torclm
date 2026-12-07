"""bf16p_attention against a key-tile-by-key-tile emulation of the kernel's online softmax.

The emulation walks the key tiles in order as `attention_prefill_mma_flash` does: running
maximum, `alpha = exp(m_old - m_new)` (1 when the maximum does not grow), weights against the
running maximum, rounded to BF16 for the weighted sum, `l = l * alpha + sum(p)`, `o = o * alpha +
p16 . v`, all FP32, then `o / l` to BF16. The vectorised function must agree to within one BF16
step (the two round the FP32 sums differently, so a near tie can round either way). Runs on the CPU: python3 -m unittest discover -s
oracle (needs torch).
"""
import unittest

try:
    import torch
except ImportError:  # the argument tests run without torch; these need it
    torch = None


def emulate(q, k, v, scaling, first):
    """One head: q [rows, d], k and v [keys, d] (BF16); row i at absolute position first + i.
    The scores are the function's own (`_scores`, the same FP32 products in the same order), so
    the comparison is of the tile walk alone: a different order of the score sums would flip
    some weights' BF16 rounding, which is what the bound of the engine allows, not this test."""
    from bf16p_attention import _scores
    rows, keys = q.shape[0], k.shape[0]
    scores = _scores(q[None], k[None], scaling)[0]
    out = torch.empty(rows, q.shape[1])
    for i in range(rows):
        seen = first + i + 1
        m = torch.tensor(float("-inf"))
        l = torch.tensor(0.0)
        o = torch.zeros(q.shape[1])
        for t0 in range(0, seen, 64):
            t1 = min(seen, t0 + 64)
            s = scores[i, t0:t1]
            top = s.max()
            grows = top > m
            m_new = top if grows else m
            alpha = torch.exp(m - m_new) if grows else torch.tensor(1.0)
            p = torch.exp(s - m_new)
            p16 = p.to(torch.bfloat16).float()
            l = l * alpha + p.sum()
            o = o * alpha + p16 @ v[t0:t1].float()
            m = m_new
        out[i] = o / l
    return out.to(torch.bfloat16)


@unittest.skipIf(torch is None, "needs torch")
class Bf16pAttention(unittest.TestCase):
    def setUp(self):
        from bf16p_attention import bf16p_attention
        self.attention = bf16p_attention
        g = torch.Generator().manual_seed(7)
        self.heads, self.kv, self.d = 4, 2, 128
        self.keys, self.rows = 200, 130  # 70 keys cached before the rows: tiles cross the rows
        r = lambda *s: (torch.rand(*s, generator=g) * 2 - 1).to(torch.bfloat16)
        self.q = (r(1, self.heads, self.rows, self.d).float() * 4).to(torch.bfloat16)
        self.k = r(1, self.kv, self.keys, self.d)
        self.v = (r(1, self.kv, self.keys, self.d).float() * 2).to(torch.bfloat16)
        self.scaling = self.d ** -0.5

    def call(self, q, rows):
        module = type("M", (), {"training": False})()
        out, _ = self.attention(module, q, self.k[:, :, :70 + rows] if rows == 1 else self.k,
                                self.v[:, :, :70 + rows] if rows == 1 else self.v, None,
                                self.scaling)
        return out[0]  # [rows, heads, d]

    def test_prompt_rows_match_the_tile_walk(self):
        got = self.call(self.q, self.rows).float()
        worst = 0.0
        for h in range(self.heads):
            kv = h // (self.heads // self.kv)
            want = emulate(self.q[0, h], self.k[0, kv], self.v[0, kv], self.scaling,
                           self.keys - self.rows).float()
            # One BF16 step at the larger of the two values: a near tie rounded the other way.
            big = torch.maximum(want.abs(), got[:, h].abs())
            step = torch.where(big == 0, torch.tensor(2.0 ** -133),
                               2.0 ** (torch.floor(torch.log2(big)) - 7))
            # Plus the FP32 rounding of the sums in two orders: up to 200 terms of magnitude at
            # most max|v| = 2, 2 x 200 x 2^-24 x 2 (it matters only near zero, where a step is
            # small).
            diff = ((got[:, h] - want).abs() - 2 * 200 * 2.0 ** -24 * 2).clamp(min=0) / step
            worst = max(worst, diff.max().item())
        self.assertLessEqual(worst, 1.0)

    def test_the_bf16_weights_are_visible(self):
        # The same rows with FP32 weights (plain softmax) differ in some outputs.
        got = self.call(self.q, self.rows).float()
        k = self.k.repeat_interleave(2, dim=1).float()
        v = self.v.repeat_interleave(2, dim=1).float()
        s = (self.q.float() @ k.transpose(-1, -2)) * self.scaling
        pos = torch.arange(70, 200)[:, None]
        s = s.masked_fill(torch.arange(200)[None, :] > pos, float("-inf"))
        exact = (torch.softmax(s, -1) @ v).to(torch.bfloat16).float()[0].transpose(0, 1)
        self.assertGreater((got != exact).sum().item(), 0)

    def test_one_row_is_fp32_softmax(self):
        q = self.q[:, :, :1]
        got = self.call(q, 1).float()
        k = self.k[:, :, :71].repeat_interleave(2, dim=1).float()
        v = self.v[:, :, :71].repeat_interleave(2, dim=1).float()
        p = torch.softmax((q.float() @ k.transpose(-1, -2)) * self.scaling, -1)
        want = (p @ v).to(torch.bfloat16).float()[0].transpose(0, 1)
        self.assertTrue(torch.equal(got, want))


if __name__ == "__main__":
    unittest.main()
