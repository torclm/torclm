"""gemv_route.py (needs torch; the Triton kernel needs a GPU and is skipped without one): the
order on a hand-built case, the Triton kernel against the plain model, bit for bit, and the
routing of small calls. `python3 -m unittest discover -s oracle`.
"""
import unittest

try:
    import torch
except ImportError:  # the argument tests run without torch; these need it
    torch = None

if torch is not None:
    import gemv_route

GPU = torch is not None and torch.cuda.is_available() and getattr(gemv_route, "triton", None)


def sequential(x, w):
    """One FP32 accumulator over k in order, rounded once to BF16: a plain sum."""
    acc = torch.zeros(w.shape[0], dtype=torch.float32)
    for j in range(x.shape[-1]):
        acc += x[0, j].float() * w[:, j].float()
    return acc.to(torch.bfloat16)


def hand_built():
    """k = 256 (one word per lane): 1 in lane 0, 2^24 in lane 1, -2^24 in lane 2, 255 in lane 3.
    In order, 2^24 + 1 rounds the 1 away and the sum is 255. On the GEMV's lanes, the butterfly
    adds lanes 0 and 2 (1 - 2^24, exact) and lanes 1 and 3 (2^24 + 255, rounded to 2^24 + 256),
    then those two: 257, which BF16 rounds to 256. One BF16 step from 255."""
    x = torch.ones(1, 256, dtype=torch.bfloat16)
    w = torch.zeros(1, 256, dtype=torch.float32)
    w[0, 0], w[0, 8], w[0, 16], w[0, 24] = 1.0, 2.0 ** 24, -(2.0 ** 24), 255.0
    return x, w.to(torch.bfloat16)


def scattered(seed, shape):
    g = torch.Generator().manual_seed(seed)
    x = torch.randn(*shape, generator=g)
    return (x * torch.exp2(torch.randint(-8, 9, shape, generator=g).float())).to(torch.bfloat16)


@unittest.skipIf(torch is None, "needs torch")
class Order(unittest.TestCase):
    def test_gemv_route_order(self):
        x, w = hand_built()
        self.assertEqual(sequential(x, w).item(), 255.0)
        self.assertEqual(gemv_route.gemv_order(x, w).item(), 256.0)
        if GPU:
            got = gemv_route.gemv_route_linear(x.cuda(), w.cuda()).cpu()
            self.assertEqual(got.item(), 256.0)

    def test_lanes_and_rounds(self):
        # k = 8 x 32 x 2 + 8 x 5: lanes 0-4 take three words, the others two; the plain model
        # equals a lane-by-lane loop with the butterfly written out.
        k, n = 8 * 32 * 2 + 8 * 5, 3
        x, w = scattered(1, (2, k)), scattered(2, (n, k))
        got = gemv_route.gemv_order(x, w)
        for r in range(2):
            for c in range(n):
                lanes = torch.zeros(32, dtype=torch.float32)
                for lane in range(32):
                    for word in range(lane, k // 8, 32):
                        for j in range(word * 8, word * 8 + 8):
                            lanes[lane] += x[r, j].float() * w[c, j].float()
                for m in (16, 8, 4, 2, 1):
                    lanes = torch.stack([lanes[l] + lanes[l ^ m] for l in range(32)])
                self.assertEqual(got[r, c].view(torch.int16).item(),
                                 lanes[0].to(torch.bfloat16).view(torch.int16).item(), (r, c))

    @unittest.skipUnless(GPU, "needs a GPU and Triton")
    def test_triton_equals_the_model(self):
        for seed, (m, n, k) in enumerate([(1, 4096, 4096), (16, 1024, 4096), (3, 77, 12288),
                                          (1, 151936, 4096), (5, 130, 8 * 37)]):
            x, w = scattered(10 + seed, (m, k)), scattered(20 + seed, (n, k))
            want = gemv_route.gemv_order(x.cuda(), w.cuda())
            got = gemv_route.gemv_route_linear(x.cuda(), w.cuda())
            self.assertTrue(torch.equal(got.view(torch.int16), want.view(torch.int16)), (m, n, k))

    def test_small_calls_only(self):
        calls = []
        lin = torch.nn.Linear(256, 4, bias=False).to(torch.bfloat16)
        model = torch.nn.Sequential(lin)
        big = lambda x: calls.append(("big", x.shape)) or torch.zeros(*x.shape[:-1], 4)
        lin.forward = big
        n = gemv_route.route_small_calls(
            model, linear=lambda x, w: calls.append(("gemv", x.shape)) or torch.zeros(*x.shape[:-1], 4))
        self.assertEqual(n, 1)
        lin(torch.zeros(1, 16, 256, dtype=torch.bfloat16))
        lin(torch.zeros(1, 17, 256, dtype=torch.bfloat16))
        self.assertEqual([c[0] for c in calls], ["gemv", "big"])


if __name__ == "__main__":
    unittest.main()
