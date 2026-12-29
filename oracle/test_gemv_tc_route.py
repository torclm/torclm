"""gemv_tc_route.py (needs torch; the Triton kernel needs a GPU and is skipped without one): the
split rule as the engine's, the steps' columns, the hand-built cases where only the order of the
warps and ranks decides the bits (the engine's `order.rs` cases), the Triton kernel against the
plain model where every step is exact, and the routing of small calls.
`python3 -m unittest discover -s oracle`.
"""
import unittest

try:
    import torch
except ImportError:  # the argument tests run without torch; these need it
    torch = None

if torch is not None:
    import gemv_tc_route as tc

GPU = torch is not None and torch.cuda.is_available() and getattr(tc, "triton", None)

TWO24, TWO16, TWO17 = 2.0 ** 24, 2.0 ** 16, 2.0 ** 17


def weights(n, k):
    """Weight row `i` every value 1, 2, 4, -1 (`order.rs`'s ROW_CODES)."""
    vals = torch.tensor([1.0, 2.0, 4.0, -1.0])[torch.arange(n) % 4]
    return vals[:, None].expand(n, k).to(torch.bfloat16).contiguous()


def signs(rows):
    return torch.tensor([(1.0 if r % 2 == 0 else -1.0) * 2.0 ** (r % 3) for r in range(rows)])


def warp_order_x(rows=16, k=1024):
    """`order.rs` case_x: 2^24, 2^16, 1, 1 at the first value of super-chunks 0 to 3."""
    x = torch.zeros(rows, k)
    for chunk, v in [(0, TWO24), (1, TWO16), (2, 1.0), (3, 1.0)]:
        x[:, chunk * 128] = signs(rows) * v
    return x.to(torch.bfloat16)


def split_x(k, sp, rows=16):
    """`order.rs` split_case_x: 2^24 at super-chunk 0, then 1, 1, 2^16 at the last rank's first
    three super-chunks."""
    last = 8 * (sp - 1)
    x = torch.zeros(rows, k)
    for chunk, v in [(0, TWO24), (last, 1.0), (last + 1, 1.0), (last + 2, TWO16)]:
        x[:, chunk * 128] = signs(rows) * v
    return x.to(torch.bfloat16)


def small_integers(seed, shape, top):
    g = torch.Generator().manual_seed(seed)
    return torch.randint(-top, top + 1, shape, generator=g).float().to(torch.bfloat16)


@unittest.skipIf(torch is None, "needs torch")
class Order(unittest.TestCase):
    def test_splits_as_the_engine(self):
        # gemv_tc.rs `the_served_shapes_split_as_measured`.
        for (n, k), want in [((6144, 4096), 2), ((4096, 4096), 4), ((24576, 4096), 2),
                             ((4096, 12288), 4), ((16, 1024), 1), ((4096, 2048), 2)]:
            self.assertEqual(tc.splits(n, k), want, (n, k))
        for n, k in tc.FUSED.values():
            self.assertTrue(tc.accepts(n, k))
        self.assertFalse(tc.accepts(8, 4096))
        self.assertFalse(tc.accepts(4096, 896))

    def test_steps_cover_a_super_chunk_once(self):
        cols = [c for h in range(2) for s in range(4) for c in tc.step_columns(3, h, s)]
        self.assertEqual(sorted(cols), list(range(3 * 128, 4 * 128)))
        # Step 1 of half 1, lane t = 2: values 64 + 16 + 4 .. + 4 of the super-chunk.
        self.assertEqual(tc.step_columns(0, 1, 1)[8:12], [84, 85, 86, 87])

    def test_warp_order_case(self):
        x, w = warp_order_x(), weights(16, 1024)
        self.assertEqual(tc.splits(16, 1024), 1)
        got = tc.tc_order(x, w, 1).float()
        # Warps in order 0 to 7: 2^24 + 2^16 is a tie BF16 rounds to 2^24 (row 0, weight 1).
        self.assertEqual(got[0, 0].item(), TWO24)
        want = (signs(16)[:, None] * torch.tensor([1.0, 2.0, 4.0, -1.0])[torch.arange(16) % 4]) * TWO24
        self.assertTrue(torch.equal(got, want))

    def test_split_order_cases(self):
        for k, sp in [(2048, 2), (4096, 4)]:
            self.assertEqual(tc.splits(16, k), sp)
            got = tc.tc_order(split_x(k, sp), weights(16, k), sp).float()
            # The last rank's sum 2^16 + 2 is exact; 2^24 + 2^16 + 2 rounds up in BF16.
            self.assertEqual(got[0, 0].item(), TWO24 + TWO17, k)
            # One rank (all chunks summed together) would lose the 2s to ties: 2^24.
            self.assertEqual(tc.tc_order(split_x(k, sp), weights(16, k), 1).float()[0, 0].item(),
                             TWO24, k)

    def test_plain_model_is_float64_when_exact(self):
        x, w = small_integers(1, (3, 4096), 3), small_integers(2, (32, 4096), 3)
        got = tc.tc_order(x, w, 4)
        self.assertTrue(torch.equal(got, (x.double() @ w.double().T).to(torch.bfloat16)))

    def test_routes_small_calls_by_fused_shape(self):
        seen = []

        def linear(x, w, sp):
            seen.append(("tc", tuple(w.shape), sp))
            return torch.zeros(*x.shape[:-1], w.shape[0], dtype=x.dtype)

        def head(x, w):
            seen.append(("gemv", tuple(w.shape)))
            return torch.zeros(*x.shape[:-1], w.shape[0], dtype=x.dtype)

        layer = torch.nn.Module()
        shapes = {"q_proj": (64, 4096), "k_proj": (16, 4096), "v_proj": (16, 4096),
                  "o_proj": (64, 4096), "gate_proj": (32, 4096), "up_proj": (32, 4096),
                  "down_proj": (64, 12288)}
        model = torch.nn.Module()
        model.layer = layer
        for name, (n, k) in shapes.items():
            setattr(layer, name, torch.nn.Linear(k, n, bias=False, dtype=torch.bfloat16))
        model.lm_head = torch.nn.Linear(4096, 32, bias=False, dtype=torch.bfloat16)
        self.assertEqual(tc.route_small_calls(model, linear, head), 8)
        model.layer.q_proj(torch.zeros(1, 4096, dtype=torch.bfloat16))
        model.layer.o_proj(torch.zeros(16, 4096, dtype=torch.bfloat16))
        model.layer.down_proj(torch.zeros(2, 12288, dtype=torch.bfloat16))
        model.layer.gate_proj(torch.zeros(1, 4096, dtype=torch.bfloat16))
        model.lm_head(torch.zeros(1, 4096, dtype=torch.bfloat16))
        model.layer.q_proj(torch.zeros(17, 4096, dtype=torch.bfloat16))  # a prompt call: kept
        self.assertEqual(seen, [("tc", (64, 4096), 2), ("tc", (64, 4096), 4),
                                ("tc", (64, 12288), 4), ("tc", (32, 4096), 2),
                                ("gemv", (32, 4096))])

    def test_refuses_an_unknown_projection(self):
        model = torch.nn.Module()
        model.w_proj = torch.nn.Linear(4096, 16, bias=False, dtype=torch.bfloat16)
        with self.assertRaises(AssertionError):
            tc.route_small_calls(model, lambda x, w, sp: x, lambda x, w: x)


@unittest.skipIf(torch is None, "needs torch")
class W4A4(unittest.TestCase):
    def test_w4a4_decode_rows_use_tc_order(self):
        """generate.py's composition under `--gemm-a fp4 --decode-route tc`: a decode row (16 rows
        or fewer) is the W4A16 tc route's row on the same dequantized weights and BF16
        activations; a prompt row (17 or more) keeps W4A4's quantized activations."""
        import nvfp4_dequantize as nd
        import w4a4
        n, k = 16, 4096
        gen = torch.Generator().manual_seed(5)
        packed = torch.randint(0, 256, (n, k // 2), generator=gen, dtype=torch.uint8)
        scale = torch.randint(0x28, 0x48, (n, k // 16), generator=gen,
                              dtype=torch.uint8).view(torch.float8_e4m3fn)
        g, a_s = torch.tensor(1.7e-3), torch.tensor(0.021)
        weight = nd.dequantize_weight("w", packed, scale, g)

        def model():
            m = torch.nn.Module()
            m.q_proj = torch.nn.Linear(k, n, bias=False, dtype=torch.bfloat16)
            with torch.no_grad():
                m.q_proj.weight.copy_(weight)
            return m

        a4, a16 = model(), model()
        for m in (a4, a16):  # the tc route, as generate.py routes it (CPU: the plain model)
            self.assertEqual(tc.route_small_calls(m, tc.tc_order, lambda x, w: x), 1)
        self.assertEqual(w4a4.route_linears(a4, "fake", {"q_proj.weight": (
            packed, scale, g, a_s)}), 1)
        x = (torch.randn(17, k, generator=gen) * 2).bfloat16()
        sp = tc.splits(*tc.FUSED["q_proj"])
        for rows in (1, 16):
            got = a4.q_proj(x[:rows])
            self.assertTrue(torch.equal(got, a16.q_proj(x[:rows])), rows)
            self.assertTrue(torch.equal(got, tc.tc_order(x[:rows], weight, sp)), rows)
        self.assertTrue(torch.equal(a4.q_proj(x),
                                    w4a4.w4a4_matmul(x, packed, scale, g, a_s, "fake")))
        self.assertFalse(torch.equal(a4.q_proj(x)[:1], a16.q_proj(x[:1])))


@unittest.skipUnless(GPU, "needs a GPU and Triton")
class Triton(unittest.TestCase):
    def test_hand_built_cases(self):
        x, w = warp_order_x().cuda(), weights(16, 1024).cuda()
        self.assertTrue(torch.equal(tc.gemv_tc_route_linear(x, w, 1).cpu(),
                                    tc.tc_order(x.cpu(), w.cpu(), 1)))
        for k, sp in [(2048, 2), (4096, 4)]:
            x, w = split_x(k, sp).cuda(), weights(16, k).cuda()
            got = tc.gemv_tc_route_linear(x, w, sp).cpu()
            self.assertEqual(got[0, 0].float().item(), TWO24 + TWO17, k)
            self.assertTrue(torch.equal(got, tc.tc_order(x.cpu(), w.cpu(), sp)))

    def test_equals_the_plain_model_where_exact(self):
        # Small integers: every step and partial exact, so only the order is compared.
        for (n, k), m in [((6144, 4096), 1), ((4096, 4096), 9), ((4096, 12288), 16),
                          ((1040, 1152), 3)]:
            sp = tc.splits(n, k)
            x, w = small_integers(n + m, (m, k), 4), small_integers(k, (n, k), 4)
            got = tc.gemv_tc_route_linear(x.cuda(), w.cuda(), sp).cpu()
            self.assertTrue(torch.equal(got, tc.tc_order(x, w, sp)), (n, k, m))

    def test_rows_are_invariant(self):
        g = torch.Generator().manual_seed(7)
        x = torch.randn(16, 4096, generator=g).to(torch.bfloat16).cuda()
        w = (torch.randn(6144, 4096, generator=g) * 0.02).to(torch.bfloat16).cuda()
        whole = tc.gemv_tc_route_linear(x, w, 2)
        for r in (0, 7, 15):
            self.assertTrue(torch.equal(whole[r:r + 1], tc.gemv_tc_route_linear(x[r:r + 1], w, 2)))


if __name__ == "__main__":
    unittest.main()
