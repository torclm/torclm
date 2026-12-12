"""fp8_rows.py against the engine's committed rounding vectors, bit for bit (needs torch; skipped
without it): on the CPU, and on the GPU when one is present, since the references run there.
`python3 -m unittest discover -s oracle`, from the repository (the vectors live in
`crates/torclm-reference/tests/data/`).
"""
import json, unittest
from pathlib import Path

try:
    import torch
except ImportError:  # the argument tests run without torch; these need it
    torch = None

if torch is not None:
    import fp8_rows

VECTORS = (Path(__file__).resolve().parent.parent
           / "crates/torclm-reference/tests/data/fp8_rows_vectors.json")


def hex_words(text, width):
    """The integers of a hex string of `width` digits each."""
    return [int(text[i:i + width], 16) for i in range(0, len(text), width)]


def bf16_tensor(bits, device):
    """A BF16 tensor from its bit patterns."""
    signed = [b - 0x10000 if b >= 0x8000 else b for b in bits]
    return torch.tensor(signed, dtype=torch.int16, device=device).view(torch.bfloat16)


def bits16(t):
    return [b & 0xFFFF for b in t.view(torch.int16).tolist()]


@unittest.skipIf(torch is None, "needs torch")
class Vectors(unittest.TestCase):
    def check(self, device):
        rows = json.loads(VECTORS.read_text(encoding="utf-8"))["rows"]
        self.assertEqual(len(rows), 8 + 512)
        x = torch.stack([bf16_tensor(hex_words(r["bf16"], 4), device) for r in rows])
        # All rows at once ([rows, 128]) and as one long row of 128-value groups ([1, rows x 128]):
        # each group of 128 is rounded on its own either way.
        for shaped in (x, x.reshape(1, -1)):
            codes, scales = fp8_rows.quantize(shaped)
            back = fp8_rows.kv_read(codes, scales).reshape(x.shape)
            codes = codes.reshape(x.shape).view(torch.uint8).cpu().tolist()
            scales = scales.reshape(-1).cpu().view(torch.int32).tolist()
            back = back.cpu()
            for i, r in enumerate(rows):
                name = f"{r['name']} on {device}"
                self.assertEqual(codes[i], hex_words(r["codes"], 2), name)
                self.assertEqual(scales[i] & 0xFFFFFFFF, int(r["scale_bits"], 16), name)
                self.assertEqual(bits16(back[i]), hex_words(r["read_back"], 4), name)
        self.assertTrue(torch.equal(fp8_rows.round_trip(x).view(torch.int16),
                                    fp8_rows.kv_read(*fp8_rows.quantize(x)).view(torch.int16)))

    def test_fp8_rows_vectors(self):
        self.check("cpu")

    @unittest.skipIf(torch is None or not torch.cuda.is_available(), "needs a GPU")
    def test_fp8_rows_vectors_on_the_gpu(self):
        self.check("cuda")

    def test_refusals(self):
        with self.assertRaises(ValueError):
            fp8_rows.quantize(torch.zeros(2, 100, dtype=torch.bfloat16))
        with self.assertRaises(ValueError):
            fp8_rows.round_trip(torch.zeros(1, 128, dtype=torch.float32))


if __name__ == "__main__":
    unittest.main()
