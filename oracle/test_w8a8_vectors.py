"""w8a8.py against the committed W8A8 vectors (needs torch; skipped without it): recomputed by
`w8a8_vectors.py` on the CPU, they must be the committed file, byte for byte, so `w8a8.py` and
the engine's CPU reference (`crates/torclm-reference/tests/w8a8.rs`, which reads the same file)
stay one model of the GPU's arithmetic. `python3 -m unittest discover -s oracle`.
"""
import json, unittest

try:
    import torch
except ImportError:  # the argument tests run without torch; these need it
    torch = None

if torch is not None:
    import w8a8_vectors


@unittest.skipIf(torch is None, "needs torch")
class Vectors(unittest.TestCase):
    def test_w8a8_vectors_are_current(self):
        committed = json.loads(w8a8_vectors.OUT.read_text(encoding="utf-8"))
        fresh = w8a8_vectors.build()
        self.assertEqual(fresh["w8a8_py_sha256"], committed["w8a8_py_sha256"],
                         "w8a8.py changed since the vectors were written")
        for got, want in zip(fresh["cases"], committed["cases"]):
            for model in w8a8_vectors.MODELS:
                self.assertEqual(got["outputs"][model], want["outputs"][model],
                                 f"{want['name']}, {model}")
        self.assertEqual(fresh, committed)


if __name__ == "__main__":
    unittest.main()
