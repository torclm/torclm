"""Argument rules of generate.py (stdlib only, no GPU): `python3 -m unittest discover -s oracle`."""
import unittest
from contextlib import redirect_stderr
from io import StringIO

import generate


class Args(unittest.TestCase):
    base = ["--model", "m", "--out", "o"]

    def test_defaults(self):
        a = generate.parse_args(self.base)
        self.assertEqual((a.attention, a.reruns, a.teacher_forced_from, a.dump_hidden),
                         ("eager", 2, None, None))

    def test_second_reference_flags(self):
        a = generate.parse_args(self.base + ["--attention", "sdpa", "--teacher-forced-from", "r"])
        self.assertEqual((a.attention, a.teacher_forced_from), ("sdpa", "r"))

    def rejected(self, extra):
        with redirect_stderr(StringIO()), self.assertRaises(SystemExit):
            generate.parse_args(self.base + extra)

    def test_refusals(self):
        self.rejected(["--attention", "flash"])
        self.rejected(["--reruns", "0"])
        self.rejected(["--dump-hidden", "01-one-line"])  # needs --dump-dir
        self.rejected(["--dump-dir", "d"])               # needs --dump-hidden

    def test_dump_flags_together(self):
        a = generate.parse_args(self.base + ["--dump-hidden", "01-one-line", "--dump-dir", "d"])
        self.assertEqual((a.dump_hidden, a.dump_dir), ("01-one-line", "d"))


class HubId(unittest.TestCase):
    def test_from_cache_snapshot(self):
        rev = "0" * 40
        self.assertEqual(generate.hub_id(f"/hf/models--Qwen--Qwen3-4B/snapshots/{rev}"), "Qwen/Qwen3-4B")
        self.assertEqual(generate.hub_id(f"/hf/models--Qwen--Qwen3-8B/snapshots/{rev}/"), "Qwen/Qwen3-8B")
        self.assertEqual(generate.hub_id(f"/hf/models--gpt2/snapshots/{rev}"), "gpt2")

    def test_not_a_cache_snapshot(self):
        rev = "0" * 40
        self.assertIsNone(generate.hub_id(f"/models/qwen3-4b/{rev}"))
        self.assertIsNone(generate.hub_id(f"/hf/models--a--b--c/snapshots/{rev}"))
        self.assertIsNone(generate.hub_id(f"/hf/models----Qwen3-4B/snapshots/{rev}"))


if __name__ == "__main__":
    unittest.main()
