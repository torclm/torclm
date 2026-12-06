"""Rules of long_prompts.py (stdlib only, no tokenizer): `python3 -m unittest discover -s oracle`."""
import io, tarfile, tempfile, unittest
from pathlib import Path

import long_prompts as lp

COMMIT = "a" * 40


def archive(files, commit=COMMIT):
    """A tar like `git archive` makes: the commit in the pax global header."""
    buf = io.BytesIO()
    with tarfile.open(fileobj=buf, mode="w", format=tarfile.PAX_FORMAT,
                      pax_headers={"comment": commit} if commit else None) as tar:
        for name, data in files.items():
            info = tarfile.TarInfo(name)
            info.size = len(data)
            tar.addfile(info, io.BytesIO(data))
    path = Path(tempfile.mkdtemp()) / "repo.tar"
    path.write_bytes(buf.getvalue())
    return path


def words(text):
    return len(text.split())


def template(text, options=None):
    return words(text) + 5  # a stand-in for the chat template's own tokens


class Archive(unittest.TestCase):
    def test_reads_text_files_of_the_pinned_commit(self):
        path = archive({"a.md": b"hello", "img.png": b"\x89PNG\x00\xff", "z.rs": b"fn main() {}"})
        self.assertEqual(lp.read_archive(path, COMMIT), {"a.md": "hello", "z.rs": "fn main() {}"})

    def test_refuses_another_commit(self):
        for commit in ("b" * 40, None):
            with self.assertRaises(ValueError):
                lp.read_archive(archive({"a.md": b"x"}, commit), COMMIT)


class Build(unittest.TestCase):
    files = {
        "README.md": "TorcLM stands for something " * 3,
        "a.rs": "one two three " * 10,
        "b.rs": "four five " * 10,
        "oracles/x/01.json": "numbers " * 5,
        "Cargo.lock": "lock " * 5,
        "c.md": "a literal <|im_start|> here",
        "d.toml": "x = 1",
    }

    def test_candidates(self):
        usable, left = lp.candidate_files(self.files, ["<|im_start|>"])
        self.assertEqual(usable, ["README.md", "a.rs", "b.rs", "d.toml"])
        self.assertEqual(left, {"Cargo.lock": "generated data", "c.md": "contains a special token",
                                "oracles/x/01.json": "generated data"})

    def test_first_file_first_then_by_path_within_budget(self):
        usable, _ = lp.candidate_files(self.files, ["<|im_start|>"])
        for target in (40, 60, 80, 200):
            text, taken = lp.build_one(self.files, usable, "d.toml", "Q?", target, template, words)
            self.assertEqual(taken[0], "d.toml")
            self.assertEqual(taken[1:], [p for p in usable if p != "d.toml"][:len(taken) - 1])
            self.assertLessEqual(template(text), target)
            self.assertTrue(text.startswith(lp.INTRO + "=== d.toml ===\n"))
            self.assertTrue(text.endswith("Question: Q?"))
        _, all_of_them = lp.build_one(self.files, usable, "d.toml", "Q?", 10_000, template, words)
        self.assertEqual(len(all_of_them), len(usable))

    def test_refusals(self):
        usable, _ = lp.candidate_files(self.files, [])
        with self.assertRaises(ValueError):
            lp.build_one(self.files, usable, "missing.md", "Q?", 100, template, words)
        with self.assertRaises(ValueError):
            lp.build_one(self.files, usable, "a.rs", "Q?", 10, template, words)

    def test_deterministic_and_shaped_like_prompts_json(self):
        files = {f: "word " * 50 for f in ("README.md", "rust-toolchain.toml", "oracle/requirements.txt")}
        files.update({f"src/{i:03}.rs": "tok " * 1000 for i in range(150)})
        one, _ = lp.build(files, [], template, words)
        two, _ = lp.build(files, [], template, words)
        self.assertEqual(one, two)
        self.assertEqual([p["id"] for p in one], ["long-1-40k", "long-2-64k", "long-3-120k"])
        for p, (_, target, first, *_) in zip(one, lp.PROMPTS):
            self.assertEqual(set(p), {"id", "messages", "options", "source"})
            self.assertEqual(p["options"], lp.OPTIONS)
            self.assertEqual(p["source"]["first_file"], first)
            self.assertLessEqual(p["source"]["prompt_tokens"], target)
            self.assertGreater(p["source"]["prompt_tokens"], target - 1100)


    def test_plain_set(self):
        files = {f: "word " * 50 for f in ("Cargo.toml", "README.md")}
        files.update({f"src/{i:03}.rs": "tok " * 1000 for i in range(40)})
        (p,), _ = lp.build(files, [], template, words, which=lp.SETS["plain"])
        self.assertEqual(p["id"], "long-plain-30k")
        self.assertEqual(p["options"]["enable_thinking"], True)
        self.assertEqual(p["source"]["first_file"], "Cargo.toml")
        self.assertLessEqual(p["source"]["prompt_tokens"], 30_000)


if __name__ == "__main__":
    unittest.main()
