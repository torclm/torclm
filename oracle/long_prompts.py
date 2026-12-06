"""Builds the long prompts for the YaRN references from this repository's own text.

    git archive --format=tar <PINNED_COMMIT> > repo.tar
    python long_prompts.py --archive repo.tar --model <snapshot folder> --out long-prompts.json
                           [--set yarn|plain]

`--set yarn` (the default): three conversations of about 40,000, 64,000 and 120,000 prompt
tokens (the chat template included, counted with the model's tokenizer), for the references with
YaRN. `--set plain`: one of about 30,000 tokens, with thinking on, for the model as it is (within
Qwen3's 40,960 positions without YaRN), where a long prompt with reasoning is checked. Each is one user message: the repository's files
at `PINNED_COMMIT`, one after the other, with a chosen file first, then a question whose answer is
in that first file. The answer sits near the start and the question at the end, so attention that
breaks over a long distance shows in the generated ids.

Deterministic: the files come in a fixed order (the chosen one, then the others by path) and are
taken whole while they fit the budget. The archive must be `git archive` of `PINNED_COMMIT` (its
pax header names the commit; anything else is refused). Files are left out when they are not
UTF-8 text, are generated data (`oracles/`, `Cargo.lock`), or contain one of the tokenizer's
special tokens written literally (the chat template would read them as control tokens). The text
is this repository's, under its own licence.

The output has the shape of prompts.json (an `id`, `messages` and `options` per conversation)
plus a `source` record per prompt; `generate.py --long-prompts` reads it.
"""
import argparse, hashlib, json, sys, tarfile
from pathlib import Path

# The engine commit whose text the prompts are made of (main, 5 December 2026).
PINNED_COMMIT = "0fb3b2c3d22bc7ffff8953e1fb5d1237e0bb82f4"

INTRO = ("Below are the files of a software repository, TorcLM, one after the other. Each file "
         "starts with a line `=== <path> ===`.\n\n")

# (id, target prompt tokens, first file, question about the first file[, options])
PROMPTS = [
    ("long-1-40k", 40_000, "README.md",
     "According to the first file above, README.md, what does the name TorcLM stand for? "
     "Answer in one sentence."),
    ("long-2-64k", 64_000, "rust-toolchain.toml",
     "Which Rust toolchain channel does the first file above, rust-toolchain.toml, pin? "
     "Answer with the version only."),
    ("long-3-120k", 120_000, "oracle/requirements.txt",
     "Which version of the transformers package does the first file above, "
     "oracle/requirements.txt, pin? Answer with the version only."),
]

PLAIN_PROMPTS = [
    ("long-plain-30k", 30_000, "Cargo.toml",
     "Which Rust edition does the workspace in the first file above, Cargo.toml, declare? "
     "Answer with the edition only.",
     {"enable_thinking": True, "add_generation_prompt": True, "tools": None}),
]
SETS = {"yarn": PROMPTS, "plain": PLAIN_PROMPTS}

SKIPPED_PREFIXES = ("oracles/",)
SKIPPED_NAMES = ("Cargo.lock",)
OPTIONS = {"enable_thinking": False, "add_generation_prompt": True, "tools": None}


def read_archive(path, commit=PINNED_COMMIT):
    """{path: text} of the archive's files; refuses an archive of another commit."""
    with tarfile.open(path) as tar:
        found = tar.pax_headers.get("comment")
        if found != commit:
            raise ValueError(f"the archive is of commit {found!r}, not {commit}")
        files = {}
        for member in tar.getmembers():
            if not member.isfile():
                continue
            data = tar.extractfile(member).read()
            try:
                text = data.decode("utf-8")
            except UnicodeDecodeError:
                continue
            if "\x00" not in text:
                files[member.name] = text
    return files


def candidate_files(files, specials):
    """The paths usable in a prompt, sorted; the reasons for the others, for the record."""
    usable, left_out = [], {}
    for path in sorted(files):
        if path.startswith(SKIPPED_PREFIXES) or Path(path).name in SKIPPED_NAMES:
            left_out[path] = "generated data"
        elif any(s in files[path] for s in specials):
            left_out[path] = "contains a special token"
        else:
            usable.append(path)
    return usable, left_out


def block(path, text):
    return f"=== {path} ===\n{text.rstrip()}\n\n"


def build_one(files, usable, first, question, target, count, count_piece):
    """The user message: INTRO, `first`, then the other usable files by path while the whole
    prompt (`count(message)`, the chat template included) stays within `target`; `count_piece`
    counts a piece of text alone."""
    if first not in usable:
        raise ValueError(f"{first} is not a usable file")
    order = [first] + [p for p in usable if p != first]
    tail = f"Question: {question}"
    taken = []
    used = count(INTRO + tail)
    for path in order:
        cost = count_piece(block(path, files[path]))
        if used + cost > target:
            break
        taken.append(path)
        used += cost
    if first not in taken:
        raise ValueError(f"{first} alone does not fit in {target} tokens")

    def message(paths):
        return INTRO + "".join(block(p, files[p]) for p in paths) + tail

    # The per-file counts add up only approximately (merges across file boundaries), so the
    # exact count decides: drop files from the end until it fits.
    while len(taken) > 1 and count(message(taken)) > target:
        taken.pop()
    return message(taken), taken


def build(files, specials, count, count_piece, commit=PINNED_COMMIT, which=PROMPTS):
    """`count(text, options)` counts a one-message prompt with those chat-template options."""
    usable, left_out = candidate_files(files, specials)
    prompts = []
    for pid, target, first, question, *rest in which:
        options = dict(rest[0] if rest else OPTIONS)
        text, taken = build_one(files, usable, first, question, target,
                                lambda t: count(t, options), count_piece)
        prompts.append({
            "id": pid,
            "messages": [{"role": "user", "content": text}],
            "options": options,
            "source": {"commit": commit, "first_file": first, "files": len(taken),
                       "target_tokens": target, "prompt_tokens": count(text, options)},
        })
    return prompts, left_out


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--archive", required=True, help="`git archive --format=tar` of PINNED_COMMIT")
    ap.add_argument("--model", required=True, help="model snapshot folder (its tokenizer and template)")
    ap.add_argument("--out", required=True, help="new JSON file")
    ap.add_argument("--set", choices=sorted(SETS), default="yarn",
                    help="yarn: the three prompts for YaRN (default); plain: the 30K one without")
    args = ap.parse_args()
    out = Path(args.out)
    if out.exists():
        sys.exit(f"{out} exists: not overwriting")
    from transformers import AutoTokenizer
    tok = AutoTokenizer.from_pretrained(args.model)

    def count(user_text, options):
        """Prompt tokens of a one-message conversation, as generate.py tokenizes it."""
        rendered = tok.apply_chat_template(
            [{"role": "user", "content": user_text}], tools=options["tools"],
            add_generation_prompt=options["add_generation_prompt"],
            enable_thinking=options["enable_thinking"], tokenize=False)
        return len(tok(rendered, add_special_tokens=False).input_ids)

    def count_piece(text):
        return len(tok(text, add_special_tokens=False).input_ids)

    try:
        files = read_archive(args.archive)
    except ValueError as e:
        sys.exit(f"--archive: {e}")
    specials = sorted(tok.get_added_vocab())
    prompts, left_out = build(files, specials, count, count_piece, which=SETS[args.set])
    data = json.dumps(prompts, ensure_ascii=False, indent=1) + "\n"
    out.write_text(data, encoding="utf-8")
    for path, why in left_out.items():
        print(f"left out: {path} ({why})")
    for p in prompts:
        s = p["source"]
        print(f"{p['id']}: {s['prompt_tokens']} prompt tokens (target {s['target_tokens']}), "
              f"{s['files']} files, first {s['first_file']}")
    print(f"sha256 {hashlib.sha256(data.encode('utf-8')).hexdigest()}  {out.name}")


if __name__ == "__main__":
    main()
