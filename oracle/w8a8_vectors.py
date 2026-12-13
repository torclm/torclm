"""The W8A8 vectors (TorcLM 0.4.0 K5b): small W8A8 products computed by `w8a8.py`'s `blocked`
order, on the CPU (its readable path, `_mma`), under four accumulation models, written to
`crates/torclm-reference/tests/data/w8a8_vectors.json`. The engine's CPU reference
(`torclm_reference::w8a8`) must give the same bits from the same inputs (its test `w8a8_vectors`),
and `test_w8a8_vectors.py` checks this file still gives the committed ones, so the two models of
the GPU's arithmetic cannot drift apart.

`w8a8.py` itself is not changed (the reference manifests record its SHA-256); this file only
imports it. Run from the repository, in the oracle image, no GPU needed:
`python3 oracle/w8a8_vectors.py` (writes the file), `--check` (compares instead of writing).

Each case gives BF16 activations `x` `[m][k]` (`w8a8_matmul` quantizes them by `fp8_rows.py`),
e4m3 weight codes `[n][k]` and an FP32 grid `[n / 128][k / 128]`; each output is the BF16 bits
of `w8a8_matmul(x, codes, grid, "blocked", model)`. The models: `truncated:26` (the GB10, K5a),
`wider` and `fp32-rn` (the four MMAs of a block chained through C, the kernel's `PerBlock`) and
`narrower:12` (each MMA from zero, added in FP32, `PerMma`).
"""
import argparse, hashlib, json, random, sys
from pathlib import Path

import torch

import w8a8

HERE = Path(__file__).resolve().parent
OUT = HERE.parent / "crates/torclm-reference/tests/data/w8a8_vectors.json"
MODELS = ("truncated:26", "wider", "fp32-rn", "narrower:12")
# The 254 finite e4m3 codes (every byte but 0x7f and 0xff).
FINITE = [b for b in range(256) if b & 0x7F != 0x7F]


def bf16_bits_of(value):
    """The BF16 bits of a Python float, rounded to nearest even (through torch)."""
    t = torch.tensor([value], dtype=torch.float64).to(torch.bfloat16)
    return t.view(torch.int16).item() & 0xFFFF


def random_x(rng, m, k, spread):
    """`m x k` BF16 bits: uniform values times `2^e`, `e` drawn per value in `[-spread, 0]`, with
    one all-zero row (scale 1) and a row of signed zeros and one value when `m > 2`."""
    rows = []
    for r in range(m):
        if m > 2 and r == 1:
            rows.append([0] * k)
            continue
        if m > 2 and r == 2:
            row = [0x8000 if rng.random() < 0.5 else 0 for _ in range(k)]
            row[rng.randrange(k)] = bf16_bits_of(rng.uniform(-3, 3))
            rows.append(row)
            continue
        rows.append([bf16_bits_of(rng.uniform(-1, 1) * 2.0 ** -rng.randint(0, spread))
                     for _ in range(k)])
    return rows


def random_codes(rng, n, k):
    return [[rng.choice(FINITE) for _ in range(k)] for _ in range(n)]


def random_grid(rng, n, k):
    """BF16-valued scales from 2^-12 to just below 2^-4, as a block checkpoint's."""
    cells = []
    for _ in range(n // 128):
        row = []
        for _ in range(k // 128):
            e, mant = rng.randrange(8), rng.randrange(128)
            bits = ((127 - 12 + e) << 7 | mant) << 16
            row.append(torch.tensor([bits], dtype=torch.int32).view(torch.float32).item())
        cells.append(row)
    return cells


def code_of(value):
    """The e4m3 code of an exact e4m3 value."""
    t = torch.tensor([value], dtype=torch.float32).to(torch.float8_e4m3fn)
    return t.view(torch.uint8).item()


def promotion_case():
    """Where the promotions differ: in each 128-wide block, MMA 1 multiplies 448 by 448 (32 times,
    a partial of 6,422,528), MMA 2 small values, MMA 3 -448 by 448, MMA 4 zeros. Chained through
    C, MMA 2's terms are aligned with the large C and truncated to multiples of 2^-3; each MMA
    from zero keeps them, and the FP32 sum with the large partial rounds them to 2^-1 instead.
    The activations: x = 448 in the first 32 values of a block (so its scale is 1 and its codes
    the values), small multiples of 2^-6 in the next 32, -448 in the next 32."""
    rng = random.Random(5)
    m, n, k = 2, 128, 256
    x, codes = [], []
    for _ in range(m):
        row = []
        for _ in range(k // 128):
            row += [bf16_bits_of(448.0)] * 32
            row += [bf16_bits_of(rng.randint(1, 63) * 2.0 ** -6 * rng.choice((1, -1)))
                    for _ in range(32)]
            row += [bf16_bits_of(-448.0)] * 32 + [0] * 32
        x.append(row)
    for _ in range(n):
        row = []
        for _ in range(k // 128):
            row += [code_of(448.0)] * 32
            row += [code_of(rng.choice((1.0, 1.125, 1.25, 1.5, 1.75)) * rng.choice((1, -1)))
                    for _ in range(32)]
            row += [code_of(448.0)] * 32 + [0] * 32
        codes.append(row)
    grid = [[1.0] * (k // 128) for _ in range(n // 128)]
    return "promotions differ", m, n, k, x, codes, grid


def cases():
    rng = random.Random(4)
    out = []
    m, n, k = 5, 256, 384
    out.append(("random", m, n, k, random_x(rng, m, k, 4), random_codes(rng, n, k),
                random_grid(rng, n, k)))
    m, n, k = 3, 384, 256
    # NVIDIA's per-tensor FP32 scales (not BF16 values), one band of 128 rows each.
    grid = [[s] * (k // 128) for s in (0.0123, 0.0071, 0.0042)]
    out.append(("per-tensor scales", m, n, k, random_x(rng, m, k, 2), random_codes(rng, n, k),
                grid))
    m, n, k = 4, 128, 512
    # A wide spread of magnitudes in each block: many subnormal codes, and truncation at work.
    out.append(("wide spread", m, n, k, random_x(rng, m, k, 24), random_codes(rng, n, k),
                random_grid(rng, n, k)))
    out.append(promotion_case())
    return out


def compute(case):
    name, m, n, k, x, codes, grid = case
    x_t = torch.tensor([[b - 0x10000 if b >= 0x8000 else b for b in row] for row in x],
                       dtype=torch.int16).view(torch.bfloat16)
    c_t = torch.tensor(codes, dtype=torch.uint8).view(torch.float8_e4m3fn)
    g_t = torch.tensor(grid, dtype=torch.float32)
    outputs = {}
    for model in MODELS:
        y = w8a8.w8a8_matmul(x_t, c_t, g_t, "blocked", w8a8.parse_accumulation(model))
        outputs[model] = "".join(f"{b & 0xFFFF:04x}" for b in y.view(torch.int16).flatten().tolist())
    grid_bits = [torch.tensor(row, dtype=torch.float32).view(torch.int32).tolist() for row in grid]
    return {
        "name": name, "m": m, "n": n, "k": k,
        "x": "".join(f"{b:04x}" for row in x for b in row),
        "w": "".join(f"{b:02x}" for row in codes for b in row),
        "grid": "".join(f"{b & 0xFFFFFFFF:08x}" for row in grid_bits for b in row),
        "outputs": outputs,
    }


def build():
    torch.set_num_threads(1)
    return {
        "generator": "oracle/w8a8_vectors.py",
        "w8a8_py_sha256": hashlib.sha256((HERE / "w8a8.py").read_bytes()).hexdigest(),
        "fp8_rows_py_sha256": hashlib.sha256((HERE / "fp8_rows.py").read_bytes()).hexdigest(),
        "models": list(MODELS),
        "cases": [compute(c) for c in cases()],
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("--check", action="store_true",
                        help="compare with the committed file instead of writing it")
    args = parser.parse_args()
    text = json.dumps(build(), indent=1) + "\n"
    if args.check:
        same = OUT.read_text(encoding="utf-8") == text
        print("w8a8_vectors.json is current" if same else "w8a8_vectors.json differs")
        return 0 if same else 1
    OUT.write_text(text, encoding="utf-8")
    print(f"wrote {OUT}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
