"""The W4A4 vectors (TorcLM 0.6.0 N6): small W4A4 products computed by `w4a4.py` (`quantize_rows`,
then `w4a4_matmul` in the `mma64` order with the accumulation the GB10 measured, `rz`), on the
CPU, written to `crates/torclm-reference/tests/data/w4a4_vectors.json`. The engine's CPU reference
(`torclm_reference::w4a4`) must give the same codes, scales and outputs from the same inputs (its
tests `quantize_act_reference_matches_script` and `w4a4_vectors`), and `test_w4a4_vectors.py`
checks this file still gives the committed ones, so the two models cannot drift apart.

`w4a4.py` itself is not changed (the reference manifests record its SHA-256); this file only
imports it. Run from the repository, in the oracle image, no GPU needed:
`python3 oracle/w4a4_vectors.py` (writes the file), `--check` (compares instead of writing).

Each case gives BF16 activations `x` `[m][k]`, an FP32 `input_scale`, an NVFP4 weight (packed
`[n][k / 2]`, E4M3 block scales `[n][k / 16]`) and an FP32 `weight_scale_2`; it records the
activations' packed codes and block scales (`quantize_rows`) and each output's BF16 bits.
"""
import argparse, hashlib, json, random, sys
from pathlib import Path

import torch

import w4a4

HERE = Path(__file__).resolve().parent
OUT = HERE.parent / "crates/torclm-reference/tests/data/w4a4_vectors.json"
ACCUMULATION = "rz"


def bf16_bits_of(value):
    t = torch.tensor([value], dtype=torch.float64).to(torch.bfloat16)
    return t.view(torch.int16).item() & 0xFFFF


def random_x(rng, m, k, spread):
    """`m x k` BF16 bits: uniform values times `2^e`, `e` per value in `[-spread, 0]`; when
    `m > 3`, row 1 all zeros, row 2 signed zeros and one value, row 3 values exactly at the E2M1
    midpoints of a block whose largest value is 6 (ties), and some very large values."""
    rows = []
    for r in range(m):
        if m > 3 and r == 1:
            rows.append([0] * k)
            continue
        if m > 3 and r == 2:
            row = [0x8000 if rng.random() < 0.5 else 0 for _ in range(k)]
            row[rng.randrange(k)] = bf16_bits_of(rng.uniform(-3, 3))
            rows.append(row)
            continue
        if m > 3 and r == 3:
            ties = [6.0, 0.25, 0.75, 1.25, 1.75, 2.5, 3.5, 5.0, -0.25, -0.75, -1.25, -1.75,
                    -2.5, -3.5, -5.0, -6.0]
            rows.append([bf16_bits_of(ties[i % 16] * 2.0 ** (i // 16 % 3 - 1)) for i in range(k)])
            continue
        rows.append([bf16_bits_of(rng.uniform(-1, 1) * 2.0 ** -rng.randint(0, spread)
                                  * (64.0 if rng.random() < 0.01 else 1.0))
                     for _ in range(k)])
    return rows


def random_weight(rng, n, k):
    packed = [[rng.randrange(256) for _ in range(k // 2)] for _ in range(n)]
    # Positive finite E4M3 scales, as a checkpoint's (bytes 0x01 to 0x7e).
    scales = [[rng.randrange(1, 0x7F) for _ in range(k // 16)] for _ in range(n)]
    return packed, scales


def f32(v):
    return torch.tensor([v], dtype=torch.float32)


def f32_bits(v):
    return f32(v).view(torch.int32).item() & 0xFFFFFFFF


def cases():
    rng = random.Random(6)
    out = []
    # (name, m, n, k, spread, input_scale, weight_scale_2): a checkpoint's scales are of this
    # order (Qwen3-8B-NVFP4: input_scale 1e-3 to 1e-1, weight_scale_2 1e-4 to 1e-3).
    for name, m, n, k, spread, s_in, s_w in (
        ("random", 6, 16, 256, 4, 0.0123, 0.00042),
        ("wide spread", 5, 8, 512, 24, 0.0031, 0.0011),
        ("large values", 4, 8, 128, 2, 0.00005, 0.0002),
        ("deep", 2, 8, 2048, 6, 0.071, 0.00017),
    ):
        x = random_x(rng, m, k, spread)
        packed, scales = random_weight(rng, n, k)
        out.append((name, m, n, k, x, f32(s_in).item(), packed, scales, f32(s_w).item()))
    return out


def compute(case):
    name, m, n, k, x, s_in, packed, scales, s_w = case
    x_t = torch.tensor([[b - 0x10000 if b >= 0x8000 else b for b in row] for row in x],
                       dtype=torch.int16).view(torch.bfloat16)
    p_t = torch.tensor(packed, dtype=torch.uint8)
    s_t = torch.tensor(scales, dtype=torch.uint8).view(torch.float8_e4m3fn)
    codes, a_scales = w4a4.quantize_rows(x_t, f32(s_in).reshape(()))
    a_packed = (codes[:, 0::2] | (codes[:, 1::2] << 4)).to(torch.uint8)
    y = w4a4.w4a4_matmul(x_t, p_t, s_t, f32(s_w).reshape(()), f32(s_in).reshape(()), "mma64",
                         ACCUMULATION)
    hexes = lambda t, d: "".join(f"{v & ((1 << 4 * d) - 1):0{d}x}" for v in t.flatten().tolist())
    return {
        "name": name, "m": m, "n": n, "k": k,
        "x": "".join(f"{b:04x}" for row in x for b in row),
        "input_scale": f"{f32_bits(s_in):08x}",
        "w": "".join(f"{b:02x}" for row in packed for b in row),
        "w_scales": "".join(f"{b:02x}" for row in scales for b in row),
        "weight_scale_2": f"{f32_bits(s_w):08x}",
        "a_packed": hexes(a_packed, 2),
        "a_scales": hexes(a_scales.view(torch.uint8), 2),
        "y": hexes(y.view(torch.int16), 4),
    }


def build():
    torch.set_num_threads(1)
    return {
        "generator": "oracle/w4a4_vectors.py",
        "w4a4_py_sha256": hashlib.sha256((HERE / "w4a4.py").read_bytes()).hexdigest(),
        "accumulation": ACCUMULATION,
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
        print("w4a4_vectors.json is current" if same else "w4a4_vectors.json differs")
        return 0 if same else 1
    OUT.write_text(text, encoding="utf-8")
    print(f"wrote {OUT}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
