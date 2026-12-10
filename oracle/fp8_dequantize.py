"""Dequantizes an FP8 checkpoint to BF16, in memory: the rule TorcLM's FP8 weights are held to.

    python fp8_dequantize.py --model <snapshot folder> [--hashes-out <file>] [--cross-check-transformers]

Two layouts are read, both with e4m3 weights for the seven projections of every layer (q, k, v,
o, gate, up, down) and everything else (embeddings, norms, `lm_head`) in BF16:

- `quant_method: fp8` (the model makers' block checkpoint): `<projection>.weight_scale_inv`, one
  scale per 128 x 128 block, `[out/128, in/128]`. Despite the name the value multiplies.
- `quant_method: modelopt`, `quant_algo: FP8` (a per-tensor checkpoint): `<projection>.weight_scale`,
  one FP32 scalar per matrix. Its `input_scale` (static activation scales for FP8 activations),
  `k_scale` and `v_scale` (KV cache scales) are dropped: the references keep BF16 activations and
  a BF16 KV cache.

Each weight is `(fp8.float() * scale.float()).to(torch.bfloat16)`: the e4m3 value widened to FP32
(exact), multiplied by its block's scale in FP32, rounded once to BF16 (to nearest, ties to
even). A BF16 scale makes the FP32 product exact, so that is one rounding of the true value; an
FP32 scale rounds the product to FP32 first, then to BF16, which is what the engine's kernels
compute (TorcLM's `torclm_reference::fp8::dequantize` is the same rule). transformers'
`dequantize=True` path computes the same (`Fp8Dequantize`: the weight and the scale as FP32, their
product cast to the model's dtype); `--cross-check-transformers` compares every projection with
it, bit for bit: through the loader when `accelerate` is installed, else by calling that
conversion on the stored tensors (the oracle image has no `accelerate`).

Refused, naming the tensor: a NaN byte (`0x7f` or `0xff`, which e4m3 has no other use for), an
FP8 tensor without its scale, a scale without its weight, a scale of the other layout, a grid of
the wrong shape, a scale that is not finite and positive, a quantization other than the two
above.

`--hashes-out <file>` writes `{tensor name: SHA-256 of its BF16 little-endian bytes}` for every
dequantized projection (`hashes_json`); `generate.py --dequantize-fp8` records the SHA-256 of
that same text as its manifest's `dequantized_sha256`. Nothing else is written: the BF16 copy is
never saved.
"""
import argparse, hashlib, inspect, json, sys
from pathlib import Path

import torch

BLOCK = 128
# Tensors of a per-tensor checkpoint that the references do not use (W8A8 and FP8 KV cache data).
DROPPED_SUFFIXES = (".input_scale", ".k_scale", ".v_scale")
SCALE_SUFFIX = {"block": ".weight_scale_inv", "tensor": ".weight_scale"}


class Fp8Error(ValueError):
    """A checkpoint this rule does not read, with the reason (naming the tensor or field)."""


def scheme(quantization_config):
    """`block` or `tensor` from a `quantization_config`; Fp8Error for anything else."""
    q = quantization_config
    if not isinstance(q, dict):
        raise Fp8Error("quantization_config must be a JSON object")
    method = q.get("quant_method")
    if method == "fp8":
        if q.get("fmt", "e4m3") != "e4m3":
            raise Fp8Error(f"quantization_config.fmt {q.get('fmt')!r}: only e4m3 is read")
        if list(q.get("weight_block_size") or []) != [BLOCK, BLOCK]:
            raise Fp8Error(f"quantization_config.weight_block_size {q.get('weight_block_size')!r}: "
                           f"only [{BLOCK}, {BLOCK}] is read")
        return "block"
    if method == "modelopt":
        if q.get("quant_algo") != "FP8":
            raise Fp8Error(f"quantization_config.quant_algo {q.get('quant_algo')!r}: only FP8 is read")
        if q.get("ignore", ["lm_head"]) != ["lm_head"]:
            raise Fp8Error(f"quantization_config.ignore {q.get('ignore')!r}: only [\"lm_head\"] is read")
        return "tensor"
    raise Fp8Error(f"quantization_config.quant_method {method!r}: only fp8 and modelopt FP8 are read")


def find_nan(fp8):
    """The (row, column) of the first NaN byte (`0x7f` or `0xff`) of an e4m3 matrix, or None."""
    bad = (fp8.view(torch.uint8) & 0x7F) == 0x7F
    if not bool(bad.any()):
        return None
    return tuple(int(i) for i in bad.nonzero()[0])


def dequantize_weight(name, fp8, scale, kind):
    """One projection, `[n, k]` e4m3 with its scale (`kind` `block`: `[n/128, k/128]`; `tensor`:
    one value), to BF16 by the rule above. Fp8Error names `name` when it refuses."""
    if fp8.dtype != torch.float8_e4m3fn or fp8.dim() != 2:
        raise Fp8Error(f"{name}: an e4m3 matrix is expected, not {fp8.dtype} {list(fp8.shape)}")
    at = find_nan(fp8)
    if at is not None:
        raise Fp8Error(f"{name}: a NaN byte at row {at[0]}, column {at[1]}")
    if not scale.dtype.is_floating_point:
        raise Fp8Error(f"{name}: a scale of dtype {scale.dtype}")
    s = scale.float()
    if not bool(torch.isfinite(s).all()) or not bool((s > 0).all()):
        raise Fp8Error(f"{name}: a scale that is not finite and positive")
    n, k = fp8.shape
    if kind == "block":
        grid = (n // BLOCK, k // BLOCK)
        if n % BLOCK or k % BLOCK or tuple(s.shape) != grid:
            raise Fp8Error(f"{name}: a scale grid of shape {list(s.shape)} for a [{n}, {k}] "
                           f"weight; expected {list(grid)} (one per {BLOCK} x {BLOCK} block)")
        s = s.repeat_interleave(BLOCK, dim=0).repeat_interleave(BLOCK, dim=1)
    else:
        if s.numel() != 1:
            raise Fp8Error(f"{name}: a per-tensor scale of shape {list(s.shape)}; one value expected")
        s = s.reshape(())
    return (fp8.float() * s).to(torch.bfloat16)


def _tensors(snapshot):
    """{tensor name: safetensors file} over the snapshot's `*.safetensors` files."""
    from safetensors import safe_open
    where = {}
    for path in sorted(Path(snapshot).glob("*.safetensors")):
        with safe_open(str(path), framework="pt") as f:
            for name in f.keys():
                if name in where:
                    raise Fp8Error(f"{name}: in two files")
                where[name] = path
    if not where:
        raise Fp8Error(f"{snapshot}: no *.safetensors file")
    return where


def dequantize_with_names(snapshot):
    """`dequantize`, and the sorted names of the projections it dequantized."""
    from safetensors import safe_open
    config = json.loads((Path(snapshot) / "config.json").read_text(encoding="utf-8"))
    if "quantization_config" not in config:
        raise Fp8Error("config.json has no quantization_config: not an FP8 checkpoint")
    kind = scheme(config.pop("quantization_config"))
    other = SCALE_SUFFIX["tensor" if kind == "block" else "block"]
    where = _tensors(snapshot)
    names = set(where)
    handles = {}

    def get(name):
        path = where[name]
        if path not in handles:
            handles[path] = safe_open(str(path), framework="pt")
        return handles[path].get_tensor(name)

    state, projections = {}, []
    for name in sorted(names):
        if name.endswith(other):
            raise Fp8Error(f"{name}: a scale of the other layout in a {kind}-scale checkpoint")
        if name.endswith(SCALE_SUFFIX[kind]):
            weight = name[: -len(SCALE_SUFFIX[kind])] + ".weight"
            if weight not in names:
                raise Fp8Error(f"{name}: a scale without its weight {weight}")
            continue
        if name.endswith(DROPPED_SUFFIXES):
            if kind != "tensor":
                raise Fp8Error(f"{name}: unexpected in a block-scale checkpoint")
            continue
        tensor = get(name)
        if tensor.dtype == torch.float8_e4m3fn:
            scale = name[: -len(".weight")] + SCALE_SUFFIX[kind] if name.endswith(".weight") else None
            if scale is None or scale not in names:
                raise Fp8Error(f"{name}: an FP8 tensor without its scale {scale or '(not a .weight)'}")
            state[name] = dequantize_weight(name, tensor, get(scale), kind)
            projections.append(name)
        elif tensor.dtype.is_floating_point and tensor.element_size() == 1:
            raise Fp8Error(f"{name}: {tensor.dtype} is not e4m3")
        else:
            state[name] = tensor
    if not projections:
        raise Fp8Error("no FP8 tensor in the checkpoint")
    return config, state, projections


def dequantize(snapshot):
    """The checkpoint's config without `quantization_config`, and its state dict with every FP8
    projection dequantized to BF16 (the other tensors as stored; the per-tensor checkpoint's
    `input_scale`, `k_scale`, `v_scale` dropped). Fp8Error when the checkpoint is refused."""
    config, state, _ = dequantize_with_names(snapshot)
    return config, state


def bf16_sha256(tensor):
    """SHA-256 of a BF16 tensor's bytes, little-endian, row-major."""
    import numpy as np
    assert tensor.dtype == torch.bfloat16
    bits = tensor.detach().to("cpu").contiguous().view(torch.int16).numpy()
    return hashlib.sha256(np.ascontiguousarray(bits, dtype="<i2").tobytes()).hexdigest()


def hashes_json(state, names):
    """The hashes file's text (bytes): `{name: bf16_sha256}` for `names`, sorted, one per line."""
    doc = {name: bf16_sha256(state[name]) for name in sorted(names)}
    return (json.dumps(doc, indent=1, sort_keys=True) + "\n").encode("utf-8")


def has_dequantize_option():
    """True when the installed transformers' FineGrainedFP8Config takes `dequantize`."""
    from transformers import FineGrainedFP8Config
    return "dequantize" in inspect.signature(FineGrainedFP8Config.__init__).parameters


def has_accelerate():
    """True when `accelerate` is installed: transformers' FP8 loader requires it."""
    import importlib.util
    return importlib.util.find_spec("accelerate") is not None


def transformers_dequantized(snapshot, projections, route):
    """{name: BF16 tensor} for `projections` of the block checkpoint, as transformers'
    `dequantize=True` gives them. `route` `load`: the checkpoint loaded with
    `FineGrainedFP8Config(dequantize=True)` on the CPU (needs `accelerate`). `route` `op`: the
    conversion that load applies to each weight and its `weight_scale_inv` (`Fp8Dequantize`,
    its `convert`), called on the stored tensors without the loader."""
    if route == "load":
        from transformers import AutoModelForCausalLM, FineGrainedFP8Config
        model = AutoModelForCausalLM.from_pretrained(
            Path(snapshot), quantization_config=FineGrainedFP8Config(dequantize=True),
            dtype=torch.bfloat16)
        theirs = model.state_dict()
        return {name: theirs.get(name) for name in projections}
    from safetensors import safe_open
    from transformers.integrations.finegrained_fp8 import Fp8Dequantize
    where = _tensors(snapshot)
    op, out = Fp8Dequantize(None), {}
    for name in projections:
        scale = name + "_scale_inv"
        with safe_open(str(where[name]), framework="pt") as f:
            weight = f.get_tensor(name)
        with safe_open(str(where[scale]), framework="pt") as f:
            s = f.get_tensor(scale)
        out[name] = op.convert({"weight": weight, "weight_scale_inv": s},
                               full_layer_name=name)[name]
    return out


def cross_check_transformers(snapshot, state, projections, route):
    """Compares every projection of `state` with `transformers_dequantized` (`route`), bit for
    bit. Returns the names that differ (empty: all identical)."""
    theirs = transformers_dequantized(snapshot, projections, route)
    differ = []
    for name in projections:
        t = theirs.get(name)
        if t is None or t.dtype != torch.bfloat16 or not torch.equal(
                t.view(torch.int16), state[name].view(torch.int16)):
            differ.append(name)
    return differ


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--model", required=True, help="snapshot folder of an FP8 checkpoint")
    ap.add_argument("--hashes-out", metavar="FILE", help="write the dequantized projections' SHA-256")
    ap.add_argument("--cross-check-transformers", action="store_true",
                    help="compare every projection with transformers' dequantize=True (block checkpoint)")
    args = ap.parse_args(argv)
    if args.hashes_out and Path(args.hashes_out).exists():
        sys.exit(f"{args.hashes_out} exists: not overwriting")
    try:
        config, state, projections = dequantize_with_names(Path(args.model))
    except Fp8Error as e:
        sys.exit(f"refused: {e}")
    except OSError as e:
        sys.exit(f"{args.model}: {e}")
    print(f"{len(projections)} projections dequantized to BF16, no NaN byte; "
          f"{len(state) - len(projections)} other tensors as stored", flush=True)
    if args.hashes_out:
        text = hashes_json(state, projections)
        with open(args.hashes_out, "xb") as f:
            f.write(text)
        print(f"wrote {args.hashes_out} (sha256 {hashlib.sha256(text).hexdigest()})", flush=True)
    if args.cross_check_transformers:
        raw = json.loads((Path(args.model) / "config.json").read_text(encoding="utf-8"))
        if scheme(raw["quantization_config"]) != "block":
            sys.exit("--cross-check-transformers: transformers reads the block checkpoint only "
                     "(it has no modelopt quantizer)")
        if not has_dequantize_option():
            print("--cross-check-transformers: this transformers' FineGrainedFP8Config has no "
                  "`dequantize` option; the fallback is the reading of `_dequantize_fp8_weight` "
                  "recorded in oracle/README.md", file=sys.stderr)
            sys.exit(2)
        # The image has no `accelerate`, which the loader requires: then the conversion the loader
        # applies is called directly on the stored tensors (oracle/README.md says why).
        route = "load" if has_accelerate() else "op"
        what = {"load": "FineGrainedFP8Config(dequantize=True), the checkpoint loaded",
                "op": "Fp8Dequantize.convert, the conversion dequantize=True loads with "
                      "(no accelerate here for the loader)"}[route]
        differ = cross_check_transformers(Path(args.model), state, projections, route)
        if differ:
            sys.exit(f"{len(differ)} of {len(projections)} projections differ from transformers' "
                     f"{what}, first {differ[0]}")
        print(f"all {len(projections)} projections identical to transformers' {what}, bit for bit",
              flush=True)


if __name__ == "__main__":
    main()
