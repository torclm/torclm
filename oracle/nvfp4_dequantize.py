"""Dequantizes an NVFP4 checkpoint to BF16, in memory: the rule TorcLM's NVFP4 weights are held to.

    python nvfp4_dequantize.py --model <snapshot folder> [--hashes-out <file>]
                               [--cross-check-modelopt <nvfp4_tensor.py>]

The layout read is ModelOpt's (`quant_method: modelopt`, `quant_algo: NVFP4`, NVIDIA's
`nvidia/Qwen3-*-NVFP4` files). Each of the seven projections of every layer (q, k, v, o, gate,
up, down) is stored as

- `<projection>.weight`: U8 `[out, in/2]`, two E2M1 values a byte, the first in the low nibble;
- `<projection>.weight_scale`: E4M3 `[out, in/16]`, one block scale per 16 values along `in`;
- `<projection>.weight_scale_2`: one FP32 value, the global scale;
- `<projection>.input_scale`: one FP32 value, the static activation scale (W4A4 only; dropped here,
  read by `w4a4.py`);

and `k_proj.k_scale`, `v_proj.v_scale` (KV cache scales) are dropped: the engine computes its own.
Everything else (embeddings, norms, `lm_head`) is BF16 and kept as stored.

**The rule** (ModelOpt's `NVFP4QTensor.dequantize`, the non-fast path, Model-Optimizer
`3f0dba668941`): `per_block = fp32(scale_e4m3) * weight_scale_2` (one FP32 rounding), then
`e2m1 * per_block` in FP32 (a second), then one rounding to BF16 (to nearest, ties to even). The
E2M1 table is ModelOpt's: code 8 (the format's -0) reads as +0, so no weight is -0. TorcLM's
`torclm_model::nvfp4::dequantize_reference` is the same rule (its fixture is checked here, by
`test_nvfp4_dequantize.py`).

Refused, naming the tensor or field: a `quantization_config` the engine's loader refuses (the same
fields and values: one group, weights and inputs 4-bit floats in groups of 16, static, `targets`
`["Linear"]`, `ignore` exactly `["lm_head"]`, an optional static 8-bit float KV scheme); a packed
weight, block scale or global scale missing or of the wrong dtype or shape; a NaN or negative
block scale (-0 is accepted, as ModelOpt reads it); a global or input scale that is not finite and
positive; fused partners (q, k, v; gate, up) whose `weight_scale_2` or `input_scale` differ (the
engine keeps one per fused region); a U8 or E4M3 tensor that is not a projection's.

`--hashes-out <file>` writes `{tensor name: SHA-256 of its BF16 little-endian bytes}` for every
dequantized projection (`fp8_dequantize.hashes_json`, the same file shape as the FP8
checkpoints'); `generate.py --dequantize-nvfp4` records the SHA-256 of that text as its manifest's
`dequantized_sha256`. Nothing else is written: the BF16 copy is never saved.

`--cross-check-modelopt <file>` compares every projection with ModelOpt's own code: `<file>` is
`modelopt/torch/quantization/qtensor/nvfp4_tensor.py` at the pin (fetched beside the run, never
committed here; its SHA-256 must be `MODELOPT_SHA256`). transformers cannot load pre-quantized
NVFP4 files, and the oracle image has no ModelOpt and no network, so the file is executed as it
is, its four package-relative imports (`fp4_compatible`, `BaseQuantizedTensor`, the `reduce_*`
helpers and the numeric constants) given by `modelopt_module`, none of which `dequantize` calls
(the base class only stores the packed data and the shape). Every projection must be bit for bit
`NVFP4QTensor(shape, bf16, packed).dequantize(dtype=bf16, fast=False, scale=..., double_scale=...,
block_sizes={-1: 16})`.
"""
import argparse, hashlib, json, re, sys, types
from pathlib import Path

import torch

GROUP = 16
# ModelOpt's `e2m1_values` (code 8, the format's -0, reads as +0).
E2M1 = (0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0, 0.0, -0.5, -1.0, -1.5, -2.0, -3.0, -4.0, -6.0)
# ModelOpt's nvfp4_tensor.py at the pin the design names (Model-Optimizer 3f0dba668941).
MODELOPT_COMMIT = "3f0dba668941fd674db1f7b4c708453c547a93d3"
MODELOPT_SHA256 = "471ccaba79b27b9df0dc52b65a98430657d4e69e9cec7487470ff80edd4f846c"
# The projections of a layer and their fused regions (the engine's `qkv`, `gate_up`).
PROJECTION = re.compile(r"^(.*\.)(self_attn\.(q|k|v|o)_proj|mlp\.(gate|up|down)_proj)$")
FUSED = {"q": "qkv", "k": "qkv", "v": "qkv", "gate": "gate_up", "up": "gate_up"}
DROPPED_SUFFIXES = (".k_scale", ".v_scale")


class Nvfp4Error(ValueError):
    """A checkpoint this rule does not read, with the reason (naming the tensor or field)."""


def _refuse(path, value, reads):
    raise Nvfp4Error(f"{path} {json.dumps(value)}: only {reads} is read")


def _object(value, path):
    if not isinstance(value, dict):
        _refuse(path, value, "an object")
    return value


def _only(q, path, known):
    """Refuses a key outside `known` whose value is not null (the engine loader's rule)."""
    for key, value in q.items():
        if value is not None and key not in known:
            raise Nvfp4Error(f"{path}.{key} {json.dumps(value)}: a key the engine does not read")


def _equals(q, path, key, want):
    if key not in q or q[key] != want or type(q[key]) is not type(want):
        _refuse(f"{path}.{key}", q.get(key, "missing"), json.dumps(want))


def check_config(quantization_config):
    """Accepts what the engine's loader accepts for NVFP4 (`torclm_model::quant`), field by field;
    Nvfp4Error otherwise. compressed-tensors (Red Hat's NVFP4 files) is refused with its format."""
    path = "quantization_config"
    q = _object(quantization_config, path)
    if q.get("quant_method") == "compressed-tensors":
        raise Nvfp4Error(f"{path}.quant_method \"compressed-tensors\" (format "
                         f"{json.dumps(q.get('format'))}): only ModelOpt's NVFP4 layout is read")
    _equals(q, path, "quant_method", "modelopt")
    _only(q, path, ("quant_method", "quant_algo", "config_groups", "ignore", "kv_cache_scheme",
                    "producer"))
    _equals(q, path, "quant_algo", "NVFP4")
    groups = _object(q.get("config_groups"), f"{path}.config_groups")
    if len(groups) != 1:
        _refuse(f"{path}.config_groups", groups, "exactly one group")
    for name, group in groups.items():
        gpath = f"{path}.config_groups.{name}"
        _only(_object(group, gpath), gpath, ("weights", "input_activations", "targets"))
        for part in ("weights", "input_activations"):
            s = _object(group.get(part), f"{gpath}.{part}")
            _only(s, f"{gpath}.{part}", ("num_bits", "type", "group_size", "dynamic"))
            _equals(s, f"{gpath}.{part}", "num_bits", 4)
            _equals(s, f"{gpath}.{part}", "type", "float")
            _equals(s, f"{gpath}.{part}", "group_size", GROUP)
            _equals(s, f"{gpath}.{part}", "dynamic", False)
        _equals(group, gpath, "targets", ["Linear"])
    _equals(q, path, "ignore", ["lm_head"])
    kv = q.get("kv_cache_scheme")
    if kv is not None:
        kpath = f"{path}.kv_cache_scheme"
        _only(_object(kv, kpath), kpath, ("num_bits", "type", "dynamic"))
        _equals(kv, kpath, "num_bits", 8)
        _equals(kv, kpath, "type", "float")
        _equals(kv, kpath, "dynamic", False)


def e2m1_table(device="cpu"):
    return torch.tensor(E2M1, dtype=torch.float32, device=device)


def unpack(packed):
    """`[n, k/2]` U8 to `[n, k]` FP32 E2M1 values (the low nibble first; code 8 reads +0)."""
    codes = torch.stack((packed & 0x0F, packed >> 4), dim=-1).reshape(packed.shape[0], -1)
    return e2m1_table(packed.device)[codes.long()]


def check_block_scales(name, scale):
    """Refuses a NaN (0x7f, 0xff) or negative (sign bit set, other than -0, 0x80) block scale,
    naming the first one (row, block)."""
    bits = scale.view(torch.uint8)
    bad = ((bits & 0x7F) == 0x7F) | (((bits & 0x80) != 0) & (bits != 0x80))
    if bool(bad.any()):
        r, b = (int(i) for i in bad.nonzero()[0])
        raise Nvfp4Error(f"{name}: block scale 0x{int(bits[r, b]):02x} at row {r}, block {b} "
                         "(NaN or negative)")


def scalar(name, t):
    """A positive finite FP32 scalar (shape `[]` or `[1]`) as a 0-d FP32 tensor."""
    if t.dtype != torch.float32 or t.numel() != 1 or t.dim() > 1:
        raise Nvfp4Error(f"{name}: one FP32 value expected, not {t.dtype} {list(t.shape)}")
    v = t.reshape(())
    if not bool(torch.isfinite(v)) or not bool(v > 0):
        raise Nvfp4Error(f"{name}: {float(v)!r} is not finite and positive")
    return v


def dequantize_weight(name, packed, scale, global_scale):
    """One projection: `[n, k/2]` U8, `[n, k/16]` E4M3 and a 0-d FP32 global scale to `[n, k]`
    BF16 by the rule above. Nvfp4Error names `name` when it refuses."""
    if packed.dtype != torch.uint8 or packed.dim() != 2:
        raise Nvfp4Error(f"{name}: a U8 matrix is expected, not {packed.dtype} {list(packed.shape)}")
    n, half = packed.shape
    k = 2 * half
    if scale.dtype != torch.float8_e4m3fn or tuple(scale.shape) != (n, k // GROUP) or k % GROUP:
        raise Nvfp4Error(f"{name}: block scales {scale.dtype} {list(scale.shape)} for a "
                         f"[{n}, {k}] weight; expected float8_e4m3fn [{n}, {k // GROUP}]")
    check_block_scales(name, scale)
    per_block = scale.to(torch.float32) * global_scale  # one FP32 rounding
    values = unpack(packed).view(n, k // GROUP, GROUP) * per_block.unsqueeze(-1)  # a second
    return values.reshape(n, k).to(torch.bfloat16)


def _tensors(snapshot):
    """{tensor name: safetensors file} over the snapshot's `*.safetensors` files."""
    from safetensors import safe_open
    where = {}
    for path in sorted(Path(snapshot).glob("*.safetensors")):
        with safe_open(str(path), framework="pt") as f:
            for name in f.keys():
                if name in where:
                    raise Nvfp4Error(f"{name}: in two files")
                where[name] = path
    if not where:
        raise Nvfp4Error(f"{snapshot}: no *.safetensors file")
    return where


class _Reader:
    def __init__(self, snapshot):
        self.where = _tensors(snapshot)
        self.handles = {}

    def get(self, name):
        from safetensors import safe_open
        path = self.where[name]
        if path not in self.handles:
            self.handles[path] = safe_open(str(path), framework="pt")
        return self.handles[path].get_tensor(name)


def _projections(names):
    """{projection prefix (without `.weight`): its letter} over the tensor names."""
    out = {}
    for name in names:
        if name.endswith(".weight"):
            m = PROJECTION.match(name[: -len(".weight")])
            if m:
                out[name[: -len(".weight")]] = m.group(3) or m.group(4)
    return out


def _region(prefix, letter):
    """The fused region a projection belongs to (`<layer>.qkv`, `<layer>.gate_up`), or None."""
    fused = FUSED.get(letter)
    return None if fused is None else PROJECTION.match(prefix).group(1) + fused


def read_projections(snapshot):
    """The checkpoint's config (without `quantization_config`), a reader, the projections
    (`{prefix: (global scale, input scale)}`, scalars checked and fused partners equal) and
    every other tensor name. Nvfp4Error when the checkpoint is refused."""
    config = json.loads((Path(snapshot) / "config.json").read_text(encoding="utf-8"))
    if "quantization_config" not in config:
        raise Nvfp4Error("config.json has no quantization_config: not an NVFP4 checkpoint")
    check_config(config.pop("quantization_config"))
    reader = _Reader(snapshot)
    names = set(reader.where)
    projections = _projections(names)
    if not projections:
        raise Nvfp4Error("no projection in the checkpoint")
    owned = set()
    scalars, regions = {}, {}
    for prefix, letter in sorted(projections.items()):
        for suffix in (".weight_scale", ".weight_scale_2", ".input_scale"):
            if prefix + suffix not in names:
                raise Nvfp4Error(f"{prefix}.weight: an NVFP4 projection without {prefix}{suffix}")
        owned |= {prefix + s for s in (".weight", ".weight_scale", ".weight_scale_2", ".input_scale")}
        g = scalar(prefix + ".weight_scale_2", reader.get(prefix + ".weight_scale_2"))
        a = scalar(prefix + ".input_scale", reader.get(prefix + ".input_scale"))
        scalars[prefix] = (g, a)
        region = _region(prefix, letter)
        if region is not None:
            regions.setdefault(region, []).append(prefix)
    for region, members in sorted(regions.items()):
        first = members[0]
        for other in members[1:]:
            for i, what in ((0, "weight_scale_2"), (1, "input_scale")):
                x, y = scalars[first][i], scalars[other][i]
                if x.view(torch.int32) != y.view(torch.int32):
                    raise Nvfp4Error(f"{other}.{what} {float(y)!r} differs from {first}.{what} "
                                     f"{float(x)!r}: the fused region {region} keeps one")
    others = sorted(names - owned)
    return config, reader, scalars, others


def dequantize_with_names(snapshot):
    """`(config, state, projection weight names)`: the config without `quantization_config`, the
    state dict with every projection dequantized to BF16 and every other tensor as stored (the
    scalars and the KV cache scales dropped). Nvfp4Error when the checkpoint is refused."""
    config, reader, scalars, others = read_projections(snapshot)
    state, names = {}, []
    for prefix, (g, _) in sorted(scalars.items()):
        name = prefix + ".weight"
        state[name] = dequantize_weight(name, reader.get(name), reader.get(prefix + ".weight_scale"), g)
        names.append(name)
    for name in others:
        if name.endswith(DROPPED_SUFFIXES):
            continue
        t = reader.get(name)
        if t.element_size() == 1:
            raise Nvfp4Error(f"{name}: {t.dtype} is not a projection's (embeddings, norms and "
                             "lm_head stay BF16)")
        state[name] = t
    return config, state, names


def load_nvfp4(snapshot):
    """{projection weight name: (packed U8, block scales E4M3, global FP32, input scale FP32)} as
    stored, checked as `read_projections` checks them (W4A4's `w4a4.py` reads the codes)."""
    _, reader, scalars, _ = read_projections(snapshot)
    out = {}
    for prefix, (g, a) in sorted(scalars.items()):
        packed, scale = reader.get(prefix + ".weight"), reader.get(prefix + ".weight_scale")
        dequantize_weight(prefix, packed[:1], scale[:1], g)  # shape and scale checks only
        check_block_scales(prefix + ".weight_scale", scale)
        out[prefix + ".weight"] = (packed, scale, g, a)
    return out


def modelopt_module(path, helpers=None):
    """ModelOpt's `nvfp4_tensor.py` (at `path`, SHA-256 `MODELOPT_SHA256`) as a module, its
    package-relative imports given by stand-ins none of which `dequantize` calls. `helpers`
    (`{name: function}`) replaces the `reduce_*` stand-ins, for `quantize` in the tests."""
    source = Path(path).read_bytes()
    digest = hashlib.sha256(source).hexdigest()
    if digest != MODELOPT_SHA256:
        raise Nvfp4Error(f"{path}: sha256 {digest}, not ModelOpt's nvfp4_tensor.py at "
                         f"{MODELOPT_COMMIT} ({MODELOPT_SHA256})")
    root = "modelopt_pin"
    pkgs = {}
    for name in (root, f"{root}.backends", f"{root}.backends.utils", f"{root}.qtensor",
                 f"{root}.qtensor.base_qtensor", f"{root}.utils", f"{root}.utils.numeric_utils"):
        pkgs[name] = types.ModuleType(name)
        pkgs[name].__path__ = []

    class BaseQuantizedTensor:  # ModelOpt's base stores these two; dequantize reads nothing else
        def __init__(self, original_shape, original_dtype, quantized_data):
            self.metadata = {"shape": original_shape, "dtype": original_dtype}
            self._quantized_data = quantized_data

    def unused(*_a, **_k):
        raise AssertionError("not on the dequantize path")

    pkgs[f"{root}.backends.utils"].fp4_compatible = unused
    pkgs[f"{root}.qtensor.base_qtensor"].BaseQuantizedTensor = BaseQuantizedTensor
    for f in ("reduce_amax", "reduce_block_amax", "reduce_block_padding"):
        setattr(pkgs[f"{root}.utils"], f, (helpers or {}).get(f, unused))
    numeric = pkgs[f"{root}.utils.numeric_utils"]
    numeric.E2M1_MAX, numeric.E4M3_MAX, numeric.fp8_max_for_normalization = 6.0, 448.0, 448.0
    saved = {k: sys.modules.get(k) for k in pkgs}
    sys.modules.update(pkgs)
    try:
        module = types.ModuleType(f"{root}.qtensor.nvfp4_tensor")
        module.__package__ = f"{root}.qtensor"
        exec(compile(source, str(path), "exec"), module.__dict__)
    finally:
        for k, v in saved.items():
            if v is None:
                sys.modules.pop(k, None)
            else:
                sys.modules[k] = v
    return module


def cross_check_modelopt(snapshot, state, names, modelopt_file):
    """Compares every projection of `state` with ModelOpt's `dequantize` (non-fast path) on the
    stored tensors, bit for bit. Returns `(names that differ, elements compared)`."""
    module = modelopt_module(modelopt_file)
    _, reader, scalars, _ = read_projections(snapshot)
    differ, count = [], 0
    for name in names:
        prefix = name[: -len(".weight")]
        packed, scale = reader.get(name), reader.get(prefix + ".weight_scale")
        g = reader.get(prefix + ".weight_scale_2")
        shape = torch.Size((packed.shape[0], 2 * packed.shape[1]))
        q = module.NVFP4QTensor(shape, torch.bfloat16, packed)
        theirs = q.dequantize(dtype=torch.bfloat16, fast=False, scale=scale, double_scale=g,
                              block_sizes={-1: GROUP})
        ours = state[name]
        count += ours.numel()
        if theirs.dtype != torch.bfloat16 or theirs.shape != ours.shape or not torch.equal(
                theirs.view(torch.int16), ours.view(torch.int16)):
            differ.append(name)
    return differ, count


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--model", required=True, help="snapshot folder of an NVFP4 checkpoint")
    ap.add_argument("--hashes-out", metavar="FILE", help="write the dequantized projections' SHA-256")
    ap.add_argument("--cross-check-modelopt", metavar="FILE",
                    help="ModelOpt's nvfp4_tensor.py at the pin: compare every projection with it")
    args = ap.parse_args(argv)
    if args.hashes_out and Path(args.hashes_out).exists():
        sys.exit(f"{args.hashes_out} exists: not overwriting")
    sys.path.insert(0, str(Path(__file__).resolve().parent))
    import fp8_dequantize
    try:
        _, state, names = dequantize_with_names(Path(args.model))
    except Nvfp4Error as e:
        sys.exit(f"refused: {e}")
    except OSError as e:
        sys.exit(f"{args.model}: {e}")
    print(f"{len(names)} projections dequantized to BF16, block scales checked, fused global and "
          f"input scales equal; {len(state) - len(names)} other tensors as stored", flush=True)
    if args.hashes_out:
        text = fp8_dequantize.hashes_json(state, names)
        with open(args.hashes_out, "xb") as f:
            f.write(text)
        print(f"wrote {args.hashes_out} (sha256 {hashlib.sha256(text).hexdigest()})", flush=True)
    if args.cross_check_modelopt:
        try:
            differ, count = cross_check_modelopt(Path(args.model), state, names,
                                                 args.cross_check_modelopt)
        except Nvfp4Error as e:
            sys.exit(f"--cross-check-modelopt: {e}")
        if differ:
            sys.exit(f"{len(differ)} of {len(names)} projections differ from ModelOpt's "
                     f"NVFP4QTensor.dequantize at {MODELOPT_COMMIT}, first {differ[0]}")
        print(f"all {len(names)} projections ({count} values) identical to ModelOpt's "
              f"NVFP4QTensor.dequantize (fast=False) at {MODELOPT_COMMIT}, bit for bit", flush=True)


if __name__ == "__main__":
    main()
