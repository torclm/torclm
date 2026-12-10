"""fp8_dequantize.py on the CPU (needs torch; skipped without it): the rule on small tensors, the
refusals, and a tiny synthetic checkpoint end to end, against transformers' own `dequantize=True`
when transformers is installed. `python3 -m unittest discover -s oracle`.
"""
import hashlib, json, math, struct, tempfile, unittest
from pathlib import Path

try:
    import torch
except ImportError:  # the argument tests run without torch; these need it
    torch = None

if torch is not None:
    import fp8_dequantize as fd


def bf16_bits(x):
    """The BF16 bits of a float64 `x`, rounded to nearest even (by hand, from its FP32 bits after
    an exact conversion: `x` must be an FP32 value)."""
    (u,) = struct.unpack("<I", struct.pack("<f", x))
    assert struct.unpack("<f", struct.pack("<I", u))[0] == x, "not an FP32 value"
    upper, lower = u >> 16, u & 0xFFFF
    if lower > 0x8000 or (lower == 0x8000 and upper & 1):
        upper += 1
    return upper


def e4m3(byte):
    """The e4m3 format's value of `byte` (None for the NaN codes 0x7f, 0xff)."""
    sign = -1.0 if byte & 0x80 else 1.0
    e, m = (byte >> 3) & 0xF, byte & 7
    if e == 15 and m == 7:
        return None
    if e == 0:
        return sign * 2.0 ** -6 * m / 8
    return sign * 2.0 ** (e - 7) * (1 + m / 8)


def fp8(values):
    """An e4m3 tensor from a nested list of bytes."""
    return torch.tensor(values, dtype=torch.uint8).view(torch.float8_e4m3fn)


@unittest.skipIf(torch is None, "needs torch")
class Rule(unittest.TestCase):
    def test_block_scales_expand_per_128(self):
        # 256 x 256 with a byte that depends on the place ((row + column) mod 0x70: finite,
        # positive codes), four power-of-two block scales (exact products): every value is its
        # own byte times its own block's scale, so a block boundary off by one row or column,
        # a transposed grid or a misplaced value fails somewhere.
        rows = [[(r + c) % 0x70 for c in range(256)] for r in range(256)]
        w = fp8(rows)
        grid = [[2.0 ** -1, 2.0 ** -2], [2.0 ** -3, 2.0 ** -4]]
        out = fd.dequantize_weight("w", w, torch.tensor(grid, dtype=torch.bfloat16), "block")
        self.assertEqual(out.dtype, torch.bfloat16)
        got = out.float().tolist()
        for r in range(256):
            for c in range(256):
                want = e4m3(rows[r][c]) * grid[r // 128][c // 128]
                if got[r][c] != want:
                    self.fail(f"row {r}, column {c}: {got[r][c]} != {want}")

    def test_per_tensor_scale(self):
        w = fp8([[0x48, 0x38], [0xC8, 0x00]] * 64)  # 4.0, 1.0, -4.0, 0
        w = torch.cat([w] * 64, dim=1)               # [128, 128]
        out = fd.dequantize_weight("w", w, torch.tensor(0.125, dtype=torch.float32), "tensor")
        self.assertEqual(out[0, :2].tolist(), [0.5, 0.125])
        self.assertEqual(out[1, :2].tolist(), [-0.5, 0.0])
        # A scalar of shape [1] is the same one value; two values are refused.
        out1 = fd.dequantize_weight("w", w, torch.tensor([0.125]), "tensor")
        self.assertTrue(torch.equal(out, out1))
        with self.assertRaises(fd.Fp8Error):
            fd.dequantize_weight("w", w, torch.tensor([0.125, 0.25]), "tensor")

    def test_all_codes_match_the_format(self):
        codes = torch.arange(256, dtype=torch.uint8).view(torch.float8_e4m3fn).float().tolist()
        for byte in range(256):
            want = e4m3(byte)
            if want is None:
                self.assertTrue(math.isnan(codes[byte]), hex(byte))
            else:
                self.assertEqual(codes[byte], want, hex(byte))
        self.assertEqual(codes[0x7E], 448.0)
        self.assertEqual(codes[0xFE], -448.0)
        self.assertEqual(codes[0x01], 2.0 ** -9)
        self.assertEqual(math.copysign(1.0, codes[0x80]), -1.0)  # -0
        # The 254 finite codes, times a scale of 1, come back exactly (every e4m3 value is a
        # BF16 value).
        finite = [b for b in range(256) if b not in (0x7F, 0xFF)]
        w = fp8([finite + [0, 0]] * 128)  # [128, 256]
        out = fd.dequantize_weight("w", w, torch.ones(1, 2, dtype=torch.bfloat16), "block")
        for byte, value in zip(finite, out[0].float().tolist()):
            self.assertEqual(value, e4m3(byte), hex(byte))

    def test_nan_byte_refused(self):
        for nan in (0x7F, 0xFF):
            rows = [[0x38] * 128 for _ in range(128)]
            rows[5][77] = nan
            with self.assertRaises(fd.Fp8Error) as e:
                fd.dequantize_weight("model.layers.0.mlp.up_proj.weight", fp8(rows),
                                     torch.ones(1, 1), "block")
            self.assertIn("row 5, column 77", str(e.exception))
            self.assertIn("up_proj", str(e.exception))

    def test_wrong_grid_refused(self):
        w = fp8([[0x38] * 256] * 128)
        for grid in ((2, 1), (1, 1), (1, 3), (2,)):
            with self.assertRaises(fd.Fp8Error) as e:
                fd.dequantize_weight("q", w, torch.ones(*grid), "block")
            self.assertIn("expected [1, 2]", str(e.exception))
        with self.assertRaises(fd.Fp8Error):  # not whole blocks
            fd.dequantize_weight("q", fp8([[0x38] * 128] * 64), torch.ones(1, 1), "block")
        for bad in (0.0, -1.0, float("inf"), float("nan")):
            with self.assertRaises(fd.Fp8Error):
                fd.dequantize_weight("q", w, torch.full((1, 2), bad), "block")

    def test_one_rounding_to_bf16(self):
        # 1.125 (0x39) times a BF16 scale: the FP32 product is exact, so BF16 rounds the true
        # value once. The cases of the engine's `dequantize_rounds_once_to_nearest_even`.
        cases = [
            (1.03125, 0x3F94),    # 1.16015625, halfway between 0x3f94 and 0x3f95: to even
            (1.09375, 0x3F9E),    # 1.23046875, halfway between 0x3f9d and 0x3f9e: to even
            (1.0234375, 0x3F93),  # 1.1513671875, three eighths of a step above 0x3f93: down
        ]
        w = fp8([[0x39] + [0] * 127] * 128)
        for scale, want in cases:
            s = torch.tensor([[scale]], dtype=torch.bfloat16)
            out = fd.dequantize_weight("w", w, s, "block")
            self.assertEqual(out[0, 0].view(torch.int16).item() & 0xFFFF, want, scale)
            self.assertEqual(bf16_bits(1.125 * scale), want)
        # An FP32 scale (the per-tensor checkpoint): the FP32 product first, then BF16. 1.125 x
        # 0x3f815555 lies just under a BF16 halfway point; one rounding of the true product
        # gives 0x3f91, the FP32 product lands on the halfway point and goes to the even 0x3f92.
        (scale,) = struct.unpack("<f", struct.pack("<I", 0x3F815555))
        out = fd.dequantize_weight("w", w, torch.tensor(scale, dtype=torch.float32), "tensor")
        self.assertEqual(out[0, 0].view(torch.int16).item() & 0xFFFF, 0x3F92)


def write_snapshot(folder, kind, edit=None, layers=1, hidden=256, inter=384):
    """A tiny Qwen3 FP8 checkpoint in `folder` (config.json, model.safetensors): random FP8
    projections with their scales, BF16 elsewhere. `edit(tensors)` changes the tensors first."""
    from safetensors.torch import save_file
    gen = torch.Generator().manual_seed(0)
    heads, kv, dim, vocab = 2, 1, 128, 512
    config = {
        "architectures": ["Qwen3ForCausalLM"], "model_type": "qwen3", "hidden_size": hidden,
        "intermediate_size": inter, "num_hidden_layers": layers, "num_attention_heads": heads,
        "num_key_value_heads": kv, "head_dim": dim, "vocab_size": vocab, "rms_norm_eps": 1e-6,
        "max_position_embeddings": 4096, "rope_theta": 1000000.0, "tie_word_embeddings": False,
        "torch_dtype": "bfloat16", "bos_token_id": 1, "eos_token_id": 2, "hidden_act": "silu",
        "attention_bias": False, "attention_dropout": 0.0,
    }
    if kind == "block":
        config["quantization_config"] = {"activation_scheme": "dynamic", "fmt": "e4m3",
                                         "quant_method": "fp8", "weight_block_size": [128, 128]}
    else:
        fp8_static = {"dynamic": False, "num_bits": 8, "type": "float"}
        config["quantization_config"] = {
            "config_groups": {"group_0": {"input_activations": dict(fp8_static),
                                          "weights": dict(fp8_static), "targets": ["Linear"]}},
            "ignore": ["lm_head"], "quant_algo": "FP8", "kv_cache_scheme": dict(fp8_static),
            "producer": {"name": "modelopt", "version": "0.35.0"}, "quant_method": "modelopt"}

    def bf16(*shape):
        return (torch.randn(*shape, generator=gen) * 0.05).to(torch.bfloat16)

    def fp8_random(n, k):
        b = torch.randint(0, 256, (n, k), generator=gen, dtype=torch.int32).to(torch.uint8)
        b[(b & 0x7F) == 0x7F] = 0x38  # no NaN code
        return b.view(torch.float8_e4m3fn)

    t = {"model.embed_tokens.weight": bf16(vocab, hidden), "lm_head.weight": bf16(vocab, hidden),
         "model.norm.weight": bf16(hidden)}
    shapes = {"self_attn.q_proj": (heads * dim, hidden), "self_attn.k_proj": (kv * dim, hidden),
              "self_attn.v_proj": (kv * dim, hidden), "self_attn.o_proj": (hidden, heads * dim),
              "mlp.gate_proj": (inter, hidden), "mlp.up_proj": (inter, hidden),
              "mlp.down_proj": (hidden, inter)}
    for i in range(layers):
        p = f"model.layers.{i}."
        for norm in ("input_layernorm", "post_attention_layernorm"):
            t[p + norm + ".weight"] = bf16(hidden)
        for norm in ("self_attn.q_norm", "self_attn.k_norm"):
            t[p + norm + ".weight"] = bf16(dim)
        for proj, (n, k) in shapes.items():
            t[p + proj + ".weight"] = fp8_random(n, k)
            if kind == "block":
                s = torch.rand(n // 128, k // 128, generator=gen) * 0.01 + 0.001
                t[p + proj + ".weight_scale_inv"] = s.to(torch.bfloat16)
            else:
                t[p + proj + ".weight_scale"] = torch.tensor(0.00123 + 0.0001 * len(proj))
                t[p + proj + ".input_scale"] = torch.tensor(0.5)
        if kind == "tensor":
            t[p + "self_attn.k_proj.k_scale"] = torch.tensor(1.0)
            t[p + "self_attn.v_proj.v_scale"] = torch.tensor(1.0)
    if edit:
        edit(t)
    folder.mkdir(parents=True, exist_ok=True)
    (folder / "config.json").write_text(json.dumps(config))
    (folder / "generation_config.json").write_text(json.dumps(
        {"bos_token_id": 1, "eos_token_id": [2, 3], "do_sample": True, "temperature": 0.6}))
    save_file({k: v.contiguous() for k, v in t.items()}, str(folder / "model.safetensors"))
    return t


@unittest.skipIf(torch is None, "needs torch")
class Snapshot(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.root = Path(self.tmp.name)

    def tearDown(self):
        self.tmp.cleanup()

    def test_block_checkpoint_end_to_end(self):
        stored = write_snapshot(self.root / "b", "block")
        config, state, names = fd.dequantize_with_names(self.root / "b")
        self.assertNotIn("quantization_config", config)
        self.assertEqual(len(names), 7)
        self.assertFalse(any(k.endswith("_scale_inv") for k in state))
        q = "model.layers.0.self_attn.q_proj.weight"
        self.assertEqual(state[q].dtype, torch.bfloat16)
        want = fd.dequantize_weight(q, stored[q], stored[q + "_scale_inv"], "block")
        self.assertTrue(torch.equal(state[q].view(torch.int16), want.view(torch.int16)))
        self.assertTrue(torch.equal(state["lm_head.weight"], stored["lm_head.weight"]))
        text = fd.hashes_json(state, names)
        doc = json.loads(text)
        self.assertEqual(sorted(doc), sorted(names))
        self.assertEqual(doc[q], fd.bf16_sha256(state[q]))
        self.assertEqual(text, fd.hashes_json(state, reversed(names)))  # the order is fixed

    def test_per_tensor_checkpoint_drops_its_other_scales(self):
        write_snapshot(self.root / "t", "tensor")
        config, state = fd.dequantize(self.root / "t")
        self.assertNotIn("quantization_config", config)
        for suffix in ("input_scale", "k_scale", "v_scale", "weight_scale"):
            self.assertFalse(any(k.endswith(suffix) for k in state), suffix)
        self.assertEqual(state["model.layers.0.mlp.down_proj.weight"].dtype, torch.bfloat16)

    def refused(self, kind, edit, says):
        folder = self.root / "x"
        write_snapshot(folder, kind, edit)
        with self.assertRaises(fd.Fp8Error) as e:
            fd.dequantize(folder)
        self.assertIn(says, str(e.exception))

    def test_missing_scale_refused(self):
        name = "model.layers.0.self_attn.o_proj.weight"
        self.refused("block", lambda t: t.pop(name + "_scale_inv"), name)
        self.refused("tensor", lambda t: t.pop(name[:-len("weight")] + "weight_scale"), name)

    def test_layout_mismatches_refused(self):
        q = "model.layers.0.self_attn.q_proj."
        self.refused("block", lambda t: t.update({q + "weight_scale_inv": torch.ones(2, 3)}),
                     "expected [2, 2]")
        self.refused("block", lambda t: t.update({q + "weight_scale": torch.tensor(1.0)}),
                     "other layout")
        self.refused("block", lambda t: t.update({"model.layers.0.extra.weight_scale_inv":
                                                  torch.ones(1, 1)}), "without its weight")
        self.refused("tensor", lambda t: t.update({q + "weight_scale": torch.ones(2)}),
                     "one value expected")

        def nan(t):
            b = t[q + "weight"].view(torch.uint8).clone()
            b[3, 4] = 0xFF
            t[q + "weight"] = b.view(torch.float8_e4m3fn)
        self.refused("block", nan, "row 3, column 4")

    def test_what_the_engine_loader_refuses_is_refused(self):
        # A projection left in BF16, and an FP8 lm_head (with its scale).
        o = "model.layers.0.self_attn.o_proj."

        def bf16_projection(t):
            t[o + "weight"] = t[o + "weight"].float().to(torch.bfloat16)
            t.pop(o + "weight_scale_inv")
        self.refused("block", bf16_projection, o + "weight")

        def fp8_head(t):
            t["lm_head.weight"] = t["lm_head.weight"].to(torch.float8_e4m3fn)
            t["lm_head.weight_scale_inv"] = torch.ones(4, 2, dtype=torch.bfloat16)
        self.refused("block", fp8_head, "lm_head.weight")
        # The modelopt fields, as the loader reads them.
        good = {"quant_method": "modelopt", "quant_algo": "FP8", "ignore": ["lm_head"],
                "config_groups": {"g": {"weights": {"num_bits": 8, "type": "float",
                                                    "dynamic": False},
                                        "input_activations": {"num_bits": 8, "type": "float",
                                                              "dynamic": False},
                                        "targets": ["Linear"]}}}
        self.assertEqual(fd.scheme(good), "tensor")
        for edit, says in (
                (lambda q: q.pop("ignore"), "ignore"),
                (lambda q: q.update(ignore=["lm_head", "model.layers.0.mlp.down_proj"]), "ignore"),
                (lambda q: q["config_groups"]["g"]["weights"].update(dynamic=True), "dynamic"),
                (lambda q: q["config_groups"]["g"]["weights"].update(num_bits=4), "num_bits"),
                (lambda q: q["config_groups"]["g"].update(targets=["Conv"]), "targets"),
                (lambda q: q.update(kv_cache_scheme={"num_bits": 8, "type": "int",
                                                     "dynamic": False}), "type"),
                (lambda q: q.update(extra=1), "extra")):
            q = json.loads(json.dumps(good))
            edit(q)
            with self.assertRaises(fd.Fp8Error) as e:
                fd.scheme(q)
            self.assertIn(says, str(e.exception))
        with self.assertRaises(fd.Fp8Error):
            fd.scheme({"quant_method": "fp8", "weight_block_size": [128, 128], "other": 1})
        self.assertEqual(fd.scheme({"quant_method": "fp8", "weight_block_size": [128, 128],
                                    "activation_scheme": "dynamic"}), "block")

    def test_not_an_fp8_checkpoint_refused(self):
        with self.assertRaises(fd.Fp8Error):
            fd.scheme({"quant_method": "compressed-tensors"})
        with self.assertRaises(fd.Fp8Error):
            fd.scheme({"quant_method": "fp8", "fmt": "e4m3", "weight_block_size": [1, 128]})
        with self.assertRaises(fd.Fp8Error):
            fd.scheme({"quant_method": "modelopt", "quant_algo": "NVFP4"})


def have_transformers():
    try:
        import transformers  # noqa: F401
        return torch is not None
    except ImportError:
        return False


@unittest.skipUnless(have_transformers(), "needs torch and transformers")
class Transformers(unittest.TestCase):
    """The tiny block checkpoint against transformers' own `dequantize=True` path, and loaded the
    way `generate.py --dequantize-fp8` loads it."""

    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.folder = Path(self.tmp.name) / "s"
        write_snapshot(self.folder, "block", layers=2)

    def tearDown(self):
        self.tmp.cleanup()

    def test_cross_check_on_a_tiny_checkpoint(self):
        if not fd.has_dequantize_option():
            self.skipTest("this transformers has no dequantize option")
        _, state, names = fd.dequantize_with_names(self.folder)
        routes = ["op"] + (["load"] if fd.has_accelerate() else [])
        for route in routes:
            self.assertEqual(fd.cross_check_transformers(self.folder, state, names, route), [],
                             route)
        # A planted difference is found.
        state[names[0]] = state[names[0]].clone()
        state[names[0]].view(torch.int16)[0, 0] ^= 1
        for route in routes:
            self.assertEqual(fd.cross_check_transformers(self.folder, state, names, route),
                             [names[0]], route)

    def test_the_quality_run_checks_the_base_model(self):
        import generate
        from transformers import AutoConfig
        cache = Path(self.tmp.name) / "hub"
        rev = "1" * 40
        fp8_dir = cache / "models--o--m-fp8" / "snapshots" / rev
        fp8_dir.mkdir(parents=True)
        config = json.loads((self.folder / "config.json").read_text())
        (fp8_dir / "config.json").write_text(json.dumps(config))
        ref = {"model": "o/m", "revision": "2" * 40}
        base_dir = generate.base_snapshot(fp8_dir, ref)
        self.assertEqual(base_dir, cache / "models--o--m" / "snapshots" / ("2" * 40))
        base_dir.mkdir(parents=True)
        bf16 = dict(config)
        bf16.pop("quantization_config")
        (base_dir / "config.json").write_text(json.dumps(bf16))
        quant = json.loads(json.dumps(config))
        fp8_config = generate.load_config(fp8_dir, None, {k: v for k, v in quant.items()
                                                          if k != "quantization_config"})
        base = AutoConfig.from_pretrained(base_dir)
        self.assertEqual(generate.config_differences(fp8_config, base), [])
        bf16["hidden_size"] = 512
        (base_dir / "config.json").write_text(json.dumps(bf16))
        other = AutoConfig.from_pretrained(base_dir)
        self.assertIn("hidden_size", generate.config_differences(fp8_config, other))

    def test_generate_loads_the_dequantized_state(self):
        import generate
        model, fields = generate.load_model(torch, self.folder, None, "eager", dequantize_fp8=True)
        self.assertEqual(fields["weights"], generate.WEIGHTS_FP8)
        _, state, names = fd.dequantize_with_names(self.folder)
        self.assertEqual(fields["dequantized_sha256"],
                         hashlib.sha256(fd.hashes_json(state, names)).hexdigest())
        loaded = model.state_dict()
        for name in names:
            self.assertTrue(torch.equal(loaded[name].view(torch.int16),
                                        state[name].view(torch.int16)), name)
        # The snapshot's generation config, not one made from config.json: two EOS ids.
        self.assertEqual(model.generation_config.eos_token_id, [2, 3])
        self.assertNotIn("quantization_config", model.config.to_dict())


if __name__ == "__main__":
    unittest.main()
