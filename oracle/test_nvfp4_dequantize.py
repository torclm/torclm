"""nvfp4_dequantize.py on the CPU (needs torch and safetensors; skipped without them): the rule on
every code, the engine's fixture bit for bit, the refusals, a tiny synthetic checkpoint end to
end, and, when `TORCLM_MODELOPT_NVFP4` names ModelOpt's `nvfp4_tensor.py` at the pin, ModelOpt's
own `dequantize` on it; the compressed-tensors path (Red Hat's files: names, inverted global
scales, weight-only files) and, when `TORCLM_VLLM_NVFP4` names vLLM's `nvfp4_emulation_utils.py`
at the pin, vLLM's `dequantize_nvfp4_linear_weight` on it. `python3 -m unittest discover -s oracle`.
"""
import json, os, struct, tempfile, unittest
from pathlib import Path

try:
    import torch
    import safetensors  # noqa: F401
except ImportError:  # the argument tests run without torch; these need it
    torch = None

if torch is not None:
    import nvfp4_dequantize as nd

HERE = Path(__file__).resolve().parent
FIXTURE = HERE.parent / "crates/torclm-model/tests/fixtures/nvfp4/q-proj-slice.json"
MODELOPT = os.environ.get("TORCLM_MODELOPT_NVFP4")
VLLM = os.environ.get("TORCLM_VLLM_NVFP4")
CONFIG = {
    "quant_method": "modelopt", "quant_algo": "NVFP4",
    "config_groups": {"group_0": {
        "input_activations": {"dynamic": False, "num_bits": 4, "type": "float", "group_size": 16},
        "weights": {"dynamic": False, "num_bits": 4, "type": "float", "group_size": 16},
        "targets": ["Linear"]}},
    "ignore": ["lm_head"],
    "kv_cache_scheme": {"dynamic": False, "num_bits": 8, "type": "float"},
    "producer": {"name": "modelopt", "version": "0.35.0"},
}


def f32(x):
    return struct.unpack("<f", struct.pack("<f", x))[0]


def bf16_bits(x):
    """BF16 bits of FP32 value `x`, to nearest, ties to even (by hand)."""
    (u,) = struct.unpack("<I", struct.pack("<f", x))
    upper, lower = u >> 16, u & 0xFFFF
    if lower > 0x8000 or (lower == 0x8000 and upper & 1):
        upper += 1
    return upper & 0xFFFF


def e4m3(byte):
    sign = -1.0 if byte & 0x80 else 1.0
    e, m = (byte >> 3) & 0xF, byte & 7
    if e == 0:
        return sign * 2.0 ** -6 * m / 8
    return sign * 2.0 ** (e - 7) * (1 + m / 8)


@unittest.skipIf(torch is None, "needs torch and safetensors")
class Rule(unittest.TestCase):
    def test_every_code_and_scale_by_hand(self):
        g = torch.tensor(2.325148816453293e-4, dtype=torch.float32)
        scales = [0x00, 0x01, 0x38, 0x57, 0x7e, 0x80]  # 0, the smallest, 1.0, a real one, 448, -0
        for s in scales:
            codes = list(range(16))
            packed = torch.tensor([[codes[i] | (codes[i + 1] << 4) for i in range(0, 16, 2)]],
                                  dtype=torch.uint8)
            scale = torch.tensor([[s]], dtype=torch.uint8).view(torch.float8_e4m3fn)
            got = nd.dequantize_weight("w", packed, scale, g).view(torch.int16).tolist()[0]
            per_block = f32(e4m3(s) * float(g))
            want = [bf16_bits(f32(nd.E2M1[c] * per_block)) for c in codes]
            self.assertEqual([b & 0xFFFF for b in got], want, f"scale 0x{s:02x}")

    def test_negative_zero_code_reads_positive_zero(self):
        packed = torch.tensor([[0x88] * 8], dtype=torch.uint8)
        scale = torch.tensor([[0x38]], dtype=torch.uint8).view(torch.float8_e4m3fn)
        out = nd.dequantize_weight("w", packed, scale, torch.tensor(1.0))
        self.assertTrue(all(b == 0 for b in out.view(torch.int16).tolist()[0]))

    def test_engine_fixture_bit_for_bit(self):
        """The engine's `dequantize_reference` fixture (`torclm-model`'s tests read it too):
        this script gives its BF16 bits, so the two references are pinned to one file."""
        fx = json.loads(FIXTURE.read_text(encoding="utf-8"))
        rows, cols = fx["rows"], fx["cols"]
        packed = torch.tensor(fx["packed"], dtype=torch.uint8).view(rows, cols // 2)
        scale = torch.tensor(fx["scales"], dtype=torch.uint8).view(rows, cols // 16)
        g = torch.tensor([fx["global_bits"]], dtype=torch.int32).view(torch.float32).reshape(())
        out = nd.dequantize_weight("q", packed, scale.view(torch.float8_e4m3fn), g)
        self.assertEqual([b & 0xFFFF for b in out.view(torch.int16).flatten().tolist()],
                         fx["bf16_bits"])

    def test_block_scale_refusals(self):
        packed = torch.zeros(1, 8, dtype=torch.uint8)
        for byte in (0x7F, 0xFF, 0xB8):
            scale = torch.tensor([[byte]], dtype=torch.uint8).view(torch.float8_e4m3fn)
            with self.assertRaisesRegex(nd.Nvfp4Error, f"0x{byte:02x}"):
                nd.dequantize_weight("w", packed, scale, torch.tensor(1.0))

    def test_shape_refusals(self):
        packed = torch.zeros(2, 8, dtype=torch.uint8)
        scale = torch.zeros(2, 2, dtype=torch.uint8).view(torch.float8_e4m3fn)
        with self.assertRaisesRegex(nd.Nvfp4Error, "block scales"):
            nd.dequantize_weight("w", packed, scale, torch.tensor(1.0))

    def test_config_refusals(self):
        nd.check_config(CONFIG)
        for path, value in ((("config_groups", "group_0", "weights", "group_size"), 32),
                            (("ignore",), ["lm_head", "model.layers.0.mlp.down_proj"]),
                            (("quant_algo",), "FP8"),
                            (("config_groups", "group_0", "input_activations", "dynamic"), True)):
            bad = json.loads(json.dumps(CONFIG))
            d = bad
            for key in path[:-1]:
                d = d[key]
            d[path[-1]] = value
            with self.assertRaises(nd.Nvfp4Error, msg=str(path)):
                nd.check_config(bad)
        with self.assertRaisesRegex(nd.Nvfp4Error, "float-quantized"):
            nd.check_config({"quant_method": "compressed-tensors", "format": "float-quantized"})

    def test_ct_config(self):
        self.assertTrue(nd.check_config(CT_CONFIG))
        a16 = json.loads(json.dumps(CT_CONFIG))
        a16["config_groups"]["group_0"]["input_activations"] = None
        self.assertFalse(nd.check_config(a16))
        for path, value in ((("format",), "float-quantized"),
                            (("config_groups", "group_0", "weights", "strategy"), "group"),
                            (("config_groups", "group_0", "weights", "group_size"), 32),
                            (("config_groups", "group_0", "weights", "dynamic"), True),
                            (("config_groups", "group_0", "input_activations", "dynamic"), False),
                            (("config_groups", "group_0", "output_activations"), {"num_bits": 4}),
                            (("kv_cache_scheme",), {"num_bits": 8}),
                            (("sparsity_config",), {"format": "dense"}),
                            (("ignore",), [])):
            bad = json.loads(json.dumps(CT_CONFIG))
            d = bad
            for key in path[:-1]:
                d = d[key]
            d[path[-1]] = value
            with self.assertRaises(nd.Nvfp4Error, msg=str(path)):
                nd.check_config(bad)


SCHEME = {"actorder": None, "block_structure": None, "group_size": 16, "num_bits": 4,
          "observer": "mse", "observer_kwargs": {}, "strategy": "tensor_group",
          "symmetric": True, "type": "float"}
CT_CONFIG = {
    "quant_method": "compressed-tensors", "format": "nvfp4-pack-quantized",
    "config_groups": {"group_0": {
        "format": "nvfp4-pack-quantized",
        "input_activations": dict(SCHEME, dynamic="local"),
        "output_activations": None, "targets": ["Linear"],
        "weights": dict(SCHEME, dynamic=False)}},
    "global_compression_ratio": None, "ignore": ["lm_head"], "kv_cache_scheme": None,
    "quantization_status": "compressed", "sparsity_config": {}, "transform_config": {},
    "version": "0.11.1",
}


def write_ct_checkpoint(modelopt, folder, *, inputs=True):
    """The checkpoint `write_checkpoint` wrote in `modelopt`, as compressed-tensors writes it in
    `folder`: renamed, each global scale stored as Red Hat's layer-0 values (1.056e4, 3.872e3,
    ...) and the ModelOpt copy rewritten with `fp32(1 / x)`, so the two must dequantize alike."""
    from safetensors.torch import load_file, save_file
    stored = {"q": 10560.0, "k": 10560.0, "v": 10560.0, "o": 4544.0, "gate": 4608.0,
              "up": 4608.0, "down": 3872.0}
    src = load_file(str(Path(modelopt) / "model.safetensors"))
    ct, mo = {}, {}
    for name, t in src.items():
        if name.endswith((".k_scale", ".v_scale")):
            continue
        if name.endswith(".weight_scale_2"):
            p = name.split(".")[-2][: -len("_proj")]
            x = torch.tensor([stored[p]], dtype=torch.float32)
            ct[name[: -len(".weight_scale_2")] + ".weight_global_scale"] = x
            mo[name] = (torch.tensor(1.0) / x).reshape(())
        elif name.endswith(".input_scale"):
            if inputs:
                x = torch.tensor([4480.0], dtype=torch.float32)
                ct[name[: -len(".input_scale")] + ".input_global_scale"] = x
                mo[name] = (torch.tensor(1.0) / x).reshape(())
        elif t.dtype == torch.uint8:
            ct[name[: -len(".weight")] + ".weight_packed"] = t
            mo[name] = t
        else:
            ct[name], mo[name] = t, t
    save_file(ct, str(Path(folder) / "model.safetensors"))
    config = json.loads((Path(modelopt) / "config.json").read_text(encoding="utf-8"))
    q = json.loads(json.dumps(CT_CONFIG))
    if not inputs:
        q["config_groups"]["group_0"]["input_activations"] = None
    config["quantization_config"] = q
    (Path(folder) / "config.json").write_text(json.dumps(config), encoding="utf-8")
    if not inputs:
        mo = {k: v for k, v in mo.items() if not k.endswith(".input_scale")}
    save_file(mo, str(Path(modelopt) / "model.safetensors"))


def write_checkpoint(folder, *, k_global=None, up_input=None, drop=None):
    """A one-layer NVFP4 checkpoint (hidden 32, intermediate 64, 2 heads of 16, 1 KV head)."""
    from safetensors.torch import save_file
    gen = torch.Generator().manual_seed(7)
    h, inter, vocab = 32, 64, 48
    shapes = {"q": (32, h), "k": (16, h), "v": (16, h), "o": (h, 32), "gate": (inter, h),
              "up": (inter, h), "down": (h, inter)}
    t = {"model.embed_tokens.weight": torch.randn(vocab, h, generator=gen).bfloat16(),
         "model.norm.weight": torch.ones(h).bfloat16(),
         "lm_head.weight": torch.randn(vocab, h, generator=gen).bfloat16(),
         "model.layers.0.input_layernorm.weight": torch.ones(h).bfloat16(),
         "model.layers.0.post_attention_layernorm.weight": torch.ones(h).bfloat16(),
         "model.layers.0.self_attn.q_norm.weight": torch.ones(16).bfloat16(),
         "model.layers.0.self_attn.k_norm.weight": torch.ones(16).bfloat16()}
    for p, (n, k) in shapes.items():
        prefix = f"model.layers.0.{'mlp' if p in ('gate', 'up', 'down') else 'self_attn'}.{p}_proj"
        t[prefix + ".weight"] = torch.randint(0, 256, (n, k // 2), generator=gen, dtype=torch.uint8)
        t[prefix + ".weight_scale"] = torch.randint(0x30, 0x50, (n, k // 16), generator=gen,
                                                    dtype=torch.uint8).view(torch.float8_e4m3fn)
        region_g = {"q": 2e-3, "k": 2e-3, "v": 2e-3, "gate": 3e-3, "up": 3e-3}.get(p, 1e-3)
        if p == "k" and k_global is not None:
            region_g = k_global
        t[prefix + ".weight_scale_2"] = torch.tensor(region_g, dtype=torch.float32)
        a = 0.01 if p in ("gate", "up") else 0.02
        if p == "up" and up_input is not None:
            a = up_input
        t[prefix + ".input_scale"] = torch.tensor(a, dtype=torch.float32)
    t["model.layers.0.self_attn.k_proj.k_scale"] = torch.tensor(1.0)
    t["model.layers.0.self_attn.v_proj.v_scale"] = torch.tensor(1.0)
    if drop:
        del t[drop]
    save_file(t, str(Path(folder) / "model.safetensors"))
    config = {"model_type": "qwen3", "architectures": ["Qwen3ForCausalLM"], "hidden_size": h,
              "intermediate_size": inter, "num_hidden_layers": 1, "num_attention_heads": 2,
              "num_key_value_heads": 1, "head_dim": 16, "vocab_size": vocab,
              "max_position_embeddings": 128, "rms_norm_eps": 1e-6, "rope_theta": 10000.0,
              "tie_word_embeddings": False, "torch_dtype": "bfloat16",
              "quantization_config": CONFIG}
    (Path(folder) / "config.json").write_text(json.dumps(config), encoding="utf-8")


@unittest.skipIf(torch is None, "needs torch and safetensors")
class Checkpoint(unittest.TestCase):
    def test_end_to_end(self):
        with tempfile.TemporaryDirectory() as d:
            write_checkpoint(d)
            config, state, names = nd.dequantize_with_names(d)
            self.assertNotIn("quantization_config", config)
            self.assertEqual(len(names), 7)
            self.assertTrue(all(state[n].dtype == torch.bfloat16 for n in names))
            self.assertFalse(any(k.endswith(("_scale", "_scale_2", "k_scale", "v_scale"))
                                 for k in state))
            stored = nd.load_nvfp4(d)
            self.assertEqual(sorted(stored), names)

    def test_fused_partners_need_one_global_scale(self):
        with tempfile.TemporaryDirectory() as d:
            write_checkpoint(d, k_global=2.5e-3)
            with self.assertRaisesRegex(nd.Nvfp4Error, "k_proj.weight_scale_2.*qkv"):
                nd.dequantize_with_names(d)

    def test_fused_partners_need_one_input_scale(self):
        with tempfile.TemporaryDirectory() as d:
            write_checkpoint(d, up_input=0.02)
            with self.assertRaisesRegex(nd.Nvfp4Error, "up_proj.input_scale.*gate_up"):
                nd.dequantize_with_names(d)

    def test_missing_scale_refused(self):
        with tempfile.TemporaryDirectory() as d:
            write_checkpoint(d, drop="model.layers.0.mlp.down_proj.weight_scale")
            with self.assertRaisesRegex(nd.Nvfp4Error, "down_proj.weight_scale"):
                nd.dequantize_with_names(d)

    @unittest.skipUnless(MODELOPT, "TORCLM_MODELOPT_NVFP4 names ModelOpt's nvfp4_tensor.py")
    def test_modelopt_dequantize_agrees(self):
        with tempfile.TemporaryDirectory() as d:
            write_checkpoint(d)
            _, state, names = nd.dequantize_with_names(d)
            differ, count = nd.cross_check_modelopt(d, state, names, MODELOPT)
            self.assertEqual(differ, [])
            self.assertEqual(count, sum(state[n].numel() for n in names))

    @unittest.skipUnless(MODELOPT, "TORCLM_MODELOPT_NVFP4 names ModelOpt's nvfp4_tensor.py")
    def test_modelopt_catches_a_planted_fault(self):
        """The comparison fails when our weights are wrong: nibbles swapped in one projection."""
        with tempfile.TemporaryDirectory() as d:
            write_checkpoint(d)
            _, state, names = nd.dequantize_with_names(d)
            name = names[0]
            w = state[name]
            state[name] = w.view(w.shape[0], -1, 2).flip(-1).reshape(w.shape).contiguous()
            differ, _ = nd.cross_check_modelopt(d, state, names, MODELOPT)
            self.assertEqual(differ, [name])

    def test_wrong_modelopt_file_refused(self):
        with tempfile.NamedTemporaryFile("w", suffix=".py") as f:
            f.write("x = 1\n")
            f.flush()
            with self.assertRaisesRegex(nd.Nvfp4Error, "sha256"):
                nd.modelopt_module(f.name)


@unittest.skipIf(torch is None, "needs torch and safetensors")
class CompressedTensors(unittest.TestCase):
    def test_equals_modelopt_on_the_inverted_scale(self):
        with tempfile.TemporaryDirectory() as mo, tempfile.TemporaryDirectory() as ct:
            write_checkpoint(mo)
            write_ct_checkpoint(mo, ct)
            _, ours, names = nd.dequantize_with_names(ct)
            _, theirs, mo_names = nd.dequantize_with_names(mo)
            self.assertEqual(names, mo_names)
            for n in names:
                self.assertTrue(torch.equal(ours[n].view(torch.int16),
                                            theirs[n].view(torch.int16)), n)
            stored = nd.load_nvfp4(ct)
            g = stored["model.layers.0.mlp.down_proj.weight"][2]
            self.assertEqual(g.item(), (torch.tensor(1.0) / torch.tensor(3872.0)).item())
            # The planted fault: the stored value read as ModelOpt's global scale (no inversion)
            # gives other weights.
            r = nd._Reader(ct, ct=True)
            raw = r.stored("model.layers.0.mlp.down_proj.weight_scale_2").reshape(())
            name = "model.layers.0.mlp.down_proj.weight"
            wrong = nd.dequantize_weight(name, r.get(name),
                                         r.get("model.layers.0.mlp.down_proj.weight_scale"), raw)
            self.assertFalse(torch.equal(wrong, ours[name]))

    def test_weight_only(self):
        with tempfile.TemporaryDirectory() as mo, tempfile.TemporaryDirectory() as ct:
            write_checkpoint(mo)
            write_ct_checkpoint(mo, ct, inputs=False)
            _, state, names = nd.dequantize_with_names(ct)
            self.assertEqual(len(names), 7)
            self.assertTrue(all(v[3] is None for v in nd.load_nvfp4(ct).values()))

    def test_flag_must_match_the_file(self):
        with tempfile.TemporaryDirectory() as mo, tempfile.TemporaryDirectory() as ct:
            write_checkpoint(mo)
            write_ct_checkpoint(mo, ct)
            for folder, extra in ((ct, []), (mo, ["--compressed-tensors"]),
                                  (mo, ["--cross-check-vllm", "x"])):
                with self.assertRaises(SystemExit, msg=f"{folder} {extra}") as e:
                    nd.main(["--model", folder, *extra])
                self.assertIn("refused", str(e.exception.code))

    @unittest.skipUnless(VLLM, "TORCLM_VLLM_NVFP4 names vLLM's nvfp4_emulation_utils.py")
    def test_vllm_dequantize_agrees(self):
        with tempfile.TemporaryDirectory() as mo, tempfile.TemporaryDirectory() as ct:
            write_checkpoint(mo)
            write_ct_checkpoint(mo, ct)
            _, state, names = nd.dequantize_with_names(ct)
            differ, count, _ = nd.cross_check_vllm(ct, state, names, VLLM)
            self.assertEqual(differ, [])
            self.assertEqual(count, sum(state[n].numel() for n in names))
            # A planted fault (nibbles swapped in one projection) is caught.
            name = names[0]
            w = state[name]
            state[name] = w.view(w.shape[0], -1, 2).flip(-1).reshape(w.shape).contiguous()
            differ, _, _ = nd.cross_check_vllm(ct, state, names, VLLM)
            self.assertEqual(differ, [name])

    def test_wrong_vllm_file_refused(self):
        with tempfile.NamedTemporaryFile("w", suffix=".py") as f:
            f.write("x = 1\n")
            f.flush()
            with self.assertRaisesRegex(nd.Nvfp4Error, "sha256"):
                nd.vllm_functions(f.name)


@unittest.skipIf(torch is None, "needs torch and safetensors")
class Arguments(unittest.TestCase):
    """generate.py's rules for the NVFP4 options (the argument parser reads config.json)."""

    def parse(self, folder, *extra):
        import generate
        return generate.parse_args(["--model", str(folder), "--out", "/nonexistent/x", *extra])

    def test_nvfp4_rules(self):
        import contextlib, io
        with tempfile.TemporaryDirectory() as d:
            write_checkpoint(d)
            self.assertTrue(self.parse(d, "--dequantize-nvfp4").dequantize_nvfp4)
            a = self.parse(d, "--dequantize-nvfp4", "--gemm-a", "fp4", "--kv-cache-dtype", "fp8",
                           "--attention", "torclm_gemm_bf16p", "--teacher-forced-from", d,
                           "--fp4-mma-accumulation", "wider")
            self.assertEqual(a.gemm_a, "fp4")
            for bad in ([], ["--dequantize-fp8"], ["--dequantize-nvfp4", "--gemm-a", "fp8"],
                        ["--dequantize-nvfp4", "--dequantize-fp8"],
                        ["--dequantize-nvfp4", "--gemm-a", "fp4", "--attention",
                         "torclm_gemm_bf16p", "--teacher-forced-from", d,
                         "--mma-accumulation", "wider"],
                        ["--dequantize-nvfp4", "--gemm-a", "fp4", "--attention",
                         "torclm_gemm_bf16p", "--teacher-forced-from", d],
                        ["--dequantize-nvfp4", "--gemm-a", "fp4", "--fp4-mma-accumulation",
                         "wider"]):
                with self.assertRaises(SystemExit, msg=str(bad)), \
                        contextlib.redirect_stderr(io.StringIO()):
                    self.parse(d, *bad)

    def test_fp4_needs_nvfp4(self):
        import contextlib, io
        with tempfile.TemporaryDirectory() as d:
            (Path(d) / "config.json").write_text(json.dumps({"model_type": "qwen3"}))
            with self.assertRaises(SystemExit), contextlib.redirect_stderr(io.StringIO()):
                self.parse(d, "--gemm-a", "fp4")


if __name__ == "__main__":
    unittest.main()
