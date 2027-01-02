"""Argument rules of generate.py (stdlib only, no GPU; the nudge itself is checked when torch is
installed): `python3 -m unittest discover -s oracle`."""
import json, tempfile, unittest
from contextlib import redirect_stderr
from io import StringIO
from pathlib import Path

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

    def test_third_reference_flags(self):
        a = generate.parse_args(self.base + ["--attention", "torclm_gemm",
                                             "--teacher-forced-from", "r"])
        self.assertEqual((a.attention, a.teacher_forced_from), ("torclm_gemm", "r"))
        self.rejected(["--attention", "torclm_gemm"])  # a third reference is teacher-forced
        self.rejected(["--attention", "torclm_gemm", "--teacher-forced-from", "r",
                       "--long-prompts", "p.json"])

    def test_dump_flags_together(self):
        a = generate.parse_args(self.base + ["--dump-hidden", "01-one-line", "--dump-dir", "d"])
        self.assertEqual((a.dump_hidden, a.dump_dir), ("01-one-line", "d"))


YARN = '{"rope_parameters": {"rope_type": "yarn", "factor": 4.0, "original_max_position_embeddings": 32768}, "max_position_embeddings": 131072}'


class Overrides(unittest.TestCase):
    def test_vllm_recipe_spelling(self):
        self.assertEqual(generate.parse_overrides(YARN), {
            "rope_parameters": {"rope_type": "yarn", "factor": 4.0,
                                "original_max_position_embeddings": 32768},
            "max_position_embeddings": 131072})

    def test_older_key_name_and_theta(self):
        o = generate.parse_overrides('{"rope_scaling": {"rope_type": "yarn", "factor": 2, '
                                     '"original_max_position_embeddings": 32768, "rope_theta": 1000000}}')
        self.assertEqual(o, {"rope_parameters": {"rope_type": "yarn", "factor": 2.0,
                                                 "original_max_position_embeddings": 32768,
                                                 "rope_theta": 1000000}})

    def refused(self, text, says):
        with self.assertRaises(ValueError) as e:
            generate.parse_overrides(text)
        self.assertIn(says, str(e.exception))

    def test_refusals(self):
        rope = '"rope_type": "yarn", "factor": 4.0, "original_max_position_embeddings": 32768'
        self.refused("{", "not JSON")
        self.refused("[]", "JSON object")
        self.refused('{"max_position_embeddings": 131072}', "needs rope_parameters")
        self.refused('{"num_hidden_layers": 2, "rope_parameters": {%s}}' % rope, "'num_hidden_layers'")
        self.refused('{"rope_parameters": {%s}, "rope_scaling": {%s}}' % (rope, rope), "not both")
        self.refused('{"rope_parameters": {%s, "beta_fast": 32}}' % rope, "'beta_fast'")
        self.refused('{"rope_parameters": {"rope_type": "linear", "factor": 4.0, '
                     '"original_max_position_embeddings": 32768}}', '"yarn"')
        for factor in ("1.0", "4.5", "true", '"4"'):
            self.refused('{"rope_parameters": {"rope_type": "yarn", "factor": %s, '
                         '"original_max_position_embeddings": 32768}}' % factor, "factor")
        self.refused('{"rope_parameters": {"rope_type": "yarn", "factor": 4.0}}',
                     "original_max_position_embeddings must")
        self.refused('{"rope_parameters": {%s, "rope_theta": -1}}' % rope, "rope_theta")
        self.refused('{"rope_parameters": {%s}, "max_position_embeddings": 131073}' % rope,
                     "max_position_embeddings must")


class LongPromptMode(unittest.TestCase):
    base = ["--model", "m", "--out", "o"]
    long = ["--attention", "sdpa", "--hf-overrides", YARN, "--long-prompts", "p.json"]

    def rejected(self, extra, says):
        err = StringIO()
        with redirect_stderr(err), self.assertRaises(SystemExit):
            generate.parse_args(self.base + extra)
        self.assertIn(says, err.getvalue())

    def test_the_pair(self):
        a = generate.parse_args(self.base + self.long + ["--sdpa-backend", "flash"])
        self.assertEqual((a.long_prompts, a.sdpa_backend, a.hf_overrides["rope_parameters"]["factor"]),
                         ("p.json", "flash", 4.0))
        b = generate.parse_args(self.base + self.long + ["--sdpa-backend", "efficient",
                                                         "--teacher-forced-from", "r"])
        self.assertEqual((b.sdpa_backend, b.teacher_forced_from), ("efficient", "r"))

    def test_long_prompts_without_yarn(self):
        a = generate.parse_args(self.base + ["--attention", "sdpa", "--long-prompts", "p.json",
                                             "--sdpa-backend", "efficient"])
        self.assertEqual((a.hf_overrides, a.sdpa_backend), (None, "efficient"))

    def test_yarn_on_the_standard_prompts(self):
        a = generate.parse_args(self.base + ["--hf-overrides", YARN])
        self.assertEqual((a.attention, a.long_prompts, a.sdpa_backend), ("eager", None, None))

    def test_bf16p_reference(self):
        # The default mode's reference: standard prompts, and long prompts without a backend.
        a = generate.parse_args(self.base + ["--attention", "torclm_bf16p"])
        self.assertEqual((a.attention, a.sdpa_backend), ("torclm_bf16p", None))
        b = generate.parse_args(self.base + ["--attention", "torclm_bf16p", "--hf-overrides", YARN,
                                             "--long-prompts", "p.json"])
        self.assertEqual((b.long_prompts, b.sdpa_backend), ("p.json", None))

    def test_refusals(self):
        self.rejected(["--hf-overrides", "{}"], "--hf-overrides: needs rope_parameters")
        self.rejected(self.long, "needs --sdpa-backend")              # no backend
        self.rejected(["--attention", "sdpa", "--sdpa-backend", "flash"], "needs --long-prompts")
        self.rejected(["--sdpa-backend", "math"], "invalid choice")
        self.rejected(["--hf-overrides", YARN, "--long-prompts", "p.json", "--sdpa-backend", "flash"],
                      "needs --attention sdpa")
        self.rejected(self.long + ["--sdpa-backend", "flash", "--dump-hidden", "01-one-line",
                                   "--dump-dir", "d"], "--dump-hidden reads prompts.json")


class RopeTable(unittest.TestCase):
    def test_defaults(self):
        import rope_table
        a = rope_table.parse_args(["--model", "m", "--out", "o"])
        self.assertEqual((a.factor, a.original, a.positions), ([2.0, 4.0], 32768, 131072))
        self.assertEqual([o["max_position_embeddings"] for o in a.overrides], [65536, 131072])
        self.assertFalse(a.dequantize_fp8)
        b = rope_table.parse_args(["--model", "m", "--out", "o", "--dequantize-fp8"])
        self.assertTrue(b.dequantize_fp8)

    def test_refusals(self):
        import rope_table
        for extra in (["--factor", "4", "--factor", "4"], ["--factor", "1"], ["--factor", "8"],
                      ["--positions", "0"]):
            with redirect_stderr(StringIO()), self.assertRaises(SystemExit):
                rope_table.parse_args(["--model", "m", "--out", "o"] + extra)


class Fp8AndSensitivity(unittest.TestCase):
    """The FP8 checkpoints' flag, the default mode's third reference and the sensitivity run."""

    def snapshot(self, config):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        (Path(tmp.name) / "config.json").write_text(json.dumps(config))
        return tmp.name

    def rejected(self, argv, says):
        err = StringIO()
        with redirect_stderr(err), self.assertRaises(SystemExit):
            generate.parse_args(argv)
        self.assertIn(says, err.getvalue())

    def test_dequantize_fp8_required_for_fp8_and_refused_for_bf16(self):
        fp8 = self.snapshot({"model_type": "qwen3", "quantization_config": {"quant_method": "fp8"}})
        bf16 = self.snapshot({"model_type": "qwen3"})
        a = generate.parse_args(["--model", fp8, "--out", "o", "--dequantize-fp8"])
        self.assertTrue(a.dequantize_fp8)
        self.rejected(["--model", fp8, "--out", "o"], "give --dequantize-fp8")
        self.rejected(["--model", bf16, "--out", "o", "--dequantize-fp8"], "no quantization_config")
        self.assertFalse(generate.parse_args(["--model", bf16, "--out", "o"]).dequantize_fp8)
        self.assertEqual(generate.weights_of({"quantization_config": {}}, True),
                         "fp8 e4m3 dequantized to bf16")
        self.assertEqual(generate.weights_of({}, False), "bf16")

    def test_gemm_bf16p_third_reference(self):
        base = ["--model", "m", "--out", "o", "--attention", "torclm_gemm_bf16p"]
        a = generate.parse_args(base + ["--teacher-forced-from", "r"])
        self.assertEqual((a.attention, a.teacher_forced_from), ("torclm_gemm_bf16p", "r"))
        self.rejected(base, "third reference")
        self.rejected(base + ["--teacher-forced-from", "r", "--long-prompts", "p.json"],
                      "error:")  # refused (the long-prompt rule speaks first)

    def test_nudge_recorded(self):
        a = generate.parse_args(["--model", "m", "--out", "o", "--attention", "torclm_bf16p",
                                 "--teacher-forced-from", "r", "--nudge-rope-freq"])
        self.assertTrue(a.nudge_rope_freq)
        self.rejected(["--model", "m", "--out", "o", "--nudge-rope-freq"], "sensitivity run")
        self.assertEqual(generate.NUDGE, "rope inv_freq[0] + 1 FP32 ulp")
        try:
            import torch
        except ImportError:
            return  # the nudge itself needs torch

        class Rotary:
            inv_freq = torch.tensor([1.0, 0.5], dtype=torch.float32)

        class Model:
            pass

        model = Model()
        model.model = Model()
        model.model.rotary_emb = Rotary()
        fields = generate.nudge_rope(torch, model)
        self.assertEqual(fields["nudge"], generate.NUDGE)
        self.assertEqual(fields["nudge_inv_freq0"], {"from": (1.0).hex(),
                                                     "to": (1.0 + 2.0 ** -23).hex()})
        self.assertEqual(Rotary.inv_freq.tolist(), [1.0 + 2.0 ** -23, 0.5])


class LossyOptions(unittest.TestCase):
    """0.4.0's options: the FP8 KV cache, FP8 activations (W8A8), the route nudge; their
    refusals and manifest fields."""

    base = ["--model", "m", "--out", "o"]

    def parse(self, extra):
        return generate.parse_args(self.base + extra)

    def rejected(self, extra, says):
        err = StringIO()
        with redirect_stderr(err), self.assertRaises(SystemExit):
            generate.parse_args(self.base + extra)
        self.assertIn(says, err.getvalue())

    def test_defaults_record_nothing(self):
        a = self.parse([])
        self.assertEqual((a.kv_cache_dtype, a.gemm_a, a.gemm_a_keep, a.mma_accumulation,
                          a.nudge_route), ("bf16", "bf16", None, None, False))
        self.assertEqual(generate.option_fields(a, Path(generate.__file__).parent), {})
        self.assertEqual(generate.configuration({}), ("bf16", "bf16"))

    def test_the_configurations(self):
        here = Path(generate.__file__).parent
        sha = lambda name: generate.sha256(here / name)
        kv = self.parse(["--attention", "torclm_bf16p", "--kv-cache-dtype", "fp8"])
        self.assertEqual(generate.option_fields(kv, here), {
            "kv_cache_dtype": "fp8", "fp8_rows_py_sha256": sha("fp8_rows.py"),
            "fp8_kv_py_sha256": sha("fp8_kv.py")})
        a8 = self.parse(["--dequantize-fp8", "--attention", "torclm_bf16p", "--gemm-a", "fp8"])
        self.assertEqual(generate.option_fields(a8, here), {
            "gemm_a": "fp8", "fp8_rows_py_sha256": sha("fp8_rows.py"),
            "w8a8_py_sha256": sha("w8a8.py")})
        third = self.parse(["--dequantize-fp8", "--attention", "torclm_gemm_bf16p",
                            "--teacher-forced-from", "r", "--gemm-a", "fp8:keep=down",
                            "--kv-cache-dtype", "fp8", "--mma-accumulation", "narrower:13"])
        fields = generate.option_fields(third, here)
        self.assertEqual((fields["gemm_a"], fields["kv_cache_dtype"], fields["mma_accumulation"],
                          third.gemm_a_keep), ("fp8-except-down", "fp8", "narrower:13", "down"))
        self.assertEqual(generate.configuration(fields), ("fp8", "fp8-except-down"))
        # Every option on the other attentions (the quality run is eager).
        for attention in ("eager", "sdpa"):
            self.parse(["--attention", attention, "--kv-cache-dtype", "fp8"])

    def test_the_route_nudge(self):
        here = Path(generate.__file__).parent
        a = self.parse(["--attention", "torclm_gemm_bf16p", "--teacher-forced-from", "r",
                        "--nudge-route"])
        self.assertEqual(generate.option_fields(a, here), {
            "nudge": "route: decode rows on the GEMV order",
            "gemv_route_py_sha256": generate.sha256(here / "gemv_route.py")})
        self.assertEqual(generate.NUDGE_ROUTE, "route: decode rows on the GEMV order")
        self.parse(["--attention", "torclm_gemm", "--teacher-forced-from", "r", "--nudge-route"])

    def test_the_tc_decode_route(self):
        here = Path(generate.__file__).parent
        third = ["--dequantize-nvfp4", "--kv-cache-dtype", "fp8", "--attention",
                 "torclm_gemm_bf16p", "--teacher-forced-from", "r", "--decode-route", "tc"]
        tc = {"decode_route": "tc",
              "gemv_tc_route_py_sha256": generate.sha256(here / "gemv_tc_route.py"),
              "gemv_route_py_sha256": generate.sha256(here / "gemv_route.py")}
        fields = generate.option_fields(self.parse(third), here)
        self.assertEqual({k: fields[k] for k in tc}, tc)
        self.assertNotIn("nudge", fields)
        # Its route nudge keeps the route and adds the nudge.
        fields = generate.option_fields(self.parse(third + ["--nudge-route"]), here)
        self.assertEqual((fields["decode_route"], fields["nudge"]),
                         ("tc", "route: decode rows on the GEMV order"))
        # The default leaves a third reference's manifest as before.
        a = self.parse(third[:-2])
        self.assertEqual(a.decode_route, "gemm")
        self.assertNotIn("decode_route", generate.option_fields(a, here))
        for bad in (["--attention", "torclm_bf16p"], ["--attention", "sdpa"]):
            self.rejected(third[:3] + bad + third[5:], "--decode-route tc")
        self.rejected(third[:1] + third[3:5] + ["--attention", "torclm_gemm"] + third[5:],
                      "--decode-route tc")  # --exact's third reference: no tc route
        self.rejected(third[1:], "--decode-route tc")  # neither NVFP4 nor FP8
        # FP8 (0.7.0 V9): W8A16 decode rows, with W8A8 (or W8A8 but one projection) for the rest.
        fp8 = ["--dequantize-fp8"] + third[1:]
        for gemm_a in ([], ["--gemm-a", "fp8", "--mma-accumulation", "truncated:26"],
                       ["--gemm-a", "fp8:keep=qkv", "--mma-accumulation", "truncated:26"]):
            fields = generate.option_fields(self.parse(fp8 + gemm_a), here)
            self.assertEqual({k: fields[k] for k in tc}, tc)
        self.rejected(fp8[:3] + ["--attention", "torclm_bf16p"] + fp8[5:], "--decode-route tc")
        # W4A4 (0.8.0 W2): decode rows on the tc order, prompt rows on FP4 activations.
        fields = generate.option_fields(
            self.parse(third + ["--gemm-a", "fp4", "--fp4-mma-accumulation", "rz"]), here)
        self.assertEqual({k: fields[k] for k in tc}, tc)
        self.assertEqual(fields["gemm_a"], "fp4")
        self.rejected(fp8 + ["--gemm-a", "fp4"], "--dequantize-nvfp4")
        self.rejected(third[:-1] + ["gemv"], "invalid choice")

    def test_refusals(self):
        self.rejected(["--kv-cache-dtype", "fp16"], "invalid choice")
        for bad in ("fp4", "fp8:keep=gate", "fp8:down", "bf16:keep=down"):
            self.rejected(["--dequantize-fp8", "--gemm-a", bad], "--gemm-a")
        self.rejected(["--gemm-a", "fp8"], "needs --dequantize-fp8")
        for flag in (["--kv-cache-dtype", "fp8"], ["--dequantize-fp8", "--gemm-a", "fp8"]):
            self.rejected(["--attention", "torclm_gemm", "--teacher-forced-from", "r"] + flag,
                          "--exact")
        third = ["--dequantize-fp8", "--attention", "torclm_gemm_bf16p", "--teacher-forced-from",
                 "r", "--gemm-a", "fp8"]
        self.rejected(third, "needs --mma-accumulation")
        self.rejected(third + ["--mma-accumulation", "narrower:24"], "--mma-accumulation")
        self.rejected(third + ["--mma-accumulation", "fp32"], "--mma-accumulation")
        self.rejected(["--mma-accumulation", "wider"], "for the third reference")
        self.rejected(["--dequantize-fp8", "--attention", "torclm_bf16p", "--gemm-a", "fp8",
                       "--mma-accumulation", "wider"], "for the third reference")
        self.rejected(["--attention", "torclm_bf16p", "--teacher-forced-from", "r",
                       "--nudge-route"], "nudges a third reference")
        self.rejected(["--attention", "torclm_gemm_bf16p", "--teacher-forced-from", "r",
                       "--nudge-route", "--nudge-rope-freq"], "one nudge a run")
        self.rejected(["--attention", "torclm_gemm_bf16p", "--nudge-route"], "third reference")

    def test_the_fp8_prompt_attention(self):
        """0.9.0 W10: its first and third references need the FP8 KV cache; the third needs the
        MMA's model (which also serves W8A8), and may take the tc decode route."""
        kv = ["--kv-cache-dtype", "fp8"]
        first = self.parse(["--attention", "torclm_fp8attn"] + kv)
        self.assertEqual(first.attention, "torclm_fp8attn")
        self.parse(["--attention", "torclm_fp8attn", "--nudge-rope-freq",
                    "--teacher-forced-from", "r"] + kv)
        self.rejected(["--attention", "torclm_fp8attn"], "needs --kv-cache-dtype fp8")
        self.rejected(["--attention", "torclm_fp8attn", "--mma-accumulation", "truncated:26"]
                      + kv, "for the third reference")
        third = ["--dequantize-nvfp4", "--attention", "torclm_gemm_fp8attn",
                 "--teacher-forced-from", "r"] + kv
        self.rejected(third, "needs --mma-accumulation")
        self.rejected(third[:5] + ["--mma-accumulation", "truncated:26"], "needs --kv-cache")
        self.rejected(third[:2] + ["torclm_gemm_fp8attn", "--mma-accumulation",
                                   "truncated:26"] + kv, "third reference")  # teacher-forced
        here = Path(generate.__file__).parent
        tc = third + ["--mma-accumulation", "truncated:26", "--decode-route", "tc"]
        fields = generate.option_fields(self.parse(tc), here)
        self.assertEqual((fields["mma_accumulation"], fields["decode_route"]),
                         ("truncated:26", "tc"))
        self.parse(tc + ["--nudge-route"])
        fp8 = ["--dequantize-fp8"] + tc[1:] + ["--gemm-a", "fp8"]
        self.assertEqual(generate.option_fields(self.parse(fp8), here)["gemm_a"], "fp8")
        self.assertIn("torclm_gemm_fp8attn", generate.THIRD_REFERENCES)

    def test_accumulation_names_agree_with_w8a8(self):
        try:
            import w8a8
        except ImportError:
            return  # w8a8 needs torch
        for text in ("wider", "fp32-rn", "narrower:1", "narrower:23", "narrower:24",
                     "narrower:0", "narrower:07", "fp32", "narrower:x", "truncated:1",
                     "truncated:26", "truncated:32", "truncated:33", "truncated:0",
                     "truncated:026", "truncated"):
            try:
                w8a8.parse_accumulation(text)
                ok = True
            except ValueError:
                ok = False
            self.assertEqual(bool(generate.ACCUMULATION.fullmatch(text)), ok, text)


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
