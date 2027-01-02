"""Writes the reference outputs ("oracles") for one model, with Hugging Face transformers.

    python generate.py --model <snapshot folder> --out <new folder>
                       [--attention eager|sdpa|torclm_bf16p|torclm_gemm|torclm_gemm_bf16p
                                    |torclm_fp8attn|torclm_gemm_fp8attn]
                       [--teacher-forced-from <oracle folder>] [--reruns 2]
                       [--dequantize-fp8 | --dequantize-nvfp4] [--nudge-rope-freq | --nudge-route]
                       [--decode-route gemm|tc]
                       [--kv-cache-dtype bf16|fp8] [--gemm-a bf16|fp8[:keep=<projection>]|fp4]
                       [--mma-accumulation wider|fp32-rn|narrower:<bits>|truncated:<bits>]
                       [--dump-hidden <prompt id> --dump-dir <folder>]
                       [--hf-overrides <json>]
                       [--long-prompts <file> --sdpa-backend flash|efficient]

For each conversation in prompts.json it renders the chat template, tokenizes, decodes 64 tokens
greedily and records the top-20 log-probabilities at every generated position. `manifest.json`
records what produced them. The output folder must not exist: oracles are never overwritten, and
it is written under a temporary name and renamed at the end, so a failed run leaves nothing.

`--teacher-forced-from <folder>` adds, for each prompt, a forced decode: the prompt is prefilled,
then that folder's greedy ids are fed one at a time with the KV cache, the same shape as a free
run (a second reference to measure the first against). The file's own greedy_ids and top_logprobs are the
run's free decoding.

Everything is run `--reruns` times (default 2); the output is written only if the runs are
identical, bit for bit.

`--hf-overrides '{"rope_parameters": {"rope_type": "yarn", "factor": 4.0,
"original_max_position_embeddings": 32768}, "max_position_embeddings": 131072}'` changes the
model's configuration before loading, with the spelling `torclm serve` and vLLM take: only YaRN
RoPE settings and `max_position_embeddings` are accepted (see `parse_overrides`).

`--long-prompts <file> --sdpa-backend flash|efficient` is the long-prompt mode: the prompts come
from that file (made by `long_prompts.py`) instead of prompts.json, and attention is PyTorch's
fused SDPA restricted to one backend with `torch.nn.attention.sdpa_kernel`, so nothing falls back
to another kernel. Eager attention cannot run there (its score matrix grows with the square of
the prompt), so the two references are the two backends, the second teacher-forced from the
first. It needs `--attention sdpa`. A prompt that does not leave room for the generated tokens
within the model's positions (40,960 for Qwen3 without `--hf-overrides`) is refused.

`--attention torclm_bf16p` is the reference of TorcLM's default mode (`attention_p=bf16`): the
prompt rows' attention with the engine's rounding points, the softmax weights rounded to BF16
against a running maximum over key tiles of 64 (`bf16p_attention.py`, which says each rounding
point). It runs in FP32 matrix products with TF32 off. It also runs the long prompts, without
`--sdpa-backend` (its score block is bounded by computing 64 query rows at a time).

`--attention torclm_gemm` is the third reference of the `--exact` sets (the owner's decision of 8
December 2026): every projection computed as the engine's tensor-core GEMM route does (BF16
inputs, FP32 accumulation over k ascending in steps of 16, one rounding to BF16 per output) and
attention as the `--exact` path does (FP32 weights), `gemm_route.py`, which says each rounding
point. It runs teacher-forced from the eager reference (`--teacher-forced-from`), with TF32 off.

`--attention torclm_gemm_bf16p` is the third reference of the default mode's sets: every
projection as `torclm_gemm` computes it (`gemm_route.py`'s `gemm_route_linear`) and attention as
`torclm_bf16p` (`bf16p_attention.py`), teacher-forced from the `torclm_bf16p` reference.

`--attention torclm_fp8attn` and `--attention torclm_gemm_fp8attn` (0.9.0 W10) are the first
and third references of the opt-in FP8 prompt attention (`--prompt-attention fp8`): the prompt
rows' attention with both products in FP8 over the pool's codes (`attention_fp8.py`, which says
the scheme and each rounding point), decode rows as `torclm_bf16p`. Both need `--kv-cache-dtype
fp8` (the cache then also keeps the codes, `attention_fp8.Fp8CodesCache`, with the same read-back
values). `torclm_fp8attn` takes each product's exact value rounded once (`fake`);
`torclm_gemm_fp8attn` is a third reference (projections as `torclm_gemm_bf16p`, teacher-forced)
whose attention products follow the FP8 MMA's accumulation model, so it needs
`--mma-accumulation` (the GB10: `truncated:26`), which also serves `--gemm-a fp8`'s projections
when given; `--decode-route tc` applies to it as to `torclm_gemm_bf16p`. The manifest records
`prompt_attention` (`"fp8"`) and `attention_fp8_py_sha256`. The set's second reference is SDPA
(`--attention sdpa`), as for the other lossy sets.

`--dequantize-fp8` is required for a checkpoint whose `config.json` has a `quantization_config`
(an FP8 checkpoint), and refused for one without: no reference ever runs transformers' own FP8
path (FP8 activations). The weights are dequantized to BF16 by `fp8_dequantize.py`, in memory,
and the model is built by `from_pretrained` from that state dict (nothing written), with the
snapshot's generation config; every loaded projection is checked against the dequantized hashes.
The manifest records `weights` ("fp8 e4m3 dequantized to bf16"), `fp8_dequantize_py_sha256` and
`dequantized_sha256` (the SHA-256 of `fp8_dequantize.py --hashes-out`'s text). Such a run may be
teacher-forced from the BF16 model's reference (another revision), with eager attention: the
checkpoint's quality run (`cargo xtask oracle-quality`).

`--dequantize-nvfp4` is the same for an NVFP4 checkpoint (ModelOpt's layout, TorcLM 0.6.0): the
weights dequantized by `nvfp4_dequantize.py` (ModelOpt's own rule), `weights` "nvfp4 e2m1
dequantized to bf16", `nvfp4_dequantize_py_sha256` and `dequantized_sha256`. One of the two is
given for a quantized checkpoint, the one its `quantization_config` names.

`--nudge-rope-freq` is the sensitivity run of the lossy-mode rule: RoPE's `inv_freq[0]` raised to
the next FP32 value, nothing else changed, teacher-forced from the reference it nudges (same
attention); the manifest records `nudge` and the two values (`cargo xtask oracle-sensitivity`).

`--kv-cache-dtype fp8` and `--gemm-a fp8` (TorcLM 0.4.0's lossy options) make the references of
those configurations, the default mode's rounding plus each option's own, reproduced where the
engine rounds (both use the row rounding of `fp8_rows.py`, the engine's vectors):

- `--kv-cache-dtype fp8`: every key and value row is rounded to e4m3 with its scale when it is
  written to the cache, and every attention read, the prompt's own rows included, sees the
  rounded values (`fp8_kv.py`). Any checkpoint.
- `--gemm-a fp8` (an FP8 checkpoint, with `--dequantize-fp8`): the q, k, v, o, gate, up and down
  projections of every call of more than 16 rows (the engine's GEMM route) take FP8 activations
  with the checkpoint's own e4m3 weights and scales (`w8a8.py`); calls of 16 rows or fewer keep
  the BF16 dequantized weight (the engine's GEMV route). `fp8:keep=<projection>` (`qkv`, `o`,
  `gate_up`, `down`) leaves one projection on BF16 activations, the engine's
  `fp8-except-<projection>`. The first and second references take the formula's value in float64
  (`fake`); the third (`torclm_gemm_bf16p`) the kernel's order, which needs the FP8 MMA's
  accumulation model, `--mma-accumulation` (`blocked`).
- `--gemm-a fp4` (an NVFP4 checkpoint, with `--dequantize-nvfp4`; TorcLM 0.6.0's W4A4): the
  same projections of every call of more than 16 rows take FP4 activations, quantized with the
  checkpoint's static `input_scale` as ModelOpt does, with the checkpoint's own E2M1 weights and
  scales and the output times `alpha` (`w4a4.py`); calls of 16 rows or fewer keep the BF16
  dequantized weight (W4A16). The first and second references take the value in float64
  (`fake`); the third the MMA's steps of 64 values with an FP32 accumulator (`mma64`), recorded
  as `fp4_mma_accumulation`.

The manifest records `kv_cache_dtype` and `gemm_a` (the engine's spelling) only when they are
not BF16, with the SHA-256 of the files that computed them (`fp8_rows_py_sha256`,
`fp8_kv_py_sha256`, `w8a8_py_sha256`, `w4a4_py_sha256`) and `mma_accumulation`. A run teacher-forced from a
reference must have its configuration, except the quality run (eager, from a reference with
neither option). `--attention torclm_gemm` (the `--exact` sets') takes neither option.

`--nudge-route` is the route nudge of the sensitivity method (the owner's decision of 11 December
2026): a third reference (`torclm_gemm*`) again, every call of 16 rows or fewer (decode rows,
`lm_head` included) on the engine's GEMV order (`gemv_route.py`) instead of the GEMM's, nothing
else changed, teacher-forced from the same reference as the third. The manifest records `nudge`
(`"route: decode rows on the GEMV order"`) and `gemv_route_py_sha256`; `cargo xtask
oracle-sensitivity` measures it against the third reference.

`--decode-route tc` (0.7.0) is the third reference of the tensor-core decode route: with
`--attention torclm_gemm_bf16p` on an NVFP4 checkpoint (W4A16; 0.7.0 V3) or an FP8 checkpoint
(W8A16 decode rows, with or without `--gemm-a fp8[:keep=...]` for the larger calls; 0.7.0 V9),
or with `--gemm-a fp4` on an NVFP4 checkpoint (W4A4: BF16 activations on the decode rows, FP4
activations on the larger calls only; 0.8.0 W2), every projection call of 16 rows or fewer takes the order of the engine's tensor-core decode kernel (`gemv_tc_route.py`) at its
fused launch's split count, and `lm_head`'s the BF16 GEMV order (`gemv_route.py`); larger calls
stay on the GEMM order. The manifest records `decode_route` (`"tc"`), `gemv_tc_route_py_sha256`
and `gemv_route_py_sha256`. With `--nudge-route` too, the route nudge of that third reference:
its calls of 16 rows or fewer on the GEMV order instead, `decode_route` kept. Without the option
(`gemm`, the default) a third reference is as before and its manifest unchanged.

`--dump-hidden <prompt id> --dump-dir <folder>` writes `hidden-<id>.safetensors` with the
embeddings and the output of each decoder layer over the prompt's tokens (BF16,
`[tokens, hidden size]`), for finding the layer where an implementation departs. The dump is a
scratch file: keep it outside the repository and never commit it.
"""
import argparse, contextlib, datetime, hashlib, json, os, re, shutil, subprocess, sys
from pathlib import Path

# Deterministic cuBLAS needs this before the first CUDA call.
os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")

NEW_TOKENS, TOP_K = 64, 20

# What --hf-overrides accepts: the keys `torclm serve --hf-overrides` implements, nothing else.
OVERRIDE_KEYS = ("rope_parameters", "rope_scaling", "max_position_embeddings")
ROPE_KEYS = ("rope_type", "factor", "original_max_position_embeddings", "rope_theta")
MAX_YARN_FACTOR = 4.0
SDPA_BACKENDS = {"flash": "FLASH_ATTENTION", "efficient": "EFFICIENT_ATTENTION"}
ATTENTIONS = ["eager", "sdpa", "torclm_bf16p", "torclm_gemm", "torclm_gemm_bf16p",
              "torclm_fp8attn", "torclm_gemm_fp8attn"]
# Third references: teacher-forced from their set's first, standard prompts only.
THIRD_REFERENCES = ("torclm_gemm", "torclm_gemm_bf16p", "torclm_gemm_fp8attn")
# The FP8 prompt attention's references (0.9.0 W10, attention_fp8.py).
FP8_ATTENTIONS = ("torclm_fp8attn", "torclm_gemm_fp8attn")
WEIGHTS_BF16, WEIGHTS_FP8 = "bf16", "fp8 e4m3 dequantized to bf16"
WEIGHTS_NVFP4 = "nvfp4 e2m1 dequantized to bf16"
NUDGE = "rope inv_freq[0] + 1 FP32 ulp"
NUDGE_ROUTE = "route: decode rows on the GEMV order"
# `--decode-route`: the order of a third reference's calls of 16 rows or fewer (`gemm`: the GEMM's,
# as before 0.7.0; `tc`: the tensor-core decode kernel's, gemv_tc_route.py).
DECODE_ROUTES = ("gemm", "tc")
KV_DTYPES = ("bf16", "fp8")
# `--gemm-a fp8:keep=<p>`: the engine's projection names (`torclm_model::Projection`).
KEEP_PROJECTIONS = ("qkv", "o", "gate_up", "down")
# `--mma-accumulation`: the names `w8a8.parse_accumulation` reads (checked here without torch).
ACCUMULATION = re.compile(r"wider|fp32-rn|narrower:([1-9]|1[0-9]|2[0-3])|truncated:([1-9]|[12][0-9]|3[0-2])")


def sha256(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def driver_version():
    out = subprocess.run(["nvidia-smi", "--query-gpu=driver_version", "--format=csv,noheader"],
                         capture_output=True, text=True)
    return out.stdout.strip() or "unknown"


def hub_id(model):
    """The hub id from a Hugging Face cache snapshot path, `.../models--<owner>--<name>/snapshots/<rev>`
    (`models--<name>` gives `<name>`), as `torclm serve` names such a folder; None for other paths."""
    parts = Path(model).parts
    if len(parts) < 3 or parts[-2] != "snapshots" or not parts[-3].startswith("models--"):
        return None
    name = parts[-3][len("models--"):].split("--")
    return "/".join(name) if len(name) <= 2 and all(name) else None


def _is_number(v):
    return isinstance(v, (int, float)) and not isinstance(v, bool)


def parse_overrides(text):
    """`--hf-overrides` JSON to `{"rope_parameters": {...}[, "max_position_embeddings": n]}`.

    Accepted: `rope_parameters` (or its older name `rope_scaling`, not both) with `rope_type`
    "yarn", `factor` in (1, 4], `original_max_position_embeddings` and optionally `rope_theta`
    (checked against the model's at load); `max_position_embeddings` at most
    `original_max_position_embeddings x factor`. Any other key is refused by name. Raises
    ValueError with the reason."""
    try:
        doc = json.loads(text)
    except json.JSONDecodeError as e:
        raise ValueError(f"not JSON: {e}") from None
    if not isinstance(doc, dict):
        raise ValueError("must be a JSON object")
    unknown = sorted(set(doc) - set(OVERRIDE_KEYS))
    if unknown:
        raise ValueError(f"unsupported key {unknown[0]!r} (accepted: {', '.join(OVERRIDE_KEYS)})")
    if "rope_parameters" in doc and "rope_scaling" in doc:
        raise ValueError("give rope_parameters or rope_scaling, not both")
    rope = doc.get("rope_parameters", doc.get("rope_scaling"))
    if rope is None:
        raise ValueError("needs rope_parameters")
    if not isinstance(rope, dict):
        raise ValueError("rope_parameters must be a JSON object")
    unknown = sorted(set(rope) - set(ROPE_KEYS))
    if unknown:
        raise ValueError(f"unsupported rope_parameters key {unknown[0]!r} (accepted: {', '.join(ROPE_KEYS)})")
    if rope.get("rope_type") != "yarn":
        raise ValueError('rope_parameters.rope_type must be "yarn"')
    factor = rope.get("factor")
    if not _is_number(factor) or not 1.0 < factor <= MAX_YARN_FACTOR:
        raise ValueError(f"rope_parameters.factor must be a number in (1, {MAX_YARN_FACTOR:g}]")
    original = rope.get("original_max_position_embeddings")
    if not isinstance(original, int) or isinstance(original, bool) or original < 1:
        raise ValueError("rope_parameters.original_max_position_embeddings must be a positive integer")
    out_rope = {"rope_type": "yarn", "factor": float(factor),
                "original_max_position_embeddings": original}
    if "rope_theta" in rope:
        if not _is_number(rope["rope_theta"]) or rope["rope_theta"] <= 0:
            raise ValueError("rope_parameters.rope_theta must be a positive number")
        out_rope["rope_theta"] = rope["rope_theta"]
    out = {"rope_parameters": out_rope}
    if "max_position_embeddings" in doc:
        n = doc["max_position_embeddings"]
        if not isinstance(n, int) or isinstance(n, bool) or not 1 <= n <= original * factor:
            raise ValueError("max_position_embeddings must be a positive integer, at most "
                             "original_max_position_embeddings x factor")
        out["max_position_embeddings"] = n
    return out


def is_nvfp4(config):
    """True when a `config.json` (a dict) names ModelOpt's NVFP4 quantization."""
    q = config.get("quantization_config")
    return isinstance(q, dict) and q.get("quant_algo") == "NVFP4"


def weights_of(config, dequantize_fp8, dequantize_nvfp4=False):
    """The references' `weights` for a checkpoint's `config.json` (a dict): `--dequantize-fp8` is
    required for an FP8 checkpoint (a `quantization_config`), `--dequantize-nvfp4` for an NVFP4
    one (`quant_algo` NVFP4), and both are refused for a BF16 one. Raises ValueError with the
    reason."""
    quantized = "quantization_config" in config
    nvfp4 = is_nvfp4(config)
    if quantized and not (dequantize_fp8 or dequantize_nvfp4):
        flag = "--dequantize-nvfp4" if nvfp4 else "--dequantize-fp8"
        raise ValueError("the checkpoint is quantized (config.json has quantization_config): "
                         f"give {flag} (no reference runs transformers' own quantized path)")
    if (dequantize_fp8 or dequantize_nvfp4) and not quantized:
        raise ValueError("--dequantize-fp8 and --dequantize-nvfp4 are for a quantized checkpoint; "
                         "config.json has no quantization_config")
    if dequantize_nvfp4 and not nvfp4:
        raise ValueError("--dequantize-nvfp4 is for an NVFP4 checkpoint (quant_algo NVFP4)")
    if dequantize_fp8 and nvfp4:
        raise ValueError("the checkpoint is NVFP4 (quant_algo NVFP4): give --dequantize-nvfp4")
    if not quantized:
        return WEIGHTS_BF16
    return WEIGHTS_NVFP4 if nvfp4 else WEIGHTS_FP8


def load_config(model_path, overrides, config_dict=None):
    """The model's configuration (from `config_dict` when given, else the snapshot's file) with
    `overrides` (from `parse_overrides`) applied, or as it is."""
    from transformers import AutoConfig
    if config_dict is None:
        config = AutoConfig.from_pretrained(model_path)
    else:
        rest = dict(config_dict)
        config = AutoConfig.for_model(rest.pop("model_type"), **rest)
    if overrides is None:
        return config
    rope = dict(overrides["rope_parameters"])
    theta = config.rope_parameters["rope_theta"]
    if rope.setdefault("rope_theta", theta) != theta:
        sys.exit(f"--hf-overrides: rope_theta {rope['rope_theta']} is not the model's {theta}")
    config.rope_parameters = {**config.rope_parameters, **rope}
    if "max_position_embeddings" in overrides:
        config.max_position_embeddings = overrides["max_position_embeddings"]
    return config


def rope_facts(model, overrides):
    """What the loaded model's RoPE is, checked against the override (YaRN's attention factor is
    0.1 ln(factor) + 1); recorded in the manifest."""
    import math
    rotary = model.model.rotary_emb
    facts = {"rope_type": rotary.rope_type, "attention_scaling": rotary.attention_scaling,
             "inv_freq_dtype": str(rotary.inv_freq.dtype).replace("torch.", "")}
    if overrides is not None:
        factor = overrides["rope_parameters"]["factor"]
        if rotary.rope_type != "yarn" or facts["inv_freq_dtype"] != "float32" or not math.isclose(
                rotary.attention_scaling, 0.1 * math.log(factor) + 1.0, rel_tol=1e-12):
            sys.exit(f"--hf-overrides did not take: {facts}")
    return facts


def parse_gemm_a(text):
    """`--gemm-a`: `bf16`, `fp8`, `fp8:keep=<projection>` or `fp4` to `(gemm_a, keep)`, `gemm_a`
    in the engine's spelling (`bf16`, `fp8`, `fp8-except-<projection>`, `fp4`). Raises
    ValueError."""
    if text in ("bf16", "fp8", "fp4"):
        return text, None
    head, _, keep = text.partition(":keep=")
    if head == "fp8" and keep in KEEP_PROJECTIONS:
        return f"fp8-except-{keep}", keep
    raise ValueError(f"{text!r}: bf16, fp8, fp8:keep=<{'|'.join(KEEP_PROJECTIONS)}> or fp4")


def configuration(manifest):
    """`(kv_cache_dtype, gemm_a)` a manifest records (absent: `bf16`)."""
    return manifest.get("kv_cache_dtype", "bf16"), manifest.get("gemm_a", "bf16")


def option_fields(args, here):
    """The manifest fields of `--kv-cache-dtype`, `--gemm-a` and `--nudge-route` (`here`: the
    folder of the files they hash); empty without them, so other manifests keep their shape."""
    fields = {}
    if args.kv_cache_dtype != "bf16":
        fields.update({"kv_cache_dtype": args.kv_cache_dtype,
                       "fp8_rows_py_sha256": sha256(here / "fp8_rows.py"),
                       "fp8_kv_py_sha256": sha256(here / "fp8_kv.py")})
    if args.gemm_a == "fp4":
        fields.update({"gemm_a": args.gemm_a, "w4a4_py_sha256": sha256(here / "w4a4.py")})
        if args.attention in THIRD_REFERENCES:
            import w4a4
            fields["fp4_mma_accumulation"] = w4a4.accumulation_field(args.fp4_mma_accumulation)
    elif args.gemm_a != "bf16":
        fields.update({"gemm_a": args.gemm_a,
                       "fp8_rows_py_sha256": sha256(here / "fp8_rows.py"),
                       "w8a8_py_sha256": sha256(here / "w8a8.py")})
    if args.mma_accumulation:
        fields["mma_accumulation"] = args.mma_accumulation
    if args.decode_route == "tc":
        fields.update({"decode_route": "tc",
                       "gemv_tc_route_py_sha256": sha256(here / "gemv_tc_route.py"),
                       "gemv_route_py_sha256": sha256(here / "gemv_route.py")})
    if args.nudge_route:
        fields.update({"nudge": NUDGE_ROUTE, "gemv_route_py_sha256": sha256(here / "gemv_route.py")})
    return fields


def parse_args(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--model", required=True, help="snapshot folder: .../snapshots/<revision>")
    ap.add_argument("--out", required=True, help="new folder for the results")
    ap.add_argument("--attention", choices=ATTENTIONS, default="eager",
                    help="attention implementation (eager: the plain maths, no fused kernel; "
                         "torclm_bf16p: the engine's default-mode rounding, bf16p_attention.py; "
                         "torclm_gemm: the --exact engine's projections and attention, gemm_route.py; "
                         "torclm_gemm_bf16p: the engine's projections with torclm_bf16p attention)")
    ap.add_argument("--teacher-forced-from", metavar="DIR",
                    help="oracle folder whose greedy ids are fed back after the prefilled prompt, one at a time with the KV cache")
    ap.add_argument("--reruns", type=int, default=2,
                    help="how many times everything is run; the runs must be identical")
    ap.add_argument("--dump-hidden", metavar="PROMPT_ID", help="dump the hidden states of one prompt")
    ap.add_argument("--dump-dir", metavar="DIR", help="folder for the hidden-state dump")
    ap.add_argument("--hf-overrides", metavar="JSON",
                    help="YaRN RoPE settings applied to the model's configuration before loading")
    ap.add_argument("--long-prompts", metavar="FILE",
                    help="prompts file made by long_prompts.py, instead of prompts.json")
    ap.add_argument("--sdpa-backend", choices=sorted(SDPA_BACKENDS),
                    help="the only SDPA backend allowed (long-prompt mode)")
    ap.add_argument("--dequantize-fp8", action="store_true",
                    help="an FP8 checkpoint: its weights dequantized to BF16 by fp8_dequantize.py")
    ap.add_argument("--dequantize-nvfp4", action="store_true",
                    help="an NVFP4 checkpoint: its weights dequantized to BF16 by nvfp4_dequantize.py")
    ap.add_argument("--nudge-rope-freq", action="store_true",
                    help="the sensitivity run: RoPE inv_freq[0] raised by one FP32 step")
    ap.add_argument("--nudge-route", action="store_true",
                    help="the route nudge: a third reference's calls of 16 rows or fewer on the "
                         "GEMV order (gemv_route.py)")
    ap.add_argument("--decode-route", choices=DECODE_ROUTES, default="gemm",
                    help="tc: a third reference's calls of 16 rows or fewer on the tensor-core "
                         "decode kernel's order (gemv_tc_route.py; NVFP4 W4A16 or W4A4, or FP8, "
                         "default mode)")
    ap.add_argument("--kv-cache-dtype", choices=KV_DTYPES, default="bf16",
                    help="fp8: keys and values rounded as the engine's FP8 pool stores them")
    ap.add_argument("--gemm-a", default="bf16", metavar="bf16|fp8[:keep=<projection>]|fp4",
                    help="fp8: FP8 activations on the GEMM route's projections (W8A8); fp4: FP4 "
                         "activations on an NVFP4 checkpoint's (W4A4)")
    ap.add_argument("--mma-accumulation", metavar="MODEL",
                    help="the FP8 MMA's accumulation (wider, fp32-rn, narrower:<bits>, truncated:<bits>; "
                         "the GB10: truncated:26), for the "
                         "third reference under --gemm-a fp8")
    ap.add_argument("--fp4-mma-accumulation", metavar="MODEL",
                    help="the FP4 MMA's accumulation as the engine's fp4mma_accumulation check "
                         "printed (wider, rz, or undetermined), for the third reference under "
                         "--gemm-a fp4")
    args = ap.parse_args(argv)
    try:
        args.gemm_a, args.gemm_a_keep = parse_gemm_a(args.gemm_a)
    except ValueError as e:
        ap.error(f"--gemm-a: {e}")
    lossy = args.kv_cache_dtype != "bf16" or args.gemm_a != "bf16"
    if args.dequantize_fp8 and args.dequantize_nvfp4:
        ap.error("--dequantize-fp8 and --dequantize-nvfp4: one checkpoint format a run")
    fp8_a = args.gemm_a.startswith("fp8")
    if fp8_a and not args.dequantize_fp8:
        ap.error("--gemm-a fp8 runs an FP8 checkpoint's own weights: it needs --dequantize-fp8")
    if args.gemm_a == "fp4" and not args.dequantize_nvfp4:
        ap.error("--gemm-a fp4 runs an NVFP4 checkpoint's own weights: it needs "
                 "--dequantize-nvfp4")
    if lossy and args.attention == "torclm_gemm":
        ap.error("--attention torclm_gemm is the --exact sets' third reference, and --exact "
                 "keeps a BF16 KV cache and BF16 activations")
    blocked = fp8_a and args.attention in THIRD_REFERENCES
    if blocked and not args.mma_accumulation:
        ap.error("the third reference under --gemm-a fp8 computes in the kernel's order: it "
                 "needs --mma-accumulation (the FP8 MMA's model, from the engine's probe)")
    fp4_third = args.gemm_a == "fp4" and args.attention in THIRD_REFERENCES
    if fp4_third and args.fp4_mma_accumulation not in ("wider", "rz", "undetermined"):
        ap.error("the third reference under --gemm-a fp4 needs --fp4-mma-accumulation wider, rz "
                 "or undetermined (what the engine's fp4mma_accumulation check printed; another "
                 "model needs its own order in w4a4.py first)")
    if args.fp4_mma_accumulation and not fp4_third:
        ap.error("--fp4-mma-accumulation is for the third reference under --gemm-a fp4")
    fp8attn_third = args.attention == "torclm_gemm_fp8attn"
    if args.attention in FP8_ATTENTIONS and args.kv_cache_dtype != "fp8":
        ap.error(f"--attention {args.attention} (the FP8 prompt attention) reads the FP8 KV "
                 "cache's codes: it needs --kv-cache-dtype fp8")
    if fp8attn_third and not args.mma_accumulation:
        ap.error("--attention torclm_gemm_fp8attn computes the attention products in the FP8 "
                 "MMA's order: it needs --mma-accumulation (the FP8 MMA's model, from the "
                 "engine's probe)")
    if args.mma_accumulation and not (blocked or fp8attn_third):
        ap.error("--mma-accumulation is for the third reference under --gemm-a fp8 or of the "
                 "FP8 prompt attention (--attention torclm_gemm_fp8attn)")
    if args.mma_accumulation and not ACCUMULATION.fullmatch(args.mma_accumulation):
        ap.error(f"--mma-accumulation {args.mma_accumulation!r}: wider, fp32-rn, "
                 "narrower:<bits> (1 to 23) or truncated:<bits> (1 to 32; w8a8.py's models)")
    if args.nudge_route and args.attention not in THIRD_REFERENCES:
        ap.error("--nudge-route nudges a third reference: it needs --attention torclm_gemm or "
                 "torclm_gemm_bf16p")
    tc_weights = ((args.dequantize_nvfp4 and args.gemm_a in ("bf16", "fp4"))
                  or (args.dequantize_fp8 and args.gemm_a != "fp4"))
    if args.decode_route == "tc" and (args.attention not in ("torclm_gemm_bf16p",
                                                             "torclm_gemm_fp8attn")
                                      or not tc_weights):
        ap.error("--decode-route tc is the default-mode third reference of an NVFP4 checkpoint "
                 "(--dequantize-nvfp4: W4A16 without --gemm-a, or W4A4 with --gemm-a fp4) or of "
                 "an FP8 checkpoint (--dequantize-fp8, --gemm-a bf16 or fp8[:keep=...]): it "
                 "needs --attention torclm_gemm_bf16p (or torclm_gemm_fp8attn)")
    if args.nudge_route and args.nudge_rope_freq:
        ap.error("one nudge a run: --nudge-route or --nudge-rope-freq")
    if args.reruns < 1:
        ap.error("--reruns must be at least 1")
    if bool(args.dump_hidden) != bool(args.dump_dir):
        ap.error("--dump-hidden and --dump-dir go together")
    if args.hf_overrides is not None:
        try:
            args.hf_overrides = parse_overrides(args.hf_overrides)
        except ValueError as e:
            ap.error(f"--hf-overrides: {e}")
    if args.sdpa_backend and not args.long_prompts:
        ap.error("--sdpa-backend needs --long-prompts")
    if args.long_prompts and not args.sdpa_backend and args.attention != "torclm_bf16p":
        ap.error("--long-prompts needs --sdpa-backend (or --attention torclm_bf16p)")
    if args.sdpa_backend and args.attention != "sdpa":
        ap.error("--sdpa-backend needs --attention sdpa")
    if args.attention in THIRD_REFERENCES and (args.long_prompts or not args.teacher_forced_from):
        ap.error(f"--attention {args.attention} is a third reference: it needs "
                 "--teacher-forced-from and runs the standard prompts only")
    if args.nudge_rope_freq and not args.teacher_forced_from:
        ap.error("--nudge-rope-freq is a sensitivity run: it needs --teacher-forced-from "
                 "(the reference it nudges)")
    config_file = Path(args.model) / "config.json"
    if config_file.is_file():
        try:
            weights_of(json.loads(config_file.read_text(encoding="utf-8")), args.dequantize_fp8,
                       args.dequantize_nvfp4)
        except ValueError as e:
            ap.error(str(e))
    if args.long_prompts and args.dump_hidden:
        ap.error("--dump-hidden reads prompts.json, not --long-prompts")
    return args


def top_k_rows(logprobs):
    """[n, vocab] log-probabilities to a list (one per row) of [id, log-probability] x TOP_K."""
    vals, idx = logprobs.topk(TOP_K)
    return [[[i, v] for i, v in zip(ids, vs)] for ids, vs in zip(idx.tolist(), vals.tolist())]


def cache_kwargs(cache):
    """`past_key_values` from the cache factory `cache` (`--kv-cache-dtype fp8`), or nothing: the
    model then makes its own cache, as it always did."""
    return {} if cache is None else {"past_key_values": cache()}


def free_run(torch, model, ids, cache=None):
    """Greedy decoding of NEW_TOKENS from `ids` ([1, tokens]): the ids and the top-k rows."""
    with torch.no_grad():
        gen = model.generate(ids, do_sample=False, max_new_tokens=NEW_TOKENS,
                             output_logits=True, return_dict_in_generate=True,
                             **cache_kwargs(cache))
    new = gen.sequences[0, ids.shape[1]:].tolist()
    # one [1, vocab] tensor per generated token
    lp = torch.stack([torch.log_softmax(step[0].float(), dim=-1) for step in gen.logits])
    return new, top_k_rows(lp)


def teacher_forced(torch, model, ids, ref, cache=None):
    """The reference's greedy ids fed back one at a time, in the same shape as the free run.

    The prompt is prefilled once, then each of the reference's ids goes in as a one-token step
    with the KV cache, exactly as `generate` does; the log-probabilities after each step are
    kept. (One full-sequence pass would use other matrix shapes and measure more than the
    attention implementation.) Returns this run's top-k at each generated position and its
    log-probabilities of the reference's top-k ids, in the reference's order."""
    n = len(ref["greedy_ids"])
    rows = []
    with torch.no_grad():
        out = model(input_ids=ids, use_cache=True, logits_to_keep=1, **cache_kwargs(cache))
        rows.append(out.logits[0, -1].float())
        for token in ref["greedy_ids"][:-1]:  # the last id's own next-token row is not needed
            step = torch.tensor([[token]], device=ids.device)
            out = model(input_ids=step, past_key_values=out.past_key_values, use_cache=True)
            rows.append(out.logits[0, -1].float())
    lp = torch.log_softmax(torch.stack(rows), dim=-1)
    assert lp.shape[0] == n
    ref_ids = torch.tensor([[e[0] for e in row] for row in ref["top_logprobs"]], device=ids.device)
    of_ref = lp.gather(1, ref_ids)
    return {
        "ids": ref["greedy_ids"],
        "top_logprobs": top_k_rows(lp),
        "reference_top_logprobs": [[[i, v] for i, v in zip(ri, vs)]
                                   for ri, vs in zip(ref_ids.tolist(), of_ref.tolist())],
    }


def run_all(torch, model, tok, prompts, refs, eos, cache=None):
    results = []
    for p in prompts:
        o = p["options"]
        text = tok.apply_chat_template(
            p["messages"], tools=o["tools"], add_generation_prompt=o["add_generation_prompt"],
            enable_thinking=o["enable_thinking"], tokenize=False)
        ids = tok(text, add_special_tokens=False, return_tensors="pt").input_ids.to("cuda")
        if ids.shape[1] + NEW_TOKENS > model.config.max_position_embeddings:
            sys.exit(f"{p['id']}: {ids.shape[1]} prompt tokens + {NEW_TOKENS} do not fit in the "
                     f"model's {model.config.max_position_embeddings} positions")
        new, top = free_run(torch, model, ids, cache)
        assert len(new) == NEW_TOKENS or new[-1] in eos, (p["id"], len(new))
        result = {"id": p["id"], "messages": p["messages"], "options": o, "text": text,
                  "input_ids": ids[0].tolist(), "greedy_ids": new,
                  "greedy_text": tok.decode(new), "top_logprobs": top}
        if refs is not None:
            ref = refs[p["id"]]
            if ref["input_ids"] != result["input_ids"]:
                sys.exit(f"{p['id']}: the prompt's token ids differ from the reference's")
            result["teacher_forced"] = teacher_forced(torch, model, ids, ref, cache)
        results.append(result)
        print(p["id"], len(ids[0]), "prompt tokens,", len(new), "generated, peak",
              f"{torch.cuda.max_memory_allocated() / 2**30:.1f} GiB allocated", flush=True)
    return results


def dump_hidden(torch, model, tok, prompt, dump_dir, cache=None):
    """Embeddings and each decoder layer's output over the prompt, BF16 [tokens, hidden]."""
    from safetensors.torch import save_file
    target = Path(dump_dir) / f"hidden-{prompt['id']}.safetensors"
    if target.exists():
        sys.exit(f"{target} exists: not overwriting")
    o = prompt["options"]
    text = tok.apply_chat_template(
        prompt["messages"], tools=o["tools"], add_generation_prompt=o["add_generation_prompt"],
        enable_thinking=o["enable_thinking"], tokenize=False)
    ids = tok(text, add_special_tokens=False, return_tensors="pt").input_ids.to("cuda")
    tensors, hooks = {}, []

    def keep(name):
        def hook(_module, _inputs, output):
            out = output[0] if isinstance(output, tuple) else output
            tensors[name] = out[0].detach().to("cpu").contiguous()  # drop the batch dimension
        return hook

    # transformers' last hidden_states entry is taken after the final norm, so use hooks instead
    hooks.append(model.model.embed_tokens.register_forward_hook(keep("embeddings")))
    for i, layer in enumerate(model.model.layers):
        hooks.append(layer.register_forward_hook(keep(f"layer.{i}")))
    try:
        with torch.no_grad():
            model(input_ids=ids, **cache_kwargs(cache))
    finally:
        for h in hooks:
            h.remove()
    assert len(tensors) == 1 + len(model.model.layers), sorted(tensors)
    Path(dump_dir).mkdir(parents=True, exist_ok=True)
    save_file(tensors, str(target))
    print("hidden states of", prompt["id"], "->", target.name, flush=True)


def load_model(torch, model_path, overrides, attention, dequantize_fp8, dequantize_nvfp4=False):
    """The model on the CPU, BF16, and its manifest fields (`weights`, and for a quantized
    checkpoint `fp8_dequantize_py_sha256` or `nvfp4_dequantize_py_sha256`, and
    `dequantized_sha256`). A quantized checkpoint is dequantized by its script in memory and built
    by `from_pretrained` from that state dict, with the snapshot's generation config; every loaded
    projection must have the dequantized bits."""
    from transformers import MODEL_FOR_CAUSAL_LM_MAPPING, AutoModelForCausalLM, GenerationConfig
    here = Path(__file__).resolve().parent
    if not (dequantize_fp8 or dequantize_nvfp4):
        config = load_config(model_path, overrides)
        model = AutoModelForCausalLM.from_pretrained(
            model_path, config=config, dtype=torch.bfloat16, attn_implementation=attention)
        return model, {"weights": WEIGHTS_BF16}
    sys.path.insert(0, str(here))
    import fp8_dequantize
    flag = "--dequantize-nvfp4" if dequantize_nvfp4 else "--dequantize-fp8"
    if dequantize_nvfp4:
        import nvfp4_dequantize
        config_dict, state, projections = nvfp4_dequantize.dequantize_with_names(model_path)
        script, weights = "nvfp4_dequantize.py", WEIGHTS_NVFP4
    else:
        config_dict, state, projections = fp8_dequantize.dequantize_with_names(model_path)
        script, weights = "fp8_dequantize.py", WEIGHTS_FP8
    hashes = fp8_dequantize.hashes_json(state, projections)
    config = load_config(model_path, overrides, config_dict)
    # The class AutoModelForCausalLM would pick; from_pretrained with no folder and a state dict
    # builds it from that state, nothing read from the snapshot's weight files.
    model, info = MODEL_FOR_CAUSAL_LM_MAPPING[type(config)].from_pretrained(
        None, config=config, state_dict=state, dtype=torch.bfloat16,
        attn_implementation=attention, output_loading_info=True)
    del state
    left = {k: v for k, v in info.items() if v}
    if left:
        sys.exit(f"{flag}: the dequantized state did not load exactly: {left}")
    if fp8_dequantize.hashes_json(model.state_dict(), projections) != hashes:
        sys.exit(f"{flag}: a loaded projection differs from its dequantized bits")
    model.generation_config = GenerationConfig.from_pretrained(model_path)
    return model, {
        "weights": weights,
        script.replace(".", "_") + "_sha256": sha256(here / script),
        "dequantized_sha256": hashlib.sha256(hashes).hexdigest(),
    }


def base_snapshot(model_dir, ref_manifest):
    """The snapshot folder of the model a reference was made for, in the same Hugging Face
    cache as `model_dir` (`<cache>/models--<owner>--<name>/snapshots/<revision>`)."""
    cache = Path(model_dir).parent.parent.parent
    repo = "models--" + ref_manifest["model"].replace("/", "--")
    return cache / repo / "snapshots" / ref_manifest["revision"]


def config_differences(fp8_config, base_config):
    """The fields in which two loaded transformers configurations differ, apart from the
    quantization, the path and the library version: empty when the FP8 checkpoint is a
    quantization of that BF16 model."""
    skip = {"_name_or_path", "transformers_version", "quantization_config"}
    a = {k: v for k, v in fp8_config.to_dict().items() if k not in skip}
    b = {k: v for k, v in base_config.to_dict().items() if k not in skip}
    return sorted(k for k in set(a) | set(b) if a.get(k) != b.get(k))


def nudge_rope(torch, model):
    """Raises RoPE's `inv_freq[0]` (FP32) to the next FP32 value, in place: the sensitivity run's
    one-step nudge. Returns the manifest's fields (`nudge` and the two values, hex)."""
    inv = model.model.rotary_emb.inv_freq
    if inv.dtype != torch.float32:
        sys.exit(f"--nudge-rope-freq: inv_freq is {inv.dtype}, not float32")
    before = inv[0].item()
    inv[0] = torch.nextafter(inv[0], torch.tensor(float("inf"), device=inv.device))
    return {"nudge": NUDGE, "nudge_inv_freq0": {"from": before.hex(), "to": inv[0].item().hex()}}


def main():
    args = parse_args()
    model_dir = Path(args.model).resolve()
    revision = Path(args.model).name
    if not re.fullmatch(r"[0-9a-f]{40}", revision):
        sys.exit(f"--model must end in the 40-hex revision folder, not '{revision}'")
    model_id = hub_id(args.model)
    if model_id is None:
        sys.exit("--model must be a Hugging Face cache snapshot: .../models--<owner>--<name>/snapshots/<revision>")
    out = Path(args.out)
    tmp = out.with_name(out.name + ".tmp")
    for p in (out, tmp):
        if p.exists():
            sys.exit(f"{p} exists: oracles are never overwritten; write a new folder")
    here = Path(__file__).resolve().parent
    prompts_path = Path(args.long_prompts) if args.long_prompts else here / "prompts.json"
    prompts = json.loads(prompts_path.read_text(encoding="utf-8"))
    if args.dump_hidden and args.dump_hidden not in [p["id"] for p in prompts]:
        sys.exit(f"--dump-hidden: no prompt '{args.dump_hidden}'")

    refs = ref_manifest = None
    if args.teacher_forced_from:
        ref_dir = Path(args.teacher_forced_from)
        ref_manifest = json.loads((ref_dir / "manifest.json").read_text(encoding="utf-8"))
        if "nudge" in ref_manifest:
            sys.exit("--teacher-forced-from is a sensitivity run, not a reference")
        # Another revision only for an FP8 checkpoint's quality run: eager, from a BF16 reference.
        quality_run = ((args.dequantize_fp8 or args.dequantize_nvfp4) and args.attention == "eager"
                       and not args.nudge_rope_freq
                       and ref_manifest.get("weights", WEIGHTS_BF16) == WEIGHTS_BF16)
        if ref_manifest["revision"] != revision and not quality_run:
            sys.exit("--teacher-forced-from is a reference for another revision")
        if ref_manifest["revision"] != revision:
            base_dir = base_snapshot(model_dir, ref_manifest)
            if not (base_dir / "config.json").is_file():
                sys.exit(f"the quality run's reference was made for {ref_manifest['model']} at "
                         f"{ref_manifest['revision']}: its snapshot ({base_dir}) must be in the "
                         "same cache, to check it is this checkpoint's BF16 model")
        if args.nudge_rope_freq and ref_manifest["attention_implementation"] != args.attention:
            sys.exit("--nudge-rope-freq nudges its reference: the same --attention")
        ours = (args.kv_cache_dtype, args.gemm_a)
        # The quality run of a configuration: eager, from a reference with neither option. It
        # is broad (any eager BF16-configuration reference of either revision); the later
        # commands guard what it feeds: `cargo xtask oracle-tolerances` refuses a second or third
        # reference of another configuration, `cargo xtask oracle-quality` a lossy reference.
        lossy_quality = (args.attention == "eager" and not args.nudge_rope_freq
                         and ref_manifest["attention_implementation"] == "eager"
                         and configuration(ref_manifest) == ("bf16", "bf16"))
        if configuration(ref_manifest) != ours and not lossy_quality:
            sys.exit(f"--teacher-forced-from was made with kv_cache_dtype, gemm_a "
                     f"{configuration(ref_manifest)}, this run {ours}: a set shares its "
                     "configuration")
        if ref_manifest.get("hf_overrides") != args.hf_overrides:
            sys.exit("--teacher-forced-from was made with other --hf-overrides")
        if ref_manifest["prompts_json_sha256"] != sha256(prompts_path):
            sys.exit("--teacher-forced-from was made from another prompts file")
        ref_bf16p = ref_manifest["attention_implementation"] == "torclm_bf16p"
        if args.sdpa_backend and not ref_bf16p and ref_manifest.get("sdpa_backend") in (
                None, args.sdpa_backend):
            sys.exit("--teacher-forced-from: the long-prompt pair needs two different SDPA backends")
        refs = {p["id"]: json.loads((ref_dir / f"{p['id']}.json").read_text(encoding="utf-8"))
                for p in prompts}

    import torch, transformers
    from transformers import AutoTokenizer
    torch.use_deterministic_algorithms(True)
    torch.backends.cudnn.benchmark = False
    # The references' precision rule (the owner's decision of 9 December 2026): every BF16
    # product accumulates in FP32 to the end. PyTorch lets cuBLAS reduce split-k partial sums in
    # BF16 (or FP16) by default, which moved up to half the outputs of some projections by a BF16
    # step; disallowed here. FP32 products are FP32, not TF32 (NVIDIA's images can force TF32 by
    # variable, which is refused).
    if os.environ.get("TORCH_ALLOW_TF32_CUBLAS_OVERRIDE", "0") != "0":
        sys.exit("TORCH_ALLOW_TF32_CUBLAS_OVERRIDE forces TF32: unset it")
    torch.backends.cuda.matmul.allow_bf16_reduced_precision_reduction = False
    torch.backends.cuda.matmul.allow_fp16_reduced_precision_reduction = False
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    torch.set_float32_matmul_precision("highest")
    lossy = args.kv_cache_dtype != "bf16" or args.gemm_a != "bf16"
    if args.attention in ("torclm_bf16p", "torclm_gemm", "torclm_gemm_bf16p") + FP8_ATTENTIONS \
            or lossy \
            or args.nudge_route or args.decode_route == "tc":
        sys.path.insert(0, str(here))
    if args.attention == "torclm_bf16p":
        import bf16p_attention
        bf16p_attention.register()
    if args.attention == "torclm_gemm":
        import gemm_route
        gemm_route.register()
    if args.attention == "torclm_gemm_bf16p":
        import bf16p_attention, gemm_route
        from transformers import AttentionInterface
        AttentionInterface.register("torclm_gemm_bf16p", bf16p_attention.bf16p_attention)
    if args.attention in FP8_ATTENTIONS:
        import attention_fp8, w8a8
        if args.attention == "torclm_gemm_fp8attn":
            import gemm_route
        attention_fp8.register(args.attention, w8a8.parse_accumulation(args.mma_accumulation)
                               if args.attention == "torclm_gemm_fp8attn" else None)
        if args.attention == "torclm_gemm_fp8attn":  # the fast path's bits, before any prompt
            attention_fp8.check_fast_path(w8a8.parse_accumulation(args.mma_accumulation))
    tok = AutoTokenizer.from_pretrained(Path(args.model))
    try:
        weights_of(json.loads((model_dir / "config.json").read_text(encoding="utf-8")),
                   args.dequantize_fp8, args.dequantize_nvfp4)
    except ValueError as e:
        sys.exit(str(e))
    model, weight_fields = load_model(torch, Path(args.model), args.hf_overrides, args.attention,
                                      args.dequantize_fp8, args.dequantize_nvfp4)
    if ref_manifest is not None and ref_manifest["revision"] != revision:
        base = load_config(base_snapshot(model_dir, ref_manifest), args.hf_overrides)
        differ = config_differences(model.config, base)
        if differ:
            sys.exit(f"the quality run's reference model {ref_manifest['model']} is not this "
                     f"checkpoint's BF16 model: their configurations differ in {differ}")
    fp8_weights = nvfp4_weights = None
    if args.gemm_a == "fp4":
        import nvfp4_dequantize, w4a4
        nvfp4_weights = nvfp4_dequantize.load_nvfp4(model_dir)
        w4a4.check_codes(model, nvfp4_weights)  # the codes are the loaded weights, bit for bit
    elif args.gemm_a != "bf16":
        import w8a8
        fp8_weights = w8a8.load_fp8(model_dir)
        w8a8.check_codes(model, fp8_weights)  # the codes are the loaded weights, bit for bit
    model = model.to("cuda").eval()
    expected = 7 * model.config.num_hidden_layers + 1  # q, k, v, o, gate, up, down; lm_head
    if args.attention in THIRD_REFERENCES:
        routed = gemm_route.route_linears(model)
        if routed != expected:
            sys.exit(f"{args.attention} routed {routed} projections, expected {expected}")
    if args.decode_route == "tc":
        import gemv_tc_route
        routed = gemv_tc_route.route_small_calls(model)
        if routed != expected:
            sys.exit(f"--decode-route tc routed {routed} projections, expected {expected}")
    if args.nudge_route:  # outermost: the nudge takes the small calls from the tc order too
        import gemv_route
        routed = gemv_route.route_small_calls(model)
        if routed != expected:
            sys.exit(f"--nudge-route routed {routed} projections, expected {expected}")
    if args.gemm_a == "fp4":
        order = "mma64" if args.attention in THIRD_REFERENCES else "fake"
        routed = w4a4.route_linears(model, order, nvfp4_weights,
                                    w4a4.model_of(args.fp4_mma_accumulation or "wider"))
        if routed != 7 * model.config.num_hidden_layers:
            sys.exit(f"--gemm-a fp4 routed {routed} projections, expected "
                     f"{7 * model.config.num_hidden_layers}")
        del nvfp4_weights  # each routed projection holds its own codes on the device
    elif args.gemm_a != "bf16":
        order = "blocked" if args.attention in THIRD_REFERENCES else "fake"
        accumulation = (w8a8.parse_accumulation(args.mma_accumulation)
                        if order == "blocked" else None)
        routed = w8a8.route_linears(model, order, accumulation, fp8_weights, keep=args.gemm_a_keep)
        want = 7 * model.config.num_hidden_layers
        want -= {None: 0, "qkv": 3, "o": 1, "gate_up": 2, "down": 1}[args.gemm_a_keep] * \
            model.config.num_hidden_layers
        if routed != want:
            sys.exit(f"--gemm-a {args.gemm_a} routed {routed} projections, expected {want}")
        del fp8_weights  # each routed projection holds its own codes on the device
    cache = None
    if args.kv_cache_dtype == "fp8":
        import fp8_kv
        cache = lambda: fp8_kv.Fp8RoundedCache(config=model.config)
        if args.attention in FP8_ATTENTIONS:  # the same values, and the codes the attention reads
            import attention_fp8
            cache = lambda: attention_fp8.Fp8CodesCache(config=model.config)
    nudge = nudge_rope(torch, model) if args.nudge_rope_freq else {}
    rope = rope_facts(model, args.hf_overrides)
    attention = contextlib.nullcontext  # a new context for each run: sdpa_kernel's is single-use
    if args.sdpa_backend:
        from torch.nn.attention import SDPBackend, sdpa_kernel
        from transformers.integrations import sdpa_attention
        # The memory-efficient backend has no grouped-query attention (`enable_gqa`), so both
        # backends take transformers' other path: keys and values repeated per query head for
        # prompt rows, query heads packed per key/value head for one-row steps. Same code, only
        # the kernel differs.
        sdpa_attention.use_gqa_in_sdpa = lambda *_args, **_kwargs: False
        backend = getattr(SDPBackend, SDPA_BACKENDS[args.sdpa_backend])
        attention = lambda: sdpa_kernel([backend])
    eos = model.generation_config.eos_token_id
    eos = set(eos if isinstance(eos, list) else [eos])

    tmp.mkdir(parents=True)
    try:
        runs = []
        for k in range(args.reruns):
            print(f"run {k + 1} of {args.reruns}", flush=True)
            with attention():
                runs.append(run_all(torch, model, tok, prompts, refs, eos, cache))
        for k, later in enumerate(runs[1:], start=2):
            for a, b in zip(runs[0], later):
                if a != b:
                    sys.exit(f"run {k} differs from run 1 at {a['id']}: nothing written")
        if args.dump_hidden:
            dump_hidden(torch, model, tok, next(p for p in prompts if p["id"] == args.dump_hidden),
                        args.dump_dir, cache)
        for result in runs[0]:
            (tmp / f"{result['id']}.json").write_text(
                json.dumps(result, ensure_ascii=False, separators=(",", ":")) + "\n", encoding="utf-8")

        blobs = {f.name: os.path.basename(os.path.realpath(f))
                 for f in sorted(model_dir.glob("*.safetensors"))}
        manifest = {
            "model": model_id, "revision": revision, "dtype": "bfloat16",
            "attention_implementation": args.attention,
            "decoding": "greedy (do_sample=False), batch 1",
            "new_tokens": NEW_TOKENS, "top_logprobs": TOP_K, "eos_token_ids": sorted(eos),
            "weight_blobs": blobs,  # blob names in the Hugging Face cache are the files' sha256
            "transformers": transformers.__version__, "torch": torch.__version__,
            "cuda_runtime": torch.version.cuda, "driver": driver_version(),
            "gpu": torch.cuda.get_device_name(0), "deterministic_algorithms": True,
            "cublas_workspace_config": os.environ["CUBLAS_WORKSPACE_CONFIG"],
            "image_base": os.environ.get("TORCLM_ORACLE_BASE_IMAGE", "unknown"),
            "date": datetime.date.today().isoformat(),
            "generate_py_sha256": sha256(__file__),
            "prompts_json_sha256": sha256(prompts_path),
            "reruns": args.reruns, "reruns_identical": True if args.reruns > 1 else None,
            "matmul_reductions": "FP32: BF16 and FP16 reduced-precision reductions disallowed, TF32 off",
        }
        # The options below are recorded only when given, so those manifests keep their shape.
        # `weight_fields` is always recorded (`weights`: "bf16" for a BF16 checkpoint), so a BF16
        # rerun's manifest gains that field; its per-prompt files are unchanged.
        if args.hf_overrides is not None:
            manifest["hf_overrides"] = args.hf_overrides
        if args.hf_overrides is not None or args.long_prompts:
            manifest["rope"] = rope
        manifest.update(weight_fields)
        manifest.update(nudge)
        manifest.update(option_fields(args, here))
        if args.attention in ("torclm_bf16p", "torclm_gemm_bf16p") + FP8_ATTENTIONS:
            manifest["bf16p_attention_py_sha256"] = sha256(here / "bf16p_attention.py")
            manifest["fp32_matmul"] = "TF32 off"
        if args.attention in FP8_ATTENTIONS:
            manifest["prompt_attention"] = "fp8"
            manifest["attention_fp8_py_sha256"] = sha256(here / "attention_fp8.py")
        if args.attention in THIRD_REFERENCES:
            import triton
            manifest["gemm_route_py_sha256"] = sha256(here / "gemm_route.py")
            manifest["fp32_matmul"] = "TF32 off"
            manifest["triton"] = triton.__version__
        if args.long_prompts:
            manifest["prompts_file"] = prompts_path.name
        if args.sdpa_backend:
            manifest["sdpa_backend"] = args.sdpa_backend
            manifest["sdpa_gqa"] = "repeat_kv for prompt rows, pack_gqa for one-row steps"
        if ref_manifest is not None:
            manifest["teacher_forced_from"] = {
                "folder": Path(args.teacher_forced_from).name,
                "attention_implementation": ref_manifest["attention_implementation"],
                "generate_py_sha256": ref_manifest["generate_py_sha256"],
            }
            if "sdpa_backend" in ref_manifest:
                manifest["teacher_forced_from"]["sdpa_backend"] = ref_manifest["sdpa_backend"]
            if ref_manifest["revision"] != revision:  # the quality run: say which model it was
                manifest["teacher_forced_from"]["model"] = ref_manifest["model"]
                manifest["teacher_forced_from"]["revision"] = ref_manifest["revision"]
        (tmp / "manifest.json").write_text(json.dumps(manifest, indent=1) + "\n", encoding="utf-8")
        os.rename(tmp, out)  # the only moment the result appears
    except BaseException:
        shutil.rmtree(tmp, ignore_errors=True)
        raise


if __name__ == "__main__":
    main()
