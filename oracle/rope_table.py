"""Dumps transformers' RoPE `cos` and `sin` with YaRN, as the model uses them, for the engine to
compare its own table against.

    python rope_table.py --model <snapshot folder> --out <new folder> [--factor 2.0 --factor 4.0]
                         [--original 32768] [--positions 131072] [--dequantize-fp8]

For each factor the model is loaded the way generate.py loads it (BF16, on the GPU, with
`--hf-overrides '{"rope_parameters": {"rope_type": "yarn", "factor": F,
"original_max_position_embeddings": 32768}, "max_position_embeddings": 32768 x F}'`), and its own
rotary module (`model.model.rotary_emb`) is called on positions 0..positions-1 with a BF16 input
on the GPU, exactly as the forward pass calls it: the angles, `cos` and `sin` in FP32, times
YaRN's attention factor, then rounded to BF16. An FP8 checkpoint (`--dequantize-fp8`) is loaded
as generate.py loads it with that flag (its weights dequantized to BF16 in memory): the rotary
module depends on the configuration only, and this way the one loader serves both. `yarn-factor<F>.safetensors` holds `cos` and `sin`
(`[positions, head size]`, BF16). `manifest.json` records versions, the attention factor, the
files' SHA-256 and how many BF16 values the same module gives differently on the CPU (the engine
builds its table on the host). The files are large: keep them outside the repository; the
repository keeps their SHA-256.
"""
import argparse, datetime, json, os, shutil, sys
from pathlib import Path

import generate


def parse_args(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--model", required=True, help="snapshot folder: .../snapshots/<revision>")
    ap.add_argument("--out", required=True, help="new folder for the tables")
    ap.add_argument("--factor", type=float, action="append",
                    help="YaRN factor, repeatable (default: 2.0 and 4.0)")
    ap.add_argument("--original", type=int, default=32768,
                    help="original_max_position_embeddings (default 32768)")
    ap.add_argument("--positions", type=int, default=131072,
                    help="positions 0..N-1 dumped (default 131072)")
    ap.add_argument("--dequantize-fp8", action="store_true",
                    help="an FP8 checkpoint, loaded as generate.py --dequantize-fp8 loads it")
    args = ap.parse_args(argv)
    args.factor = args.factor or [2.0, 4.0]
    if len(set(args.factor)) != len(args.factor):
        ap.error("--factor given twice")
    if args.positions < 1:
        ap.error("--positions must be at least 1")
    args.overrides = []
    for f in args.factor:
        try:
            args.overrides.append(generate.parse_overrides(json.dumps({
                "rope_parameters": {"rope_type": "yarn", "factor": f,
                                    "original_max_position_embeddings": args.original},
                "max_position_embeddings": int(args.original * f)})))
        except ValueError as e:
            ap.error(f"--factor {f:g}: {e}")
    return args


def file_name(factor):
    return f"yarn-factor{factor:g}.safetensors"


def main():
    args = parse_args()
    model_path = Path(args.model)
    revision = model_path.name
    model_id = generate.hub_id(args.model)
    if model_id is None:
        sys.exit("--model must be a Hugging Face cache snapshot: .../models--<owner>--<name>/snapshots/<revision>")
    out = Path(args.out)
    tmp = out.with_name(out.name + ".tmp")
    for p in (out, tmp):
        if p.exists():
            sys.exit(f"{p} exists: not overwriting")

    import torch, transformers
    from safetensors.torch import save_file
    from transformers import AutoModelForCausalLM
    torch.use_deterministic_algorithms(True)

    tmp.mkdir(parents=True)
    try:
        tables = []
        for factor, overrides in zip(args.factor, args.overrides):
            config = generate.load_config(model_path, overrides)
            if args.dequantize_fp8:
                model, loaded = generate.load_model(torch, model_path, overrides, "eager", True)
                model = model.to("cuda").eval()
                weights = loaded["weights"]
            else:
                model = AutoModelForCausalLM.from_pretrained(
                    model_path, config=config, dtype=torch.bfloat16,
                    attn_implementation="eager").to("cuda").eval()
                weights = None
            rope = generate.rope_facts(model, overrides)
            rotary = model.model.rotary_emb
            positions = torch.arange(args.positions, device="cuda")[None, :]
            x = torch.zeros(1, device="cuda", dtype=torch.bfloat16)  # only its device and dtype are read
            cos, sin = rotary(x, positions)
            cos, sin = cos[0].contiguous().cpu(), sin[0].contiguous().cpu()
            # The same module on the CPU (FP32 libm instead of CUDA's cos and sin).
            rotary_cpu = rotary.to("cpu")
            cos_cpu, sin_cpu = rotary_cpu(x.cpu(), positions.cpu())
            differ = {
                "cos": int((cos_cpu[0].view(torch.int16) != cos.view(torch.int16)).sum()),
                "sin": int((sin_cpu[0].view(torch.int16) != sin.view(torch.int16)).sum()),
            }
            target = tmp / file_name(factor)
            save_file({"cos": cos, "sin": sin}, str(target))
            tables.append({
                "factor": factor, "file": target.name, "sha256": generate.sha256(target),
                "hf_overrides": overrides, "rope": rope,
                "shape": list(cos.shape), "dtype": "bfloat16",
                "cpu_differing_bf16_values": differ,
            })
            print(f"factor {factor:g}: {list(cos.shape)}, attention factor {rope['attention_scaling']}, "
                  f"CPU differs in cos {differ['cos']} sin {differ['sin']} values", flush=True)
            del model, rotary, rotary_cpu
            torch.cuda.empty_cache()
        here = Path(__file__).resolve().parent
        manifest = {
            "model": model_id, "revision": revision, "positions": args.positions,
            **({"weights": weights} if weights else {}),
            "computed_on": "cuda, by the loaded model's own rotary module",
            "tables": tables,
            "transformers": transformers.__version__, "torch": torch.__version__,
            "cuda_runtime": torch.version.cuda, "driver": generate.driver_version(),
            "gpu": torch.cuda.get_device_name(0),
            "image_base": os.environ.get("TORCLM_ORACLE_BASE_IMAGE", "unknown"),
            "date": datetime.date.today().isoformat(),
            "rope_table_py_sha256": generate.sha256(__file__),
            "generate_py_sha256": generate.sha256(here / "generate.py"),
        }
        (tmp / "manifest.json").write_text(json.dumps(manifest, indent=1) + "\n", encoding="utf-8")
        (tmp / "SHA256SUMS").write_text("".join(f"{t['sha256']}  {t['file']}\n" for t in tables))
        os.rename(tmp, out)
    except BaseException:
        shutil.rmtree(tmp, ignore_errors=True)
        raise


if __name__ == "__main__":
    main()
