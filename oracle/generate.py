"""Writes the reference outputs ("oracles") for one model, with Hugging Face transformers.

    python generate.py --model <snapshot folder> --out <new folder>

For each conversation in prompts.json it renders the chat template, tokenizes, decodes 64 tokens
greedily and records the top-20 log-probabilities at every generated position. `manifest.json`
records what produced them. The output folder must not exist: oracles are never overwritten.
"""
import argparse, datetime, hashlib, json, os, re, subprocess, sys
from pathlib import Path

# Deterministic cuBLAS needs this before the first CUDA call.
os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")

import torch
import transformers
from transformers import AutoModelForCausalLM, AutoTokenizer

NEW_TOKENS, TOP_K, ATTENTION = 64, 20, "eager"  # eager: the plain attention maths, no fused kernel


def sha256(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def driver_version():
    out = subprocess.run(["nvidia-smi", "--query-gpu=driver_version", "--format=csv,noheader"],
                         capture_output=True, text=True)
    return out.stdout.strip() or "unknown"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True, help="snapshot folder: .../snapshots/<revision>")
    ap.add_argument("--out", required=True, help="new folder for the results")
    args = ap.parse_args()

    model_dir = Path(args.model).resolve()
    revision = Path(args.model).name
    if not re.fullmatch(r"[0-9a-f]{40}", revision):
        sys.exit(f"--model must end in the 40-hex revision folder, not '{revision}'")
    out = Path(args.out)
    if out.exists():
        sys.exit(f"{out} exists: oracles are never overwritten; write a new folder")
    here = Path(__file__).resolve().parent
    prompts = json.loads((here / "prompts.json").read_text(encoding="utf-8"))

    torch.use_deterministic_algorithms(True)
    torch.backends.cudnn.benchmark = False
    tok = AutoTokenizer.from_pretrained(Path(args.model))
    model = AutoModelForCausalLM.from_pretrained(
        Path(args.model), dtype=torch.bfloat16, attn_implementation=ATTENTION).to("cuda").eval()
    eos = model.generation_config.eos_token_id
    eos = set(eos if isinstance(eos, list) else [eos])

    out.mkdir(parents=True)
    for p in prompts:
        o = p["options"]
        text = tok.apply_chat_template(
            p["messages"], tools=o["tools"], add_generation_prompt=o["add_generation_prompt"],
            enable_thinking=o["enable_thinking"], tokenize=False)
        ids = tok(text, add_special_tokens=False, return_tensors="pt").input_ids.to("cuda")
        with torch.no_grad():
            gen = model.generate(ids, do_sample=False, max_new_tokens=NEW_TOKENS,
                                 output_logits=True, return_dict_in_generate=True)
        new = gen.sequences[0, ids.shape[1]:].tolist()
        top = []
        for step in gen.logits:  # one [1, vocab] tensor per generated token
            lp = torch.log_softmax(step[0].float(), dim=-1)
            vals, idx = lp.topk(TOP_K)
            top.append([[i, v] for i, v in zip(idx.tolist(), vals.tolist())])
        assert len(new) == NEW_TOKENS or new[-1] in eos, (p["id"], len(new))
        result = {"id": p["id"], "messages": p["messages"], "options": o, "text": text,
                  "input_ids": ids[0].tolist(), "greedy_ids": new,
                  "greedy_text": tok.decode(new), "top_logprobs": top}
        (out / f"{p['id']}.json").write_text(
            json.dumps(result, ensure_ascii=False, separators=(",", ":")) + "\n", encoding="utf-8")
        print(p["id"], len(ids[0]), "prompt tokens,", len(new), "generated", flush=True)

    blobs = {f.name: os.path.basename(os.path.realpath(f)) for f in sorted(model_dir.glob("*.safetensors"))}
    manifest = {
        "model": "Qwen/Qwen3-8B", "revision": revision, "dtype": "bfloat16",
        "attention_implementation": ATTENTION, "decoding": "greedy (do_sample=False), batch 1",
        "new_tokens": NEW_TOKENS, "top_logprobs": TOP_K, "eos_token_ids": sorted(eos),
        "weight_blobs": blobs,  # blob names in the Hugging Face cache are the files' sha256
        "transformers": transformers.__version__, "torch": torch.__version__,
        "cuda_runtime": torch.version.cuda, "driver": driver_version(),
        "gpu": torch.cuda.get_device_name(0), "deterministic_algorithms": True,
        "cublas_workspace_config": os.environ["CUBLAS_WORKSPACE_CONFIG"],
        "image_base": os.environ.get("TORCLM_ORACLE_BASE_IMAGE", "unknown"),
        "date": datetime.date.today().isoformat(),
        "generate_py_sha256": sha256(__file__), "prompts_json_sha256": sha256(here / "prompts.json"),
    }
    (out / "manifest.json").write_text(json.dumps(manifest, indent=1) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
