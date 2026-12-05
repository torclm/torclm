"""Writes the reference outputs ("oracles") for one model, with Hugging Face transformers.

    python generate.py --model <snapshot folder> --out <new folder> [--attention eager|sdpa]
                       [--teacher-forced-from <oracle folder>] [--reruns 2]
                       [--dump-hidden <prompt id> --dump-dir <folder>]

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

`--dump-hidden <prompt id> --dump-dir <folder>` writes `hidden-<id>.safetensors` with the
embeddings and the output of each decoder layer over the prompt's tokens (BF16,
`[tokens, hidden size]`), for finding the layer where an implementation departs. The dump is a
scratch file: keep it outside the repository and never commit it.
"""
import argparse, datetime, hashlib, json, os, re, shutil, subprocess, sys
from pathlib import Path

# Deterministic cuBLAS needs this before the first CUDA call.
os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")

NEW_TOKENS, TOP_K = 64, 20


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


def parse_args(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--model", required=True, help="snapshot folder: .../snapshots/<revision>")
    ap.add_argument("--out", required=True, help="new folder for the results")
    ap.add_argument("--attention", choices=["eager", "sdpa"], default="eager",
                    help="attention implementation (eager: the plain maths, no fused kernel)")
    ap.add_argument("--teacher-forced-from", metavar="DIR",
                    help="oracle folder whose greedy ids are fed back after the prefilled prompt, one at a time with the KV cache")
    ap.add_argument("--reruns", type=int, default=2,
                    help="how many times everything is run; the runs must be identical")
    ap.add_argument("--dump-hidden", metavar="PROMPT_ID", help="dump the hidden states of one prompt")
    ap.add_argument("--dump-dir", metavar="DIR", help="folder for the hidden-state dump")
    args = ap.parse_args(argv)
    if args.reruns < 1:
        ap.error("--reruns must be at least 1")
    if bool(args.dump_hidden) != bool(args.dump_dir):
        ap.error("--dump-hidden and --dump-dir go together")
    return args


def top_k_rows(logprobs):
    """[n, vocab] log-probabilities to a list (one per row) of [id, log-probability] x TOP_K."""
    vals, idx = logprobs.topk(TOP_K)
    return [[[i, v] for i, v in zip(ids, vs)] for ids, vs in zip(idx.tolist(), vals.tolist())]


def free_run(torch, model, ids):
    """Greedy decoding of NEW_TOKENS from `ids` ([1, tokens]): the ids and the top-k rows."""
    with torch.no_grad():
        gen = model.generate(ids, do_sample=False, max_new_tokens=NEW_TOKENS,
                             output_logits=True, return_dict_in_generate=True)
    new = gen.sequences[0, ids.shape[1]:].tolist()
    # one [1, vocab] tensor per generated token
    lp = torch.stack([torch.log_softmax(step[0].float(), dim=-1) for step in gen.logits])
    return new, top_k_rows(lp)


def teacher_forced(torch, model, ids, ref):
    """The reference's greedy ids fed back one at a time, in the same shape as the free run.

    The prompt is prefilled once, then each of the reference's ids goes in as a one-token step
    with the KV cache, exactly as `generate` does; the log-probabilities after each step are
    kept. (One full-sequence pass would use other matrix shapes and measure more than the
    attention implementation.) Returns this run's top-k at each generated position and its
    log-probabilities of the reference's top-k ids, in the reference's order."""
    n = len(ref["greedy_ids"])
    rows = []
    with torch.no_grad():
        out = model(input_ids=ids, use_cache=True, logits_to_keep=1)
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


def run_all(torch, model, tok, prompts, refs, eos):
    results = []
    for p in prompts:
        o = p["options"]
        text = tok.apply_chat_template(
            p["messages"], tools=o["tools"], add_generation_prompt=o["add_generation_prompt"],
            enable_thinking=o["enable_thinking"], tokenize=False)
        ids = tok(text, add_special_tokens=False, return_tensors="pt").input_ids.to("cuda")
        new, top = free_run(torch, model, ids)
        assert len(new) == NEW_TOKENS or new[-1] in eos, (p["id"], len(new))
        result = {"id": p["id"], "messages": p["messages"], "options": o, "text": text,
                  "input_ids": ids[0].tolist(), "greedy_ids": new,
                  "greedy_text": tok.decode(new), "top_logprobs": top}
        if refs is not None:
            ref = refs[p["id"]]
            if ref["input_ids"] != result["input_ids"]:
                sys.exit(f"{p['id']}: the prompt's token ids differ from the reference's")
            result["teacher_forced"] = teacher_forced(torch, model, ids, ref)
        results.append(result)
        print(p["id"], len(ids[0]), "prompt tokens,", len(new), "generated", flush=True)
    return results


def dump_hidden(torch, model, tok, prompt, dump_dir):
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
            model(input_ids=ids)
    finally:
        for h in hooks:
            h.remove()
    assert len(tensors) == 1 + len(model.model.layers), sorted(tensors)
    Path(dump_dir).mkdir(parents=True, exist_ok=True)
    save_file(tensors, str(target))
    print("hidden states of", prompt["id"], "->", target.name, flush=True)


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
    prompts = json.loads((here / "prompts.json").read_text(encoding="utf-8"))
    if args.dump_hidden and args.dump_hidden not in [p["id"] for p in prompts]:
        sys.exit(f"--dump-hidden: no prompt '{args.dump_hidden}'")

    refs = ref_manifest = None
    if args.teacher_forced_from:
        ref_dir = Path(args.teacher_forced_from)
        ref_manifest = json.loads((ref_dir / "manifest.json").read_text(encoding="utf-8"))
        if ref_manifest["revision"] != revision:
            sys.exit("--teacher-forced-from is a reference for another revision")
        refs = {p["id"]: json.loads((ref_dir / f"{p['id']}.json").read_text(encoding="utf-8"))
                for p in prompts}

    import torch, transformers
    from transformers import AutoModelForCausalLM, AutoTokenizer
    torch.use_deterministic_algorithms(True)
    torch.backends.cudnn.benchmark = False
    tok = AutoTokenizer.from_pretrained(Path(args.model))
    model = AutoModelForCausalLM.from_pretrained(
        Path(args.model), dtype=torch.bfloat16, attn_implementation=args.attention).to("cuda").eval()
    eos = model.generation_config.eos_token_id
    eos = set(eos if isinstance(eos, list) else [eos])

    tmp.mkdir(parents=True)
    try:
        runs = []
        for k in range(args.reruns):
            print(f"run {k + 1} of {args.reruns}", flush=True)
            runs.append(run_all(torch, model, tok, prompts, refs, eos))
        for k, later in enumerate(runs[1:], start=2):
            for a, b in zip(runs[0], later):
                if a != b:
                    sys.exit(f"run {k} differs from run 1 at {a['id']}: nothing written")
        if args.dump_hidden:
            dump_hidden(torch, model, tok, next(p for p in prompts if p["id"] == args.dump_hidden),
                        args.dump_dir)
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
            "prompts_json_sha256": sha256(here / "prompts.json"),
            "reruns": args.reruns, "reruns_identical": True if args.reruns > 1 else None,
        }
        if ref_manifest is not None:
            manifest["teacher_forced_from"] = {
                "folder": Path(args.teacher_forced_from).name,
                "attention_implementation": ref_manifest["attention_implementation"],
                "generate_py_sha256": ref_manifest["generate_py_sha256"],
            }
        (tmp / "manifest.json").write_text(json.dumps(manifest, indent=1) + "\n", encoding="utf-8")
        os.rename(tmp, out)  # the only moment the result appears
    except BaseException:
        shutil.rmtree(tmp, ignore_errors=True)
        raise


if __name__ == "__main__":
    main()
