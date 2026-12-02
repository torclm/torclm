# Reference outputs ("oracles")

TorcLM's own code (tokenizer, chat template, and later the forward pass) is checked against what
Hugging Face `transformers` produces for the same model and prompts. This folder holds what makes
those outputs: the prompts, the generator and the image it runs in. The outputs themselves are
committed under `oracles/<model>/<revision>/` and are **never overwritten**: a new model revision
or library version writes a new folder.

For each conversation in `prompts.json` an oracle file has the rendered chat template (`text`),
the prompt token ids, 64 greedily decoded token ids and their text, and the top 20 log-probabilities
at each generated position. `manifest.json` records the model revision, dtype, attention
implementation, library and driver versions, the base image digest, the date and the SHA-256 of
`generate.py`, `prompts.json` and the weight files.

## Prompts

Eight conversations written for this repository: a one-line question, a long technical text to
summarize, a three-turn chat, two tool definitions with JSON Schema parameters, thinking on and
off for the same question, French and Chinese text, and code with tabs, emoji and `<|im_start|>`
written literally in the user text. The technical text (`02-long-text`) was written for this
project and is released with it under Apache-2.0.

## How they were made

- Greedy decoding (`do_sample=False`), batch of one, bfloat16, 64 new tokens (fewer only at an
  end-of-sequence token).
- Attention implementation `eager`: the plain attention maths, so a from-scratch kernel can be
  compared with the simplest possible reference.
- `torch.use_deterministic_algorithms(True)` with `CUBLAS_WORKSPACE_CONFIG=:4096:8`.
- The run happens in a container with the GPU, **no network**, `HF_HUB_OFFLINE=1`, the model cache
  mounted read-only and only the output folder writable.
- The image is the pinned NVIDIA PyTorch base (by digest) plus the packages in `requirements.txt`,
  installed with `pip install --require-hashes --no-deps`. They are exactly what
  `pip install transformers==5.23.0` adds or upgrades in that image (`huggingface-hub`, `hf-xet`,
  `typer`, `shellingham`, `annotated-doc`); torch, numpy, tokenizers and safetensors come from
  the image. Hashes pin the artifacts; `pip check` runs for them at build time.
- Each result was produced twice; the two runs gave identical token ids and bit-identical
  log-probabilities. Another machine or library build may still differ in the last bits, so
  compare token ids exactly and log-probabilities with a tolerance.
- The image carries CUDA forward-compatibility libraries (CUDA 13.3 userspace on the R580
  kernel driver); the manifest's `cuda_runtime` and `driver` fields record both.

## Regenerate (into a new folder)

On a machine with an NVIDIA GPU, Docker with the NVIDIA runtime, and the model downloaded:

```
docker build -t torclm-oracle oracle
docker run --rm --gpus all --network none --user "$(id -u):$(id -g)" -e HOME=/tmp/home \
  -e HF_HUB_OFFLINE=1 -e TRANSFORMERS_OFFLINE=1 \
  -v <HF_HUB_CACHE>:/hf:ro -v "$PWD/oracles:/out" torclm-oracle \
  python generate.py \
    --model /hf/models--Qwen--Qwen3-8B/snapshots/<revision> \
    --out /out/qwen3-8b/<revision>
```

`<HF_HUB_CACHE>` is the Hugging Face hub cache folder (`hub/` inside the Hugging Face cache
directory, where `hf download` puts it). The script refuses to write into an
existing folder. The generator starts no worker
processes and uses no multi-GPU communication, so the container needs no `--ipc=host`: the NVIDIA
banner that suggests it can be ignored (a run without it gave identical results, byte for byte).
If PyTorch fails for lack of shared memory on your machine, add `--shm-size=1g`. When the revision, `transformers` or the base image changes, the folder name or
the manifest tells them apart: write a new folder, never edit an old one. Maintainers use the
GPU-machine and lock procedure in `CONTRIBUTING.md` for the run.
