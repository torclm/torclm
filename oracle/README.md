# Reference outputs ("oracles")

TorcLM's own code (tokenizer, chat template, and later the forward pass) is checked against what
Hugging Face `transformers` produces for the same model and prompts. This folder holds what makes
those outputs: the prompts, the generator and the image it runs in. The outputs themselves are
committed under `oracles/<model>/<revision>/` (Qwen3-8B and Qwen3-4B so far) and are **never
overwritten**: a new model revision or library version writes a new folder.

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
- Attention implementation `eager` by default (`--attention`): the plain attention maths, so a from-scratch kernel can be
  compared with the simplest possible reference.
- `torch.use_deterministic_algorithms(True)` with `CUBLAS_WORKSPACE_CONFIG=:4096:8`.
- **The precision rule** (the owner's decision of 9 December 2026): every BF16 product accumulates
  in FP32 to the end. `generate.py` disallows PyTorch's BF16 and FP16 reduced-precision
  reductions (`torch.backends.cuda.matmul.allow_bf16_reduced_precision_reduction = False`, and the
  FP16 one) and TF32, and refuses `TORCH_ALLOW_TF32_CUBLAS_OVERRIDE`; the manifest records it
  (`matmul_reductions`). PyTorch's default lets cuBLAS add split-`k` partial sums in BF16: on real
  rows of Qwen3-4B and Qwen3-8B that moved 27 to 50 % of the outputs of some projections (o and
  down for 4B, q and o for 8B) by a BF16 step against one FP32 accumulation, more than anything
  the rule is meant to measure. With it off, a projection of many rows gives the engine's GEMM
  bits on every projection but k and v (cuBLAS splits `k` there and adds the parts in FP32: other
  FP32 roundings), and a one-row (decode) step differs from the engine's GEMM as much as the
  engine's own GEMV does (cuBLAS takes a vector kernel there). The `--exact` standard references
  of Qwen3-4B and Qwen3-8B were regenerated under this rule (`<revision>-fp32r`, `-fp32r-sdpa`,
  `-fp32r-gemm`); the folders made before it (`<revision>`, `-sdpa`, `-gemm`, the YaRN, long and
  `-bf16p` sets) stay as they were, and their manifests do not have the field.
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

## Second reference and options

`--attention sdpa --teacher-forced-from <folder>` makes the **second reference**: the same weights
with PyTorch's fused attention, plus a `teacher_forced` field per prompt. For it the prompt is
prefilled and the first reference's greedy ids are fed back one at a time with the KV cache, the
same shape as the first reference's own decoding, so the difference between the two is the
attention implementation and not the matrix shapes. Its `greedy_ids` and `top_logprobs` are its own
free decoding. `teacher_forced.top_logprobs` is its top 20 at each step and
`teacher_forced.reference_top_logprobs` its log-probabilities of the first reference's top-20 ids,
in the first reference's order. The tolerances are derived from the two (`cargo xtask
oracle-tolerances`, see `docs/checks.md`).

- `--reruns N` (default 2): everything is run N times and nothing is written unless the runs are
  identical bit for bit; the manifest records `reruns` and `reruns_identical`.
- Results are written to `<out>.tmp` and renamed at the end, so a failed run leaves nothing.
- `--dump-hidden <prompt id> --dump-dir <folder>`: writes `hidden-<id>.safetensors` with
  `embeddings` and `layer.<i>` for the 36 layers (BF16, `[tokens, 4096]`, taken with forward
  hooks over the prompt's tokens) for finding the layer where an implementation departs. It is a
  scratch file: keep it outside the repository, never commit it. Needs a writable folder mounted
  for `--dump-dir`.
- The sdpa manifest's `generate_py_sha256` names `generate.py` as committed at `8278983` (see
  the git history); later edits to this file only reword text.
- The YaRN manifests (`-yarn4*`) and the RoPE table's manifest name `generate.py` as committed in
  "oracle: a new SDPA backend context for each rerun"; the later change (long prompts allowed
  without `--hf-overrides`, the position check) does not touch what those runs compute. The
  `-long30k` manifests name `generate.py` as committed in "oracle: long prompts without YaRN,
  and one plain 30K prompt". Since then, a long-prompt run also records its `rope` (type,
  attention factor, frequency dtype) without `--hf-overrides`. The `-long30k` runs predate this:
  they used the checkpoint's own RoPE (`rope_type` default, θ 1,000,000, attention factor 1),
  since their manifests have no `hf_overrides`.
- The manifest's `model` is the hub id read from the snapshot path (`models--<owner>--<name>`),
  so `--model` must be a Hugging Face cache snapshot. The Qwen3-8B manifests predate this and
  name their `generate.py` by its earlier hashes; the Qwen3-4B ones were made with this version.
- `python3 -m unittest discover -s oracle` checks the argument rules (and `long_prompts.py`'s
  selection) without a GPU. With torch installed (the oracle image, or a local virtual
  environment with `torch`, `safetensors` and `numpy`) it also checks `bf16p_attention.py` and
  `fp8_dequantize.py` on the CPU, and with `transformers` the FP8 cross-check and the loading of
  a dequantized checkpoint on a tiny synthetic one; without them those tests are skipped.

## The default mode's references: `torclm_bf16p`

TorcLM's default precision (`precision attention_p=bf16`) rounds the softmax weights of prompt
rows to BF16 before they multiply the values (`attention_prefill_mma_flash`); `--exact` keeps them
in FP32. Each mode is held to references made with its own rounding: `--exact` to the sets above,
unchanged; the default mode to sets whose first reference is made with `--attention
torclm_bf16p`, an attention function (`bf16p_attention.py`) with the kernel's rounding points:
FP32 scores of the BF16 queries and keys, key tiles of 64 at absolute positions, each weight
`exp(s - m)` against the running maximum of its tile rounded to BF16 for the weighted sum, FP32
sums, the output rounded to BF16 once; one-row (decode) steps keep FP32 weights, as the engine's
decode kernel does. FP32 products run with TF32 off (run the image with
`TORCH_ALLOW_TF32_CUBLAS_OVERRIDE=0`; the script refuses otherwise). `test_bf16p_attention.py`
checks the function against a key-tile-by-key-tile emulation of the kernel's online softmax. A one-row call takes the FP32 path (a decode step); the engine runs a one-row *prompt* chunk
(a one-token prompt, or a prefix-cache hit that leaves one prompt row) with BF16 weights, which no
reference prompt has (each is prefilled whole). This note lives here so the function's file,
whose SHA-256 the references record, stays as it was when they were made.

Each default-mode pair is the exact-mode pair with its first reference replaced and nothing else:
the second is made as before (sdpa, or the memory-efficient backend for the long prompts),
teacher-forced from the new first, and the tolerances come from `cargo xtask oracle-tolerances`
with the same arguments (`--delta-from` for the long pair). Folders: `<revision>-bf16p`,
`-bf16p-sdpa`, `-bf16p-yarn4`, `-bf16p-yarn4-sdpa`, `-bf16p-yarn4-long`,
`-bf16p-yarn4-long-efficient`, `-bf16p-long30k`, `-bf16p-long30k-efficient`; tolerances
`tolerances-<rev8>-bf16p.json` and its `-yarn4`, `-yarn4-long`, `-long30k` siblings.

## A third reference for `--exact`: `torclm_gemm`

The owner's decision of 8 December 2026. Qwen3-4B's batching check (E1) under `--exact` went over
its corpus limit with no engine defect found: when a request's decode rows share a step with
another request's prompt chunk, their projections run on the tensor-core GEMM instead of the
decode GEMV, a route the default mode allows, and the limit came from two references that both
compute projections another way. So the `--exact` sets of Qwen3-4B and Qwen3-8B get a third
reference, made with `--attention torclm_gemm --teacher-forced-from <eager folder>`
(`gemm_route.py`):

- **Every projection as the engine's GEMM route computes it** (`gemm_route_linear`): BF16 inputs,
  one FP32 accumulator per output to which the tensor cores add `k` in steps of 16 in increasing
  order, no split of `k`, one rounding to BF16. A Triton kernel issues those instructions (one
  `tl.dot` of 16 values of `k` at a time). cuBLAS, which `F.linear` and so the eager reference
  use, chooses kernels by shape, and some of them split `k` or reduce in BF16.
- **Attention as the `--exact` path computes it** (`exact_attention`): FP32 scores, softmax and
  weighted sum, the output rounded to BF16 once.
- Nothing else changes (embeddings, norms, RoPE, SiLU and residual adds are transformers' own).

Before any reference was made, `gemm_route_linear` was compared with the engine's `gemm_mma` on
real inputs of both models: the q, k, v, o, gate, up and down projections of the first, middle and
last layers and `lm_head`, 64 prompt rows in one call and the same rows one at a time. Every
output was bit-identical. The criterion was written before the measurement: at most a quarter of
the differences the engine's own GEMV route shows against its GEMM. cuBLAS with reduced-precision
reduction disallowed matched too, except on k and v (and on Qwen3-8B's down projection), where it
takes other kernels, so it was not used.

`gemm_route.py`'s docstring says the figures are in "TorcLM knowledge records" and the pull
request: those records are the maintainers' notes and are not published. The result is the one stated here
(every output bit-identical). The file is left as it is because the references record its SHA-256.

Folders `<revision>-gemm`, with their manifest's `gemm_route_py_sha256`, `triton` and `fp32_matmul`.
`cargo xtask oracle-tolerances --third <folder>` derives tolerances from the three references
(`docs/checks.md`). Made first next to the earlier references (`<revision>-gemm`, files `-v3`), then
again under the precision rule above (`<revision>-fp32r-gemm`, files `-v4`).

## FP8 checkpoints (M4b)

TorcLM serves an FP8 checkpoint's weights as stored and converts each one to BF16 inside its
kernels, so its references are those of the checkpoint's **dequantized BF16 copy**, made by
`fp8_dequantize.py` and the tooling above, unchanged otherwise. No reference runs
transformers' own FP8 path, which also quantizes the activations (W8A8).

**The rule** (`fp8_dequantize.py`, the same as the engine's `torclm_reference::fp8::dequantize`):
each e4m3 value widened to FP32 (exact), multiplied by its scale in FP32, rounded once to BF16 (to
nearest, ties to even). The block checkpoint (`quant_method: fp8`) stores one BF16
`weight_scale_inv` per 128 × 128 block, which multiplies despite its name; the FP32 product is
exact, so this is one rounding of the true value. The per-tensor checkpoint (`quant_method:
modelopt`, `quant_algo: FP8`) stores one FP32 `weight_scale` per matrix; the product is rounded
to FP32 and then to BF16, as the kernels compute. Its `input_scale`, `k_scale` and `v_scale`
(static activation scales and KV cache scales) are dropped. Refused, naming the tensor: a NaN
byte (`0x7f`, `0xff`), a weight without its scale or a scale without its weight, a scale of the
other layout, a grid of the wrong shape, a scale that is not finite and positive, a projection
left in BF16, an FP8 tensor that is not one of the seven projections (`lm_head` included), and a
`quantization_config` the engine's loader refuses (the same fields and values, `ignore` exactly
`["lm_head"]` for modelopt). `test_fp8_dequantize.py` checks the rule on all 256 codes, the rounding cases the
engine's tests pin, both layouts on a tiny synthetic checkpoint, and each refusal.

**Against transformers.** `python fp8_dequantize.py --model <snapshot> --cross-check-transformers`
compares every projection of the block checkpoint with transformers' `dequantize=True`, bit for
bit. transformers 5.23.0 (the image's) has the option: `FineGrainedFP8Config(dequantize=True)`
makes the loader apply `Fp8Dequantize`, whose `_dequantize_one` computes `(weight.to(float32) *
scale.to(float32)).to(<the parameter's dtype>)`, the rule above. That loader requires
`accelerate`, which the image does not have; there the script calls `Fp8Dequantize.convert` on
each stored weight and its scale, the conversion the loader would apply, and says so (with
`accelerate` installed it loads the checkpoint instead; the tests run both routes when they can).
The design's fallback for a transformers without the option (the script then exits with status
2) is a reading of the code, recorded here: at transformers `61a74f023997861252da227d113bb57c18e03067`
(`src/transformers/integrations/finegrained_fp8.py`, the same text as in 5.23.0),
`Fp8Dequantize._dequantize_one` is the FP32 product above; `_dequantize_fp8_weight`, used for
the backward pass, converts the weight and the scale to the model's dtype and multiplies there,
which for BF16 scales gives the same bits (BF16 × BF16 is computed in FP32 and rounded once) and
for FP32 scales would round the scale first: the per-tensor checkpoint follows the FP32 rule. No
`modelopt` quantizer exists in transformers, so the per-tensor checkpoint has no such
cross-check; its rule is the same code path with a scalar scale.

**References.** `generate.py --dequantize-fp8` (required for a `config.json` with a
`quantization_config`, refused without one) dequantizes in memory and builds the model with
`from_pretrained` from that state dict, with the snapshot's `generation_config.json`; nothing is
written. It checks that every key loaded and that the loaded projections have the dequantized
bits (their hashes). The manifest records `weights` (`"fp8 e4m3 dequantized to bf16"`; `"bf16"`
for a BF16 checkpoint), `fp8_dequantize_py_sha256` and `dequantized_sha256`, the SHA-256 of the
text `fp8_dequantize.py --hashes-out <file>` writes (`{projection: SHA-256 of its BF16
little-endian bytes}`), so that file, committed beside the references, ties them to the bits.
Host memory: the dequantized state and the model it builds, about twice the BF16 size at the
peak (an estimate for Qwen3-8B: about 33 GB; plan from `MemAvailable`).

**The three references of each mode** (the owner's rule of 7 December 2026 for lossy modes: at
least three references, one computing as the GPU does):

- `--exact`: eager (`<revision>-fp32r`), sdpa (`-fp32r-sdpa`) and `torclm_gemm` (`-fp32r-gemm`),
  as above.
- default: `torclm_bf16p` (`<revision>-bf16p`), sdpa (`-bf16p-sdpa`), and `--attention
  torclm_gemm_bf16p` (`-bf16p-gemm`): every projection as `torclm_gemm` computes it
  (`gemm_route.py`'s `gemm_route_linear`) and attention as `torclm_bf16p` (`bf16p_attention.py`),
  teacher-forced from the first. Its manifest records both files' SHA-256, `triton` and
  `fp32_matmul`.

**Sensitivity** (the same rule: measured when the references are made). `--nudge-rope-freq`
runs the default mode's first reference again with RoPE's `inv_freq[0]` raised to the next FP32
value (for Qwen3 1.0 becomes 1 + 2⁻²³), teacher-forced from it, the same attention
(`-bf16p-nudge`); the manifest records `nudge` (`"rope inv_freq[0] + 1 FP32 ulp"`) and both
values. `cargo xtask oracle-sensitivity` then classes each prompt (`docs/checks.md`).

**Limits.** Every tolerance file derived since 10 December 2026 adds `--corpus-gap-floor`: the corpus limit is never smaller than twice the widest corpus NLL difference among the references (the decisions of 10 and 11 December 2026, `docs/checks.md`). The FP8 files in use are listed there (`-v2` for the `--exact` sets of both checkpoints and NVIDIA's default mode, the first files for Qwen's default mode).

**Quality** (informative). `--dequantize-fp8` with eager attention may be teacher-forced from
the BF16 model's reference (another revision; only that combination is accepted), its manifest's
`teacher_forced_from` then naming that model and revision; `cargo xtask oracle-quality` gives the
top-1 agreement and KL(BF16 ‖ FP8).

The commands, for one checkpoint (in the container as above, with this folder mounted
read-only over the image's copy, `-v "$PWD/oracle:/oracle:ro"`, since the image copies only
`generate.py` and the prompt scripts and these runs import `fp8_dequantize.py`,
`bf16p_attention.py` and `gemm_route.py` beside it; `<snapshot>` its snapshot folder,
`<rev>` its revision, `<YARN>` the override string of the next section; the YaRN sets add
`--hf-overrides '<YARN>'` and take the `-yarn4` names):

```
python fp8_dequantize.py --model <snapshot> --hashes-out <rev>-dequantized-sha256.json [--cross-check-transformers]
python generate.py --model <snapshot> --dequantize-fp8 --out <rev>-fp32r
python generate.py --model <snapshot> --dequantize-fp8 --attention sdpa --teacher-forced-from <rev>-fp32r --out <rev>-fp32r-sdpa
python generate.py --model <snapshot> --dequantize-fp8 --attention torclm_gemm --teacher-forced-from <rev>-fp32r --out <rev>-fp32r-gemm
python generate.py --model <snapshot> --dequantize-fp8 --attention torclm_bf16p --out <rev>-bf16p
python generate.py --model <snapshot> --dequantize-fp8 --attention sdpa --teacher-forced-from <rev>-bf16p --out <rev>-bf16p-sdpa
python generate.py --model <snapshot> --dequantize-fp8 --attention torclm_gemm_bf16p --teacher-forced-from <rev>-bf16p --out <rev>-bf16p-gemm
python generate.py --model <snapshot> --dequantize-fp8 --attention torclm_bf16p --nudge-rope-freq --teacher-forced-from <rev>-bf16p --out <rev>-bf16p-nudge
python generate.py --model <snapshot> --dequantize-fp8 --teacher-forced-from <bf16 model's -fp32r folder> --out <rev>-quality
cargo xtask oracle-tolerances --reference <rev>-fp32r --second <rev>-fp32r-sdpa --third <rev>-fp32r-gemm --corpus-gap-floor --out tolerances-<rev8>.json
cargo xtask oracle-tolerances --reference <rev>-bf16p --second <rev>-bf16p-sdpa --third <rev>-bf16p-gemm --widest-pair --corpus-gap-floor --out tolerances-<rev8>-bf16p.json
cargo xtask oracle-sensitivity --reference <rev>-bf16p --nudged <rev>-bf16p-nudge --tolerances tolerances-<rev8>-bf16p.json --out tolerances-<rev8>-bf16p.sensitivity.json
cargo xtask oracle-quality --reference <bf16 model's -fp32r folder> --candidate <rev>-quality --out quality-<rev8>.json
```

## Long contexts: YaRN

Qwen3 reaches 131,072 positions only with YaRN, a change of the RoPE frequencies (Qwen's model
card, "Processing Long Texts"). YaRN changes every position, short prompts included, so the
references made without it do not apply and the YaRN references are a set of their own, made
before TorcLM runs any forward pass with YaRN.

- `--hf-overrides '<json>'` applies the override to the model's configuration before loading,
  in the spelling of vLLM's Qwen3 recipe and `torclm serve`:
  `{"rope_parameters": {"rope_type": "yarn", "factor": 4.0, "original_max_position_embeddings":
  32768}, "max_position_embeddings": 131072}`. Accepted: `rope_parameters` (or its older name
  `rope_scaling`) with `rope_type` `"yarn"`, `factor` in (1, 4], `original_max_position_embeddings`,
  optionally `rope_theta` (it must be the model's), and `max_position_embeddings` up to
  `original_max_position_embeddings × factor`. Any other key is refused by name. The run checks
  that the loaded model took it (YaRN, FP32 frequencies, attention factor `0.1 ln(factor) + 1`)
  and the manifest records `hf_overrides` and `rope`.
- **The standard prompts with YaRN**: eager, then sdpa teacher-forced from eager, as above, each
  with the same `--hf-overrides`.
- **The long prompts.** `long_prompts.py` builds three conversations of about 40,000, 64,000 and
  120,000 prompt tokens from this repository's own text at a pinned commit (`PINNED_COMMIT`;
  the input is `git archive` of that commit, whose header names it): one file first, the others
  by path, whole files while they fit, then a question answered in the first file, so attention
  that breaks over a long distance shows in the ids. Files that are not UTF-8 text, generated data
  (`oracles/`, `Cargo.lock`) and files with a special token written literally are left out. The
  prompts file is not committed (the oracle files carry each prompt's text and token ids, and its
  SHA-256 is in the manifest); the script rebuilds it byte for byte.
- **Eager attention cannot run at these lengths** (its score matrix is 32 heads × n² FP32 a layer,
  about 550 GB at 64K). The long-prompt mode, `--long-prompts <file> --sdpa-backend
  flash|efficient` (with `--attention sdpa`, and `--hf-overrides` past 40,960 positions), restricts PyTorch's fused
  attention to one backend with `torch.nn.attention.sdpa_kernel`, so nothing falls back to
  another kernel. The two references are the flash backend and the memory-efficient backend
  teacher-forced from it: two correct implementations differing by implementation only. The
  memory-efficient kernel has no grouped-query mode, so in this mode both runs take transformers'
  other path for grouped heads (keys and values repeated for prompt rows, query heads packed for
  one-row steps; `sdpa_gqa` in the manifest): the same transformers code, only the kernel differs.
- **A long prompt without YaRN.** `long_prompts.py --set plain` builds one prompt of about
  30,000 tokens (29,888) the same way, with thinking on, for Qwen3-8B as it is (no
  `--hf-overrides`, within its 40,960 positions); its pair is the same two SDPA backends
  (`<revision>-long30k-flash`, `<revision>-long30k-efficient`). Eager does not fit at 30K
  either. Its 64 ids are thinking text that stops before the answer: they check reasoning over a
  long context, not retrieval. `generate.py` refuses a prompt that does not leave room for 64 ids
  within the model's positions.
- **The RoPE table.** `rope_table.py` loads the model with YaRN at factors 2.0 and 4.0 the way
  `generate.py` does and calls its own rotary module on positions 0 to 131,071 on the GPU, as the
  forward pass does: `cos` and `sin` in FP32 times the attention factor, rounded to BF16.
  `yarn-factor<F>.safetensors` (`cos`, `sin`, `[131072, 128]` BF16, 64 MiB each) are kept outside
  the repository; their SHA-256 and the manifest are committed in
  `oracles/qwen3-8b/rope-yarn-b968826d/`. The manifest also counts the BF16 values the same
  module gives differently on the CPU.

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

With YaRN, add `--hf-overrides '<json>'` to both runs and write `<revision>-yarn4` and
`<revision>-yarn4-sdpa`. The long pair:

```
git archive --format=tar <PINNED_COMMIT> > repo.tar
python long_prompts.py --archive repo.tar --model <snapshot> --out long-prompts.json
python generate.py --model <snapshot> --hf-overrides '<json>' --attention sdpa \
  --sdpa-backend flash --long-prompts long-prompts.json --out <revision>-yarn4-long-flash
python generate.py --model <snapshot> --hf-overrides '<json>' --attention sdpa \
  --sdpa-backend efficient --long-prompts long-prompts.json \
  --teacher-forced-from <revision>-yarn4-long-flash --out <revision>-yarn4-long-efficient
python rope_table.py --model <snapshot> --out <folder outside the repository>
```

(in the container as above, with the prompts file's folder mounted read-only). At 118,473
tokens PyTorch's peak allocation was 43.4 GiB (weights, a 17.5 GB cache, activations). The
long tolerances: `cargo xtask oracle-tolerances --reference <…-long-flash> --second
<…-long-efficient> --out tolerances-<rev8>-yarn4-long.json --delta-from
tolerances-<rev8>-yarn4.json`. The long answers have no uncertain position to measure δ from.
`--delta-from` is accepted only for such a pair, from a file of the same model and revision
with the same thresholds and a measured δ, and records that file's name, SHA-256 and reference.
The other tolerances are still the pair's own (`docs/checks.md`). The 30K pair takes δ from
`tolerances-<rev8>.json` the same way.

Since 6 December 2026, ε_nll_corpus is twice the standard error of the pair's corpus NLL
difference rather than twice the difference (`docs/checks.md` § The oracle comparison rule).
The files in use are the `-v2` ones (`tolerances-<rev8>-v2.json`, `-v2-yarn4`,
`-v2-yarn4-long`, `-v2-long30k`), each derived with `--supersedes <earlier file> --reason
<why>`; the earlier files stay as they were.

For the second reference, run it again with `--attention sdpa --teacher-forced-from
/out/<model>/<revision> --out /out/<model>/<revision>-sdpa`, then derive the tolerances with
`cargo xtask oracle-tolerances --reference oracles/<model>/<revision> --second
oracles/<model>/<revision>-sdpa --out oracles/<model>/tolerances-<first 8 of revision>.json`.

`<HF_HUB_CACHE>` is the Hugging Face hub cache folder (`hub/` inside the Hugging Face cache
directory, where `hf download` puts it). The script refuses to write into an
existing folder. The generator starts no worker
processes and uses no multi-GPU communication, so the container needs no `--ipc=host`: the NVIDIA
banner that suggests it can be ignored (a run without it gave identical results, byte for byte).
If PyTorch fails for lack of shared memory on your machine, add `--shm-size=1g`. When the revision, `transformers` or the base image changes, the folder name or
the manifest tells them apart: write a new folder, never edit an old one. Maintainers use the
GPU-machine and lock procedure in `CONTRIBUTING.md` for the run.
