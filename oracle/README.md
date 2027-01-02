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
  `pip install transformers==5.25.1` adds or upgrades in that image (`huggingface-hub`, `hf-xet`,
  `typer`, `shellingham`, `annotated-doc`, `tokenizers`, `kernels`, `httpx2`, `httpcore2`,
  `tomlkit`, `truststore`); torch, numpy and safetensors come from the image. Hashes pin the
  artifacts; `pip check` runs for them at build time.
- **Which version made the committed files.** Every manifest under `oracles/` records
  `"transformers": "5.23.0"`: that version made all of them. The pin moved to 5.25.1 afterwards
  (a security alert on `transformers serve`, which the oracle never runs); the files are not
  regenerated and stay valid as files pinned by hash. The next regeneration uses the new pin and
  its manifest will say so.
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
  environment with `torch`, `safetensors` and `numpy`) it also checks `bf16p_attention.py`,
  `fp8_dequantize.py` and 0.4.0's `fp8_rows.py`, `w8a8.py` and `gemv_route.py`'s plain model on
  the CPU, and with `transformers` the FP8 cross-check, the loading of a dequantized checkpoint
  and `fp8_kv.py` on a tiny synthetic one; without them those tests are skipped. With a GPU (the
  oracle image) it also checks the rounding vectors there and `gemv_route.py`'s Triton kernel
  against its plain model. Run it from the repository: `test_fp8_rows.py` reads the engine's
  vectors in `crates/torclm-reference/tests/data/`. `test_nvfp4_dequantize.py` and
  `test_w4a4.py` (0.6.0) need torch and safetensors; their ModelOpt comparisons run when
  `TORCLM_MODELOPT_NVFP4` names ModelOpt's `nvfp4_tensor.py` at the pin.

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
bit. transformers 5.25.1 (the image's; 5.23.0 had it too) has the option: `FineGrainedFP8Config(dequantize=True)`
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

## 0.4.0: an FP8 KV cache, FP8 activations and the route nudge

TorcLM 0.4.0 adds two lossy options: an FP8 KV cache (`--kv-cache-dtype fp8`) and FP8
activations on the GEMM route for FP8 checkpoints (`--gemm-a fp8`, W8A8). Each is held to its own
references, made before the engine's first forward pass with the option, by the rule of the
lossy modes (three references, one computing as the GPU does; limits from the widest gap;
sensitivity measured when the references are made). The references are those of the default
mode (`torclm_bf16p`, its sdpa second and `torclm_gemm_bf16p` third) with the option's rounding
reproduced where the engine rounds. Both options share one row rounding, `fp8_rows.py`, the same
as the engine's (`torclm_reference::fp8_rows`), checked bit for bit against the engine's committed
vectors (`test_fp8_rows.py`, on the CPU and the GPU):

- *a row of 128 values* (each a BF16 value widened to FP32): `amax = max |x|`, `s = amax / 448`
  (an FP32 division; `s = 1` when `amax` is 0), each code `x / s` (a division per value) rounded
  to the nearest e4m3 value, ties to even, saturated to ±448;
- *a code read back*: `bf16_rne(e4m3(code) * s)`, the product in FP32.

**`--kv-cache-dtype fp8`** (`fp8_kv.py`, any checkpoint). The engine stores each key and value
row (one position, one KV head, the 128 values after the norm and RoPE) as codes with one scale,
and every attention read, the prompt's own rows included, sees them read back.
`Fp8RoundedCache` is transformers' `DynamicCache` whose `update` rounds each new row once and
stores the read-back BF16 values: every attention call reads what the engine's pool returns, a
row is never rounded twice, and a prompt prefilled whole stores the bits a chunked one stores
(`test_fp8_kv.py`).

**`--gemm-a fp8`** (`w8a8.py`, an FP8 checkpoint, with `--dequantize-fp8`). The engine runs a
projection on its tensor-core GEMM when a step has more than 16 rows; there W8A8 quantizes the
BF16 input per row and per 128 values and multiplies the codes with the checkpoint's own e4m3
weights and FP32 scale grid (the block checkpoint's 128 × 128 cells, the per-tensor
checkpoint's one value filling its grid; NVIDIA's static `input_scale` is not used). Calls of
16 rows or fewer, decode rows and short prompts, run on the GEMV with the BF16 dequantized
weight, as in 0.3.0. So the references route the q, k, v, o, gate, up and down projections of
every call of more than 16 rows through the formula, and leave the others (and `lm_head`, BF16
in every checkpoint) as they were. The codes are read from the snapshot as stored and checked
against the loaded weights: dequantized by `fp8_dequantize.py`'s rule they give the model's BF16
weights bit for bit. Two orders of the same formula, `y[r][c] = Σ_kb P · a_s[r][kb] ·
g[c/128][kb]` with `P` the block's sum of 128 products:

- `fake`, for the first and second references: the formula's value in float64 (each `P` exact,
  since e4m3 products and their sums of 128 fit float64's 53 bits), rounded once to BF16;
- `blocked`, for the third: the kernel's order. For each 128-wide block in ascending order, the
  block's partial from four FP8 MMAs of 32 values as the hardware accumulates them, `t = p ×
  a_s` in FP32, `acc = fma(t, g, acc)` in FP32 (one rounding), then `y = bf16_rne(acc)`.
  `--mma-accumulation` names the model the engine's probe found (0.4.0's K5a): `wider` (each MMA
  is `rn32(C + the exact sum)`, the four chained through `C`), `fp32-rn` (each product added to
  `C` in `k` order, every sum rounded to FP32; chained the same way), `narrower:<b>` (the
  terms truncated toward zero to `b` bits below the largest term's leading bit, summed exactly,
  rounded to FP32; each MMA from zero and the four results added in FP32, as the kernel then
  promotes every MMA), or `truncated:<b>` (the terms aligned to the largest exponent among `C`'s
  and the products', a product's exponent being the sum of its operands' exponents, each
  truncated toward zero to `b` bits below it, summed exactly, the sum truncated to FP32; chained
  through `C`). **The GB10's FP8 MMA is `truncated:26`** (`mma_probe_fp8_accumulation`; the
  first three models each miss outputs there). A model the probe finds outside these four needs
  a new one here first.

`--gemm-a fp8:keep=<projection>` (`qkv`, `o`, `gate_up`, `down`) leaves one projection on BF16
activations: the engine's `fp8-except-<projection>`, the fallback the owner's decision of 12
December 2026 allows should all-FP8 fail its references. `test_w8a8.py` checks the formula
against exact arithmetic, `blocked` against `fake` on inputs where every step is exact (for each
model) and against the kernel's order written out by hand, the 16-row rule, the kept projection,
and a tiny synthetic checkpoint routed end to end.

**The manifest** records `kv_cache_dtype` (`fp8`) and `gemm_a` (`fp8` or
`fp8-except-<projection>`) only when they are not BF16, so other manifests keep their shape, with
`fp8_rows_py_sha256`, `fp8_kv_py_sha256`, `w8a8_py_sha256` and, for the third reference,
`mma_accumulation`. A run teacher-forced from a reference must have its configuration (the
quality run excepted: eager, from a reference with neither option). `--attention torclm_gemm`
(the `--exact` sets) takes neither option. The engine's verdicts refuse references of another
configuration, naming both (`docs/checks.md`).

**The configurations** (seven, default mode only): `kv8` on each of the three checkpoints, `a8`
and `kv8a8` on each FP8 checkpoint. Each has the standard set and the YaRN standard set, blocking,
in folders named `<revision>-bf16p-<cfg>` (first), `-sdpa`, `-gemm` (third), `-nudge` (RoPE
nudge) and `-route` (route nudge), and `-yarn4` beside them for YaRN
(`<revision>-bf16p-<cfg>-yarn4`, `…-yarn4-sdpa`, …); the tolerances
`tolerances-<rev8>-bf16p-<cfg>[-yarn4].json` and their `.sensitivity.json`. The long sets are
not made again: the FP8 KV configurations run against the existing long references, for
information (`--cross-precision-info`, `docs/checks.md`).

**The route nudge** (the owner's decision of 11 December 2026, for the reference sets made from
0.4.0 on). The third reference takes every projection on the GEMM order; `--nudge-route` runs it
again with every call of 16 rows or fewer (decode rows, `lm_head` included) on the engine's GEMV
order instead (`gemv_route.py`: lane `l` of a warp takes the 8-value groups `l`, `l + 32`, …,
adds their products in value order to its FP32 accumulator, then the butterfly `xor 16, 8, 4, 2,
1` and one rounding: `gemv_reference`'s order, as a Triton kernel beside a plain PyTorch model of
it). Nothing else changes. Its manifest records `nudge` (`"route: decode rows on the GEMV
order"`) and `gemv_route_py_sha256`. `cargo xtask oracle-sensitivity` takes both nudged runs
(`--nudged` twice) and measures the RoPE nudge against the first reference and the route nudge
against the third (`--third`), on the first's positions and ids, so each measure is its nudge's
alone. A prompt either nudge moves past half a limit is sensitive, and the file says which nudge
did (`by`). The route run must share the third reference's `mma_accumulation` and file hashes,
and a configuration's file must hold both nudges (`docs/checks.md`).

**Quality and the noise floor** (informative). Each configuration's quality run is the eager
reference with the configuration's roundings (`--exact` rules otherwise), teacher-forced from the
BF16 model's `-fp32r` reference (`<revision>-<cfg>-quality`); `cargo xtask oracle-quality` gives
its top-1 agreement and KL against BF16 (a BF16 checkpoint's run with an FP8 cache is accepted as
a candidate, and the file names the candidate's configuration). The W8A8 ablation keeps each
projection in turn (`<revision>-a8-keep-<p>-quality`). The KL between the two publishers' FP8
copies of the same model, from their existing quality runs, is the noise floor the figures are
read against: the size of a quantization difference two publishers already accept.

The commands, for one FP8 checkpoint and the `kv8a8` configuration (in the container as above,
with this folder mounted over the image's copy; `<A>` the accumulation model the probe found;
`kv8` drops `--gemm-a fp8` and `--mma-accumulation`, `a8` drops `--kv-cache-dtype fp8`; a BF16
checkpoint drops `--dequantize-fp8` and takes `kv8` only):

```
python generate.py --model <snapshot> --dequantize-fp8 --kv-cache-dtype fp8 --gemm-a fp8 --attention torclm_bf16p --out <rev>-bf16p-kv8a8
python generate.py --model <snapshot> --dequantize-fp8 --kv-cache-dtype fp8 --gemm-a fp8 --attention sdpa --teacher-forced-from <rev>-bf16p-kv8a8 --out <rev>-bf16p-kv8a8-sdpa
python generate.py --model <snapshot> --dequantize-fp8 --kv-cache-dtype fp8 --gemm-a fp8 --mma-accumulation <A> --attention torclm_gemm_bf16p --teacher-forced-from <rev>-bf16p-kv8a8 --out <rev>-bf16p-kv8a8-gemm
python generate.py --model <snapshot> --dequantize-fp8 --kv-cache-dtype fp8 --gemm-a fp8 --attention torclm_bf16p --nudge-rope-freq --teacher-forced-from <rev>-bf16p-kv8a8 --out <rev>-bf16p-kv8a8-nudge
python generate.py --model <snapshot> --dequantize-fp8 --kv-cache-dtype fp8 --gemm-a fp8 --mma-accumulation <A> --attention torclm_gemm_bf16p --nudge-route --teacher-forced-from <rev>-bf16p-kv8a8 --out <rev>-bf16p-kv8a8-route
python generate.py --model <snapshot> --dequantize-fp8 --kv-cache-dtype fp8 --gemm-a fp8 --teacher-forced-from <bf16 model's -fp32r folder> --out <rev>-kv8a8-quality
cargo xtask oracle-tolerances --reference <rev>-bf16p-kv8a8 --second <rev>-bf16p-kv8a8-sdpa --third <rev>-bf16p-kv8a8-gemm --widest-pair --corpus-gap-floor --out tolerances-<rev8>-bf16p-kv8a8.json
cargo xtask oracle-sensitivity --reference <rev>-bf16p-kv8a8 --nudged <rev>-bf16p-kv8a8-nudge --nudged <rev>-bf16p-kv8a8-route --third <rev>-bf16p-kv8a8-gemm --tolerances tolerances-<rev8>-bf16p-kv8a8.json --out tolerances-<rev8>-bf16p-kv8a8.sensitivity.json
cargo xtask oracle-quality --reference <bf16 model's -fp32r folder> --candidate <rev>-kv8a8-quality --out quality-<rev8>-kv8a8.json
```

The W8A8 ablation and the noise floor (`<p>` each of `qkv`, `o`, `gate_up`, `down`):

```
python generate.py --model <snapshot> --dequantize-fp8 --gemm-a fp8:keep=<p> --teacher-forced-from <bf16 model's -fp32r folder> --out <rev>-a8-keep-<p>-quality
cargo xtask oracle-quality --reference <bf16 model's -fp32r folder> --candidate <rev>-a8-keep-<p>-quality --out quality-<rev8>-a8-keep-<p>.json
cargo xtask oracle-ablation --all-fp8 quality-<rev8>-a8.json --kept quality-<rev8>-a8-keep-qkv.json --kept quality-<rev8>-a8-keep-o.json --kept quality-<rev8>-a8-keep-gate_up.json --kept quality-<rev8>-a8-keep-down.json --out a8-ablation-<rev8>.json
cargo xtask oracle-quality --reference <bf16 model's -fp32r folder> --baseline <Qwen FP8 rev>-quality --candidate <NVIDIA FP8 rev>-quality --out noise-floor-qwen-vs-nvidia.json
```

`oracle-ablation` names the projection whose run has the lowest corpus KL against BF16 (the one
whose BF16 activations lower it the most); it refuses a tie, a projection missing or given
twice, and quality files of another reference, checkpoint or KV cache type. `oracle-quality
--baseline` measures two quantized runs teacher-forced from the same BF16 reference against each
other: top-1 agreement between their own top-1 ids, and KL(baseline ‖ candidate) over the
reference's top-20 ids plus the rest of the mass.

Cost: `w8a8.py` computes in float64 on the GPU, the `blocked` order an MMA at a time, so a W8A8
reference's prompts take longer than 0.3.0's; `narrower:<b>` and `truncated:<b>` hold every product of an MMA at
once and goes through the rows in slices to bound its memory; on CUDA, `truncated:<b>` takes the
fast path instead (`w8a8.py`). Host memory adds the checkpoint's codes (one byte a weight) to the
dequantized load's peak. Measured for 0.4.0 on GB10 (`--reruns 2`, the standard 8 prompts): a
`fake` reference about 5 to 10 minutes, a `blocked` one (`truncated:26`, fast path) about 38
minutes.

## NVFP4 checkpoints (0.6.0)

TorcLM serves an NVFP4 checkpoint (ModelOpt's layout: E2M1 values two a byte, an E4M3 scale per
16 values, one FP32 global scale per matrix) in two modes: **W4A16**, the weights converted to
BF16 inside the kernels, held bit for bit to the checkpoint's dequantized BF16 copy; and
**W4A4** (`--gemm-a fp4`), FP4 activations on the GEMM route, a lossy mode with its own
references. transformers cannot load pre-quantized NVFP4 files, so the references are again
those of the **dequantized copy**, made by `nvfp4_dequantize.py` and the tooling above.

**The rule** (`nvfp4_dequantize.py`, the same as the engine's `torclm_model::nvfp4::dequantize_reference`):
ModelOpt's own `NVFP4QTensor.dequantize`, non-fast path, at Model-Optimizer
`3f0dba668941fd674db1f7b4c708453c547a93d3`: `per_block = fp32(scale) × weight_scale_2` (one FP32
rounding), `e2m1 × per_block` in FP32 (a second), then BF16 (a third); the first value of a byte
in its low nibble; ModelOpt's table reads code 8 (the format's -0) as +0. Refused, naming the
tensor: a `quantization_config` the engine's loader refuses, a missing scale, a scale grid of the
wrong shape, a NaN or negative block scale, a global or input scale that is not finite and
positive, fused partners (q, k, v; gate, up) with different global or input scales. The engine's
fixture (`crates/torclm-model/tests/fixtures/nvfp4/q-proj-slice.json`) is checked against the
script bit for bit (`test_nvfp4_dequantize.py`), so the two references are pinned to one file.

**Against ModelOpt.** `python nvfp4_dequantize.py --model <snapshot> --hashes-out <file>
--cross-check-modelopt <nvfp4_tensor.py>` compares every projection with ModelOpt's own code, bit
for bit. The oracle image has no ModelOpt and no network, so ModelOpt's `nvfp4_tensor.py` at the
pin is fetched beside the run (never committed here: other projects' code is read and credited,
not copied), checked by its SHA-256, and executed as it is, its package-relative imports given by
stand-ins that `dequantize` does not call (`modelopt_module`).

**compressed-tensors (Red Hat's files).** `--compressed-tensors` reads `RedHatAI/Qwen3-*-NVFP4` under ModelOpt's names, the two global scales inverted once in FP32, as the engine does; `--cross-check-vllm <nvfp4_emulation_utils.py>` compares every projection with vLLM's `dequantize_nvfp4_linear_weight(..., invert_global_scales=True)` at `4d0793d8`, run from its file (vLLM's -0 for a zero weight is counted, not failed). `oracles/redhat-qwen3-8b-nvfp4/` holds the 8B's hashes only: that file has no reference set of its own in 0.6.0 (its check is bit identity with its dequantized copy). `test_nvfp4_dequantize.py` runs the vLLM comparison when `TORCLM_VLLM_NVFP4` names that file.

**References.** `generate.py --dequantize-nvfp4` as `--dequantize-fp8` above: the state built in
memory, `weights` "nvfp4 e2m1 dequantized to bf16", `nvfp4_dequantize_py_sha256`,
`dequantized_sha256`. The sets, for `nvidia/Qwen3-8B-NVFP4` at `ccd10a893cbca613259517c3efe08e151ddf2b8e`
(standard and YaRN-standard 8, three references each; the long sets are run once against the BF16
long references, informative):

- `--exact` (W4A16, FP32 attention weights, BF16 KV): `<rev>-fp32r`, `-fp32r-sdpa`,
  `-fp32r-gemm`.
- default (W4A16, BF16 attention weights, FP8 KV cache: `auto`'s configuration until the W4A4
  ruling): `<rev>-bf16p-kv8` with `-sdpa`, `-gemm`, `-nudge`, `-route`.
- W4A4 (FP8 KV cache, `--gemm-a fp4`): `<rev>-bf16p-kv8a4` with the same four.
- Quality, informative: `<rev>-quality` (W4A16) and `<rev>-kv8a4-quality` (W4A4), teacher-forced
  from Qwen3-8B's `-fp32r` reference.

**`--gemm-a fp4`** (`w4a4.py`). Every projection call of more than 16 rows quantizes its BF16
input as ModelOpt's `NVFP4QTensor.quantize` does with the projection's static `input_scale` as
the second-level scale: per row and per 16 values, `s = amax / fp32(6 × input_scale)` (1 where
0), clamped to [2⁻⁹, 448] and rounded to E4M3; each value times the FP32 reciprocal of `fp32(s) ×
input_scale`, rounded to E2M1 (to nearest, ties to the even code, saturated at 6). The product
takes the checkpoint's own codes and block scales, and the output is multiplied by `alpha =
fp32(input_scale × weight_scale_2)`, the makers' arrangement. The first and second references
compute the sum in float64 and round once (`fake`); the third, `torclm_gemm_bf16p`, takes the
MMA's steps of 64 values, each step's exact sum added to an FP32 accumulator with one rounding,
then `bf16(fp32(acc × alpha))` (`mma64`). Before the references are made, the engine's GPU check
`fp4mma_accumulation` measures how the FP4 MMA adds its 64 scaled products (against `wider`,
truncation toward zero, and the truncated alignments `w8a8.py` models) and prints
`FP4_ACCUMULATION=<model>`; the third reference takes it as `--fp4-mma-accumulation`, and its
manifest's `fp4_mma_accumulation` says whether `wider` was measured or, the probe matching no
model, assumed. The accumulator carried between MMAs is not probed. On the GB10 the probe
found `rz` (2,048 outputs: the exact sum truncated toward zero to FP32; `wider` differs on 29), so
the W4A4 third reference adds each step with `rz32(C + sum)`. On those tiles `rz` could not
be told apart from `truncated:<b>` for every `b` ≥ 29 or from `truncated-op:<b>` for every
`b` ≥ 28 (truncating terms that far below the largest changed no output there); `rz` is the
simplest model they all agree with, and the one the reference uses. Calls of 16 rows or fewer
keep the BF16 dequantized weight (decode rows stay W4A16 in both modes). `test_w4a4.py` checks the
rounding against ModelOpt's `quantize` (with `TORCLM_MODELOPT_NVFP4` naming the pinned file), the
hand-written rule, both orders against exact arithmetic, and the 16-row rule. `w4a4_vectors.py`
(0.6.0 N6) writes `crates/torclm-reference/tests/data/w4a4_vectors.json` from this file
(`quantize_rows`, then `mma64` with `rz`): the engine's CPU model `torclm_reference::w4a4`, which
the W4A4 kernels' kit compares every output with, must give the same codes, scales and outputs,
and `test_w4a4_vectors.py` checks the file is still this script's.

**Sensitivity** of the default and W4A4 sets: both nudges, and the references' own criterion
(`docs/checks.md`): `cargo xtask oracle-sensitivity --reference <first> --nudged <nudge> --nudged
<route> --second <sdpa> --third <gemm> --tolerances <file> --out <stem>.sensitivity.json`.

The commands (in the container as above; the YaRN sets add `--hf-overrides '<YARN>'` and take the
`-yarn4` names; `<fp32r>` is Qwen3-8B's `b968826d…-fp32r` folder):

```
python nvfp4_dequantize.py --model <snapshot> --hashes-out <rev>-dequantized-sha256.json --cross-check-modelopt <nvfp4_tensor.py>
python generate.py --model <snapshot> --dequantize-nvfp4 --out <rev>-fp32r
python generate.py --model <snapshot> --dequantize-nvfp4 --attention sdpa --teacher-forced-from <rev>-fp32r --out <rev>-fp32r-sdpa
python generate.py --model <snapshot> --dequantize-nvfp4 --attention torclm_gemm --teacher-forced-from <rev>-fp32r --out <rev>-fp32r-gemm
python generate.py --model <snapshot> --dequantize-nvfp4 --kv-cache-dtype fp8 [--gemm-a fp4] --attention torclm_bf16p --out <rev>-bf16p-<cfg>
python generate.py --model <snapshot> --dequantize-nvfp4 --kv-cache-dtype fp8 [--gemm-a fp4] --attention sdpa --teacher-forced-from <rev>-bf16p-<cfg> --out <rev>-bf16p-<cfg>-sdpa
python generate.py --model <snapshot> --dequantize-nvfp4 --kv-cache-dtype fp8 [--gemm-a fp4 --fp4-mma-accumulation <probe>] --attention torclm_gemm_bf16p --teacher-forced-from <rev>-bf16p-<cfg> --out <rev>-bf16p-<cfg>-gemm
python generate.py --model <snapshot> --dequantize-nvfp4 --kv-cache-dtype fp8 [--gemm-a fp4] --attention torclm_bf16p --nudge-rope-freq --teacher-forced-from <rev>-bf16p-<cfg> --out <rev>-bf16p-<cfg>-nudge
python generate.py --model <snapshot> --dequantize-nvfp4 --kv-cache-dtype fp8 [--gemm-a fp4 --fp4-mma-accumulation <probe>] --attention torclm_gemm_bf16p --nudge-route --teacher-forced-from <rev>-bf16p-<cfg> --out <rev>-bf16p-<cfg>-route
python generate.py --model <snapshot> --dequantize-nvfp4 [--kv-cache-dtype fp8 --gemm-a fp4] --teacher-forced-from <fp32r> --out <rev>-[kv8a4-]quality
cargo xtask oracle-tolerances --reference <rev>-fp32r --second <rev>-fp32r-sdpa --third <rev>-fp32r-gemm --corpus-gap-floor --out tolerances-<rev8>.json
cargo xtask oracle-tolerances --reference <rev>-bf16p-<cfg> --second <rev>-bf16p-<cfg>-sdpa --third <rev>-bf16p-<cfg>-gemm --widest-pair --corpus-gap-floor --out tolerances-<rev8>-bf16p-<cfg>.json
cargo xtask oracle-sensitivity --reference <rev>-bf16p-<cfg> --nudged <rev>-bf16p-<cfg>-nudge --nudged <rev>-bf16p-<cfg>-route --second <rev>-bf16p-<cfg>-sdpa --third <rev>-bf16p-<cfg>-gemm --tolerances tolerances-<rev8>-bf16p-<cfg>.json --out tolerances-<rev8>-bf16p-<cfg>.sensitivity.json
cargo xtask oracle-quality --reference <fp32r> --candidate <rev>-[kv8a4-]quality --out quality-<rev8>[-kv8a4].json
```

## The tensor-core decode route (0.7.0)

From 0.7.0 the default mode runs an NVFP4 checkpoint's decode rows (a projection call of 1 to 16
rows) on the tensor-core kernel `gemv_tc_nvfp4` (`crates/torclm-kernels/src/gemv_tc.rs`), whose
order of additions is not the GEMV's; `--exact` keeps 0.6.0's GEMV and its references. The
default-mode set of `nvidia/Qwen3-8B-NVFP4` therefore gets a new third reference, the one that
computes as the GPU does, made and pushed before the engine's first forward pass on that route:

- **`--decode-route tc`** (`gemv_tc_route.py`), with `--attention torclm_gemm_bf16p` on the
  dequantized NVFP4 copy (W4A16): every projection call of 16 rows or fewer takes the kernel's
  order: `k` in super-chunks of 128 values, warp `v` of `8 S` taking super-chunks `v, v + 8 S,
  ...` as eight 16-deep MMA steps each (step `s` of half `h`: values `32 t + 16 h + 4 s + j`)
  into one FP32 accumulator, the warps' partials added in FP32 in warp order, then the `S`
  ranks' sums in rank order, one rounding to BF16. `S` is the fused launch's (`gemv_tc::splits`:
  q, k, v as one 6,144 × 4,096 weight and gate, up as one 24,576 × 4,096 take 2; o and down
  take 4). A Triton kernel issues one `tl.dot` of 16 values per MMA step, as `gemm_route.py`
  does; `tc_order` is the plain model with float64 partials, exact when every step is.
  `lm_head` keeps the BF16 GEMV order (`gemv_route.py`), as the engine does until BF16 has its
  own tensor-core kernel; calls of 17 rows and more stay on the GEMM order. The manifest
  records `decode_route` (`"tc"`), `gemv_tc_route_py_sha256` and `gemv_route_py_sha256`.
- **Its route nudge**: the same with `--nudge-route` (decode rows on the GEMV order instead),
  the route the engine takes under `--exact` and for a shape the tensor-core kernel does not
  take.
- The first reference, the sdpa reference and the RoPE nudge do not depend on the route: the
  set reuses 0.6.0's (`<rev>-bf16p-kv8`, `-sdpa`, `-nudge`), and the two new runs are
  teacher-forced from that first reference.

Before any reference was made, `gemv_tc_route_linear` was compared with the engine's
`gemv_tc_nvfp4` on the served shapes (1, 5 and 16 rows, two input distributions), bit for bit;
the criterion, fixed before the measurement, was zero differing outputs (the figures are in the
pull request that added this section). `test_gemv_tc_route.py` checks the split rule against the
engine's, the hand-built cases of the engine's `order.rs` (where only the order of the warps and
ranks decides the bits), the Triton kernel against the plain model where every step is exact,
row invariance, and the routing by fused shape.

Folders `<rev>-bf16p-kv8-tc`, `-tc-route` and their YaRN twins `<rev>-bf16p-kv8-yarn4-tc`,
`-yarn4-tc-route`; tolerances `tolerances-<rev8>-bf16p-kv8-tc[-yarn4].json` and their
`.sensitivity.json`:

```
python generate.py --model <snapshot> --dequantize-nvfp4 --kv-cache-dtype fp8 --attention torclm_gemm_bf16p --decode-route tc --teacher-forced-from <rev>-bf16p-kv8 --out <rev>-bf16p-kv8-tc
python generate.py --model <snapshot> --dequantize-nvfp4 --kv-cache-dtype fp8 --attention torclm_gemm_bf16p --decode-route tc --nudge-route --teacher-forced-from <rev>-bf16p-kv8 --out <rev>-bf16p-kv8-tc-route
cargo xtask oracle-tolerances --reference <rev>-bf16p-kv8 --second <rev>-bf16p-kv8-sdpa --third <rev>-bf16p-kv8-tc --widest-pair --corpus-gap-floor --out tolerances-<rev8>-bf16p-kv8-tc.json
cargo xtask oracle-sensitivity --reference <rev>-bf16p-kv8 --nudged <rev>-bf16p-kv8-nudge --nudged <rev>-bf16p-kv8-tc-route --second <rev>-bf16p-kv8-sdpa --third <rev>-bf16p-kv8-tc --tolerances tolerances-<rev8>-bf16p-kv8-tc.json --out tolerances-<rev8>-bf16p-kv8-tc.sensitivity.json
```

### FP8 checkpoints on the tensor-core decode route (0.7.0 V9)

From 0.7.0 V9 the default mode runs an FP8 checkpoint's decode rows on `gemv_tc_fp8`, which
shares `gemv_tc_nvfp4`'s order exactly: the engine's `gemv_tc_fp8_equals_nvfp4_order` holds an
FP8 matrix and an NVFP4 matrix that dequantize to the same BF16 values to the same bits, on the
served shapes at 1, 5 and 16 rows. `gemv_tc_route.py` models the order on the dequantized BF16
weights, so the same module serves both formats; its comparison with the engine's kernel was
made once, on NVFP4 (above), and the FP8 kernel is held to that kernel bit for bit. The FP8
defaults (`auto`: Qwen's checkpoint `-bf16p-kv8a8`, NVIDIA's `-bf16p-kv8a8xqkv`) therefore get
a tc third reference and its route nudge the same way, with the configuration's W8A8 order
(`w8a8.py`, `--mma-accumulation truncated:26` as their 0.4.0 third references) for the calls of
more than 16 rows, routed on top of the tc order (calls of 16 rows or fewer fall through to it),
teacher-forced from the committed 0.4.0 first references:

```
python generate.py --model <snapshot> --dequantize-fp8 --kv-cache-dtype fp8 --gemm-a fp8 --mma-accumulation truncated:26 --attention torclm_gemm_bf16p --decode-route tc --teacher-forced-from <rev>-bf16p-kv8a8 --out <rev>-bf16p-kv8a8-tc
python generate.py ... (the same) --nudge-route --out <rev>-bf16p-kv8a8-tc-route
cargo xtask oracle-tolerances --reference <rev>-bf16p-kv8a8 --second <rev>-bf16p-kv8a8-sdpa --third <rev>-bf16p-kv8a8-tc --widest-pair --corpus-gap-floor --out tolerances-<rev8>-bf16p-kv8a8-tc.json
cargo xtask oracle-sensitivity --reference <rev>-bf16p-kv8a8 --nudged <rev>-bf16p-kv8a8-nudge --nudged <rev>-bf16p-kv8a8-tc-route --second <rev>-bf16p-kv8a8-sdpa --third <rev>-bf16p-kv8a8-tc --tolerances tolerances-<rev8>-bf16p-kv8a8-tc.json --out tolerances-<rev8>-bf16p-kv8a8-tc.sensitivity.json
```

NVIDIA's checkpoint the same with `--gemm-a fp8:keep=qkv` and `kv8a8xqkv`; both with YaRN
(`-yarn4` folders, `-tc-yarn4` tolerances). FP8's opt-in configurations (`kv8`, `a8`, nothing
on) have no tc references: the engine keeps their decode rows on the FP8 GEMV.

### W4A4 on the tensor-core decode route (0.8.0 W2)

From 0.8.0 the default mode's W4A4 (`--gemm-a fp4` on an NVFP4 checkpoint) runs its decode rows
on `gemv_tc_nvfp4` too: those rows keep BF16 activations and the dequantized weight (W4A16), so
they take the same order, the same module, as W4A16's tc route; FP4 activations stay on the
calls of more than 16 rows. `--exact` W4A4 keeps 0.7.0's GEMV and its references. The W4A4 set
therefore gets a tc third reference and its route nudge, with `w4a4.py`'s `mma64` order (the
probed `--fp4-mma-accumulation`, as the 0.6.0 third reference) for the larger calls, routed on
top of the tc order, teacher-forced from the committed 0.6.0 first reference:

```
python generate.py --model <snapshot> --dequantize-nvfp4 --kv-cache-dtype fp8 --gemm-a fp4 --fp4-mma-accumulation <probe> --attention torclm_gemm_bf16p --decode-route tc --teacher-forced-from <rev>-bf16p-kv8a4 --out <rev>-bf16p-kv8a4-tc
python generate.py ... (the same) --nudge-route --out <rev>-bf16p-kv8a4-tc-route
cargo xtask oracle-tolerances --reference <rev>-bf16p-kv8a4 --second <rev>-bf16p-kv8a4-sdpa --third <rev>-bf16p-kv8a4-tc --widest-pair --corpus-gap-floor --out tolerances-<rev8>-bf16p-kv8a4-tc.json
cargo xtask oracle-sensitivity --reference <rev>-bf16p-kv8a4 --nudged <rev>-bf16p-kv8a4-nudge --nudged <rev>-bf16p-kv8a4-tc-route --second <rev>-bf16p-kv8a4-sdpa --third <rev>-bf16p-kv8a4-tc --tolerances tolerances-<rev8>-bf16p-kv8a4-tc.json --out tolerances-<rev8>-bf16p-kv8a4-tc.sensitivity.json
```

With YaRN the same (`-yarn4` folders, `-tc-yarn4` tolerances). `test_gemv_tc_route.py`
(`test_w4a4_decode_rows_use_tc_order`) checks the composition: a W4A4 decode row equals the
W4A16 tc row on the same weights, a prompt row keeps the FP4 activations.

## The FP8 prompt attention (0.9.0 W10)

`--prompt-attention fp8` (opt-in, lossy) runs the prompt rows' attention with both products on
the FP8 tensor cores over the FP8 KV cache's codes; decode rows keep the default mode's. Its
scheme and each rounding point are in `attention_fp8.py` (Q codes one scale per row and head,
the V scale folded into the base-2 exponent, P codes `e4m3(256 p)` against the running maximum,
FP32 accumulation). Its sets, on each checkpoint's default configuration (Qwen FP8 `kv8a8`,
NVIDIA FP8 `kv8a8xqkv`, NVIDIA NVFP4 `kv8`; standard and `-yarn4`), by the lossy-mode rule:

| Folder | Made with |
| --- | --- |
| `<rev>-bf16p-<cfg>-attn8` | `--attention torclm_fp8attn` (the first: each product's exact value rounded once) |
| `...-attn8-sdpa` | `--attention sdpa`, teacher-forced from the first (no FP8 rounding in attention) |
| `...-attn8-gemm` | `--attention torclm_gemm_fp8attn --mma-accumulation truncated:26 --decode-route tc` (the GPU's order), teacher-forced from the first |
| `...-attn8-nudge` | the first with `--nudge-rope-freq` |
| `...-attn8-route` | the third with `--nudge-route` |
| `...-attn8-quality` (standard set) | the third's options, teacher-forced from the committed default first reference `<rev>-bf16p-<cfg>`: the quality floor (corpus top-1 agreement >= 0.94, mean KL <= 0.08 against the BF16-arithmetic attention) |

each with the configuration's own options (`--kv-cache-dtype fp8`, and `--gemm-a fp8` or
`fp8:keep=qkv` on the FP8 checkpoints). `test_attention_fp8.py` checks the scheme on a
hand-computed tile, the two orders against each other, the chunk-start invariance and the cache;
a `torclm_gemm_fp8attn` run first checks its fast path against the readable MMA model
(`check_fast_path`).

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
