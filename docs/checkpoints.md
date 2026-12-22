# Checkpoints

Crate: `crates/torclm-model`. It reads safetensors checkpoints, checks them before trusting them, and loads their weights into an arena. It contains no `unsafe` code and knows no model family.

## What it does

`Checkpoint::open` takes a model folder and returns the list of tensors it holds: name, element type, shape, file, byte offset and length. It reads headers only, never the weights, and touches no GPU, so a damaged or incomplete checkpoint is an error before anything is allocated. `load` then copies every tensor into its own region of an arena. `verify_tensor` copies a tensor back and compares it with the bytes in the file.

## How it works

A folder holds either `model.safetensors` or `model.safetensors.index.json` with its shards. A safetensors file is eight bytes (the header length), a JSON header, then the data. The header is parsed with the `safetensors` crate. Everything around it is checked here.

**What is refused, and why**

| Refused | Why |
| --- | --- |
| No `model.safetensors` and no index | Nothing to load; the error names the folder. |
| A header over 100 MB, or longer than the file | A damaged length field must not make the reader allocate gigabytes or read past the file. |
| A key twice in a header | A JSON parser would silently keep the last one; the tensor you meant is lost without a word. |
| A shape and element type that do not give the tensor's byte count | Offsets and sizes are trusted later, so they are proved here. |
| A tensor that ends after its file | A truncated download. The error gives the file length. |
| Bytes after the last tensor | A wrong or damaged file. |
| An element type TorcLM does not load | Only BF16, F16, F32, F8 E4M3, U8, I8, I32 and I64 are loaded; the error names the tensor and the type. |
| An index that is empty, too large (64 MiB) or not JSON | Not an index. |
| A shard name that is absolute, holds `..` or is empty | The index must not point outside the model folder. |
| A tensor the index lists but its shard lacks, or the reverse | The index and the shards disagree: a mixed or damaged download. |
| A file that is not a regular file (a pipe, a device) | Opened without blocking and checked on the open handle, so nothing swapped in at the last moment is read. |

All offsets are 64-bit with checked arithmetic; files larger than 4 GiB are normal.

**Loading** (`load.rs`). Tensors are placed in file order, each in its own region of the arena, named after the tensor and starting at a multiple of 256 bytes whatever its offset in the file. The arena must hold `Checkpoint::device_bytes` (every size rounded up to 256 bytes, summed). `Checkpoint::memory_request` is that figure as a memory request, with no state and no workspace, because this milestone keeps no cache and no activations; `torclm load`, `torclm inspect` and the GPU checks all plan with it. Each file is read once through one pinned staging buffer shared by the whole load, using the segmented copy of the [GPU runtime](gpu-runtime.md), so the GB10 copy rule holds. A file that changed between the check and the load is caught by the copy's short-read check.

**Verifying.** `sample_names` picks the first, middle and last tensor by name; `verify_tensor` copies one back from the device and compares every byte with the file, and says at which byte the first difference is.

## Rules it enforces

- Headers are validated completely before any weight is read or any memory is allocated.
- No shard name may point outside the model folder. Links inside the folder are followed, as in the Hugging Face cache, whose snapshot files link into its blob store.
- Every region is 256-byte aligned and exactly the tensor's size.

## FP8 checkpoints

From 0.3.0 (M4b), two FP8 checkpoints of Qwen3-8B are served, each at a pinned revision. Both store the seven projections of every layer in e4m3 (one byte a weight) and keep the embedding, the norms and `lm_head` in BF16. They differ in their scales:

| Checkpoint | Revision | Scales | Weights on the device |
| --- | --- | --- | --- |
| [`Qwen/Qwen3-8B-FP8`](https://huggingface.co/Qwen/Qwen3-8B-FP8) | `220b46e3b2180893580a4454f21f22d3ebb187d3` | one BF16 `weight_scale_inv` per 128 × 128 block | 9.44 GB |
| [`nvidia/Qwen3-8B-FP8`](https://huggingface.co/nvidia/Qwen3-8B-FP8) | `2cebc4c89e25abc17668c81b01dceaf3d8b914d5` | one FP32 `weight_scale` per matrix (ModelOpt); also an `input_scale` per projection and a `k_scale` and `v_scale` per layer, read and not used | 9.44 GB |

**What is accepted** (`crates/torclm-model/src/quant.rs`, from `config.json`'s `quantization_config`): `quant_method: fp8` with `fmt: e4m3` and `weight_block_size: [128, 128]` (transformers' fine-grained FP8; any `activation_scheme`, since the activations stay BF16 here), and `quant_method: modelopt` with `quant_algo: FP8`, one config group of 8-bit float weights and inputs with static scales, `ignore` exactly `["lm_head"]`, and a KV cache scheme, if any, of static 8-bit floats. **What is refused**, before anything is loaded, naming the field: any other `quant_method` (per-channel `compressed-tensors` checkpoints such as `RedHatAI/Qwen3-8B-FP8-dynamic`, for example), another `fmt` or block size, dynamic weight scales, more than one config group, another `ignore` list, and any key the reader does not know. The model family then checks the tensors: e4m3 projections, each with its scale tensor, and BF16 for the rest, or a refusal naming the tensor ([Qwen3](qwen3.md#the-weights)). No byte of an FP8 tensor may be one of e4m3's NaN codes (`0x7f`, `0xff`); a GPU check scans both checkpoints for them.

**What the engine computes.** Each weight is widened to FP32, multiplied by its block's scale and rounded once to BF16 inside the kernel, then used as the BF16 kernels use it. So with BF16 activations and the same KV cache on both sides (`--exact`, or `--gemm-a bf16 --kv-cache-dtype bf16`) a run of an FP8 checkpoint gives, bit for bit, the logits of a run of its dequantized BF16 copy, which the GPU checks verify on both checkpoints ([checks](checks.md)). By default since 0.4.0 an FP8 checkpoint runs with FP8 activations on the GEMM route (W8A8) and an FP8 KV cache, each held to its own references ([Qwen3](qwen3.md#fp8-weights), [precision](serving.md#precision)).

**Each checkpoint's quality against the BF16 model** (information only, never a gate). This measures the makers' quantization, not the engine. The FP8 checkpoint's dequantized copy is teacher-forced on the BF16 model's `--exact` reference tokens (`oracles/qwen3-8b/b968826d…-fp32r`), and `cargo xtask oracle-quality` compares them position by position: **top-1 agreement** is the share of positions where the FP8 copy's most likely token is the BF16 model's, and **KL** is KL(BF16 ‖ FP8) over the BF16 model's top 20 tokens plus one bucket for the rest, averaged over the positions ([checks](checks.md#the-oracle-comparison-rule-cratestorclm-oracle)). The files are `oracles/qwen3-8b-fp8/quality-220b46e3.json` and `oracles/nvidia-qwen3-8b-fp8/quality-2cebc4c8.json`.

| Prompt | Positions | `Qwen/Qwen3-8B-FP8`: top-1 agreement | KL | `nvidia/Qwen3-8B-FP8`: top-1 agreement | KL |
| --- | --- | --- | --- | --- | --- |
| 01-one-line | 11 | 100 % | 0.0000 | 100 % | 0.0011 |
| 02-long-text | 64 | 96.9 % | 0.0100 | 98.4 % | 0.0096 |
| 03-three-turns | 16 | 93.8 % | 0.0050 | 87.5 % | 0.0133 |
| 04-tools | 62 | 100 % | 0.0000 | 100 % | 0.0000 |
| 05-thinking-on | 64 | 100 % | 0.0024 | 98.4 % | 0.0032 |
| 06-thinking-off | 64 | 98.4 % | 0.0024 | 100 % | 0.0013 |
| 07-french-chinese | 63 | 98.4 % | 0.0099 | 100 % | 0.0110 |
| 08-code-emoji-literal | 64 | 100 % | 0.0032 | 100 % | 0.0019 |
| **Corpus** | 408 | **98.8 %** | **0.0046** | **99.0 %** | **0.0048** |

On these eight prompts both checkpoints pick the BF16 model's token at about 99 positions in 100, and their distributions stay close to it (a KL of about 0.005 nats a position on average). The prompts are few and short: the table says the two quantizations are of the same order, not which one is better at a task.

**0.4.0's configurations, the same measure** (information only; each configuration's references teacher-forced from the BF16 model's `--exact` reference, eager attention, with the configuration's roundings; corpus of 408 positions; files `quality-<rev8>-<configuration>.json` beside the ones above). The last line is the **noise floor**: Qwen's FP8 copy against NVIDIA's, two publishers' quantizations of the same model (`oracles/qwen3-8b-fp8/noise-floor-qwen-vs-nvidia.json`).

| Configuration | Top-1 agreement with BF16 | KL(BF16 ‖ configuration) |
| --- | --- | --- |
| `Qwen/Qwen3-8B`, FP8 KV (opt-in) | 100 % | 0.0033 |
| `Qwen/Qwen3-8B-FP8`, FP8 weights only (0.3.0) | 98.8 % | 0.0046 |
| `Qwen/Qwen3-8B-FP8`, FP8 KV | 98.3 % | 0.0069 |
| `Qwen/Qwen3-8B-FP8`, W8A8 | 97.8 % | 0.0065 |
| `Qwen/Qwen3-8B-FP8`, FP8 KV and W8A8 (the default) | 98.3 % | 0.0065 |
| `nvidia/Qwen3-8B-FP8`, FP8 weights only (0.3.0) | 99.0 % | 0.0048 |
| `nvidia/Qwen3-8B-FP8`, FP8 KV | 99.3 % | 0.0078 |
| `nvidia/Qwen3-8B-FP8`, W8A8, every projection | 99.5 % | 0.0060 |
| `nvidia/Qwen3-8B-FP8`, W8A8 but `qkv` | 99.5 % | 0.0045 |
| `nvidia/Qwen3-8B-FP8`, FP8 KV and W8A8, every projection | 99.0 % | 0.0106 |
| `nvidia/Qwen3-8B-FP8`, FP8 KV and W8A8 but `qkv` (the default) | 99.3 % | 0.0076 |
| Noise floor: `nvidia/Qwen3-8B-FP8` against `Qwen/Qwen3-8B-FP8`, FP8 weights only | 98.8 % | 0.0096 |

On the KL, every configuration but one stays under the noise floor: on these prompts the FP8 cache and FP8 activations move the distributions less than the choice between the two publishers' FP8 weights does. The exception is NVIDIA's all-FP8 combination (0.0106), which is not a default. Top-1 agreement varies more, 97.8 to 100 %, on eight short prompts.

## NVFP4 checkpoints

From 0.6.0 three NVIDIA checkpoints (ModelOpt's NVFP4) are served, each at a pinned revision:

| Checkpoint | Revision | Files | Level |
| --- | --- | --- | --- |
| [`nvidia/Qwen3-8B-NVFP4`](https://huggingface.co/nvidia/Qwen3-8B-NVFP4) | `ccd10a893cbca613259517c3efe08e151ddf2b8e` | 6.41 GB | checked against `transformers` ([Qwen3](qwen3.md#nvfp4-weights)) |
| [`nvidia/Qwen3-14B-NVFP4`](https://huggingface.co/nvidia/Qwen3-14B-NVFP4) | `bc39319a4dc265d9bbb9a9731bc52c4988d9ece7` | 10.56 GB | runs: loads, answers, calls tools; not checked against references |
| [`nvidia/Qwen3-32B-NVFP4`](https://huggingface.co/nvidia/Qwen3-32B-NVFP4) | `16426c6eb87be9e27c14cc9fb318f9c7a5f8588c` | 20.68 GB | runs: loads, answers, calls tools; not checked against references |
| [`RedHatAI/Qwen3-8B-NVFP4`](https://huggingface.co/RedHatAI/Qwen3-8B-NVFP4) | `312e3de703471d60194c6a5cd513e06f4316ee28` | 6.4 GB | W4A16 only; no reference set of its own: bit identity with its dequantized copy (below), loads, answers, calls tools |
| [`RedHatAI/Qwen3-14B-NVFP4`](https://huggingface.co/RedHatAI/Qwen3-14B-NVFP4) | `fa4935843e83bbbc8abd9c427d65cc1d8df9a0ee` | 10.5 GB | W4A16 only; runs: loads, answers, calls tools; not checked against references |
| [`RedHatAI/Qwen3-32B-NVFP4A16`](https://huggingface.co/RedHatAI/Qwen3-32B-NVFP4A16) | `024ca4920b7e1908fe46c7e40bda8f6cac94015d` | 20.7 GB | W4A16 only (weight-only file); read by the same code, not run in 0.6.0 (the GPU machine's disk) |

On the device the 14B checkpoint takes 9.82 GiB (10.54 GB) and the 32B one 19.25 GiB (20.67 GB). The 14B and 32B checkpoints have the same layout and the same code; only the 8B one has its references, its tolerances and its identity checks. A run that "runs" says the numbers are plausible and the plumbing works, not that they match a reference ([Qwen3](qwen3.md#the-checkpoints-it-runs) says what was run and what it measured).

Each of them stores each projection as packed E2M1 values (two a byte, the first in the low nibble, `[n][k / 2]`), one E4M3 block scale per 16 values (`weight_scale`, `[n][k / 16]`) and one FP32 global scale (`weight_scale_2`); the embedding, the norms and `lm_head` stay BF16. The start-up line prints `weights nvfp4 e2m1, 16-value e4m3 scales, per-tensor fp32 scale`. The loader keeps the packed values and the block scales in the arena as stored, a fused weight's members and their block scales stacked alike (q, k, v; gate, up), and reads the global scales on the host. Before anything is allocated it refuses a file whose fused partners do not share one `weight_scale_2` and one `input_scale`, and any NaN or negative block scale, naming the tensor; binding checks the shared global scale again.

The forward pass runs the NVFP4 kernels of each route (the decode GEMV for one row, `gemv_rows` for 2 to 16, the tensor-core GEMM above, and every row on the GEMM under `--reproducible`), each of which dequantizes by ModelOpt's rule in registers and then computes as its BF16 kernel does. So a run (W4A16, `gemm_a=bf16`, the default and `--exact`) is, bit for bit, a run of the checkpoint's dequantized BF16 copy: `dequant_equals_script` holds every projection, dequantized on the GPU, to the SHA-256 the references' script recorded for ModelOpt's dequantization, and `nvfp4_model_equals_dequantized_copy` holds the model's logits to the copy's on the oracle prompts with 64 decode steps, in both routes. Its references are that copy's (`oracles/nvidia-qwen3-8b-nvfp4/`). The `input_scale` and the KV cache scales are recognised and not used in W4A16.

**Red Hat's compressed-tensors files** (`quant_method: compressed-tensors`, `format: nvfp4-pack-quantized`, `crates/torclm-model/src/quant/compressed_tensors.rs`) hold the same values under other names, and store the global scales inverted: `weight_global_scale` and `input_global_scale` are the scales that quantize, ModelOpt's `weight_scale_2` and `input_scale` the ones that dequantize. `Checkpoint::open` reads such a folder under ModelOpt's names (`weight_packed` as `weight`) and gives each of the two scalars as `1 / x`, one FP32 division, as vLLM does when it loads them; from there everything above applies unchanged, kernels included. Their configuration is checked field by field (one group, 4-bit floats in groups of 16, `strategy: tensor_group`, symmetric, static weights, input activations `dynamic: "local"` or none, no KV cache scheme, `ignore` exactly `["lm_head"]`); any other compressed-tensors scheme is refused with its format named. They are served in **W4A16 only**: `--gemm-a fp4` is refused ("W4A4 on compressed-tensors checkpoints is not checked yet; use --gemm-a bf16"), with input scales or without. The 8B file has no reference set of its own; its check is bit identity with its dequantized copy: `dequant_equals_script` holds its 252 projections, dequantized on the GPU, to the SHA-256 recorded by `oracle/nvfp4_dequantize.py --compressed-tensors` (`oracles/redhat-qwen3-8b-nvfp4/`), which agrees bit for bit with vLLM's `dequantize_nvfp4_linear_weight(..., invert_global_scales=True)` but for the sign of zeros, and `nvfp4_model_equals_dequantized_copy` holds its logits to the copy's on the oracle prompts in both routes (18 runs, every bit equal).

## Where the code is

`crates/torclm-model/src/`: `checkpoint.rs` (reading and validation), `load.rs`, `verify.rs`, `error.rs`, `quant.rs` (the `quantization_config` reader) and `quant/compressed_tensors.rs`. The tests, with small crafted files for every refusal in the table, are in `crates/torclm-model/tests/checkpoint.rs`.

## Not done yet

- No family knows its weight names, so nothing says "this checkpoint is the model it claims to be": only that it is a sound safetensors checkpoint.
- Quantized layouts load as plain bytes; their meaning belongs to a model family (for FP8, the Qwen3 family builds the scale grids, [above](#fp8-checkpoints); for NVFP4 it binds the block and global scales, [above](#nvfp4-checkpoints)).
- No download, no checksum of the whole checkpoint against a published hash.
- One device and one arena; no loading of part of a checkpoint.
