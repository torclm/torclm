# Measuring speed: `torclm bench`

`torclm bench` loads a model as `torclm serve` does, runs a fixed set of workloads through the engine core on its own thread (no HTTP, no engine thread), and prints one line a workload: the median, the range of the runs, and the share of a yardstick measured on the same machine a few seconds before. Every speed figure TorcLM quotes from M4 on comes from this command, with its header as the receipt.

```
torclm bench --model Qwen/Qwen3-8B --offline --csv bench.csv --note "CI idle, nothing else on the GPU"
```

It needs the `kernels` build (see [CONTRIBUTING](../CONTRIBUTING.md#the-torclm-command)); without it, it exits 3. Plan memory as for `serve`: the weights, the KV pool (18 GiB by default) and the workspace for steps of 2,048 rows.

## Options

| Option | Meaning |
| --- | --- |
| `--model`, `--revision`, `--offline` | The model, as for `serve` ([the model](serving.md#the-model-a-folder-or-a-hub-id)). |
| `--max-model-len`, `--kv-cache-memory-bytes`, `--hf-overrides`, `--reproducible`, `--exact` | As for `serve` ([options](serving.md#options)). The other limits are `serve`'s defaults: 8 running, steps of 2,048 rows, prompt chunks of 512 rows while others run. |
| `--workloads <list>` | Comma-separated names (below) or the groups `all` (the default), `decode`, `ttft`, `replies` (`all` does not hold the replies). |
| `--speculative-config <json>` | As for `serve` ([speculative decoding](serving.md#speculative-decoding), `ngram` or `eagle3`); applies to the reply workloads only. Its four columns at the end of the CSV (`spec`, `k`, `accept`, `tokens_per_step`) are empty for the other rows. |
| `--csv <file>` | Also write the results as CSV (the file is replaced). |
| `--note <text>` | A free-text note printed in the header: the machine's state (CI idle or not, what else runs on the GPU). Printed as given, never run. |

## The workloads

| Name | What is timed | Runs |
| --- | --- | --- |
| `ttft-4k-cold`, `ttft-32k-cold` | One request alone, from submission to its first id, the prefix cache off. | 4K: median of 5 after 1 warm-up; 32K: median of 3 after 1 |
| `ttft-4k-warm`, `ttft-32k-warm` | The same prompt again with the prefix cache on: the warm-up computes it and leaves it in the cache, so each timed run computes only the rows past the last whole cached block (the line says how many tokens came from the cache). | as cold |
| `ttft-120k-cold` | A prompt of about 120,000 tokens, cold. Only with YaRN (`--hf-overrides`, see [long contexts](serving.md#long-contexts-yarn)) at a context that holds it; `all` includes it then. | one run (about 2 minutes; 9 under `--exact`) |
| `decode-b{1,4,8}-{short,1k,4k}` | 1, 4 or 8 copies of a prompt (one seed each) decode together; once every request has its first id, 128 decode steps are timed. Tokens per second (all requests together) and milliseconds a step. | median of 5 after 1 warm-up |
| `decode-b1-32k` | One request decoding after a 32K prompt (0.4.0): the window where the KV cache's bytes weigh most, so where an FP8 cache (`--kv-cache-dtype fp8`) shows. Measured as the decode lines. | median of 3 after 1 |
| `code-edit`, `json-extract`, `free-text`, `chat` | One greedy request alone, from its first id to its end (its end-of-sequence id, or 512 ids): ids after the first, per second. The prompts (0.7.0): rewrite a 30-line Python function with two changes, six supplier records to JSON, a 350-word story, a trip-planning question; thinking off. With `--speculative-config` they speculate; the line gives the drafts kept and the ids a step, and the digest of the reply's ids, which must be the same with speculation on and off. | median of 3 after 1 |
| `code-edit-b4` | Four `code-edit` requests submitted together (0.7.0 V7: speculation in batches), from the first id of any to the last of any: the ids after each one's first, per second, in total. The four replies must be the same; named only, not in `replies`. | median of 3 after 1 |
| `chat-sampled` | The `chat` request sampled with the checkpoint's defaults (Qwen3: temperature 0.6, top-k 20, top-p 0.95) and seed 0 (0.7.0 V8: rejection sampling), so every run gives the same reply; measured as `chat`. Named only, not in `replies`. | median of 3 after 1 |

They run in this order, the prompts first: a long decode heats the GPU, and a compute-bound prompt measured right after it runs about 3 % slower (M4a S1 measured 1.551 s after `decode-b8-4k` against 1.50 s alone).

The reply workloads' prompts are compiled in from `crates/torclm-cli/src/bench_replies.json`. The other prompts are the repository's oracle prompts (`oracle/prompts.json`), compiled into the binary: `short` is the one-line question as the chat template renders it (19 tokens for Qwen3-8B), and the others repeat the long text and cut it at a word into 1,000-1,050, 4,000-4,050, 32,000-32,050 and 120,000-120,050 tokens. Requests use the checkpoint's sampling defaults with their own seed and no stop id, so no reply ends inside a run. A workload that the pool or the context cannot hold is printed as skipped, with the numbers.

## The two yardsticks

Before loading the model, `torclm bench` measures:

- **The memory ceiling**: the best read bandwidth of the streaming probes and the decode GEMV over 256 MiB a run, the figure `torclm check` prints ([the kit](kernels.md#the-kit-for-every-kernel)). The same over 1 GiB a run is printed beside it as information: it is a few percent lower, and a decode step that streams 15 GB is closer to that regime, so a share against the 1 GiB figure would read about 5 points higher.
- **The tensor-core peak**: `mma_probe_peak`, dense BF16 MMAs from registers on every multiprocessor, the median of 20 runs timed with CUDA events.

Each decode line gives its **share of the memory ceiling**:

```
bytes read a step = weight bytes + KV bytes
weight bytes      = b x projection parameters of every layer + 4 x scale cells + 2 x head parameters
KV bytes          = batch x KV bytes per token x (held - 1 + (128 + 1) / 2)
share             = bytes read a step / median step time / memory ceiling
```

The weights are counted as stored: `b` is 2 for BF16 projections and 1 for FP8 ones, whose scales are read alongside them as one FP32 value per 128 × 128 block (`scale cells`, 0 for BF16); the head stays BF16. NVFP4 projections count 0.5625 bytes a weight (half a byte for the packed value and one E4M3 block scale for each 16 values, so 4.5 bits); their FP32 global scales, a few hundred bytes, are left out. The head is read whole each step (with tied embeddings, it is the embedding table). The norms' weights and the batch's embedding rows are left out (under 0.01 %). `held` is the tokens a request holds when the window starts (its prompt and the ids it has, the mean over the batch: the first requests of a batch keep decoding while the others prefill, so they start with more than one id). Window step `j` attends `held - 1 + j` positions, so the mean over 128 steps is `held + 63.5`; for a request with only its first id, `prompt + 64.5`. For Qwen3-8B the weights are 15.14 GB a step in BF16 and 8.19 GB with FP8 projections (6.95 GB of projections, 1.7 MB of scales and the 1.24 GB head) and 5.15 GB with NVFP4 projections (3.47 GB of packed values, 0.43 GB of block scales and the 1.24 GB head), and a token's keys and values 147,456 bytes in a BF16 pool, 76,032 in an FP8 one (`--kv-cache-dtype fp8`: 128 codes and a 4-byte scale a row): the KV bytes are the pool's own.

A decode line also gives the **kernel launches a step**: the launches the window's steps made (every launcher of `torclm-kernels` counts its launch, `torclm_kernels::launches`), divided by the steps. Each launch costs a gap on the GPU between kernels, so the count is what the fused kernels and, later, CUDA graphs bring down. For Qwen3-8B the count is 365 at batch 1, 4 and 8 with the fused row kernels (`add_rmsnorm_rows`, `qk_norm_rope_store`: [the kernels](kernels.md)): 10 a layer (the decode attention is two, its split and its merge), the first layer's input norm, the embedding, the logit-row gather, the final norm and `lm_head`. Before them it was 14 a layer, 508 (counted from the forward pass, not measured: the counter came with them). Fewer launches did not make batch-1 decode faster (71.6 ms a step both ways, M4a S5): the host queues kernels ahead of the GPU, so the gaps a step shows come from elsewhere than the launch count.

Every line names the **launch mode** (`launch graphs+pdl`: `eager` or `graphs`, then `+pdl`, then `+async`), followed by the session's `launch:` line (the graphs' shapes and memory, or why they are off), and the CSV gives a decode line's **host phase times** a step. The launch mode is how the session sends a step to the GPU (`--enforce-eager` and `--no-pdl` turn its mechanisms off: all off is 0.4.0's plain loop), and every line and CSV row carries it so two runs are never compared without it. The bench alone switches the phase times on (`torclm serve` and `torclm chat` read no clock for them), and each is the mean over the window's steps, in milliseconds:

| Column | What it covers |
| --- | --- |
| `host_sampling_ms` | choosing each request's next id, sending the events, the stops and the endings |
| `host_schedule_ms` | the cancels, `schedule`, `build_batch` and the write check (`check_writes`) |
| `host_stage_ms` | laying out the step's inputs and copying them to the device (for a replay, filling the step to its row bucket and running the launch contract's checks first) |
| `host_launch_ms` | the host launching the kernels, or, for a step that replays a graph, launching the graph (one call) |
| `host_wait_ms` | waiting for the logits to reach the host: the GPU's work not yet finished when the launches ended |
| `replays_per_step` | the share of steps that replayed a captured graph: 1 for a decode line with graphs on (every step is a decode step of at most `--max-num-seqs` rows), 0 with `--enforce-eager` |

The five phases cover the engine's step end to end except the bench's own reading of the events; their sum is below the step's wall time. A model that does not report its inner phases (a test's fake does; the session does when the bench asks) counts all of its step as `host_launch_ms`. Timing adds a few clock readings a step; the bench's figures with it on are the ones published.

Each prompt line gives its **share of the tensor-core peak**:

```
FLOP  = 2 x projection parameters of every layer x rows computed
      + 2 x head parameters                          (the one logit row)
      + layers x heads x 4 x head_dim x (sum of the positions each computed row attends)
share = FLOP / median time to first token / tensor-core peak
```

A query row at position `p` (counting from 1) multiplies against `p` keys and `p` values, 2 FLOP a multiply-add each. Rows that came from the prefix cache are not computed and not counted. The time to first token includes everything the step does besides the kernels (the upload, the sampling, the host), so the share is a floor on the kernels' own. The peak is the BF16 one whatever the [precision configuration](serving.md#precision): under `gemm_a=fp8` the projections run on the FP8 tensor cores, but a prompt's share stays against the BF16 peak, so shares before and after compare directly.

## The header and the CSV

The header names the start time (UTC), the build (`torclm --version`'s release and commit), the checkpoint (hub id, revision, the SHA-256 of its `config.json`), the command line, the operator's note, the device and driver, `MemAvailable` before and after the load, the ceiling, the 1 GiB figure and the peak, the launch mode (`launch eager`), how the checkpoint stores its weights (`weights bf16`, `weights fp8 e4m3, 128x128 block scales` or `weights fp8 e4m3, per-tensor scales`), the [precision configuration](serving.md#precision) (`precision attention_p=bf16 kv=bf16 gemm_a=bf16`, or `attention_p=f32 kv=bf16 gemm_a=bf16` under `--exact`, with the line saying what `auto` chose and the KV cache's bytes a token), and the engine's limits and mode. Every workload's line ends with the precision it ran under and the GPU's temperature and SM clock when the workload started (`[precision attention_p=bf16 kv=bf16 gemm_a=bf16; GPU at start 64 C, 2405 MHz]`, from `nvidia-smi`; `n/a` when it cannot be read). The CSV has one row a workload under the header line:

```
date,commit,checkpoint_revision,mode,yarn,max_model_len,workload,batch,prompt_tokens,cached_tokens,runs,unit,median,min,max,ms_per_step,work,work_unit,yardstick,yardstick_unit,share_pct,precision,launches_per_step,launch,replays_per_step,host_sampling_ms,host_schedule_ms,host_stage_ms,host_launch_ms,host_wait_ms,gpu_temperature_c,sm_clock_mhz,weights,spec,k,accept,tokens_per_step
```

The first six columns name the run, so rows of several runs appended to one file stay apart: the start time (UTC, RFC 3339), the build, the checkpoint's revision (or its `config.json` SHA-256 for a folder outside the cache), the mode (`default` or `reproducible`), the YaRN factor (or `none`) and `--max-model-len`. `unit` is `tokens/s` for decode and `s` for a prompt; `work` is the bytes a step reads (decode) or the FLOP computed (a prompt); `yardstick` is the ceiling in GB/s or the peak in TFLOP/s. Then come the precision configuration (`attention_p=bf16 kv=bf16 gemm_a=bf16`), for decode the launches a step (empty for a prompt), the launch mode (every row), for decode the share of steps that replayed a graph and the host phase times (empty for a prompt; 0.5.0 put them here, beside the launch count, which moved the three columns after them), and the GPU's temperature (°C) and SM clock (MHz) at the workload's start (empty when not read); they came at the end in M4a so the columns before them keep their places in the files written before them. Then, added in 0.3.0 for the same reason, the weight format (`bf16`, `fp8-e4m3-block128`, `fp8-e4m3-per-tensor`). The last four (0.7.0) are a reply row's speculation: the method (`ngram`, `eagle3`, or `off`), k, the share of drafts kept and the ids a decode step gave; empty for the other rows, and `work`, `yardstick` and `share_pct` are empty for a reply row. The bench records the GPU's state but does not control it: it neither waits for the GPU to cool nor fixes its clocks. A compute-bound prompt timed right after a long decode, on a GPU near 80 °C, ran about 3 % slower than on a cool one; the default order runs the prompts first for that reason, and two builds compared A-B-B-A run in fresh processes in the same order. Rows of several runs append to a dated file per machine.

## Reading a result

Speed is a target, never a gate on its own: what blocks a change is being slower than the release before it on these workloads. A claim of a few percent is measured A-B-B-A (the old build, the new, the new, the old) with nothing else running on the GPU, and a run that overlapped other GPU work is redone. The GPU checks' speed receipts (`--only speed`, [checks](checks.md)) are built on the same code (`torclm_engine::bench`).

## Receipts by release

Each release's speed, measured on the release's code before it shipped, against the release before it. The README shows the current release only; the earlier figures stay here. 0.1.0's figures over HTTP (the prefix cache's next turn, long contexts with YaRN) are in [serving](serving.md#the-prefix-cache) and [long contexts](serving.md#long-contexts-yarn), its release checks in the [changelog](../CHANGELOG.md).

### BF16, faster: receipts of 0.2.0's code (M4a)

`torclm bench` on a DGX Spark on 8 December 2026: `main` at `2b7bd42`, where Qwen3-8B runs the same kernels as in 0.2.0, against the build before M4a's kernel work (`29ccce1`, 0.1.0's kernels), in A-B-B-A order, each in a fresh process, median of 5 runs (32K: 3; 120K: one run each); decode on the engine core.

| What | Before M4a | 0.2.0 | Target for M4a |
| --- | --- | --- | --- |
| First token of a 4,000-token prompt | 1.49 s | 0.96 s | ≤ 1.1 s |
| First token of a 32,000-token prompt, cold | 44.3 s | 13.3 s | ≤ 20 s |
| First token of a 120,000-token prompt, cold (YaRN on) | 9.1 min | 1.9 min | ≤ 3 min |
| Decode, one request, short prompt | 14.04 tokens/s (86.6 % of the memory ceiling) | 14.41 tokens/s (90.7 %) | ≥ 93 % of the ceiling |
| Decode, one request, at 4K context | 13.71 tokens/s | 13.88 tokens/s | |
| Decode, 4 requests at 1K context, in total | 53.9 tokens/s | 54.4 tokens/s | ≥ 58 |
| Decode, 8 requests at 1K context, in total | 101.1 tokens/s | 103.0 tokens/s | |
| Prompt projections, share of the tensor cores' peak (4K prompt) | | about 64 % | ≥ 70 % |

On the release's own code (commit `e0a714a` of the release pull request), on the same machine on 8 December 2026, two more runs of each workload, each in a fresh process, stayed within 1.1 % of these figures: 0.96 s to the first token of a 4,000-token prompt, 13.2 s at 32,000 tokens and 1.9 min at 120,000; 14.40 tokens/s for one request after a short prompt; 55.0 tokens/s for four at 1K and 103.2 for eight.

Met: the three time-to-first-token targets. Missed: the prompt projections' share of the peak (about 64 % against 70 %) and the decode targets. A batch-1 decode step reads 15.1 GB of weights, which takes about 62 ms at the day's ceiling; 93 % of the ceiling would be a step of about 66 ms, and the step takes 69.4 ms. Reading the weights is 65.9 ms of it (a profile of the step); the rest is the small kernels and the GPU idling between launches (1.3 ms a step median, 2.5 ms mean); CUDA graphs and programmatic dependent launch, planned for 0.5.0, address the part spent between queued kernels and in launches. Fewer bytes a token (FP8 weights, in 0.3.0, below) is what moves the floor itself. The memory ceiling measured 237 to 246 GB/s from process to process that day. `--exact` keeps 0.1.0's FP32 prompt attention ([precision](serving.md#precision)).

### FP8 weights: receipts of 0.3.0's code

`torclm bench` on `main` at `32444e2` (the code of 0.3.0), on a DGX Spark on 11 December 2026, no CI job running, nothing else on the GPU but an idle server holding memory, each round two fresh processes (`--workloads ttft`, then `--workloads decode`), two rounds a checkpoint, median of 5 runs (32K: 3; 120K: one run). The BF16 column is the mean of the same day's two runs of `main` in the A-B-B-A against 0.2.0 ([checks](checks.md)). Each decode line's share is of its own process's memory ceiling (246 to 249 GB/s that evening), with the weights counted as stored (8.19 GB a step for FP8, 15.14 for BF16, plus the KV cache read); each prompt's share is of the BF16 tensor-core peak (117 TFLOP/s), since the products still multiply BF16 values.

| Workload | BF16 (`Qwen/Qwen3-8B`) | `Qwen/Qwen3-8B-FP8` | `nvidia/Qwen3-8B-FP8` |
| --- | --- | --- | --- |
| First token, 4K prompt, cold / warm | 0.988 s / 0.082 s | 1.005, 1.005 s / 0.065 s | 1.006, 1.008 s / 0.065-0.066 s |
| First token, 32K prompt, cold / warm | 13.50 s / 0.151 s | 13.61, 13.79 s / 0.134 s | 13.64, 13.64 s / 0.134 s |
| First token, 120K prompt, cold (YaRN, one run) | 117.2 s | 118.0 s | 118.0 s |
| Decode, one request, short / 1K / 4K | 14.55 / 14.32 / 14.02 tokens/s | 26.47 / 25.68 / 24.64 | 26.52 / 25.69 / 24.60 |
| Share of the tensor-core peak, 4K / 32K / 120K prompt, cold | 52.2 / 47.2 / 43.1 % | 51.3 / 46.3-46.9 / 42.9 % | 51.1-51.2 / 46.8 / 42.9 % |
| Share of the ceiling, one request, short | 88.8 % | 87.7-88.2 % | 87.7 % |
| Decode, 4 requests, short / 1K / 4K | 57.6 / 55.0 / 49.2 | 100.5 / 95.3 / 77.0 | 100.3 / 95.3 / 77.0 |
| Decode, 8 requests, short / 1K / 4K | 111.4 / 104.4 / 85.6 | 179.8 / 160.9 / 119.8 | 179.6 / 161.0 / 119.7 |
| Share of the ceiling, 8 requests at 1K | 86.2 % | 76.7-77.2 % | 76.4-76.9 % |
| Weights on the device | 16.38 GB | 9.44 GB | 9.44 GB |

FP8 figures are the mean of the two runs where one number is given. Against the design's targets: one request at least 22 tokens/s, met (26.5); a 4K prompt within 10 % of 0.2.0's 0.962 s, that is at most 1.058 s, met (1.005 to 1.008 s). The design expected 23 to 26 tokens/s for one request and about 90 and 180 tokens/s for four at 1K and eight short requests. A prompt takes about 2 % longer than in BF16: the FP8 GEMM is slower than the BF16 one at most prompt sizes ([kernels](kernels.md#fp8-in-030-what-fell-short)). Batches of 8 read a smaller share of the ceiling than one request, because the batched FP8 GEMV is bound by its arithmetic at 8 rows (same section).

On the release's own code (commit `f111dca` of the release pull request), on the same machine on 12 December 2026, two more runs of each workload on each checkpoint, each in a fresh process, came out no more than 1 % slower than these figures on average, but one request at 4K on NVIDIA's checkpoint (24.54 and 24.00 tokens/s; a third run gave 24.50); the BF16 prompts came out 2 to 3 % faster (0.96 s at 4K, 13.2 s at 32K). The GPU checks gave the same results, figure for figure.

Decode reads about 8.2 GB a token instead of 15.1, so one request is 1.8 times faster; prompts stay bound by the tensor cores, which still multiply BF16 values, and take about 2 % longer than in BF16. With the KV pool sized from what is left (`--gpu-memory-utilization`), the smaller weights hold about 47,000 more tokens of KV cache ([serving](serving.md#fp8-checkpoints)). On the BF16 checkpoint nothing is slower than in 0.2.0 (A-B-B-A against the 0.2.0 release binary, two rounds), and the tokens are the same. Two kernel targets were missed and are stated with their figures in [kernels](kernels.md#fp8-in-030-what-fell-short): the batched FP8 GEMV at 8 and 16 rows, and the FP8 prompt GEMM on the down projection at 1,024 rows. One more shortfall is stated there: the FP8 GEMM on decode batches in `--reproducible` meets its time target (0.86 to 1.03 of the BF16 kernel's time) but reads 37 to 44 % of the ceiling against BF16's 71 to 79 %. Each checkpoint's quality against the BF16 model (top-1 agreement 98.8 and 99.0 % on the oracle prompts) is in [checkpoints](checkpoints.md#fp8-checkpoints).

### FP8 KV cache and FP8 activations: receipts of 0.4.0's code

`torclm bench` on `main` at `b4f4414` (the code of 0.4.0), on a DGX Spark on 17 December 2026, CI idle and no other process on the GPU for every run, each run two fresh processes (`--workloads ttft`, then the nine decode workloads 0.3.0 has), median of 5 runs (32K: 3; 120K: one run). A is the 0.3.0 binary, rebuilt from `v0.3.0`. On each FP8 checkpoint the order was A, nothing on, the default, the default, nothing on, A ("nothing on" is `--kv-cache-dtype bf16 --gemm-a bf16`); each option alone was run twice more, and `decode-b1-32k`, which 0.3.0 does not have, in a palindrome of the four configurations. The figures are the mean of a configuration's two runs.

| Workload | `Qwen/Qwen3-8B-FP8`: 0.3.0 | default (FP8 KV, W8A8) | FP8 KV alone | W8A8 alone | `nvidia/Qwen3-8B-FP8`: 0.3.0 | default (FP8 KV, W8A8 but `qkv`) | FP8 KV alone | W8A8 but `qkv` alone |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| First token, 4K prompt, cold / warm | 1.003 / 0.065 s | 0.707 / 0.066 s | 1.006 / 0.066 | 0.706 / 0.065 | 1.004 / 0.065 s | 0.740 / 0.065 s | 1.006 / 0.065 | 0.737 / 0.065 |
| First token, 32K prompt, cold / warm | 13.59 / 0.134 s | 11.47 / 0.138 s | 13.80 / 0.139 | 11.38 / 0.134 | 13.60 / 0.133 s | 11.73 / 0.139 s | 13.78 / 0.140 | 11.52 / 0.133 |
| First token, 120K prompt, cold (YaRN, one run) | 117.7 s | 112.6 s | 120.9 | 109.5 | 117.7 s | 113.5 s | 120.9 | 110.4 |
| Decode, one request, short / 1K / 4K | 26.06 / 25.24 / 24.31 tokens/s | 25.83 / 25.16 / 24.51 | 25.87 / 25.16 / 24.57 | 26.09 / 25.27 / 24.28 | 26.01 / 25.28 / 24.29 | 25.82 / 25.20 / 24.52 | 25.79 / 25.20 / 24.55 | 26.04 / 25.25 / 24.24 |
| Decode, one request, 32K | 15.95 (nothing on) | 18.59 | 18.61 | 15.97 | 16.02 (nothing on) | 18.64 | 18.56 | 15.93 |
| Decode, 4 requests, short / 1K / 4K | 97.9 / 93.5 / 76.2 | 97.5 / 94.8 / 83.1 | 97.4 / 94.9 / 83.4 | 97.7 / 93.4 / 76.2 | 97.8 / 93.4 / 76.3 | 97.1 / 94.9 / 83.2 | 97.2 / 94.8 / 83.2 | 97.6 / 93.5 / 75.3 |
| Decode, 8 requests, short / 1K / 4K | 178.1 / 159.3 / 118.0 | 177.6 / 165.9 / 136.9 | 177.7 / 166.2 / 137.2 | 178.2 / 159.2 / 118.5 | 178.2 / 159.5 / 119.0 | 177.6 / 163.8 / 137.0 | 177.5 / 166.1 / 136.8 | 178.3 / 160.0 / 118.9 |
| KV pool, default 18 GiB | 131,072 tokens | 254,192 tokens | 254,192 | 131,072 | 131,072 | 254,192 | 254,192 | 131,072 |

**The gate, nothing on against 0.3.0**: B/A of the means, taken as speed (a time line inverted, so above 1 is faster), 0.9946 to 1.0060 on every line of both FP8 checkpoints and 0.997 to 1.003 on BF16 (which runs nothing new by default); the lowest, Qwen's four requests after a short prompt at 0.9946, has one of its two runs inside 0.3.0's range. Nothing is slower than 0.3.0. `torclm bench` has no workload of four or eight requests at 32K, so those are not measured (eight at 32K would not fit in the FP8 pool of 254,192 tokens anyway); decode at 32K is one request. The 32K decode line has no 0.3.0 figure; its nothing-on column stands for 0.3.0, which the other lines show it matches.

**Against the design's targets** (the targets set before the work):

| Target | Measured | |
| --- | --- | --- |
| KV bytes a token 76,032; about 254,000 tokens in the 18 GiB pool | 76,032; 254,192 | met |
| Decode, one request at 32K, at least 10 % faster (estimate: about 20 %, to about 20 tokens/s) | +16.5 % (Qwen), +16.3 % (NVIDIA), 18.6 tokens/s; against nothing on | met, below the estimate |
| Decode and prompts at short contexts within 3 % | decode short, 1K, 4K: 0.991 to 1.009; a 4K prompt warm 1.000 to 1.007 | met |
| W8A8 alone (ratios against nothing on): first token at least 15 % sooner at 4K and 32K on both checkpoints, decode within 3 % | Qwen 0.703 and 0.836; NVIDIA (`qkv` kept) 0.735 and 0.848; decode 0.986 to 1.002 | met (NVIDIA's 32K by 0.2 points) |
| The defaults (both options): the same bar against 0.3.0 | Qwen 0.705 and 0.845; NVIDIA 0.737 and 0.862 | NVIDIA's 32K missed: 13.8 % sooner, not 15 % |
| A 4K prompt's first token about 0.65 to 0.75 s | 0.707 (Qwen), 0.740 (NVIDIA) | met |

NVIDIA's combined 32K figure misses because FP8 KV makes prompt attention slower, by about 1.5 % of the whole 32K prompt here (0.862 against 0.848 for W8A8 alone), the prompt-attention kernel's cost on an FP8 pool ([kernels](kernels.md#040-what-fell-short)). The same cost shows on a prompt that reads a long cache: with FP8 KV alone a 32K prompt takes 1.4 % longer, a 120K prompt 2.7 % longer, and a 32K prompt found in the prefix cache (warm) 3.9 % (Qwen) and 4.4 % (NVIDIA) longer, against nothing on. With BF16 weights and FP8 KV (an opt-in) one request decodes at 11.91 tokens/s at 32K against 10.69 (+11.4 %), eight requests at 4K at 93.6 against 84.6 (+10.7 %).

**Where the time goes** (`nsys`, `Qwen/Qwen3-8B-FP8`, same build). A 4K prompt: 705 ms a run at the default against 997 ms with nothing on; the projections take 494 ms instead of 785 (`gemm_w8a8_large` 361, `gemm_w8a8_deep` 123, the standalone quantizer for `o` 4.4), attention 112 ms instead of 110, the row kernels that now write the FP8 codes 97 ms instead of 100. One request at 32K: 55.4 ms a step against 64.1, decode attention 14.3 ms instead of 22.8 (the KV it reads halved), the FP8 projections 30.3 ms and the BF16 `lm_head` 5.3 ms in both.

On the release's own code (commit `eb4233d` of the release pull request), on 18 December 2026, one more A-B-B-A round against the 0.3.0 binary put every workload at the defaults within 1.3 % of these figures (0.9954 to 1.0125), and the GPU checks gave the same verdict lines, figure for figure.

### Graphs and PDL: receipts of 0.5.0's code

`torclm bench` on `fa95cd9` (`main` at `18ee3d3`, the code of 0.5.0, with the two accepted vLLM options), on a DGX Spark on 20 December 2026, CI idle, no other process on the GPU and no request to any other server in every run, the fourteen workloads in one fresh process a run, median of 5 runs (32K: 3). A is the 0.4.0 binary, rebuilt from `v0.4.0`. On each checkpoint the order was A, the default (graphs and PDL), graphs alone (`--no-pdl`), PDL alone (`--enforce-eager`), the plain loop (`--enforce-eager --no-pdl`), then the same five in reverse; a figure is the mean of a configuration's two runs, in seconds for a first token and tokens/s for decode, the default's change against A in brackets (+ is faster).

| Workload | `Qwen/Qwen3-8B-FP8`: 0.4.0 | default | graphs alone | PDL alone | plain loop | `nvidia/Qwen3-8B-FP8`: 0.4.0 | default | graphs alone | PDL alone | plain loop |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| First token, 4K prompt, cold | 0.724 | 0.708 (+2.34 %) | 0.708 | 0.707 | 0.707 | 0.742 | 0.743 (−0.13 %) | 0.744 | 0.741 | 0.742 |
| First token, 4K prompt, warm | 0.065 | 0.065 (+0.77 %) | 0.065 | 0.065 | 0.064 | 0.066 | 0.065 (+0.69 %) | 0.065 | 0.065 | 0.065 |
| First token, 32K prompt, cold | 11.55 | 11.46 (+0.81 %) | 11.48 | 11.46 | 11.48 | 11.72 | 11.73 (−0.07 %) | 11.74 | 11.73 | 11.73 |
| First token, 32K prompt, warm | 0.139 | 0.137 (+1.24 %) | 0.138 | 0.137 | 0.139 | 0.138 | 0.138 (+0.15 %) | 0.138 | 0.138 | 0.138 |
| Decode, one request, short | 26.08 | 26.79 (+2.71 %) | 26.78 | 26.70 | 26.11 | 26.01 | 26.81 (+3.08 %) | 26.73 | 26.69 | 26.08 |
| Decode, one request, 1K | 25.40 | 26.08 (+2.67 %) | 25.95 | 25.98 | 25.33 | 25.37 | 26.05 (+2.70 %) | 25.92 | 25.93 | 25.29 |
| Decode, one request, 4K | 24.75 | 25.34 (+2.42 %) | 25.31 | 25.31 | 24.71 | 24.72 | 25.35 (+2.56 %) | 25.28 | 25.26 | 24.69 |
| Decode, one request, 32K | 18.75 | 19.20 (+2.39 %) | 19.20 | 19.18 | 18.80 | 18.76 | 19.20 (+2.32 %) | 19.12 | 19.21 | 18.61 |
| Decode, 4 requests, short | 98.5 | 101.9 (+3.54 %) | 101.8 | 100.9 | 98.1 | 98.6 | 102.0 (+3.46 %) | 101.6 | 100.8 | 97.6 |
| Decode, 4 requests, 1K | 96.1 | 94.9 (−1.23 %) | 96.4 | 93.9 | 95.0 | 96.1 | 95.0 (−1.11 %) | 96.4 | 93.9 | 94.9 |
| Decode, 4 requests, 4K | 84.4 | 86.0 (+1.87 %) | 86.2 | 85.4 | 84.0 | 84.2 | 86.1 (+2.24 %) | 85.9 | 85.2 | 83.9 |
| Decode, 8 requests, short | 178.8 | 182.8 (+2.22 %) | 183.6 | 181.7 | 179.4 | 177.3 | 183.4 (+3.45 %) | 183.5 | 181.6 | 179.2 |
| Decode, 8 requests, 1K | 167.2 | 169.0 (+1.08 %) | 169.4 | 168.0 | 165.9 | 166.7 | 169.3 (+1.54 %) | 169.3 | 167.8 | 165.8 |
| Decode, 8 requests, 4K | 138.0 | 140.3 (+1.68 %) | 140.6 | 137.7 | 138.1 | 137.8 | 140.3 (+1.83 %) | 140.5 | 139.7 | 137.9 |

`Qwen/Qwen3-8B` (BF16), the same order and method:

| Workload | 0.4.0 | default | graphs alone | PDL alone | plain loop |
| --- | --- | --- | --- | --- | --- |
| First token, 4K prompt, cold | 0.966 | 0.967 (−0.14 %) | 0.966 | 0.968 | 0.965 |
| First token, 4K prompt, warm | 0.082 | 0.081 (+1.48 %) | 0.081 | 0.081 | 0.082 |
| First token, 32K prompt, cold | 13.33 | 13.36 (−0.26 %) | 13.36 | 13.34 | 13.28 |
| First token, 32K prompt, warm | 0.151 | 0.149 (+0.94 %) | 0.150 | 0.149 | 0.150 |
| Decode, one request, short | 14.43 | 14.65 (+1.53 %) | 14.62 | 14.61 | 14.43 |
| Decode, one request, 1K | 14.23 | 14.44 (+1.48 %) | 14.38 | 14.39 | 14.20 |
| Decode, one request, 4K | 13.93 | 14.13 (+1.42 %) | 14.11 | 14.09 | 13.80 |
| Decode, one request, 32K | 10.76 | 10.88 (+1.13 %) | 10.87 | 10.85 | 10.75 |
| Decode, 4 requests, short | 57.1 | 58.1 (+1.74 %) | 58.0 | 57.3 | 57.2 |
| Decode, 4 requests, 1K | 55.2 | 55.5 (+0.65 %) | 55.9 | 55.0 | 55.2 |
| Decode, 4 requests, 4K | 48.84 | 49.56 (+1.48 %) | 49.44 | 49.45 | 48.87 |
| Decode, 8 requests, short | 110.8 | 112.8 (+1.77 %) | 112.6 | 112.5 | 111.2 |
| Decode, 8 requests, 1K | 103.8 | 105.4 (+1.57 %) | 105.3 | 105.2 | 104.1 |
| Decode, 8 requests, 4K | 85.0 | 86.2 (+1.37 %) | 86.0 | 86.0 | 85.3 |

On BF16 no line is slower than 0.4.0 beyond its spread with the defaults; the plain loop is slower on one (one request at 1K, −0.22 % against 0.15 %).

**The gate** (no line slower than 0.4.0 beyond the run-to-run spread, the larger of the two configurations' spreads): with the defaults, one line fails it on both FP8 checkpoints, four requests at 1K (−1.2 % and −1.1 %, spreads under 0.1 %). Graphs alone are faster than 0.4.0 there (+0.4 % and +0.3 %), PDL alone slower (−2.2 % and −2.3 %): on that shape PDL costs more than it gives. With `--no-pdl` the kernels run their PDL entries' code, whose wait and trigger do nothing in a plain launch, and the plain loop is slower than 0.4.0 beyond its spread on nine of the 28 lines, by 0.1 to 1.2 % (the most: four requests at 1K, −1.1 and −1.2 %; NVIDIA's four requests after a short prompt, −1.0 %); its results are 0.4.0's, line for line. One more line reads slower than its spread with graphs alone only, NVIDIA's 32K cold prompt (−0.13 % against 0.10 %). On Qwen's 4K cold prompt one of the two 0.4.0 runs came out slow (0.742 s against 0.706), so that line reads 2.3 % faster; every 0.5.0 run there was 0.707 to 0.708 s. These are stated, not tuned; the batched PDL cost is to be looked into after the release.

**Every decode step replayed a graph** with graphs on (`replays_per_step` 1.000), none with `--enforce-eager`. The graphs took 2.5 s to capture on the FP8 checkpoints and 4.3 s on BF16 (32 graphs) and were measured at 21.5 to 114.5 MiB in these runs (a difference of the machine's available memory, which moves by tens of MiB on its own).

**Each mechanism's share.** On one request, graphs alone give nearly all of it (+1.9 to +2.8 %), and PDL alone about as much (+2.2 to +2.7 %): the two remove mostly the same gaps between kernels, and a graph already launches its kernels back to back, so PDL adds 0 to 0.5 % on top. On four and eight requests, graphs alone are within 0.3 % of the default or faster (+0.3 to +3.5 % against 0.4.0), and PDL alone gains less (−2.3 to +2.5 %).

**Against the targets** (frozen from the idle measured before the work, `torclm bench` against 0.4.0 with the defaults):

| Target | Qwen FP8 | NVIDIA FP8 | |
| --- | --- | --- | --- |
| One request, short, at least +2.5 % | +2.71 % | +3.08 % | met |
| One request, 1K and 4K, at least +2.4 % | +2.67 %, +2.42 % | +2.70 %, +2.56 % | met |
| One request, 32K, at least +1.8 % | +2.39 % | +2.32 % | met |
| 4 requests, short, 1K, 4K: at least +3.4, +3.3, +3.0 % | +3.54, −1.23, +1.87 % | +3.46, −1.11, +2.24 % | short met; 1K and 4K missed |
| 8 requests, short, 1K, 4K: at least +4.2, +4.0, +3.3 % | +2.22, +1.08, +1.68 % | +3.45, +1.54, +1.83 % | missed |
| BF16: one request, short, 1K, 4K, at least +1.3 % | +1.53, +1.48, +1.42 % (BF16) | | met |
| BF16: 4 and 8 requests, short, at least +1.9 and +2.6 % | +1.74, +1.77 % (BF16) | | missed |
| First tokens unchanged within ±1 % | no line slower | no line slower | met |

The batched targets counted parallel row sampling (0.25 to 0.95 ms a step at eight rows), which was left out of 0.5.0 because it made batched decode slower on Qwen's FP8 checkpoint; without it they were out of reach.

**Where the idle went** (`nsys --trace cuda-sw --cuda-graph-trace node`, `Qwen/Qwen3-8B-FP8` at its defaults, steady decode steps, the same split as before the work). One request after a short prompt: 37.37 ms a step against 38.58 before (`main` at `42fadb3`, 18 December); the 362 queued gaps between kernels (0.82 ms a step) are down to about 2 a step, the 15 stream synchronizes to 1, and the kernels now overlap (their sum, 38.67 ms, exceeds the step, since a PDL kernel starts before the one ahead ends and counts its wait). The step boundary is 0.43 ms against 0.37: the uploads now run before the graph launch and are waited on by the stream. At 32K: 51.83 ms against 52.86, the same pattern. The profiler adds its own cost to graph nodes, so these steps are not the bench's; the bench's figures above are the receipts.

### NVFP4 weights: receipts of 0.6.0's code

`torclm bench` on `main` at `18b2877` (every 0.6.0 task merged), on a DGX Spark on 23 December 2026, CI idle and nothing else on the GPU, every checkpoint at the engine's defaults (graphs and PDL). Each line below is an A-B-B-A: four fresh processes, A, B, B, A, after a discarded warm-up; a value is the mean of each mode's two process medians (five runs each, 32K lines three). A run that CI overlapped is thrown away and measured again.

**NVFP4 (`nvidia/Qwen3-8B-NVFP4`, revision `ccd10a89`): W4A16 (`--gemm-a bf16`, the default) against W4A4 (`--gemm-a fp4`).**

| Workload | W4A16 | W4A4 | Target |
| --- | --- | --- | --- |
| First token, 4K prompt, cold | 1.141 s | 0.849 s (−26 %) | W4A16 at most 1.1 s: missed by 3.7 %; W4A4 at most 0.6 s: missed by 0.25 s |
| First token, 32K prompt, cold | 14.85 s | 12.62 s (−15 %) | not set |
| One request, short prompt | 38.87 tokens/s | 38.29 | at least 36: met |
| One request, 1K / 4K context | 37.43 / 36.01 | 37.08 / 35.79 | |
| One request, 32K context | 24.62 tokens/s | 24.58 | at least 25: missed by 1.5 % |
| Four requests, short / 1K / 4K | 119.3 / 108.7 / 96.3 | 119.3 / 108.9 / 96.4 | at least 10 % above FP8: met (below) |
| Eight requests, short / 1K / 4K | 190.8 / 174.9 / 144.6 | 190.7 / 175.3 / 144.6 | within 5 % of FP8: met (above it) |

Decode is the same in both modes: W4A4 changes the prompt rows only. A batch-1 decode step reads 5.15 GB, about 200 GB/s at 38.9 tokens/s. The two W4A16 misses come from the prompt kernel: `gemm_mma_nvfp4` dequantizes each stage into a BF16 tile and takes 1.06 to 1.25 times the time of the BF16 kernel on the same shape ([kernels](kernels.md)). W4A4's FP4 product runs at 28 to 34 % of the FP4 tensor cores' measured peak (130 to 157 TFLOP/s against 465.5), and the activations are quantized by a separate kernel. The 4K first token in W4A4 (0.85 s) is still slower than FP8 checkpoints with FP8 activations (0.72 to 0.76 s, below).

**NVFP4 against FP8, the same code** (W4A16 above against each FP8 checkpoint's default, below): four requests 119.3 / 108.7 / 96.3 tokens/s against 102.0 / 94.9 / 86.1 on Qwen's FP8 checkpoint (+17, +15, +12 %); eight requests 190.8 / 174.9 / 144.6 against 182.9 / 169.1 / 140.7 (+4, +3, +3 %); one request 38.9 against 26.8 (+45 %).

**Nothing slower on BF16 and FP8: 0.6.0 against v0.5.0** (A = the v0.5.0 binary, B = `18b2877`, each checkpoint at its defaults). All 42 lines are within noise, taken as the larger of the two modes' spreads and at least 1 %:

| Workload | `Qwen/Qwen3-8B` v0.5.0 → 0.6.0 | `Qwen/Qwen3-8B-FP8` | `nvidia/Qwen3-8B-FP8` |
| --- | --- | --- | --- |
| First token, 4K cold (s) | 0.976 → 0.981 | 0.717 → 0.722 | 0.753 → 0.762 (recheck: 0.740 → 0.740) |
| First token, 4K warm (s) | 0.0816 → 0.0821 | 0.0643 → 0.0659 (recheck: 0.0643 → 0.0642) | 0.0645 → 0.0647 |
| First token, 32K cold (s) | 13.44 → 13.54 | 11.50 → 11.56 | 11.77 → 11.83 |
| One request, short (tokens/s) | 14.65 → 14.63 | 26.81 → 26.81 | 26.81 → 26.79 |
| One request, 4K | 14.13 → 14.13 | 25.44 → 25.37 | 25.40 → 25.40 |
| One request, 32K | 10.87 → 10.87 | 19.22 → 19.22 | 19.23 → 19.22 |
| Four requests, 1K | 55.63 → 55.63 | 95.11 → 94.86 | 95.13 → 95.10 |
| Four requests, 4K | 49.54 → 49.54 | 86.21 → 86.13 | 86.14 → 86.22 |
| Eight requests, 1K | 105.28 → 105.24 | 169.35 → 169.11 | 169.33 → 169.13 |

Two lines first read just past their noise (Qwen FP8's warm 4K first token, +2.6 % with a 2.0 % spread; NVIDIA FP8's cold one, +1.2 % with 1.2 %). An A-B-B-A of those two workloads alone, the same day, read −0.2 % and 0.0 %. They were noise. The full tables, every workload and every spread, are in the measurement bench's report.

**Checks on the same commit**, twice (the second pass with `CUDA_DISABLE_PTX_JIT=1`), lines identical between the passes: BF16, Qwen FP8 and NVIDIA FP8 at their defaults give v0.5.0's lines exactly, plus the new kernel checks (29 lines, all PASS), with Qwen FP8's two documented `03-three-turns` lines as before ([checks](checks.md)). NVFP4: 270 PASS in the default mode, 269 with `--gemm-a fp4`, and under `--exact` the oracle sets, E1 and the whole-model bit identity (`nvfp4_model_equals`), none failing. The long prompts on NVFP4 against the BF16 model's references, information only: the 30K prompt leaves the BF16 limits (its free run parts after 6 ids, corpus NLL 0.25 away), as a 4-bit checkpoint is expected to; the YaRN long set needs this checkpoint's own RoPE table and was not judged. Compute-sanitizer (`memcheck`, `racecheck`, `synccheck`) on the NVFP4 GEMV, the NVFP4 GEMM, the W4A4 quantizer and product and the FP4 MMA tile: 0 errors (one `racecheck` run stalled at its 30-minute cap and was clean when re-run alone, as in 0.3.0).

### Small batches and speculative decoding: receipts of 0.7.0's code

`torclm bench` on `main` at `5475935` (every 0.7.0 task merged; `c3312e0` after it changes a check and the launch entry that check uses, not a serving path), on a DGX Spark on 28 and 29 December 2026, CI idle and nothing else on the GPU, every checkpoint at the engine's defaults (graphs and PDL). Each line is an A-B-B-A, as for 0.6.0 below.

**Speculation off: 0.7.0 against 0.6.0's code** (A = the 0.6.0 build, `18b2877`; B = `5475935`). Nothing is slower beyond its noise (the larger of the two spreads, at least 1 %). One line first read just past it (NVIDIA FP8, 4K first token, cold: +1.6 % against a 1.4 % spread). Measured again alone the next day, it read +0.2 %: noise.

| Workload | `nvidia/Qwen3-8B-NVFP4` | `Qwen/Qwen3-8B-FP8` | `nvidia/Qwen3-8B-FP8` | `Qwen/Qwen3-8B`, BF16 |
| --- | --- | --- | --- | --- |
| First token, 4K cold (s) | 1.145 → 1.155 | 0.720 → 0.727 | 0.757 → 0.770 (recheck: 0.751 → 0.752) | 0.979 → 0.930 |
| First token, 4K warm (s) | 0.0649 → 0.0379 | 0.0652 → 0.0488 | 0.0637 → 0.0489 | 0.0815 → 0.0813 |
| First token, 32K cold (s) | 14.95 → 15.05 | 11.54 → 11.58 | 11.81 → 11.98 (recheck: 11.76 → 11.76) | 13.50 → 13.10 |
| One request, short (tokens/s) | 38.86 → 40.38 (+3.9 %) | 26.81 → 28.05 (+4.6 %) | 26.80 → 27.72 (+3.4 %) | 14.65 → 14.63 |
| One request, 4K | 35.98 → 37.37 | 25.36 → 26.52 | 25.38 → 26.49 | 14.12 → 14.12 |
| One request, 32K | 24.69 → 25.16 | 19.22 → 19.73 | 19.22 → 19.75 | 10.88 → 10.87 |
| Four requests, short | 119.3 → 159.1 (+33 %) | 102.1 → 110.6 (+8.4 %) | 101.9 → 110.4 (+8.4 %) | 58.12 → 58.10 |
| Four requests, 4K | 96.4 → 122.4 (+27 %) | 86.0 → 91.7 | 86.2 → 91.3 | 49.46 → 49.56 |
| Eight requests, short | 189.9 → 307.6 (+62 %) | 183.2 → 212.1 (+16 %) | 183.1 → 211.1 (+15 %) | 111.9 → 112.7 |
| Eight requests, 1K | 174.2 → 271.4 (+56 %) | 169.3 → 192.7 (+14 %) | 169.2 → 192.9 (+14 %) | 105.3 → 105.3 |
| Eight requests, 4K | 144.4 → 202.5 (+40 %) | 140.1 → 157.8 (+13 %) | 140.3 → 157.5 (+12 %) | 86.18 → 86.07 |

NVFP4 and FP8 decode rows now run on a tensor-core kernel for 1 to 16 rows ([kernels](kernels.md)); BF16 and `lm_head` stay on the GEMV, so BF16's decode is unchanged. BF16's cold first token is 3-5 % shorter: its SwiGLU is fused into the gate/up GEMM since 0.7.0 (the prompt-path change, which also took W4A4's 4K first token from 0.85 to 0.57 s, measured on that change's commit). A warm first token is shorter on every quantized checkpoint (−25 % on FP8, −42 % at 4K on NVFP4) because the one uncached row now takes the decode kernels. Targets for small batches: NVFP4 one request at least 0.6.0 − 1 %, four at least +20 %, eight at least +35 %; FP8 and BF16 one request at least 0.6.0 − 1 %: all met.

**Speculation on** (A = off, B = on, the same build; one greedy request alone unless named; tokens/s and the factor):

| Workload | Qwen FP8, n-gram k 4 / k 8 | Qwen FP8, EAGLE-3 k 3 | NVFP4, n-gram k 4 / k 8 | NVFP4, EAGLE-3 k 3 |
| --- | --- | --- | --- | --- |
| `code-edit` | 27.5 → 88.3 / 118.4 (3.21× / 4.30×) | 27.6 → 71.4 (2.59×) | 39.1 → 125.8 / 164.5 (3.22× / 4.21×) | 39.1 → 92.9 (2.38×) |
| `json-extract` | 27.5 → 44.1 / 46.3 (1.61× / 1.69×) | 27.5 → 56.1 (2.04×) | 39.2 → 71.0 / 75.1 (1.81× / 1.91×) | 39.1 → 90.7 (2.32×) |
| `free-text` | 27.8 → 28.9 / 28.8 (+4.2 % / +3.7 %) | 27.8 → 44.5 (1.60×) | 39.7 → 40.0 / 39.8 (+0.8 % / +0.4 %) | 39.6 → 57.3 (1.44×) |
| `chat` | | 27.8 → 43.2 (1.56×) | | 39.5 → 53.7 (1.36×) |
| `code-edit-b4` (four together) | 106.2 → 285.5 / 285.1 (2.69× / 2.68×) | | 151.5 → 399.4 / 400.1 (2.64×) | |
| `chat-sampled` | 27.6 → 28.9 / 28.9 (+4.8 % / +4.6 %) | | 39.3 → 41.7 / 41.6 (+6.2 % / +5.8 %) | |

NVIDIA FP8 and BF16, n-gram k 8 / EAGLE-3 k 3: `code-edit` 4.21× / 2.58× and 4.37× / 2.96×, `chat` 1.08× / 1.54× and 1.07× / 1.78×, `free-text` 1.00× / 1.49× and 1.01× / 1.83×. Every speculating reply has the plain reply's ids (the CSV's digest; the checks below hold it at 1, 4 and 8 requests and k 1, 3 and 8). Targets: n-gram on FP8, `code-edit` k 8 at least 3× (4.30×), `json-extract` at least 1.4× (1.69×), `free-text` not below −2 % (+3.7 %); EAGLE-3 k 3 `chat` at least +30 % on FP8 (+56 %) and +25 % on NVFP4 (+36 %): all met. One draft pass of EAGLE-3 takes about 3.6 ms, against the 1.5 ms first planned, which was below what reading the drafter's BF16 weights takes; graphing it is for a later release.

**Thinking on**, information: through `torclm serve` with EAGLE-3 k 3 (and `--gpu-memory-utilization 0.5`, which plans the drafter's 0.74 GiB and starts), the four reply prompts with thinking off and on, greedy, up to 1,024 ids. Drafts kept, Qwen FP8 / NVFP4: `chat` 38 % / 35 % off, 35 % / 29 % on; `code-edit` 86 % / 84 % off, 44 % / 43 % on; `free-text` 39 % / 37 % off, 56 % / 38 % on; `json-extract` 61 % / 82 % off, 54 % / 50 % on. A thinking reply starts with reasoning text, which the drafter predicts about as well as chat.

**Checks on the same commit**, with the pinned EAGLE-3 drafter so its checks run on all four checkpoints: BF16 323 PASS, Qwen FP8 325, NVIDIA FP8 327 (`c3312e0`), none failing. Each ran twice (the second pass with `CUDA_DISABLE_PTX_JIT=1`), lines identical between the passes. NVFP4: 325 PASS on `c3312e0`, checked once there (the first pass); its second pass ran on `5475935`, 324 PASS, the same lines without the new fused-bands case, none failing. Qwen FP8's `03-three-turns` and NVIDIA FP8's E1 line, the diagnosed exceptions of earlier releases, pass on the tensor-core route. `--exact` (the oracle sets, E1, chunked prompts; NVFP4's whole-model identity): all pass on the four checkpoints. W4A4 (`--gemm-a fp4`, decode on the GEMV): 319 PASS. The opt-in configurations, which decode on the GEMV, against their own references: Qwen FP8 BF16 KV with BF16 or FP8 activations and FP8 KV with BF16 activations, NVIDIA FP8 FP8 KV, FP8 KV with FP8 activations and BF16 KV with `fp8:keep=qkv`, all pass. The documented exceptions stay where they were: BF16 weights with an FP8 KV cache (`03-three-turns`, NLL 0.134 against 0.089), and NVIDIA FP8 with BF16 activations and KV (E1 one every 3 steps, 0.0169 against 0.0150). Compute-sanitizer (`memcheck`, `racecheck`, `synccheck`) on the NVFP4 and FP8 tensor-core decode kernels, the device argmax, the fused FP4 quantizer and the W4A4 product: 0 errors.

### 0.8.0's code

`torclm bench` on `main` at `6b1a5b5` (every 0.8.0 task merged), on a DGX Spark on 31 December 2026 and 1 January 2027, CI idle and nothing else on the GPU, every checkpoint at the engine's defaults. Each line is an A-B-B-A against the 0.7.0 build (`00d431a`).

**Speculation off: 0.8.0 against 0.7.0** (A → B). Nothing is slower beyond its noise (the larger of the two spreads, at least 1 %) on any of the 56 lines: 0.8.0 changes nothing on this path.

| Workload | `nvidia/Qwen3-8B-NVFP4` | `Qwen/Qwen3-8B-FP8` | `nvidia/Qwen3-8B-FP8` | `Qwen/Qwen3-8B`, BF16 |
| --- | --- | --- | --- | --- |
| First token, 4K cold (s) | 1.151 → 1.154 | 0.726 → 0.729 | 0.763 → 0.767 | 0.928 → 0.939 |
| First token, 32K cold (s) | 15.07 → 15.08 | 11.59 → 11.61 | 11.89 → 11.93 | 13.05 → 13.19 |
| One request, short (tokens/s) | 40.33 → 40.28 | 28.12 → 28.13 | 28.16 → 28.12 | 14.70 → 14.69 |
| One request, 32K | 25.23 → 25.15 | 19.71 → 19.80 | 19.74 → 19.72 | 10.83 → 10.92 |
| Four requests, short | 158.5 → 158.4 | 110.8 → 110.7 | 110.9 → 110.6 | 58.34 → 58.31 |
| Eight requests, short | 306.9 → 306.5 | 212.5 → 212.3 | 212.6 → 212.0 | 113.2 → 113.0 |
| Eight requests, 4K | 203.1 → 202.7 | 158.1 → 158.4 | 158.1 → 157.0 | 86.60 → 86.47 |

**W4A4** (`--gemm-a fp4`, NVFP4), 0.7.0 → 0.8.0: one request 38.85 → 40.41 tokens/s (+4.0 %), four 118.5 → 158.9 (+34 %), eight 189.8 → 307.4 (+62 %), the same as the default W4A16 at those rows; 4K first token cold 0.567 → 0.569 s, warm 0.065 → 0.037 s. Its decode rows now run on the tensor-core kernel.

**EAGLE-3 k 3** (greedy unless named; tokens/s, 0.7.0 → 0.8.0 with the BF16 drafter → 0.8.0 with the FP8 drafter, `"draft_weights": "fp8"`):

| Workload | NVFP4 | Qwen FP8 | NVIDIA FP8 | BF16 |
| --- | --- | --- | --- | --- |
| `chat` | 53.7 → 54.5 → 63.8 (+19 %) | 43.3 → 43.9 → 50.2 (+16 %) | 42.5 → 43.0 → 48.6 (+14 %) | 25.8 → 26.2 → 28.8 (+11 %) |
| `code-edit` | 91.7 → 93.5 → 109.8 (+20 %) | 71.9 → 72.8 → 82.6 (+15 %) | 71.2 → 72.1 → 82.2 (+15 %) | 42.9 → 43.3 → 46.5 (+8 %) |
| `json-extract` | 91.3 → 92.7 → 108.0 (+18 %) | 56.0 → 56.6 → 64.2 (+15 %) | 56.4 → 57.1 → 64.3 (+14 %) | 41.6 → 41.9 → 45.2 (+9 %) |
| `free-text` | 57.2 → 58.3 → 66.5 (+16 %) | 44.6 → 45.1 → 51.3 (+15 %) | 41.5 → 42.0 → 49.7 (+20 %) | 26.7 → 26.8 → 28.9 (+8 %) |
| `chat-sampled` | 52.7 → 53.3 → 62.8 (+19 %) | 40.9 → 41.2 → 48.1 (+18 %) | 40.5 → 41.3 → 47.5 (+17 %) | 23.8 → 24.0 → 26.1 (+10 %) |

The percentages are the FP8 drafter against 0.7.0. The BF16 drafter's 1-2 % comes from staging the draft pass's indices. The FP8 drafter reads half the bytes in each draft pass (128 × 128 block scales on the same tensor-core kernel); it keeps as many tokens a step as the BF16 drafter, within 0.1 on every line (from 0.06 fewer to 0.07 more). Sampled replies with other prompts and seeds, against speculation off, Qwen FP8 / NVFP4: `chat` seed 1 1.53× / 1.37× with the BF16 drafter and 1.76× / 1.63× with the FP8 one; `code-edit` 2.66× / 2.37× and 3.01× / 2.77×; `json-extract` 2.52× / 2.33× and 2.85× / 2.72×; `free-text` 1.59× / 1.43× and 1.83× / 1.69×. n-gram k 8 (`code-edit`, `json-extract`, `free-text`, four code edits together, sampled chat) is unchanged from 0.7.0 on all four checkpoints (−0.5 % to +0.2 %).

**Checks on the same commit**, each run twice (the second pass with `CUDA_DISABLE_PTX_JIT=1`), lines identical between the passes. With the BF16 drafter: BF16 330 PASS, Qwen FP8 332, NVIDIA FP8 333, NVFP4 331, none failing. The EAGLE-3 checks with the FP8 drafter (device codes equal the host quantizer's, the CPU reference, greedy identity at k 1 and 3, alone, 4 and 8 together, mixed greedy and sampled): 9 PASS on each checkpoint. `--exact` on the four: all pass. W4A4: 322 PASS. The NVFP4 long sets (information, against the BF16 references): pass. The opt-in configurations: all pass but the documented exceptions, at the same values as 0.7.0 (BF16 weights with an FP8 KV cache, `03-three-turns`, NLL 0.134 against 0.089; NVIDIA FP8 with BF16 activations and KV, E1 one every 3 steps, 0.0169 against 0.0150). Compute-sanitizer: `memcheck`, `racecheck`, `synccheck` on the NVFP4 and FP8 tensor-core decode kernels, the staging area, the fused FP4 quantizer and the device argmax, and `memcheck`, `synccheck` on the EAGLE-3 draft path (BF16 and FP8 drafter) and W4A4's decode route: 0 errors.

## vLLM on the same machine, for information

vLLM is measured once a milestone on the same DGX Spark (GB10), on the day of the milestone's receipts, with the same checkpoints and the workloads above. These figures are information, not a target.

### BF16 (M4a, 8 December 2026)

Qwen/Qwen3-8B in BF16, at the same revision.

- Version: vLLM 0.34.0, official image `vllm/vllm-openai:v0.34.0` (arm64), digest `sha256:20fdb089454afbb324efa4110a2c025ff7b27cc1a086e07aa580b18df8ad1ce1`.
- Settings: those of vLLM's DGX Spark article, `--gpu-memory-utilization 0.85`, with prefix caching and CUDA graphs on (both its defaults); `--max-model-len 40960`; everything else at its defaults (FlashAttention backend, chunked prefill, torch.compile).
- Method: the prompts `torclm bench` makes, sent as token ids to vLLM's OpenAI completions endpoint and streamed over HTTP; a cold prompt starts with a fresh nonce, so no block of it is cached; warm is the same prompt sent just before; a decode figure counts the ids all requests produced over a window of 128 steps, median of 5 runs after 1 warm-up. `torclm bench` measures through the engine core, without HTTP, so the two methods differ.

| Workload | vLLM 0.34.0 |
| --- | --- |
| First token, 4K prompt, cold / warm | 0.843 s / 0.084 s |
| First token, 32K prompt, cold / warm | 10.21 s / 0.131 s |
| Decode, one request, short / 1K / 4K | 13.95 / 13.81 / 13.45 tokens/s |
| Decode, 4 requests, short / 1K / 4K | 57.9 / 57.0 / 54.9 tokens/s |
| Decode, 8 requests, short / 1K / 4K | 114.3 / 112.0 / 105.8 tokens/s |

### FP8 weights (M4b, 11 December 2026)

Both FP8 checkpoints at the pinned revisions, right after the receipts above.

- Version: vLLM 0.35.0, the latest release that day, official image `vllm/vllm-openai:v0.35.0`, index digest `sha256:626d4b152473e627bf5e90e91e4e37a654e9e3701c27926e89acec55a6cc3c56` (arm64 `sha256:4f8ede6850009b356bbc25ef0844dbde8fe2583d2b754968ce9776eb4b16e55b`).
- Settings: as in M4a, except `--gpu-memory-utilization 0.6` (another, idle server held part of the memory, so 0.85 did not fit); its KV cache still held over 400,000 tokens. Everything else at vLLM's defaults, which differ from TorcLM's computation: vLLM runs both checkpoints with FP8 activations on the FP8 tensor cores (W8A8: per token and 128-group for Qwen's, the checkpoint's static input scales for NVIDIA's), and for NVIDIA's checkpoint it also stores the KV cache in FP8, taken from the checkpoint's KV scheme. TorcLM keeps the activations and the KV cache in BF16.
- Method: as in M4a, over HTTP for vLLM, on the engine core for TorcLM (its figures are the receipts above).

| Workload | vLLM, `Qwen/Qwen3-8B-FP8` | TorcLM | vLLM, `nvidia/Qwen3-8B-FP8` | TorcLM |
| --- | --- | --- | --- | --- |
| First token, 4K prompt, cold / warm | 0.567 / 0.053 s | 1.005 / 0.065 s | 0.487 / 0.049 s | 1.007 / 0.066 s |
| First token, 32K prompt, cold / warm | 8.10 / 0.093 s | 13.70 / 0.134 s | 7.17 / 0.072 s | 13.64 / 0.134 s |
| Decode, one request, short / 1K / 4K | 22.6 / 22.3 / 21.3 tokens/s | 26.5 / 25.7 / 24.6 | 25.4 / 25.2 / 24.6 | 26.5 / 25.7 / 24.6 |
| Decode, 4 requests, short / 1K / 4K | 92.9 / 90.4 / 84.9 | 100.5 / 95.3 / 77.0 | 104.9 / 102.1 / 100.6 | 100.3 / 95.3 / 77.0 |
| Decode, 8 requests, short / 1K / 4K | 183.0 / 176.9 / 161.5 | 179.8 / 160.9 / 119.8 | 207.4 / 203.5 / 193.0 | 179.6 / 161.0 / 119.7 |

vLLM's prompts reach the first token 1.77 (Qwen's) and 2.07 (NVIDIA's) times sooner at 4K, 1.69 and 1.90 times at 32K. It was already ahead in BF16 on this machine (1.14 times at 4K, 1.30 at 32K, above), and here it also computes the products with FP8 activations on tensor cores that multiply FP8 at about twice the BF16 rate ([kernels](kernels.md#tensor-cores-on-sm_121-what-was-proven)); this run does not separate the two. After a short prompt, one request decodes 17 % (Qwen's) and 4 % (NVIDIA's) faster in TorcLM; at 1K the gap is 15 % and 2 %, and at 4K 16 % on Qwen's while the two are level on NVIDIA's (24.6 tokens/s each). Differences of a few percent are within what separates the two methods (HTTP streaming for vLLM, the engine core for TorcLM). With batches, TorcLM is ahead only on Qwen's checkpoint, for 4 requests after a short prompt (100.5 against 92.9 tokens/s) and for 4 requests at 1K (95.3 against 90.4); on NVIDIA's, vLLM leads at 4 requests after a short prompt too (104.9 against 100.3); the two are within 2 % for 8 requests after a short prompt on Qwen's, and vLLM is ahead everywhere else, most at 4K and on NVIDIA's checkpoint, by up to 61 % (8 requests at 4K on NVIDIA's: 193.0 against 119.7 tokens/s). The setups differ there too: vLLM's FP8 activations on both checkpoints, and its FP8 KV cache on NVIDIA's, which halves the bytes attention reads; this run measured the speeds, not which difference causes them. The two engines do not compute the same numbers here, so the table compares speed only, not quality.

### FP8 KV cache and FP8 activations (0.4.0, 17 December 2026)

Both FP8 checkpoints, right after the receipts above, with vLLM's FP8 KV cache asked for.

- Version: vLLM 0.35.0, still the latest release that day, the same image as for M4b (digest above).
- Settings: as in M4b, `--gpu-memory-utilization 0.6`, plus `--kv-cache-dtype fp8`. vLLM computes as before (FP8 activations on both checkpoints, `DeepGemmFp8BlockScaledMMKernel` for Qwen's, `FlashInferFP8ScaledMMLinearKernel` with the static input scales for NVIDIA's), now with an FP8 cache on both, scaled by 1.0 where the checkpoint gives no scale; about 870,000 KV tokens. TorcLM computes its own scale for each row of the cache and of the activations.
- Method: as in M4a, plus one request at 32K.

| Workload | vLLM, `Qwen/Qwen3-8B-FP8` | TorcLM | vLLM, `nvidia/Qwen3-8B-FP8` | TorcLM |
| --- | --- | --- | --- | --- |
| First token, 4K prompt, cold / warm | 0.562 / 0.051 s | 0.707 / 0.066 s | 0.477 / 0.050 s | 0.740 / 0.065 s |
| First token, 32K prompt, cold / warm | 7.81 / 0.073 s | 11.47 / 0.138 s | 7.08 / 0.072 s | 11.73 / 0.139 s |
| Decode, one request, short / 1K / 4K | 22.6 / 22.4 / 22.0 tokens/s | 25.8 / 25.2 / 24.5 | 24.9 / 24.8 / 24.2 | 25.8 / 25.2 / 24.5 |
| Decode, one request, 32K | 18.2 | 18.6 | 19.9 | 18.6 |
| Decode, 4 requests, short / 1K / 4K | 93.5 / 92.6 / 90.4 | 97.5 / 94.8 / 83.1 | 103.7 / 102.6 / 99.9 | 97.1 / 94.9 / 83.2 |
| Decode, 8 requests, short / 1K / 4K | 185.5 / 182.7 / 175.2 | 177.6 / 165.9 / 136.9 | 203.9 / 199.3 / 187.5 | 177.6 / 163.8 / 137.0 |

Both engines now quantize the activations of prompts and store the KV cache in FP8 on these checkpoints, so the prompt figures compare closer computations than in M4b, though not the same ones (other scales, other kernels, other rounding points). vLLM reaches the first token of a 4K prompt 1.26 (Qwen's) and 1.55 (NVIDIA's) times sooner, of a 32K prompt 1.47 and 1.66 times; in M4b the gaps were 1.77 and 2.07 at 4K. One request decodes faster in TorcLM after a short prompt (by 14 % on Qwen's checkpoint, 4 % on NVIDIA's) and at 4K; at 32K TorcLM is 2 % ahead on Qwen's and vLLM 6 % ahead on NVIDIA's. With batches vLLM leads but for four requests after a short prompt and at 1K on Qwen's checkpoint, most at 4K: eight requests at 4K decode at 175 to 188 tokens/s in vLLM against 137 in TorcLM, where TorcLM's batched FP8 GEMV is the known weak spot. The methods differ as before (HTTP for vLLM, the engine core for TorcLM), so a few percent mean nothing.

### NVFP4 weights (0.6.0, 23 December 2026)

`nvidia/Qwen3-8B-NVFP4` at the pinned revision, on the day of the receipts above.

- Version: vLLM 0.35.0, still the latest release that day, the same image as for M4b (digest above).
- Settings: as in M4b, with `--gpu-memory-utilization 0.5` (another, idle server held part of the memory) and `--generation-config auto`; everything else at vLLM's defaults. vLLM chose FP4 weights **and** FP4 activations on every projection (`FlashInferCutlassNvFp4LinearKernel`, the computation of TorcLM's opt-in `--gemm-a fp4`, not of its W4A16 default), an FP8 KV cache taken from the checkpoint's KV scheme (scale 1.0), FlashInfer attention and CUDA graphs. TorcLM's figures are its own defaults on this checkpoint: `auto` chooses W4A16 and an FP8 KV cache here (as on the FP8 checkpoints; on BF16 checkpoints it keeps a BF16 KV cache, FP8 being opt-in), so both engines store the KV cache in FP8 in this run.
- Method: as in M4a, plus one request at 32K. A first attempt was thrown away because CI started a job during it.

| Workload | vLLM 0.35.0 | TorcLM W4A16 (default) | TorcLM W4A4 (`--gemm-a fp4`) |
| --- | --- | --- | --- |
| First token, 4K prompt, cold / warm | 0.363 / 0.034 s | 1.141 / 0.065 s | 0.849 / 0.065 s |
| First token, 32K prompt, cold / warm | 6.19 / 0.055 s | 14.85 / 0.138 s | 12.62 / 0.138 s |
| Decode, one request, short / 1K / 4K | 39.0 / 38.6 / 37.2 tokens/s | 38.9 / 37.4 / 36.0 | 38.3 / 37.1 / 35.8 |
| Decode, one request, 32K | 27.5 | 24.6 | 24.6 |
| Decode, 4 requests, short / 1K / 4K | 166.4 / 164.5 / 156.9 | 119.3 / 108.7 / 96.3 | 119.3 / 108.9 / 96.4 |
| Decode, 8 requests, short / 1K / 4K | 329.7 / 321.5 / 298.0 | 190.8 / 174.9 / 144.6 | 190.7 / 175.3 / 144.6 |

One request after a short prompt is level (39.0 against 38.9 tokens/s); vLLM leads by 3 % at 1K and 4K and by 12 % at 32K, with an FP8 KV cache in both engines. The prompt is where it leads most: the first token of a 4K prompt 3.1 times sooner than TorcLM's default and 2.3 times sooner than its W4A4, of a 32K prompt 2.4 and 2.0 times. Batched decode is its widest lead: 1.4 times for 4 requests after a short prompt and 1.6 at 4K, 1.7 times for 8 requests after a short prompt and 2.1 at 4K, where TorcLM's batched GEMV is again the weak spot. The computations differ (other quantizers, scales and kernels, and W4A4 against TorcLM's W4A16 default), so the table compares speed only, not quality, and this run does not separate the causes. The methods differ as before (HTTP for vLLM, the engine core for TorcLM).

### Batched decode with a unique prompt per copy (23 December 2026)

The vLLM figures above for 4 and 8 requests at 1K and 4K were measured with identical prompt copies, so vLLM's prefix cache let the copies share their KV blocks, while `torclm bench` runs decode with its prefix cache off and gives each copy its own KV. That favoured vLLM on those rows. This run repeats them with a different prompt for every copy, so no two requests share a block.

- Versions and images: as before. NVFP4 and Qwen's FP8 checkpoint: vLLM 0.35.0, the image of M4b (digest above); BF16: vLLM 0.34.0, the image of M4a (digest above). Same checkpoints at the same revisions, `--max-model-len 40960`, `--generation-config auto`, and `--kv-cache-dtype fp8` for Qwen's FP8 checkpoint as on 17 December.
- `--gpu-memory-utilization 0.5` on all three, because another server was holding part of the memory (M4a used 0.85, the FP8 runs 0.6). The setting only changes how large vLLM's KV pool is; the pool held far more tokens than any of these workloads uses, so no request was ever short of cache.
- Method: as in M4a, except that every copy, in every run, starts with its own random nonce (`Request <hex>. `). A short prompt grows from 19 to about 50 tokens with it. Medians of 5 runs after 1 warm-up, over HTTP.
- NVFP4 was run three times on one server, with unique prompts, then with identical ones (the old way), then with unique prompts again; the two unique passes agree within 0.3 % on every line.
- Not measured here: `nvidia/Qwen3-8B-FP8` was not repeated, so its figures above stand as they were measured and carry the same caveat.
- Not published: lines on which CI jobs were running on the machine for part of the run, which read a few percent low. These are Qwen's FP8 checkpoint at 8 requests at 4K, and BF16 at 4 requests at 4K and every 8-request line.

| Workload | vLLM, shared copies | vLLM, unique prompts | Change |
| --- | --- | --- | --- |
| NVFP4, 4 requests, short / 1K / 4K (tokens/s) | 166.1 / 163.9 / 157.3 | 165.9 / 159.0 / 138.2 | 0 % / −3.0 % / −12.2 % |
| NVFP4, 8 requests, short / 1K / 4K | 330.7 / 322.8 / 300.1 | 329.9 / 302.2 / 234.2 | 0 % / −6.4 % / −22.0 % |
| Qwen FP8, 4 requests, short / 1K / 4K | 93.5 / 92.6 / 90.4 | 92.8 / 90.4 / 82.8 | −0.7 % / −2.4 % / −8.4 % |
| Qwen FP8, 8 requests, short / 1K | 185.5 / 182.7 | 183.9 / 174.5 | −0.9 % / −4.5 % |
| BF16, 4 requests, short / 1K | 57.9 / 57.0 | 58.2 / 56.5 | +0.5 % / −0.9 % |

For NVFP4 the shared column is the same day's run with identical copies, and it differs slightly from the table above because it is a separate run; the Qwen FP8 and BF16 shared columns are the figures of 17 and 8 December. A short prompt does not move; the longer the context and the more requests, the more the copies had been sharing: 12 % at 4 requests and 22 % at 8 requests at 4K on NVFP4. Against TorcLM's figures above, vLLM's lead at 4K shrinks accordingly: on NVFP4 from 1.63 to 1.43 times for 4 requests and from 2.06 to 1.62 times for 8 (against the W4A16 default); Qwen's FP8 checkpoint at 4 requests at 4K is level (82.8 against 83.1 tokens/s for 0.4.0). The methods differ as before (HTTP for vLLM, the engine core for TorcLM).

### Speculative decoding with the same drafters (0.7.0, 29 December 2026)

vLLM 0.36.0 (the latest release that day; official image by digest, offline). The checkpoints were at TorcLM's revisions, with the same EAGLE-3 drafter snapshot. n-gram was set to k 8 with lookups from 4 down to 2, as TorcLM's; EAGLE-3 to k 3. The server ran `--gpu-memory-utilization 0.5 --max-model-len 40960`, everything else at vLLM's defaults. The reply prompts of `torclm bench` were sent as token ids over HTTP, greedy, measured as `torclm bench` measures them (median of 3 after 1). TorcLM's figures are the receipts above.

| Reply (tokens/s) | vLLM, Qwen FP8: off / n-gram / EAGLE-3 | TorcLM, Qwen FP8 | vLLM, NVFP4 | TorcLM, NVFP4 |
| --- | --- | --- | --- | --- |
| `code-edit` | 22.5 / 118.0 / 66.1 | 27.5 / 118.4 / 71.4 | 39.1 / 149.8 / 99.8 | 39.1 / 164.5 / 92.9 |
| `json-extract` | 22.3 / 50.1 / 62.5 | 27.5 / 46.3 / 56.1 | 38.9 / 86.9 / 101.6 | 39.2 / 75.1 / 90.7 |
| `free-text` | 22.6 / 24.0 / 38.2 | 27.8 / 28.8 / 44.5 | 39.2 / 42.7 / 58.4 | 39.7 / 39.8 / 57.3 |
| `chat` (EAGLE-3) | 22.6 / 39.4 | 27.8 / 43.2 | 39.1 / 56.7 | 39.5 / 53.7 |

Reading, from the figures alone:
- With speculation off, TorcLM is 22 % faster on Qwen FP8 at one request and level on NVFP4.
- n-gram on the code edit gives the same speed on FP8 in both engines; TorcLM is 10 % faster on NVFP4. vLLM gains more where the reply repeats little (free text +6 to +9 %, against TorcLM's 0 to +4 %).
- EAGLE-3 multiplies vLLM's own speed by 1.45 to 2.9, TorcLM's by 1.36 to 2.6. vLLM leads on NVFP4 by 2-12 % and on Qwen FP8's JSON reply by 11 %. TorcLM's draft pass (3.6 ms, not yet in a CUDA graph) is the likely difference.
- The computations differ (other kernels; vLLM's NVFP4 runs W4A4), so the table compares speed only.
