# Qwen3

The first model family TorcLM runs, in `models/qwen3`, checked on `Qwen/Qwen3-8B` at revision `b968826d9c46dd6066d109eabc6255188de91218` and `Qwen/Qwen3-4B` at revision `1cfa9a7208912126459214e8b04321603b3df60c`. A Qwen3 model is a dense decoder: grouped-query attention, RoPE, SwiGLU, RMSNorm, and one detail that makes it its own family rather than a Llama-style layer with other numbers: a per-head RMSNorm of the queries and the keys (`q_norm`, `k_norm`) before RoPE. The family writes its own forward pass, a page of calls into the shared blocks of `torclm-model`.

## The checkpoints it runs

The family reads the sizes from `config.json`, so every dense Qwen3 checkpoint that has BF16 weights, heads of 128 and the options below runs. Qwen3-8B is the model the engine is tuned on; 8B and 4B are checked against `transformers`; the others are the same code on other numbers, with two differences between them, the head and the context: the 0.6B, 1.7B and 4B checkpoints tie it to the embedding table (see below), and the 2507 variants declare a context of 262,144 positions, of which the engine serves 40,960.

| Checkpoint | Revision run | Embeddings | Level of checking | Weights | Decode, one request (information) |
| --- | --- | --- | --- | --- | --- |
| `Qwen/Qwen3-0.6B` | `c1899de2` | tied | runs: loads, answers, calls tools | 1.19 GB | 119 tokens/s |
| `Qwen/Qwen3-1.7B` | `70d244cc` | tied | runs: loads, answers, calls tools | 3.44 GB | 54 tokens/s |
| `Qwen/Qwen3-4B` | `1cfa9a72` | tied | **checked against transformers**: under `--exact`, against its current references and tolerances (`-fp32r`, `tolerances-1cfa9a72-v4.json`), the oracle comparison passes (corpus NLL difference 0.002398, limit 0.0026507) and so does the batching check E1 (0.001780 and 0.002329). The diagnosis of E1's earlier failure (0.004270 against the `-v2` limit 0.003800) is closed: mixed steps route some decode rows through the tensor-core GEMM, which the default mode allows, and the references now accumulate in FP32 to the end, without PyTorch's BF16 reduced-precision reductions ([checks](checks.md#the-oracle-comparison-rule-cratestorclm-oracle)) | 8.04 GB | 25 tokens/s |
| `Qwen/Qwen3-4B-Instruct-2507` | `cdbee75f` | tied | runs: loads (40,960 of its 262,144 positions), answers, calls tools | 8.04 GB | 25 tokens/s |
| `Qwen/Qwen3-4B-Thinking-2507` | | tied | not run yet | | |
| `Qwen/Qwen3-8B` | `b968826d` | untied | **checked against transformers**: the oracle comparison passes (under `--exact` against `tolerances-b968826d-v4.json`, corpus NLL difference 0.001642 against 0.0027011; 0.0025825 with the `-v2` file, 0.0043854 before 6 December), alone and batched (E1-E11); the model the engine is tuned on | 16.38 GB | 13.8 tokens/s |
| `Qwen/Qwen3-14B` | `40c06982` | untied | runs: loads, answers, calls tools | 29.54 GB | 7.8 tokens/s |
| `Qwen/Qwen3-32B` | `9216db57` | untied | runs: loads, answers, calls tools | 65.52 GB | 3.4 tokens/s |

What the levels mean:

- **Checked against transformers**: the checkpoint has its own pair of references and tolerances, committed before TorcLM ran it, and the engine's output passes the comparison of [checks](checks.md#the-oracle-comparison-rule) on all eight oracle prompts, alone and batched with the others (E1-E8). Qwen3-4B was checked at commit `b240176`, and again under `--exact` against its `-v4` references (the pull request that added them).
- **Runs**: on 0.2.0's code (the release candidate, commit `d598979`, the default precision), Qwen3-14B and Qwen3-32B loaded, answered a plain and a streamed chat, a tool call and a 2,185-token prompt sensibly; the 0.2.0 smoke also ran Qwen3-0.6B. Before that, `torclm serve` built from commit `b240176` loaded the checkpoint from the Hugging Face cache, listed it in `/v1/models`, answered a plain and a streamed chat sensibly, and answered a request carrying a `get_weather(city)` tool with a parsed `tool_calls` entry and `finish_reason: "tool_calls"` (with `reasoning_content` when thinking is on; Qwen3-4B-Instruct-2507 is a model without a thinking mode). Its output is not compared with a reference: a subtle error in the numbers could still pass.
- **Qwen3-4B's tolerances are looser than 8B's.** Each tolerance is twice the largest difference between the model's two `transformers` references (and the corpus limit twice the widest standard error among three), and 4B's references differ more (top-1 log-probability 0.364 against 8B's 0.308 with the `-v4` references), so 4B is held to ε 0.72716 where 8B is held to 0.61662; both have a near-tie threshold δ of 1.5 (with the earlier `-v2` files: 0.62229 and 0.26997, δ 1.25 and 1.0). A pass says the engine is as close to `transformers` as `transformers`' own attention paths are to each other on that model, which for 4B is a wider band. Five of 4B's eight free runs reached a near tie under `-v4` (after 0, 1, 7, 11 and 28 ids; two of 8B's, after 5 and 45), where the free-run comparison stops as the rule allows; the teacher-forced comparison covers every position.
- **Decode** is information, not a measured claim: the `tok_s` of the request log for one request alone, a 200-token reply with thinking off, `torclm serve` built from commit `b240176` with a KV pool of 32,768 tokens, once per model, on a DGX Spark that was running other work. From 4B up, each figure is about what reading every weight once per token allows at 200 to 230 GB/s; the smaller models spend relatively more of a token outside the weights. Only Qwen3-8B is tuned and has speed targets: its figure in the [README](../README.md), 14.41 tokens/s in 0.2.0 (14.2 in 0.1.0), is the engine core's median of five runs, with a receipt.
- **Memory**: the weights, plus the KV pool (`--kv-cache-memory-bytes`, 18 GiB = 19.3 GB by default whatever the model, which holds 168,512 tokens for 0.6B and 1.7B, 131,072 for 4B and 8B, 117,952 for 14B, 73,728 for 32B), plus a workspace under 1 GB. With the defaults Qwen3-32B needs about 85 GB. The pool must hold one request of `--max-model-len` (40,960 tokens by default), and a token of 32B takes 262,144 bytes, so the smallest pool at the default context is `--kv-cache-memory-bytes 10Gi`: about 77 GB in all (weights 61.02 GiB, pool 10 GiB, workspace 0.53 GiB). A smaller pool needs a shorter context with it, for example `--max-model-len 16384 --kv-cache-memory-bytes 4Gi`, about 70 GB.

The core of the engine names no model. The registry in `models/families` reads `architectures` from `config.json` and hands back the family (`Qwen3ForCausalLM` here), or a refusal that lists the architectures it supports.

## The configuration

`config.rs` reads the numbers the forward pass uses and refuses, before anything is loaded, every option it does not compute. A model run with an ignored option gives plausible but wrong text, the worst kind of failure, so each refusal names the field and the value found.

| Field | Qwen3-8B | What the engine does with it |
| --- | --- | --- |
| `hidden_size` | 4,096 | Width of the residual stream; a multiple of 8 (the kernels read 16-byte words) |
| `num_hidden_layers` | 36 | Layers; `layer_types`, if present, must list as many entries, all `full_attention` |
| `num_attention_heads`, `num_key_value_heads` | 32, 8 | Query heads must be a whole multiple of the key/value heads (four share one here) |
| `head_dim` | 128 | The one head size the attention kernel serves; any other is refused |
| `intermediate_size` | 12,288 | Width of the feed-forward layer; a multiple of 8 |
| `vocab_size` | 151,936 | Embedding rows and logits; must match both tensors |
| `rms_norm_eps` | 1e-6 | Every RMSNorm, the per-head ones included |
| `rope_theta` | 1,000,000 | The RoPE base; if `rope_parameters` also gives one, the two must agree |
| `max_position_embeddings` | 40,960 | The longest context. The engine serves at most 40,960 positions: a model that declares more (Qwen3-4B 2507 declares 262,144, with `rope_theta` 5,000,000, which is used as given) loads and is capped at 40,960, everywhere positions size something (the RoPE table, built for every served position at load; the attention scratch; the context a request may use; the memory plan). `torclm inspect` and the `serve` start-up print `positions: 40960 of the model's 262144` when the cap applies. A model that declares fewer keeps its own value. With YaRN (`--hf-overrides`, [serving](serving.md#long-contexts-yarn)) the positions are `original_max_position_embeddings × factor` (131,072 at factor 4 from 32,768), at most an overridden `max_position_embeddings` and 131,072, and the start-up line says `positions: 131072 with YaRN (factor 4, from 32768 original positions; --hf-overrides)` |

`tie_word_embeddings` is read, not refused: `false` or absent (Qwen3-8B, 14B, 32B) gives the head its own tensor, `lm_head.weight`; `true` (Qwen3-0.6B, 1.7B, 4B) makes the embedding table the head.

Refused unless they have the one value implemented (absent means the Qwen3 default, which is that value): `rope_scaling` (only `null`: YaRN is turned on with `--hf-overrides`, never by `config.json`, and a scaled `rope_parameters` is refused the same way), `use_sliding_window` (`false`), `attention_bias` (`false`), `hidden_act` (`silu`), `torch_dtype` and `dtype` (`bfloat16`).

## The weights

`weights.rs` lists the tensors the configuration implies: the embedding `[vocab][hidden]`, then 11 per layer (`input_layernorm`, `q_proj`, `k_proj`, `v_proj`, `o_proj`, `q_norm`, `k_norm`, `post_attention_layernorm`, `gate_proj`, `up_proj`, `down_proj`), then the final norm and `lm_head`: 399 tensors for Qwen3-8B, 16.38 GB. With tied embeddings there is no `lm_head` tensor: the head reads `model.embed_tokens.weight` (the same `[vocab][hidden]` layout), which is loaded once, bound to the head by sharing its device region (no copy), and counted once in the memory plan. As `transformers` does, a tied checkpoint that also ships `lm_head.weight` has it ignored: it is neither loaded nor counted (it must still be `[vocab][hidden]` BF16, or it is refused, naming it). An untied checkpoint without `lm_head.weight` is refused, naming the tensor. `torclm inspect` prints `head: tied to the embedding table, loaded once` for a tied model. `check_weights` reads the checkpoint's headers only and refuses a missing tensor, an extra one, a shape that disagrees with the configuration and a dtype other than BF16, naming the tensor, before any GPU allocation. Matrices are `[out][in]`, row-major, as stored; the kernels read them in place from the arena.

**Fused weights (M4a).** The family also names, per layer, two fused weights (`fused_weights`): `q_proj`, `k_proj` and `v_proj` loaded back to back into one region, a `[(32 + 2 x 8) x 128][4096]` matrix (`model.layers.N.self_attn.qkv_proj`), and `gate_proj` then `up_proj` into one `[2 x 12288][4096]` matrix (`model.layers.N.mlp.gate_up_proj`). It is a loader detail: the checkpoint's tensors, their names and the checks above do not change, each tensor keeps its own entry in the weight map (now a slice of its fused region), and the arena needs no more than before (one 256-byte padding per fused region instead of one per tensor). `bind` refuses a fused region that does not hold exactly its tensors, back to back in that order.

## The forward pass

`forward.rs`, one line of code for each line of this listing:

```text
x = embed(ids)
for each of the 36 layers:
    n = rms_norm(x, input_layernorm)
    [q | k | v] = n . [q_proj; k_proj; v_proj]ᵀ        (one product over the fused weight)
    q, k = rms_norm per head(q, q_norm), rms_norm per head(k, k_norm)   <- Qwen3's addition
    q, k = rope(q, k, position); store k, v in the cache at that position
    x = x + attention(q, cache) . o_projᵀ            (causal, grouped-query, scale 1/sqrt(128))
    n = rms_norm(x, post_attention_layernorm)
    [g | u] = n . [gate_proj; up_proj]ᵀ              (one product over the fused weight)
    x = x + down_proj(silu(g) * u)
logits = lm_head(rms_norm(x, norm)), on the rows whose logits are wanted
```

The pass is split in three (`embed`, a range of layers, `head`), which is what lets the layer check stop after layer 0 or start at layer 35. `linear` sends one row to `gemv_reference`, 2 to 16 rows to `gemv_rows`, more to the tensor-core GEMM (all of them to the GEMM under `--reproducible`); nothing else in the family knows whether it is a prefill or a decode. The fused products write each token's queries, keys and values (its gate and up values) side by side in one row; the per-head norms, the cache write and SwiGLU read them there (`Strided` views: an offset and a row stride, no copy). Each value is the one the separate product gave: one row of the input against one row of the weight, with the same kernel arithmetic (`fused_linear_equals_separate` checks it bit for bit). The per-head norm is a plain RMSNorm over rows of 128 values (`rows x heads` of them), read at their place in the fused rows. The precision is the model's, mirrored at every rounding listed in [kernels](kernels.md#precision): BF16 between kernels, FP32 inside, attention scores in FP32, and its probabilities in FP32 under `--exact` and for decode rows, rounded to BF16 before they multiply the values in the default prompt attention.

## The checks

- **Refusals**, on the CPU: `models/qwen3/tests/config.rs` (`config_refuses_unimplemented_options`, `config_refuses_missing_and_malformed_numbers`) changes one field of the real configuration per case; `models/qwen3/tests/weights.rs` (`weights_missing_refused`, `weights_shape_refused`, `weights_extra_refused`, `weights_dtype_refused`) builds checkpoint headers with one tensor wrong.
- **`family_qwen3_tiny_forward_matches_cpu`** (GPU): a random two-layer model with the real structure, written as a real checkpoint and loaded the way one is, seven prompt rows (the GEMM path) then two decode steps (the GEMV path), the logits against a float64 forward of the whole sequence (`reference.rs`).
- **`family_qwen3_tiny_forward_tied_matches_cpu`** (GPU): the same model with `tie_word_embeddings: true` and no `lm_head.weight`, against a float64 reference whose head is the embedding table. Planted faults, each of which must fail: the reference with every position moved by one, and the reference with the head's rows in reverse order (a head that is not the table).
- Tied embeddings, on the CPU: `models/qwen3/tests/weights.rs` (`weights_tied_have_no_head_tensor`, `weights_tied_ignore_a_stray_head`, `weights_untied_keep_their_head`, `weights_untied_without_a_head_refused`) and `config_reads_tied_embeddings`.
- **`family_qwen3_layer_matches_cpu`** (GPU, real weights): the 19 tokens of the oracle prompt `01-one-line`; layer 0 from the GPU's embedding, and layer 35 from the GPU's hidden state after layers 0 to 34, each against a float64 layer from the same input.
- **The oracle comparison** (`oracle_match`): the whole model against Hugging Face `transformers`, under a rule and tolerances committed before the first forward pass. This is the check that covers what the two above cannot: they share tensor names and conventions with the engine, so a swap of two tensors of the same shape, or a convention both get wrong, would pass them. See [checks](checks.md).

### The layer check's bound, and how it was reached

The bound was fixed before the check first ran on real weights, and it was wrong; it was corrected twice, each time on the maintainer's decision, by finding the arithmetic it had missed, never by widening it until the check passed. The record stays here because it shows how a bound is meant to be derived.

1. **`2^-5` of the row's RMS** (four BF16 steps of a value as large as the RMS). It failed on 5 values of layer 0 and 6 of layer 35, each by exactly one BF16 step of a large value (952 against 956 where the row's RMS was 26.5, at worst 4.83 times the bound). Qwen3's residual stream has outlier columns 10 to 36 times the row's RMS, and one BF16 step of such a value is larger than the whole RMS share: the bound had left out the rounding of the value itself.
2. **The larger of the RMS share and one step of the value.** One value of layer 35 was still out, 1.015 times the bound: −31 against −31.5 (row 18, column 1,443). Instead of adding margin, the check recorded the addends of the last residual add. Both sides had `h` = 54; the feed-forward output `a` was −85 on the GPU and −85.5 in the reference, one step of `a`, which moved the sum by four steps of the sum. The GPU output was `round(h + a)` at all 77,824 values: right arithmetic, a step inherited from an addend larger than the result.
3. **Every rounding of both residual adds.** A layer computes `h = round(x + o)` (`o` the attention's output after `o_proj`) and `out = round(h + a)`. The input `x` is the same on both sides, and each of `o`, `h`, `a` and `out` is one BF16 rounding that FP32 and float64 may resolve differently by one step of its own value. So the bound, per value, is `2^-5 · rms(row) + step(out) + step(h) + step(a) + step(o)`, all from the reference. On the receipts run layers 0 and 35 sit at about half of it, with no value outside.

Two planted faults go through the same comparison and must fail it on both layers: the reference with every position moved by one, and the reference with two query heads of different key/value groups swapped (the first alone was caught at layer 35 only indirectly, since RoPE sees relative positions).
