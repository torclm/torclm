# Qwen3

The first model family TorcLM runs, in `models/qwen3`, checked on `Qwen/Qwen3-8B` at revision `b968826d9c46dd6066d109eabc6255188de91218`. A Qwen3 model is a dense decoder: grouped-query attention, RoPE, SwiGLU, RMSNorm, and one detail that makes it its own family rather than a Llama-style layer with other numbers: a per-head RMSNorm of the queries and the keys (`q_norm`, `k_norm`) before RoPE. The family writes its own forward pass, a page of calls into the shared blocks of `torclm-model`.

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
| `max_position_embeddings` | 40,960 | The longest context; at most 40,960 (the RoPE table is built for every position at load) |

Refused unless they have the one value implemented (absent means the Qwen3 default, which is that value): `rope_scaling` (only `null`; no YaRN), `use_sliding_window` (`false`), `tie_word_embeddings` (`false`: `lm_head` is its own tensor), `attention_bias` (`false`), `hidden_act` (`silu`), `torch_dtype` and `dtype` (`bfloat16`).

## The weights

`weights.rs` lists the tensors the configuration implies: the embedding `[vocab][hidden]`, then 11 per layer (`input_layernorm`, `q_proj`, `k_proj`, `v_proj`, `o_proj`, `q_norm`, `k_norm`, `post_attention_layernorm`, `gate_proj`, `up_proj`, `down_proj`), then the final norm and `lm_head`: 399 tensors for Qwen3-8B, 16.38 GB. `check_weights` reads the checkpoint's headers only and refuses a missing tensor, an extra one, a shape that disagrees with the configuration and a dtype other than BF16, naming the tensor, before any GPU allocation. Matrices are `[out][in]`, row-major, as stored; the kernels read them in place from the arena.

## The forward pass

`forward.rs`, one line of code for each line of this listing:

```text
x = embed(ids)
for each of the 36 layers:
    n = rms_norm(x, input_layernorm)
    q, k, v = n . q_projᵀ, n . k_projᵀ, n . v_projᵀ
    q, k = rms_norm per head(q, q_norm), rms_norm per head(k, k_norm)   <- Qwen3's addition
    q, k = rope(q, k, position); store k, v in the cache at that position
    x = x + attention(q, cache) . o_projᵀ            (causal, grouped-query, scale 1/sqrt(128))
    n = rms_norm(x, post_attention_layernorm)
    x = x + down_proj(silu(n . gate_projᵀ) * (n . up_projᵀ))
logits = lm_head(rms_norm(x, norm)), on the rows whose logits are wanted
```

The pass is split in three (`embed`, a range of layers, `head`), which is what lets the layer check stop after layer 0 or start at layer 35. `linear` sends one row to `gemv_reference`, 2 to 16 rows to `gemv_rows`, more to the tensor-core GEMM (all of them to the GEMM under `--reproducible`); nothing else in the family knows whether it is a prefill or a decode. The per-head norm is a plain RMSNorm over rows of 128 values (`rows x heads` of them). The precision is the model's, mirrored at every rounding listed in [kernels](kernels.md#precision): BF16 between kernels, FP32 inside, attention scores and probabilities in FP32.

## The checks

- **Refusals**, on the CPU: `models/qwen3/tests/config.rs` (`config_refuses_unimplemented_options`, `config_refuses_missing_and_malformed_numbers`) changes one field of the real configuration per case; `models/qwen3/tests/weights.rs` (`weights_missing_refused`, `weights_shape_refused`, `weights_extra_refused`, `weights_dtype_refused`) builds checkpoint headers with one tensor wrong.
- **`family_qwen3_tiny_forward_matches_cpu`** (GPU): a random two-layer model with the real structure, written as a real checkpoint and loaded the way one is, seven prompt rows (the GEMM path) then two decode steps (the GEMV path), the logits against a float64 forward of the whole sequence (`reference.rs`).
- **`family_qwen3_layer_matches_cpu`** (GPU, real weights): the 19 tokens of the oracle prompt `01-one-line`; layer 0 from the GPU's embedding, and layer 35 from the GPU's hidden state after layers 0 to 34, each against a float64 layer from the same input.
- **The oracle comparison** (`oracle_match`): the whole model against Hugging Face `transformers`, under a rule and tolerances committed before the first forward pass. This is the check that covers what the two above cannot: they share tensor names and conventions with the engine, so a swap of two tensors of the same shape, or a convention both get wrong, would pass them. See [checks](checks.md).

### The layer check's bound, and how it was reached

The bound was fixed before the check first ran on real weights, and it was wrong; it was corrected twice, each time on the maintainer's decision, by finding the arithmetic it had missed, never by widening it until the check passed. The record stays here because it shows how a bound is meant to be derived.

1. **`2^-5` of the row's RMS** (four BF16 steps of a value as large as the RMS). It failed on 5 values of layer 0 and 6 of layer 35, each by exactly one BF16 step of a large value (952 against 956 where the row's RMS was 26.5, at worst 4.83 times the bound). Qwen3's residual stream has outlier columns 10 to 36 times the row's RMS, and one BF16 step of such a value is larger than the whole RMS share: the bound had left out the rounding of the value itself.
2. **The larger of the RMS share and one step of the value.** One value of layer 35 was still out, 1.015 times the bound: −31 against −31.5 (row 18, column 1,443). Instead of adding margin, the check recorded the addends of the last residual add. Both sides had `h` = 54; the feed-forward output `a` was −85 on the GPU and −85.5 in the reference, one step of `a`, which moved the sum by four steps of the sum. The GPU output was `round(h + a)` at all 77,824 values: right arithmetic, a step inherited from an addend larger than the result.
3. **Every rounding of both residual adds.** A layer computes `h = round(x + o)` (`o` the attention's output after `o_proj`) and `out = round(h + a)`. The input `x` is the same on both sides, and each of `o`, `h`, `a` and `out` is one BF16 rounding that FP32 and float64 may resolve differently by one step of its own value. So the bound, per value, is `2^-5 · rms(row) + step(out) + step(h) + step(a) + step(o)`, all from the reference. On the receipts run layers 0 and 35 sit at about half of it, with no value outside.

Two planted faults go through the same comparison and must fail it on both layers: the reference with every position moved by one, and the reference with two query heads of different key/value groups swapped (the first alone was caught at layer 35 only indirectly, since RoPE sees relative positions).
