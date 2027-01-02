# Engine description, version 1

`GET /v1/engine/describe` returns what the engine process runs: its model, the modules with
their roles, each projection's formats and kernels, the precision, how a decode step launches,
the memory plan and the scheduler's limits. It is built once at start-up from what the engine
resolved then (no measurement), so a reader such as a console can draw the model as it is
served.

- **Format:** JSON, `Content-Type: application/json`, document type `torclm.engine.describe`,
  field `schema_version` (`"1.0"`). Schema: [`v1.schema.json`](v1.schema.json) (JSON Schema
  draft 2020-12).
- **Access:** behind the API key like every `/v1/` route (`Authorization: Bearer <key>` when
  the server has one, `--api-key`); without a key it is as open as `/v1/models`. It exposes the
  machine's total and available memory, the memory plan and the device's name: set a key on a
  server others can reach.
- **Caching:** a strong `ETag` (a digest of the bytes). The document changes only when a restart
  changes it; `If-None-Match` with the current tag (weak comparison, RFC 9110: `W/` ignored; a list or `*`)
  answers `304 Not Modified`.

## Shape

```json
{
  "type": "torclm.engine.describe",
  "schema_version": "1.0",
  "server": {"name": "torclm", "version": "0.9.0", "commit": "…"},
  "device": {"name": "…", "sm": "sm_121", "memory_bytes": 128526278656},
  "model": {"id": "Qwen/Qwen3-8B-FP8", "architecture": "qwen3", "kind": "dense-decoder",
            "context_max": 40960, "vocab": 151936, "tasks": ["chat"]},
  "modules": [
    {"role": "embedding", "shape": [151936, 4096], "format": "bf16"},
    {"role": "backbone", "layers": 36, "layer_groups": [{
      "layers": [0, 35],
      "attention": {"kind": "gqa", "q_heads": 32, "kv_heads": 8, "head_dim": 128, "rope": "rope",
                    "kv_format": "fp8", "prompt_kernel": "attention_prefill_mma_fp8",
                    "decode_kernel": "attention_decode_fp8"},
      "mlp": {"kind": "swiglu", "intermediate": 12288},
      "parts": [{"name": "qkv", "weights": "fp8-e4m3-block128", "activations": "fp8",
                 "decode_activations": "bf16", "prompt_kernel": "gemm_w8a8",
                 "decode_kernel": "gemv_tc_fp8", "decode_rows_kernel": "gemv_tc_fp8"}]}]},
    {"role": "head", "format": "bf16", "shape": [151936, 4096], "prompt_kernel": "gemm_mma",
     "decode_kernel": "gemv_reference", "decode_rows_kernel": "gemv_rows"},
    {"role": "drafter", "kind": "eagle3", "k": 3, "weights": "fp8", "bytes": 1900000000}
  ],
  "precision": {"exact": false, "reproducible": false, "default_for_weights": true,
                "prompt_attention": "bf16", "kv": "fp8", "gemm_a": "fp8"},
  "decode_step": {"route": "tc (fp8)", "graphs": true, "pdl": true, "weight_bytes_read": 9400000000},
  "memory_plan": {"weights_bytes": 0, "kv_pool_bytes": 0, "workspace_bytes": 0, "graphs_bytes": 0,
                  "kv_tokens": 254192, "kv_block_tokens": 16, "available_bytes": 0,
                  "reserve_bytes": 0, "usable_bytes": 0, "source": "MemAvailable"},
  "scheduler": {"step_rows": 2048, "prompt_rows_alone": 4096, "prefill_cap": 512, "max_running": 8, "prefix_cache": true}
}
```

(Byte figures shortened to 0 here.) A part's `prompt_kernel` is the kernel of a step of more
than 16 rows, `decode_kernel` of a one-row decode step, `decode_rows_kernel` of a decode step of 2
to 16 rows; `activations` and `decode_activations` are what those kernels multiply (`bf16`, `fp8`
for W8A8, `fp4` for W4A4). `decode_step.route` and the `precision` fields spell what the
`torclm serve` start-up lines print (`decode rows: …`, `precision attention_p=… kv=… gemm_a=…`).
`weight_bytes_read` is the weight bytes one decode step reads as stored, scales included.

## Roles and kinds

| Role | What it is | Fields |
| --- | --- | --- |
| `embedding` | the token table | `shape`, `format` |
| `backbone` | the layers, as groups sharing one arrangement | `layers`, `layer_groups[]` (`layers` first and last, optional `every`, `attention`, `mlp`, `parts`) |
| `head` | the logits; an embedder has none; a reranker's may score only some `rows` | `format`, kernels, optional `rows` |
| `drafter` | speculative decoding: `kind` `ngram` (no weights), `eagle3`, `mtp` (a model's own heads), `draft-model` (with its own `model`) | `kind`, `k`, `weights`, `bytes` |
| `pooling` | an embedder's pooling | `method`, `normalize`, `dims` |

`model.kind` (`dense-decoder`, `moe-decoder`, `encoder-pooling`, …), `attention.kind` (`mha`,
`gqa`, `mqa`, `sliding`, `linear`, …), `mlp.kind` (`swiglu`, `gelu`, `moe` with `experts`,
`active`, `shared_experts`, `router`) and `model.tasks` (`chat`, `embed`, `rerank`,
`moderation`) are open strings. Hybrid attention is several layer groups; a mixture of experts is
`mlp.kind: "moe"`. The [`examples/`](examples) folder holds a MoE model, a hybrid-attention model,
an embedder and a reranker; the engine's tests validate them against the schema.

## Versioning

**Readers must ignore unknown fields and unknown `role` and `kind` values** (a console draws an
unknown module as a generic box). Adding a field, a role or a kind is a minor version (`1.1`);
removing one or changing a meaning is a major one (`2.0`), served beside the previous major for
at least one release.
