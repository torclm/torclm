"""Attention with the rounding points of TorcLM's tensor-core prompt attention, for transformers.

`torclm_bf16p` is an attention function for `attn_implementation`: the reference for the engine's
default mode (`precision attention_p=bf16`), where the prompt rows' attention runs on
`attention_prefill_mma_flash` with the softmax weights rounded to BF16. It computes what that
kernel computes, with the same rounding points, in plain PyTorch:

Prompt rows (a call with more than one query row, as a prefill is):
  1. Scores: `q . k` of the BF16 queries and keys, products exact and sums in FP32 (the kernel's
     MMAs accumulate in FP32; the order of the sum differs, an FP32-level difference), then
     `* scaling` in FP32. Causal: a query at absolute position p sees keys 0..p.
  2. Key tiles of 64 at absolute positions (keys 0-63, 64-127, ...), as the kernel walks them.
     The running maximum after tile t is the maximum of the row's visible scores in tiles 0..t
     (FP32; it never decreases).
  3. Each weight `p = exp(s - m_t)` in FP32, against the running maximum of its own tile t, then
     rounded to BF16 (round to nearest, ties to even): the one rounding the kernel adds.
  4. The weighted sum takes the BF16 weights, the weight sum takes the FP32 ones; both are
     brought to the final maximum by `exp(m_t - m_final)` in FP32 (the kernel multiplies by the
     product of its per-tile rescales, `exp(m_old - m_new)`; the same factor, rounded otherwise),
     products and sums in FP32.
  5. The output `o / l` in FP32, rounded to BF16 once.

One-row calls (a decode step with the KV cache) are the engine's decode rows, which keep FP32
weights (`attention_decode_split`): scores and softmax in FP32, the weighted sum of the FP32
weights in FP32, the output rounded to BF16 once.

Batch of one, no dropout, no sliding window, no padding (what `generate.py` runs); the mask is
taken from the shapes (the query rows are the last of the keys), so `attention_mask` is not read.
"""
import torch

KEY_TILE = 64
# Query rows computed at once: bounds the FP32 score block (heads x rows x keys) at long contexts.
ROW_BLOCK = 64


def _scores(q, k, scaling):
    """FP32 scores [heads, rows, keys] of BF16 q [heads, rows, d] and k [heads, keys, d]."""
    return torch.matmul(q.float(), k.float().transpose(-1, -2)) * scaling


def bf16p_attention(module, query, key, value, attention_mask, scaling, dropout=0.0, **kwargs):
    """transformers' attention interface: query [1, heads, rows, d], key and value
    [1, kv_heads, keys, d] (BF16), returns ([1, rows, heads, d] BF16, None)."""
    assert query.shape[0] == 1, "batch of one only"
    assert dropout == 0.0 and kwargs.get("sliding_window") is None
    heads, rows, dim = query.shape[1], query.shape[2], query.shape[3]
    keys = key.shape[2]
    groups = heads // key.shape[1]
    q = query[0]
    k = key[0].repeat_interleave(groups, dim=0)
    v = value[0].repeat_interleave(groups, dim=0).float()
    first = keys - rows  # absolute position of the first query row
    out = torch.empty(heads, rows, dim, dtype=torch.float32, device=query.device)
    for r0 in range(0, rows, ROW_BLOCK):
        r1 = min(rows, r0 + ROW_BLOCK)
        seen = first + r1  # keys any row of the block sees
        s = _scores(q[:, r0:r1], k[:, :seen], scaling)
        pos = torch.arange(first + r0, first + r1, device=q.device)[:, None]
        visible = torch.arange(seen, device=q.device)[None, :] <= pos
        s = s.masked_fill(~visible, float("-inf"))
        if rows == 1:
            p = torch.softmax(s, dim=-1)  # FP32 weights, normalised: the decode kernel's maths
            out[:, r0:r1] = torch.matmul(p, v[:, :seen])
            continue
        tiles = -(-seen // KEY_TILE)
        padded = torch.nn.functional.pad(s, (0, tiles * KEY_TILE - seen), value=float("-inf"))
        tile_max = padded.view(heads, r1 - r0, tiles, KEY_TILE).amax(dim=-1)
        running = torch.cummax(tile_max, dim=-1).values  # m_t, FP32
        m_t = running.repeat_interleave(KEY_TILE, dim=-1)[..., :seen]
        p = torch.exp(s - m_t)  # FP32, 0 for a masked key (tile 0 always holds key 0)
        p16 = p.to(torch.bfloat16).float()  # the kernel's rounding point
        factor = torch.exp(running - running[..., -1:]).repeat_interleave(KEY_TILE, dim=-1)
        factor = factor[..., :seen]
        o = torch.matmul(p16 * factor, v[:, :seen])
        l = (p * factor).sum(dim=-1, keepdim=True)
        out[:, r0:r1] = o / l
    return out.to(torch.bfloat16).transpose(0, 1).unsqueeze(0).contiguous(), None


def register():
    """Makes `attn_implementation="torclm_bf16p"` available to transformers."""
    from transformers import AttentionInterface
    AttentionInterface.register("torclm_bf16p", bf16p_attention)
