"""The FP8 KV cache of TorcLM 0.4.0 for transformers (`generate.py --kv-cache-dtype fp8`).

The engine writes each new key and value row (one position, one KV head: `head_dim` = 128 values,
after the norm and RoPE) into its pool as e4m3 codes with one FP32 scale, and every attention
read sees those values read back (`fp8_rows.py`: the quantization and the read). Prompt attention
reads the chunk's own rows from the pool too, after they are stored, so a prompt row's attention
already sees its own and its neighbours' rounded keys and values.

`Fp8RoundedCache` is transformers' `DynamicCache` with that one change: `update` rounds the new
rows once (`fp8_rows.round_trip`) and stores the read-back BF16 values, so every attention call
of the forward pass, the prompt's own included, reads what the engine's pool returns. A row is
rounded when it is written, never again: the values stored are the read-back ones, and later
updates only append. Each row is rounded on its own, so a prompt prefilled at once and the same
prompt fed one row at a time (chunked prefill, a prefix-cache hit) store the same bits.
"""
from transformers import DynamicCache

import fp8_rows


class Fp8RoundedCache(DynamicCache):
    """A `DynamicCache` whose new key and value rows are rounded as the engine's FP8 pool rounds
    them, once, when written. Build it with `Fp8RoundedCache(config=model.config)`."""

    def update(self, key_states, value_states, layer_idx, *args, **kwargs):
        if key_states.shape[-1] != fp8_rows.GROUP or value_states.shape[-1] != fp8_rows.GROUP:
            raise ValueError(f"the engine's FP8 pool rounds rows of {fp8_rows.GROUP} values (one "
                             f"KV head): head_dim is {key_states.shape[-1]}")
        return super().update(fp8_rows.round_trip(key_states), fp8_rows.round_trip(value_states),
                              layer_idx, *args, **kwargs)
