//! The two blocks that touch the KV cache: [`rope_and_store`] writes it, [`attention`] reads it.
//! Re-exported by [`blocks`](super), so families name them `blocks::rope_and_store` and
//! `blocks::attention`.

use cuda_core::DeviceBuffer;
use torclm_gpu::Gpu;
use torclm_kernels::registry::{AttentionP, Kernels};
use torclm_kernels::{Bf16, Strided};

use super::{holds, product, shape_error};
use crate::{DeviceBatch, LayerKv, LayerKvMut, ModelError, ModelShape};

// ---- rope_and_store ------------------------------------------------------------------------

/// Sizes of the buffers `rope_and_store` touches, in values.
#[derive(Debug, Clone, Copy)]
pub struct RopeLens {
    /// `q` and `q_out`.
    pub q: usize,
    /// `k`.
    pub k: usize,
    /// `v`, whose rows are where [`check_rope_and_store`]'s `v_at` says.
    pub v: usize,
    /// Each cache buffer.
    pub cache: usize,
    /// The angle table: `shape.max_positions` rows of `head_dim` values.
    pub table: usize,
    /// The rows of the uploaded positions.
    pub positions: usize,
}

/// `rows` tokens of `shape.heads` query heads and `shape.kv_heads` key/value heads, stored in a
/// pool of `capacity` slots, rotated by a table of the model's `shape.max_positions` positions;
/// the values' rows of `kv_heads * head_dim` are read from `v` at `v_at`.
pub fn check_rope_and_store(
    shape: &ModelShape,
    rows: usize,
    capacity: usize,
    lens: RopeLens,
    v_at: Strided,
) -> Result<(), ModelError> {
    const B: &str = "rope_and_store";
    if lens.positions != rows {
        return Err(shape_error(
            B,
            format!(
                "{} positions uploaded for a step of {rows} rows (was `upload_batch` called?)",
                lens.positions
            ),
        ));
    }
    let kv_width = product(B, shape.kv_heads, shape.head_dim)?;
    holds(
        B,
        "q",
        lens.q,
        product(B, rows, shape.heads * shape.head_dim)?,
    )?;
    holds(B, "k", lens.k, product(B, rows, kv_width)?)?;
    v_at.check(kv_width)
        .map_err(|detail| shape_error(B, detail))?;
    let v_needed = v_at
        .needed(rows, kv_width)
        .ok_or_else(|| shape_error(B, format!("{rows} rows of v at {v_at:?} overflow")))?;
    holds(B, "v", lens.v, v_needed)?;
    holds(B, "cache", lens.cache, product(B, capacity, kv_width)?)?;
    holds(
        B,
        "table",
        lens.table,
        product(B, shape.max_positions, shape.head_dim)?,
    )
}

/// Refuses a batch uploaded for a pool of `uploaded` slots used with a cache of `capacity`.
fn same_pool(block: &'static str, uploaded: usize, capacity: usize) -> Result<(), ModelError> {
    if uploaded != capacity {
        return Err(shape_error(
            block,
            format!(
                "the batch was uploaded for a pool of {uploaded} slots, the cache holds {capacity}"
            ),
        ));
    }
    Ok(())
}

/// Rotates the queries and keys by their positions and writes the keys (rotated) and values
/// into the layer's cache, each row at its slot of the pool (its request's block table). The
/// values are read where they are (`v_at`: inside the fused q/k/v output). The
/// batch is the step's [`DeviceBatch`]: its checked `RopeRows` are the only way positions and
/// slots reach the kernel, and what is inside the batch is no concern of the model family.
#[allow(clippy::too_many_arguments)]
pub fn rope_and_store(
    gpu: &Gpu,
    kernels: &Kernels,
    shape: &ModelShape,
    rows: usize,
    q: &DeviceBuffer<Bf16>,
    k: &DeviceBuffer<Bf16>,
    (v, v_at): (&DeviceBuffer<Bf16>, Strided),
    batch: &DeviceBatch,
    table: &DeviceBuffer<Bf16>,
    q_out: &mut DeviceBuffer<Bf16>,
    cache: LayerKvMut<'_>,
) -> Result<(), ModelError> {
    let LayerKvMut {
        k: k_cache,
        v: v_cache,
        capacity,
    } = cache;
    let rope_rows = batch.rope_rows()?;
    let lens = RopeLens {
        positions: rope_rows.len(),
        q: q.len().min(q_out.len()),
        k: k.len(),
        v: v.len(),
        cache: k_cache.len().min(v_cache.len()),
        table: table.len(),
    };
    check_rope_and_store(shape, rows, capacity, lens, v_at)?;
    same_pool("rope_and_store", rope_rows.slot_capacity(), capacity)?;
    Ok(kernels.rope.apply_and_store(
        gpu.stream(),
        q,
        k,
        (v, v_at),
        rope_rows,
        table,
        rows,
        shape.heads,
        shape.kv_heads,
        shape.head_dim,
        q_out,
        k_cache,
        v_cache,
    )?)
}

// ---- attention -----------------------------------------------------------------------------

/// `rows` queries of `shape.heads` heads against a pool of `capacity` slots.
pub fn check_attention(
    shape: &ModelShape,
    rows: usize,
    capacity: usize,
    q_len: usize,
    cache_len: usize,
    positions_len: usize,
    out_len: usize,
) -> Result<(), ModelError> {
    const B: &str = "attention";
    if positions_len != rows {
        return Err(shape_error(
            B,
            format!(
                "{positions_len} positions on the device for a step of {rows} rows (was `upload_batch` called?)"
            ),
        ));
    }
    let q_values = product(B, rows, shape.heads * shape.head_dim)?;
    holds(B, "q", q_len, q_values)?;
    holds(B, "out", out_len, q_values)?;
    holds(
        B,
        "cache",
        cache_len,
        product(B, capacity, shape.kv_heads * shape.head_dim)?,
    )
}

/// Causal grouped-query attention of each row against its request's positions up to its own,
/// read through its block table, with the softmax scale `1 / sqrt(head_dim)`. The rows' keys
/// and values must be stored already (`rope_and_store`).
///
/// **The kernel is chosen by row kind and precision, never by row count.** Decode rows go to the
/// split-K decode attention (`attention_decode`); prompt rows to the tensor-core prefill attention
/// (`attention_prefill_mma`, weights rounded to BF16) under [`AttentionP::Bf16`], the default, or
/// to the tiled FP32 prefill attention (`attention_prefill`) under [`AttentionP::F32`]
/// (`--exact`): two launches over disjoint rows of `out`. Each kernel's arithmetic for a row
/// depends only on the row's position and keys (tiles and splits are aligned to absolute
/// positions), so a row gets the same bits whatever chunk or batch it came in. The reference
/// kernel (`attention_reference`) is off the serving path.
#[allow(clippy::too_many_arguments)]
pub fn attention(
    gpu: &Gpu,
    kernels: &Kernels,
    shape: &ModelShape,
    rows: usize,
    q: &DeviceBuffer<Bf16>,
    cache: LayerKv<'_>,
    batch: &DeviceBatch,
    out: &mut DeviceBuffer<Bf16>,
) -> Result<(), ModelError> {
    let LayerKv {
        k: k_cache,
        v: v_cache,
        capacity,
    } = cache;
    let paged = batch.paged_rows()?;
    check_attention(
        shape,
        rows,
        capacity,
        q.len(),
        k_cache.len().min(v_cache.len()),
        paged.len(),
        out.len(),
    )?;
    same_pool(
        "attention",
        paged.pool_blocks().saturating_mul(torclm_cache::BLOCK_SIZE),
        capacity,
    )?;
    let scale = (1.0 / (shape.head_dim as f64).sqrt()) as f32;
    let (decode, prompt) = (batch.decode_rows()?, batch.prompt_rows()?);
    if decode.len() + prompt.len() != rows {
        return Err(shape_error(
            "attention",
            format!(
                "{} decode and {} prompt rows uploaded for a step of {rows} rows",
                decode.len(),
                prompt.len()
            ),
        ));
    }
    if !decode.is_empty() {
        let mut scratch = batch.decode_scratch()?;
        kernels.attention_decode.attention(
            gpu.stream(),
            q,
            k_cache,
            v_cache,
            paged,
            decode,
            shape.heads,
            shape.kv_heads,
            shape.head_dim,
            scale,
            &mut scratch,
            out,
        )?;
    }
    if !prompt.is_empty() {
        let s = gpu.stream();
        let (heads, kv_heads, hd) = (shape.heads, shape.kv_heads, shape.head_dim);
        match kernels.attention_p {
            AttentionP::Bf16 => kernels.attention_prefill_mma.attention(
                s, q, k_cache, v_cache, paged, prompt, heads, kv_heads, hd, scale, out,
            )?,
            AttentionP::F32 => kernels.attention_prefill.attention(
                s, q, k_cache, v_cache, paged, prompt, heads, kv_heads, hd, scale, out,
            )?,
        }
    }
    Ok(())
}
