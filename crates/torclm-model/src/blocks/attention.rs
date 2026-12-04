//! The two blocks that touch the KV cache: [`rope_and_store`] writes it, [`attention`] reads it.
//! Re-exported by [`blocks`](super), so families name them `blocks::rope_and_store` and
//! `blocks::attention`.

use cuda_core::DeviceBuffer;
use torclm_gpu::Gpu;
use torclm_kernels::Bf16;
use torclm_kernels::registry::Kernels;

use super::{holds, product, shape_error};
use crate::{DeviceBatch, LayerKv, LayerKvMut, ModelError, ModelShape};
// ---- rope_and_store ------------------------------------------------------------------------

/// Sizes of the buffers `rope_and_store` touches, in values.
#[derive(Debug, Clone, Copy)]
pub struct RopeLens {
    /// `q` and `q_out`.
    pub q: usize,
    /// `k` and `v`.
    pub kv: usize,
    /// Each cache buffer.
    pub cache: usize,
    /// The angle table.
    pub table: usize,
    /// The rows of the uploaded positions.
    pub positions: usize,
}

/// `rows` tokens of `shape.heads` query heads and `shape.kv_heads` key/value heads, stored in a
/// cache of `capacity` positions.
pub fn check_rope_and_store(
    shape: &ModelShape,
    rows: usize,
    capacity: usize,
    lens: RopeLens,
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
    holds(B, "k and v", lens.kv, product(B, rows, kv_width)?)?;
    holds(B, "cache", lens.cache, product(B, capacity, kv_width)?)?;
    holds(
        B,
        "table",
        lens.table,
        product(B, capacity, shape.head_dim)?,
    )
}

/// Rotates the queries and keys by their positions and writes the keys (rotated) and values
/// into the layer's cache at the batch's positions. The batch is the step's [`DeviceBatch`]:
/// its validated `RopePositions` are the only way positions reach the kernel, and what is
/// inside the batch is no concern of the model family.
#[allow(clippy::too_many_arguments)]
pub fn rope_and_store(
    gpu: &Gpu,
    kernels: &Kernels,
    shape: &ModelShape,
    rows: usize,
    q: &DeviceBuffer<Bf16>,
    k: &DeviceBuffer<Bf16>,
    v: &DeviceBuffer<Bf16>,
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
    let positions = batch.rope_positions()?;
    let lens = RopeLens {
        positions: positions.len(),
        q: q.len().min(q_out.len()),
        kv: k.len().min(v.len()),
        cache: k_cache.len().min(v_cache.len()),
        table: table.len(),
    };
    check_rope_and_store(shape, rows, capacity, lens)?;
    Ok(kernels.rope.apply_and_store(
        gpu.stream(),
        q,
        k,
        v,
        positions,
        table,
        rows,
        shape.heads,
        shape.kv_heads,
        shape.head_dim,
        q_out,
        k_cache,
        v_cache,
        capacity,
    )?)
}

// ---- attention -----------------------------------------------------------------------------

/// `rows` queries of `shape.heads` heads against a cache of `capacity` positions.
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

/// Causal grouped-query attention of each row against the cache positions up to its own, with
/// the softmax scale `1 / sqrt(head_dim)`. The rows' keys and values must be stored already
/// (`rope_and_store`).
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
    let positions = batch.positions();
    check_attention(
        shape,
        rows,
        capacity,
        q.len(),
        k_cache.len().min(v_cache.len()),
        positions.len(),
        out.len(),
    )?;
    let scale = (1.0 / (shape.head_dim as f64).sqrt()) as f32;
    Ok(kernels.attention.attention(
        gpu.stream(),
        q,
        k_cache,
        v_cache,
        positions,
        rows,
        shape.heads,
        shape.kv_heads,
        shape.head_dim,
        capacity,
        scale,
        out,
    )?)
}
