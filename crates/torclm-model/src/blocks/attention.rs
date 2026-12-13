//! The two blocks that touch the KV cache: [`qk_norm_rope_and_store`] writes it, [`attention`]
//! reads it. Re-exported by [`blocks`](super), so families name them
//! `blocks::qk_norm_rope_and_store` and `blocks::attention`.

use cuda_core::DeviceBuffer;
use torclm_gpu::Gpu;
use torclm_kernels::Bf16;
use torclm_kernels::kv_fp8::{KvFp8, KvFp8Mut};
use torclm_kernels::qk_norm_rope::QkvAt;
use torclm_kernels::registry::{AttentionP, Kernels};

use super::{holds, product, shape_error};
use crate::state::{KvView, KvViewMut};
use crate::{DeviceBatch, LayerKv, LayerKvMut, ModelError, ModelShape};

/// The refusal of prompt rows on an FP8 pool, whose prompt attention comes with 0.4.0's K4: nothing
/// is launched, the decode rows of the step included.
fn no_fp8_prompt_attention(prompt_rows: usize) -> ModelError {
    shape_error(
        "attention",
        format!(
            "{prompt_rows} prompt rows on an FP8 KV cache; this build has no FP8 prompt attention \
             yet"
        ),
    )
}

// ---- qk_norm_rope_and_store ----------------------------------------------------------------

/// Sizes of the buffers `qk_norm_rope_and_store` touches, in values.
#[derive(Debug, Clone, Copy)]
pub struct RopeLens {
    /// The fused q/k/v projection's output, read where [`check_qk_norm_rope_and_store`]'s layout
    /// says.
    pub qkv: usize,
    /// The shorter of the two per-head norm weights (queries' and keys').
    pub norm_weight: usize,
    /// The rotated queries' output.
    pub q_out: usize,
    /// Each cache buffer.
    pub cache: usize,
    /// The angle table: `shape.max_positions` rows of `head_dim` values.
    pub table: usize,
    /// The rows of the uploaded positions.
    pub positions: usize,
}

/// `rows` tokens of `shape.heads` query heads and `shape.kv_heads` key/value heads read from the
/// fused q/k/v output at `at`, stored in a pool of `capacity` slots, rotated by a table of the
/// model's `shape.max_positions` positions.
pub fn check_qk_norm_rope_and_store(
    shape: &ModelShape,
    rows: usize,
    capacity: usize,
    lens: RopeLens,
    at: QkvAt,
) -> Result<(), ModelError> {
    const B: &str = "qk_norm_rope_and_store";
    if lens.positions != rows {
        return Err(shape_error(
            B,
            format!(
                "{} positions uploaded for a step of {rows} rows (was `upload_batch` called?)",
                lens.positions
            ),
        ));
    }
    let q_width = product(B, shape.heads, shape.head_dim)?;
    let kv_width = product(B, shape.kv_heads, shape.head_dim)?;
    let mut qkv_needed = 0;
    for (view, width) in at.views().into_iter().zip([q_width, kv_width, kv_width]) {
        view.check(width).map_err(|detail| shape_error(B, detail))?;
        let needed = view
            .needed(rows, width)
            .ok_or_else(|| shape_error(B, format!("{rows} rows at {at:?} overflow")))?;
        qkv_needed = qkv_needed.max(needed);
    }
    holds(B, "qkv", lens.qkv, qkv_needed)?;
    holds(B, "norm weight", lens.norm_weight, shape.head_dim)?;
    holds(B, "q_out", lens.q_out, product(B, rows, q_width)?)?;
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

/// The per-head RMSNorm of the queries (`q_norm`) and keys (`k_norm`), read where they are in
/// the fused q/k/v output (`at`), their rotation by the rows' positions, and the write of the keys
/// (rotated) and values into the layer's cache, each row at its slot of the pool (its request's
/// block table); the rotated queries go to `q_out`, where attention reads them. One kernel
/// (`qk_norm_rope_store`), with the bits of the two norms and the rotation it replaces; on an FP8
/// pool, `qk_norm_rope_store_fp8`, which stores each key and value head as the codes and scale of
/// the BF16 row the other would store. The batch is the step's [`DeviceBatch`]: its checked
/// `RopeRows` are the only way positions and slots reach the kernel, and what is inside the batch
/// is no concern of the model family.
#[allow(clippy::too_many_arguments)]
pub fn qk_norm_rope_and_store(
    gpu: &Gpu,
    kernels: &Kernels,
    shape: &ModelShape,
    rows: usize,
    (qkv, at): (&DeviceBuffer<Bf16>, QkvAt),
    (q_norm, k_norm): (&DeviceBuffer<Bf16>, &DeviceBuffer<Bf16>),
    eps: f32,
    batch: &DeviceBatch,
    table: &DeviceBuffer<Bf16>,
    q_out: &mut DeviceBuffer<Bf16>,
    cache: LayerKvMut<'_>,
) -> Result<(), ModelError> {
    let LayerKvMut { view, capacity } = cache;
    let rope_rows = batch.rope_rows()?;
    let cache_len = match &view {
        KvViewMut::Bf16 { k, v } => k.len().min(v.len()),
        KvViewMut::Fp8 { k, v, .. } => k.len().min(v.len()),
    };
    let lens = RopeLens {
        positions: rope_rows.len(),
        qkv: qkv.len(),
        norm_weight: q_norm.len().min(k_norm.len()),
        q_out: q_out.len(),
        cache: cache_len,
        table: table.len(),
    };
    check_qk_norm_rope_and_store(shape, rows, capacity, lens, at)?;
    same_pool(
        "qk_norm_rope_and_store",
        rope_rows.slot_capacity(),
        capacity,
    )?;
    let s = gpu.stream();
    let dims = (shape.heads, shape.kv_heads, shape.head_dim);
    let qk = &kernels.qk_norm_rope;
    match view {
        KvViewMut::Bf16 { k, v } => Ok(qk.norm_rope_and_store(
            s,
            (qkv, at),
            (q_norm, k_norm),
            rope_rows,
            table,
            rows,
            dims,
            eps,
            q_out,
            k,
            v,
        )?),
        KvViewMut::Fp8 {
            k,
            k_scales,
            v,
            v_scales,
        } => Ok(qk.norm_rope_and_store_fp8(
            s,
            (qkv, at),
            (q_norm, k_norm),
            rope_rows,
            table,
            rows,
            dims,
            eps,
            q_out,
            KvFp8Mut {
                k,
                k_scales,
                v,
                v_scales,
            },
        )?),
    }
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
/// and values must be stored already (`qk_norm_rope_and_store`).
///
/// **The kernel is chosen by row kind and precision, never by row count.** Decode rows go to the
/// split-K decode attention (`attention_decode`); prompt rows to the tensor-core prefill attention
/// (`attention_prefill_mma`, weights rounded to BF16) under [`AttentionP::Bf16`], the default, or
/// to the tiled FP32 prefill attention (`attention_prefill`) under [`AttentionP::F32`]
/// (`--exact`): two launches over disjoint rows of `out`. Each kernel's arithmetic for a row
/// depends only on the row's position and keys (tiles and splits are aligned to absolute
/// positions), so a row gets the same bits whatever chunk or batch it came in. The reference
/// kernel (`attention_reference`) is off the serving path.
///
/// **On an FP8 pool** decode rows go to `attention_decode_split_fp8` (then the same merge), which
/// gives the BF16 kernel's bits on the dequantized pool. Prompt rows are refused until the FP8
/// prompt attention exists (0.4.0 K4), before anything is launched, the step's decode rows
/// included.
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
    let LayerKv { view, capacity } = cache;
    let cache_len = match &view {
        KvView::Bf16 { k, v } => k.len().min(v.len()),
        KvView::Fp8 { k, v, .. } => k.len().min(v.len()),
    };
    let paged = batch.paged_rows()?;
    check_attention(
        shape,
        rows,
        capacity,
        q.len(),
        cache_len,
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
    let (heads, kv_heads, hd) = (shape.heads, shape.kv_heads, shape.head_dim);
    let s = gpu.stream();
    match view {
        KvView::Bf16 {
            k: k_cache,
            v: v_cache,
        } => {
            if !decode.is_empty() {
                let mut scratch = batch.decode_scratch()?;
                kernels.attention_decode.attention(
                    s,
                    q,
                    k_cache,
                    v_cache,
                    paged,
                    decode,
                    heads,
                    kv_heads,
                    hd,
                    scale,
                    &mut scratch,
                    out,
                )?;
            }
            if !prompt.is_empty() {
                match kernels.attention_p {
                    AttentionP::Bf16 => kernels.attention_prefill_mma.attention(
                        s, q, k_cache, v_cache, paged, prompt, heads, kv_heads, hd, scale, out,
                    )?,
                    AttentionP::F32 => kernels.attention_prefill.attention(
                        s, q, k_cache, v_cache, paged, prompt, heads, kv_heads, hd, scale, out,
                    )?,
                }
            }
        }
        KvView::Fp8 {
            k,
            k_scales,
            v,
            v_scales,
        } => {
            // Refused before the decode rows launch, so a refused step changes nothing.
            if !prompt.is_empty() {
                return Err(no_fp8_prompt_attention(prompt.len()));
            }
            if !decode.is_empty() {
                let mut scratch = batch.decode_scratch()?;
                let cache = KvFp8 {
                    k,
                    k_scales,
                    v,
                    v_scales,
                };
                kernels.attention_decode.attention_fp8(
                    s,
                    q,
                    cache,
                    paged,
                    decode,
                    heads,
                    kv_heads,
                    hd,
                    scale,
                    &mut scratch,
                    out,
                )?;
            }
        }
    }
    Ok(())
}
