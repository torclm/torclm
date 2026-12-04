//! The shared building blocks of a forward pass: thin, safe calls into the kernels.
//!
//! A family's forward pass is a page of these calls. Each block takes the device, the kernels
//! and explicit buffers (so a family borrows disjoint fields of the workspace freely), checks
//! that the buffers fit the sizes it was given, and launches. The check is a pure function,
//! `check_<block>`, so every refusal is tested on the CPU; a failure is
//! [`ModelError::Shape`] naming the block and the buffer, never a launch that half-works.
//!
//! Everything is asynchronous on the GPU's one stream. Buffers are BF16, weights are
//! `[out][in]` row-major.
//!
//! **Decode or prefill is chosen in one place: [`linear`].** One row goes to the decode GEMV
//! (the reference kernel, about 95% of the streaming ceiling), more rows to the tensor-core
//! GEMM; under `LinearRoute::MmaAlways` (the reproducible mode) every row goes to the GEMM.
//! The other blocks do not care how many rows they get.
//!
//! **What a family's shapes must allow:** the tensor-core GEMM takes `k` (the input width of a
//! projection) only as a multiple of 32, and the GEMV as a multiple of 8. [`check_linear`] checks
//! the GEMV's 8, because it is a pure function of the sizes and does not know the route; a `k`
//! that is a multiple of 8 but not of 32 is refused by the GEMM at launch (`KernelLaunch`) for
//! every multi-row call, and for every call under `LinearRoute::MmaAlways`. A family whose hidden
//! or intermediate size is not a multiple of 32 cannot run prompts until a kernel takes it.

use cuda_core::DeviceBuffer;
use torclm_gpu::Gpu;
use torclm_kernels::Bf16;
use torclm_kernels::registry::{Kernels, LinearRoute};

use crate::{DeviceBatch, LayerKv, LayerKvMut, MAX_LOGIT_ROWS, ModelError, ModelShape};

fn shape_error(block: &'static str, detail: String) -> ModelError {
    ModelError::Shape { block, detail }
}

/// `a * b`, refused rather than wrapped when it overflows.
fn product(block: &'static str, a: usize, b: usize) -> Result<usize, ModelError> {
    a.checked_mul(b)
        .ok_or_else(|| shape_error(block, format!("{a} x {b} values overflow")))
}

/// Refuses a buffer `what` holding `have` values when `needed` are required.
fn holds(block: &'static str, what: &str, have: usize, needed: usize) -> Result<(), ModelError> {
    if have < needed {
        return Err(shape_error(
            block,
            format!("{what} has {have} values, needs {needed}"),
        ));
    }
    Ok(())
}

// ---- embed ---------------------------------------------------------------------------------

/// `ids` rows of a `[vocab][width]` table into `out`.
pub fn check_embed(
    rows: usize,
    ids: usize,
    vocab: usize,
    width: usize,
    table_len: usize,
    out_len: usize,
) -> Result<(), ModelError> {
    if ids != rows {
        return Err(shape_error(
            "embed",
            format!(
                "{ids} ids on the device for a step of {rows} rows (was `upload_batch` called?)"
            ),
        ));
    }
    holds("embed", "table", table_len, product("embed", vocab, width)?)?;
    holds("embed", "out", out_len, product("embed", ids, width)?)
}

/// Gathers the embedding of each id into a row of `out`. Ids at or past `vocab` write nothing:
/// the batch refuses them first (`Workspace::upload_batch`), the kernel checks again.
#[allow(clippy::too_many_arguments)]
pub fn embed(
    gpu: &Gpu,
    kernels: &Kernels,
    table: &DeviceBuffer<Bf16>,
    vocab: usize,
    width: usize,
    rows: usize,
    ids: &DeviceBuffer<u32>,
    out: &mut DeviceBuffer<Bf16>,
) -> Result<(), ModelError> {
    check_embed(rows, ids.len(), vocab, width, table.len(), out.len())?;
    Ok(kernels
        .embed
        .gather_rows(gpu.stream(), table, width, vocab, ids, out)?)
}

// ---- rms_norm ------------------------------------------------------------------------------

/// `rows` rows of `width` values, scaled by a `width`-long weight.
pub fn check_rms_norm(
    rows: usize,
    width: usize,
    x_len: usize,
    weight_len: usize,
    out_len: usize,
) -> Result<(), ModelError> {
    let values = product("rms_norm", rows, width)?;
    holds("rms_norm", "x", x_len, values)?;
    holds("rms_norm", "weight", weight_len, width)?;
    holds("rms_norm", "out", out_len, values)
}

/// RMSNorm of each of `rows` rows of `width` values. For a per-head norm, pass `rows * heads`
/// rows of `head_dim`.
#[allow(clippy::too_many_arguments)]
pub fn rms_norm(
    gpu: &Gpu,
    kernels: &Kernels,
    x: &DeviceBuffer<Bf16>,
    weight: &DeviceBuffer<Bf16>,
    rows: usize,
    width: usize,
    eps: f32,
    out: &mut DeviceBuffer<Bf16>,
) -> Result<(), ModelError> {
    check_rms_norm(rows, width, x.len(), weight.len(), out.len())?;
    Ok(kernels
        .rmsnorm
        .rmsnorm(gpu.stream(), x, weight, out, rows, width, eps)?)
}

// ---- linear --------------------------------------------------------------------------------

/// `y = x . w^T` for `rows` rows of `k` values and a `[n][k]` weight; `k` a multiple of 8 (the
/// kernels read 16-byte words).
pub fn check_linear(
    rows: usize,
    n: usize,
    k: usize,
    x_len: usize,
    w_len: usize,
    y_len: usize,
) -> Result<(), ModelError> {
    if k == 0 || !k.is_multiple_of(8) {
        return Err(shape_error(
            "linear",
            format!("k is {k}; it must be a non-zero multiple of 8"),
        ));
    }
    holds("linear", "x", x_len, product("linear", rows, k)?)?;
    holds("linear", "w", w_len, product("linear", n, k)?)?;
    holds("linear", "y", y_len, product("linear", rows, n)?)
}

/// The kernel [`linear`] runs for `rows` rows under `route`.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum LinearKernel {
    /// The decode GEMV (`gemv_reference`).
    Gemv,
    /// The tensor-core GEMM (`gemm_mma`), which needs `k` a multiple of 32.
    Mma,
}

/// One row under [`LinearRoute::GemvForOneRow`] runs on the decode GEMV; everything else on the
/// tensor-core GEMM.
pub fn linear_kernel(rows: usize, route: LinearRoute) -> LinearKernel {
    match (rows, route) {
        (1, LinearRoute::GemvForOneRow) => LinearKernel::Gemv,
        _ => LinearKernel::Mma,
    }
}

/// `y[r][j] = sum_i x[r][i] * w[j][i]`, rounded once to BF16, for each of `rows` rows, on the
/// kernel [`linear_kernel`] picks for `kernels.linear_route`: this is where prefill and decode
/// part. The tensor-core GEMM refuses a `k` that is not a multiple of 32 (`KernelLaunch`).
#[allow(clippy::too_many_arguments)]
pub fn linear(
    gpu: &Gpu,
    kernels: &Kernels,
    x: &DeviceBuffer<Bf16>,
    w: &DeviceBuffer<Bf16>,
    rows: usize,
    n: usize,
    k: usize,
    y: &mut DeviceBuffer<Bf16>,
) -> Result<(), ModelError> {
    check_linear(rows, n, k, x.len(), w.len(), y.len())?;
    match linear_kernel(rows, kernels.linear_route) {
        LinearKernel::Gemv => kernels.gemv.reference(gpu.stream(), x, w, n, k, y)?,
        LinearKernel::Mma => kernels
            .gemm_mma
            .matmul_t(gpu.stream(), x, w, rows, n, k, y)?,
    }
    Ok(())
}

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

// ---- swiglu and add ------------------------------------------------------------------------

/// `n` values from each of two inputs into an output.
fn check_elementwise(
    block: &'static str,
    n: usize,
    (a_name, a_len): (&str, usize),
    (b_name, b_len): (&str, usize),
    out_len: usize,
) -> Result<(), ModelError> {
    holds(block, a_name, a_len, n)?;
    holds(block, b_name, b_len, n)?;
    holds(block, "out", out_len, n)
}

/// The sizes `swiglu` needs.
pub fn check_swiglu(
    n: usize,
    gate_len: usize,
    up_len: usize,
    out_len: usize,
) -> Result<(), ModelError> {
    check_elementwise("swiglu", n, ("gate", gate_len), ("up", up_len), out_len)
}

/// `out = round(round(silu(gate)) * up)` for the first `n` values.
pub fn swiglu(
    gpu: &Gpu,
    kernels: &Kernels,
    gate: &DeviceBuffer<Bf16>,
    up: &DeviceBuffer<Bf16>,
    n: usize,
    out: &mut DeviceBuffer<Bf16>,
) -> Result<(), ModelError> {
    check_swiglu(n, gate.len(), up.len(), out.len())?;
    Ok(kernels.swiglu.swiglu(gpu.stream(), gate, up, out, n)?)
}

/// The sizes `add` needs.
pub fn check_add(n: usize, a_len: usize, b_len: usize, out_len: usize) -> Result<(), ModelError> {
    check_elementwise("add", n, ("a", a_len), ("b", b_len), out_len)
}

/// `out = round(a + b)` for the first `n` values (a residual add; `out` is the other stream).
pub fn add(
    gpu: &Gpu,
    kernels: &Kernels,
    a: &DeviceBuffer<Bf16>,
    b: &DeviceBuffer<Bf16>,
    n: usize,
    out: &mut DeviceBuffer<Bf16>,
) -> Result<(), ModelError> {
    check_add(n, a.len(), b.len(), out.len())?;
    Ok(kernels.add.add(gpu.stream(), a, b, out, n)?)
}

// ---- logits --------------------------------------------------------------------------------

/// Picking `logit_rows` out of `rows` rows of `width` values.
pub fn check_gather_logit_rows(
    rows: usize,
    width: usize,
    logit_rows: &[usize],
    src_len: usize,
    out_len: usize,
) -> Result<(), ModelError> {
    const B: &str = "gather_logit_rows";
    if logit_rows.len() > MAX_LOGIT_ROWS {
        return Err(shape_error(
            B,
            format!("{} logit rows; at most {MAX_LOGIT_ROWS}", logit_rows.len()),
        ));
    }
    if let Some(row) = logit_rows.iter().find(|&&r| r >= rows) {
        return Err(shape_error(
            B,
            format!("logit row {row} asked for, but the step has {rows} rows"),
        ));
    }
    holds(B, "src", src_len, product(B, rows, width)?)?;
    holds(B, "out", out_len, product(B, logit_rows.len(), width)?)
}

/// Copies the rows `logit_rows` of `src` (`rows` rows of `width`) into the first rows of `out`,
/// in that order. It is the embedding gather over row numbers: no kernel of its own.
///
/// This is the first step of the head: gather the logit rows, apply the final norm to those
/// rows, then [`lm_head`] into `ws.logits`. RMSNorm is per row, so gathering first gives the
/// same bits as norming every row first, for far less work on a prefill. Rows of the logits
/// follow `batch.logit_rows()` (a row asked for twice is computed twice: harmless).
#[allow(clippy::too_many_arguments)]
pub fn gather_logit_rows(
    gpu: &Gpu,
    kernels: &Kernels,
    src: &DeviceBuffer<Bf16>,
    rows: usize,
    width: usize,
    logit_rows: &[usize],
    out: &mut DeviceBuffer<Bf16>,
) -> Result<(), ModelError> {
    check_gather_logit_rows(rows, width, logit_rows, src.len(), out.len())?;
    if logit_rows.is_empty() {
        return Ok(());
    }
    // Each index is below `rows` <= the step's rows, so it fits 32 bits.
    let indices: Vec<u32> = logit_rows.iter().map(|&r| r as u32).collect();
    let indices = DeviceBuffer::from_host(gpu.stream(), &indices)
        .map_err(torclm_gpu::GpuError::driver("uploading the logit rows"))?;
    Ok(kernels
        .embed
        .gather_rows(gpu.stream(), src, width, rows, &indices, out)?)
}

/// `rows` rows of `hidden` values through a `[vocab][hidden]` projection into `rows` rows of
/// logits: [`check_linear`] with the output's name.
pub fn check_lm_head(
    rows: usize,
    hidden: usize,
    vocab: usize,
    x_len: usize,
    w_len: usize,
    logits_len: usize,
) -> Result<(), ModelError> {
    if rows > MAX_LOGIT_ROWS {
        return Err(shape_error(
            "lm_head",
            format!("{rows} rows; at most {MAX_LOGIT_ROWS}"),
        ));
    }
    check_linear(rows, vocab, hidden, x_len, w_len, logits_len).map_err(|e| match e {
        ModelError::Shape { detail, .. } => shape_error("lm_head", detail),
        other => other,
    })
}

/// The logits of `rows` gathered rows: [`linear`] over the `lm_head` weight, so a single row
/// decodes with the GEMV.
#[allow(clippy::too_many_arguments)]
pub fn lm_head(
    gpu: &Gpu,
    kernels: &Kernels,
    x: &DeviceBuffer<Bf16>,
    w: &DeviceBuffer<Bf16>,
    rows: usize,
    hidden: usize,
    vocab: usize,
    logits: &mut DeviceBuffer<Bf16>,
) -> Result<(), ModelError> {
    check_lm_head(rows, hidden, vocab, x.len(), w.len(), logits.len())?;
    if rows == 0 {
        return Ok(());
    }
    linear(gpu, kernels, x, w, rows, vocab, hidden, logits)
}
