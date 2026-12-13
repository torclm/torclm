//! The shared building blocks of a forward pass: thin, safe calls into the kernels.
//!
//! A family's forward pass is a page of these calls. Each block takes the device, the kernels
//! and explicit buffers (so a family borrows disjoint fields of the workspace freely), checks
//! that the buffers fit the sizes it was given, and launches. The check is a pure function,
//! `check_<block>`, so every refusal is tested on the CPU; a failure is
//! [`ModelError::Shape`] naming the block and the buffer, never a launch that half-works.
//!
//! Everything is asynchronous on the GPU's one stream. Buffers are BF16, weights are
//! `[out][in]` row-major: BF16, or for the projections of an FP8 checkpoint e4m3 with a scale
//! grid ([`LinearWeight`]).
//!
//! **Decode or prefill is chosen in one place: [`linear`].** Up to 16 rows (a decode batch) go
//! to the GEMV kernels, which stream the weight at about 95% of the ceiling (one row to the
//! reference GEMV, 2 to 16 to `gemv_rows`, which gives each row the reference's bits), more rows
//! to the tensor-core GEMM; under `LinearRoute::MmaAlways` (the reproducible mode) every row goes
//! to the GEMM. The other blocks do not care how many rows they get.
//!
//! **What a family's shapes must allow:** the tensor-core GEMM takes `k` (the input width of a
//! projection) only as a multiple of 32, and the GEMV as a multiple of 8. [`check_linear`] checks
//! the GEMV's 8, because it is a pure function of the sizes and does not know the route; a `k`
//! that is a multiple of 8 but not of 32 is refused by the GEMM at launch (`KernelLaunch`) for
//! every call of more than 16 rows, and for every call under `LinearRoute::MmaAlways`. A family whose hidden
//! or intermediate size is not a multiple of 32 cannot run prompts until a kernel takes it.

use cuda_core::DeviceBuffer;
use torclm_gpu::Gpu;
use torclm_kernels::Bf16;
use torclm_kernels::gemv::MAX_ROWS as GEMV_MAX_ROWS;
use torclm_kernels::registry::{Kernels, LinearRoute};

use crate::{MAX_LOGIT_ROWS, ModelError};

mod attention;

pub use attention::{
    RopeLens, attention, check_attention, check_fp8_prompt_attention, check_qk_norm_rope_and_store,
    qk_norm_rope_and_store,
};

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

/// RMSNorm of each of `rows` rows of `width` values (the per-head norms of the queries and keys
/// are part of [`qk_norm_rope_and_store`]).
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
    /// The decode GEMV (`gemv_reference`), for one row.
    Gemv,
    /// The decode GEMV over a small batch (`gemv_rows`), for 2 to `gemv::MAX_ROWS` rows.
    GemvRows,
    /// The tensor-core GEMM (`gemm_mma`), which needs `k` a multiple of 32.
    Mma,
}

/// Under [`LinearRoute::GemvForSmallBatches`], one row runs on the decode GEMV, 2 to
/// `gemv::MAX_ROWS` (16) on `gemv_rows`, more on the tensor-core GEMM; under
/// [`LinearRoute::MmaAlways`], every row count on the GEMM.
pub fn linear_kernel(rows: usize, route: LinearRoute) -> LinearKernel {
    match (rows, route) {
        (1, LinearRoute::GemvForSmallBatches) => LinearKernel::Gemv,
        (2..=GEMV_MAX_ROWS, LinearRoute::GemvForSmallBatches) => LinearKernel::GemvRows,
        _ => LinearKernel::Mma,
    }
}

/// A projection's weight as the checkpoint stores it: BF16, or FP8 e4m3 (one byte a value) with
/// its FP32 scale grid (one scale per 128 × 128 block, `[n / 128][k / 128]`, row-major; a fused
/// weight's grid is its members' grids stacked).
#[derive(Clone, Copy)]
pub enum LinearWeight<'a> {
    /// A BF16 `[n][k]` matrix.
    Bf16(&'a DeviceBuffer<Bf16>),
    /// An FP8 `[n][k]` matrix and its grid. The FP8 kernels dequantize each weight to BF16 as
    /// `fp8_dequantize` does, then compute as the BF16 kernel of the same [`LinearKernel`]: the
    /// bits of the BF16 path on the dequantized matrix.
    Fp8 {
        /// The e4m3 values, row-major.
        w: &'a DeviceBuffer<u8>,
        /// The FP32 scale grid.
        scales: &'a DeviceBuffer<f32>,
    },
}

impl LinearWeight<'_> {
    /// Values in the weight buffer (BF16 values or FP8 bytes: one each).
    pub fn len(&self) -> usize {
        match self {
            LinearWeight::Bf16(w) => w.len(),
            LinearWeight::Fp8 { w, .. } => w.len(),
        }
    }

    /// True when the buffer holds no value.
    pub fn is_empty(&self) -> bool {
        self.len() == 0
    }

    /// True for FP8 weights.
    pub fn is_fp8(&self) -> bool {
        matches!(self, LinearWeight::Fp8 { .. })
    }
}

/// The kernel [`linear`] launches: [`LinearKernel`]'s route, in the weight's format.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum LinearLaunch {
    /// `gemv_reference`.
    GemvReference,
    /// `gemv_rows`.
    GemvRows,
    /// `gemm_mma`.
    GemmMma,
    /// `gemv_fp8_reference`.
    GemvFp8Reference,
    /// `gemv_fp8_rows`.
    GemvFp8Rows,
    /// `gemm_mma_fp8`.
    GemmMmaFp8,
}

impl LinearLaunch {
    /// The kernel's name.
    pub fn kernel_name(self) -> &'static str {
        match self {
            LinearLaunch::GemvReference => "gemv_reference",
            LinearLaunch::GemvRows => "gemv_rows",
            LinearLaunch::GemmMma => "gemm_mma",
            LinearLaunch::GemvFp8Reference => "gemv_fp8_reference",
            LinearLaunch::GemvFp8Rows => "gemv_fp8_rows",
            LinearLaunch::GemmMmaFp8 => "gemm_mma_fp8",
        }
    }
}

/// What [`linear`] launches for `rows` rows under `route` on a weight that is FP8 (`fp8`) or
/// not: the one decision `linear` dispatches on. The format picks the kernel family, never the
/// route ([`linear_kernel`] is the same for both).
pub fn linear_launch(rows: usize, route: LinearRoute, fp8: bool) -> LinearLaunch {
    match (linear_kernel(rows, route), fp8) {
        (LinearKernel::Gemv, false) => LinearLaunch::GemvReference,
        (LinearKernel::GemvRows, false) => LinearLaunch::GemvRows,
        (LinearKernel::Mma, false) => LinearLaunch::GemmMma,
        (LinearKernel::Gemv, true) => LinearLaunch::GemvFp8Reference,
        (LinearKernel::GemvRows, true) => LinearLaunch::GemvFp8Rows,
        (LinearKernel::Mma, true) => LinearLaunch::GemmMmaFp8,
    }
}

/// `y[r][j] = sum_i x[r][i] * w[j][i]`, rounded once to BF16, for each of `rows` rows, on the
/// kernel [`linear_launch`] picks for `kernels.linear_route` and the weight's format: this is
/// where prefill and decode part. FP8 weights take the FP8 kernel of the same route, which gives
/// the bits the BF16 kernel gives on the dequantized weights; the FP8 kernels also refuse an `n`
/// or `k` that is not a multiple of 128, or a grid of another shape (`KernelLaunch`). The
/// tensor-core GEMM refuses a `k` that is not a multiple of 32 (`KernelLaunch`).
#[allow(clippy::too_many_arguments)]
pub fn linear(
    gpu: &Gpu,
    kernels: &Kernels,
    x: &DeviceBuffer<Bf16>,
    w: LinearWeight<'_>,
    rows: usize,
    n: usize,
    k: usize,
    y: &mut DeviceBuffer<Bf16>,
) -> Result<(), ModelError> {
    use LinearLaunch as L;
    use LinearWeight::{Bf16 as B, Fp8};
    check_linear(rows, n, k, x.len(), w.len(), y.len())?;
    let s = gpu.stream();
    match (linear_launch(rows, kernels.linear_route, w.is_fp8()), w) {
        (L::GemvReference, B(w)) => kernels.gemv.reference(s, x, w, n, k, y)?,
        (L::GemvRows, B(w)) => kernels.gemv.rows(s, x, w, rows, n, k, y)?,
        (L::GemmMma, B(w)) => kernels.gemm_mma.matmul_t(s, x, w, rows, n, k, y)?,
        (L::GemvFp8Reference, Fp8 { w, scales }) => {
            kernels.gemv_fp8.reference(s, x, w, scales, n, k, y)?
        }
        (L::GemvFp8Rows, Fp8 { w, scales }) => {
            kernels.gemv_fp8.rows(s, x, w, scales, rows, n, k, y)?
        }
        (L::GemmMmaFp8, Fp8 { w, scales }) => kernels
            .gemm_mma_fp8
            .matmul_t(s, x, w, scales, rows, n, k, y)?,
        // `linear_launch` was given the weight's own format: no other pair is reached.
        (launch, _) => {
            return Err(shape_error(
                "linear",
                format!(
                    "{} does not read this weight's format",
                    launch.kernel_name()
                ),
            ));
        }
    }
    Ok(())
}

// ---- swiglu, add, add_rms_norm ----------------------------------------------------------------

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

/// The sizes `swiglu` needs: `rows` rows of `2 inter` (gate, then up) into `rows` of `inter`.
pub fn check_swiglu(
    rows: usize,
    inter: usize,
    gate_up_len: usize,
    out_len: usize,
) -> Result<(), ModelError> {
    let n = product("swiglu", rows, inter)?;
    holds("swiglu", "gate_up", gate_up_len, product("swiglu", n, 2)?)?;
    holds("swiglu", "out", out_len, n)
}

/// `out[r][c] = round(round(silu(gate)) * up)` for `rows` rows of `inter` values, from the fused
/// gate/up projection's output: row `r` of `gate_up` holds the gate's `inter` values, then the
/// up projection's.
pub fn swiglu(
    gpu: &Gpu,
    kernels: &Kernels,
    gate_up: &DeviceBuffer<Bf16>,
    rows: usize,
    inter: usize,
    out: &mut DeviceBuffer<Bf16>,
) -> Result<(), ModelError> {
    check_swiglu(rows, inter, gate_up.len(), out.len())?;
    Ok(kernels
        .swiglu
        .swiglu(gpu.stream(), gate_up, out, rows, inter)?)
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

/// The sizes `add_rms_norm` needs: `rows` rows of `width` values in each of the two inputs and
/// the two outputs, and a `width`-long weight.
pub fn check_add_rms_norm(
    rows: usize,
    width: usize,
    (a_len, b_len): (usize, usize),
    weight_len: usize,
    (sum_len, out_len): (usize, usize),
) -> Result<(), ModelError> {
    const B: &str = "add_rms_norm";
    let values = product(B, rows, width)?;
    holds(B, "a", a_len, values)?;
    holds(B, "b", b_len, values)?;
    holds(B, "weight", weight_len, width)?;
    holds(B, "sum", sum_len, values)?;
    holds(B, "out", out_len, values)
}

/// A residual add and the RMSNorm of its result, in one kernel: `sum = round(a + b)` (`sum` is
/// the other stream) and `out` the RMSNorm of `sum` scaled by `weight`, for `rows` rows of
/// `width` values; the bits of [`add`] then [`rms_norm`].
#[allow(clippy::too_many_arguments)]
pub fn add_rms_norm(
    gpu: &Gpu,
    kernels: &Kernels,
    (a, b): (&DeviceBuffer<Bf16>, &DeviceBuffer<Bf16>),
    weight: &DeviceBuffer<Bf16>,
    rows: usize,
    width: usize,
    eps: f32,
    sum: &mut DeviceBuffer<Bf16>,
    out: &mut DeviceBuffer<Bf16>,
) -> Result<(), ModelError> {
    check_add_rms_norm(
        rows,
        width,
        (a.len(), b.len()),
        weight.len(),
        (sum.len(), out.len()),
    )?;
    Ok(kernels
        .add_rmsnorm
        .add_rmsnorm(gpu.stream(), (a, b), weight, sum, out, rows, width, eps)?)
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
    // The head is BF16 in every checkpoint this engine reads, FP8 ones included.
    linear(
        gpu,
        kernels,
        x,
        LinearWeight::Bf16(w),
        rows,
        vocab,
        hidden,
        logits,
    )
}
