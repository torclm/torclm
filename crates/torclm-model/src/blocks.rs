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
//! to the GEMM. From 0.7.0 the default route (`LinearRoute::TcForDecodeRows`) sends the 1 to 16
//! rows of an NVFP4 projection to the tensor-core decode kernel (`gemv_tc_nvfp4`) instead of the
//! GEMV, where its shape allows; `--exact` keeps 0.6.0's GEMV route. The other blocks do not
//! care how many rows they get. On FP8 weights under `gemm_a=fp8`, the GEMM route multiplies FP8 activations (W8A8, the `linear` submodule's
//! documentation); [`add_rms_norm`] and [`swiglu`] can quantize the input of the projection
//! after them as they write it.
//!
//! **What a family's shapes must allow:** the tensor-core GEMM takes `k` (the input width of a
//! projection) only as a multiple of 32, and the GEMV as a multiple of 8. [`check_linear`] checks
//! the GEMV's 8, because it is a pure function of the sizes and does not know the route; a `k`
//! that is a multiple of 8 but not of 32 is refused by the GEMM at launch (`KernelLaunch`) for
//! every call of more than 16 rows, and for every call under `LinearRoute::MmaAlways`. A family
//! whose hidden or intermediate size is not a multiple of 32 cannot run prompts until a kernel takes it.

use cuda_core::DeviceBuffer;
use torclm_gpu::Gpu;
use torclm_kernels::Bf16;
use torclm_kernels::registry::{Kernels, LinearRoute};

use crate::{MAX_LOGIT_ROWS, ModelError};

mod attention;
mod linear;
mod route;

pub use attention::{
    RopeLens, attention, check_attention, check_fp8_prompt_attention, check_qk_norm_rope_and_store,
    qk_norm_rope_and_store,
};
pub(crate) use linear::linear_with;
pub use linear::{
    A8Scratch, LinearFormat, LinearKernel, LinearLaunch, LinearWeight, check_linear, linear,
    linear_from_a4, linear_from_a8, linear_kernel, linear_launch, takes_a4, takes_a8,
};
pub use route::{decode_rows_on_tc, route_label};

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

/// [`swiglu`] for a `down` projection that takes W8A8 ([`takes_a8`]): the values are quantized as
/// they are made, into the scratch (`swiglu_apply_a8`: the codes and scales `gemm_w8a8_quantize`
/// gives on [`swiglu`]'s output), and no BF16 activation is written, since nothing but `down`
/// reads it. The scratch is marked as holding codes with no BF16 copy
/// ([`A8Scratch::mark_codes_only`]): [`linear_from_a8`] multiplies them, and a product that reads
/// a BF16 input refuses them.
pub fn swiglu_a8(
    gpu: &Gpu,
    kernels: &Kernels,
    gate_up: &DeviceBuffer<Bf16>,
    rows: usize,
    inter: usize,
    a8: &mut A8Scratch,
) -> Result<(), ModelError> {
    let n = product("swiglu", rows, inter)?;
    check_swiglu(rows, inter, gate_up.len(), n)?;
    {
        let (mut codes, mut scales) = a8.views(rows, inter)?;
        kernels.swiglu.swiglu_a8(
            gpu.stream(),
            gate_up,
            (&mut codes, &mut scales),
            rows,
            inter,
        )?;
    }
    a8.mark_codes_only(rows, inter);
    Ok(())
}

/// True when the `gate_up` product of `rows` rows on `w` (`[2 inter][k]`) and SwiGLU run as one
/// kernel, [`gate_up_swiglu`] (0.7.0 V4b): BF16 weights on the tensor-core GEMM (prompt steps;
/// every step in the reproducible mode, whose rows the GEMM computes alike), with `inter` a
/// multiple of 64 and `k` of 32. Decode rows on the GEMV or the tc kernel keep the two launches.
pub fn takes_gate_up_swiglu(
    kernels: &Kernels,
    rows: usize,
    w: LinearWeight<'_>,
    inter: usize,
    k: usize,
) -> bool {
    gate_up_swiglu_fits(kernels.linear_route, w.format(), rows, inter, k)
}

/// [`takes_gate_up_swiglu`]'s answer from the route and format alone (no kernels loaded).
pub fn gate_up_swiglu_fits(
    route: LinearRoute,
    format: LinearFormat,
    rows: usize,
    inter: usize,
    k: usize,
) -> bool {
    format == LinearFormat::Bf16
        && inter.is_multiple_of(torclm_kernels::gemm_mma::SWIGLU_TILE_N)
        && k.is_multiple_of(torclm_kernels::gemm_mma::K_TILE)
        && linear_launch(rows, (2 * inter, k), route, format, false) == LinearLaunch::GemmMma
}

/// `act = swiglu(x . w^T)` in one launch (`gemm_mma_large_swiglu`): the bits of [`linear`] for
/// `gate_up` then [`swiglu`], with no `gate_up` product written. Only where
/// [`takes_gate_up_swiglu`] holds (refused otherwise, with nothing launched).
#[allow(clippy::too_many_arguments)]
pub fn gate_up_swiglu(
    gpu: &Gpu,
    kernels: &Kernels,
    x: &DeviceBuffer<Bf16>,
    w: LinearWeight<'_>,
    rows: usize,
    inter: usize,
    k: usize,
    act: &mut DeviceBuffer<Bf16>,
) -> Result<(), ModelError> {
    let refused = || {
        shape_error(
            "gate_up_swiglu",
            format!("gate_up of {rows} rows does not take the fused kernel here"),
        )
    };
    if !takes_gate_up_swiglu(kernels, rows, w, inter, k) {
        return Err(refused());
    }
    let LinearWeight::Bf16(w) = w else {
        return Err(refused());
    };
    check_linear(
        rows,
        2 * inter,
        k,
        x.len(),
        w.len(),
        product("swiglu", rows, 2 * inter)?,
    )?;
    holds(
        "gate_up_swiglu",
        "act",
        act.len(),
        product("swiglu", rows, inter)?,
    )?;
    Ok(kernels
        .gemm_mma
        .matmul_swiglu(gpu.stream(), x, w, rows, inter, k, act)?)
}

/// [`swiglu`] for a `down` projection that takes W4A4 ([`takes_a4`]): the values quantized to
/// NVFP4 with `down`'s static `input_scale` as they are made, into the W4A4 scratch
/// (`swiglu_apply_a4`: the codes and scales `gemm_w4a4_quantize` gives on [`swiglu`]'s output);
/// no BF16 activation is written. The scratch is marked as holding codes with no BF16 copy, made
/// with that input scale ([`A8Scratch::mark_codes_only_a4`]): [`linear_from_a4`] multiplies them.
pub fn swiglu_a4(
    gpu: &Gpu,
    kernels: &Kernels,
    gate_up: &DeviceBuffer<Bf16>,
    rows: usize,
    inter: usize,
    input_scale: f32,
    a4: &mut A8Scratch,
) -> Result<(), ModelError> {
    let n = product("swiglu", rows, inter)?;
    check_swiglu(rows, inter, gate_up.len(), n)?;
    {
        let (mut codes, mut scales) = a4.a4_views(rows, inter)?;
        kernels.swiglu.swiglu_a4(
            gpu.stream(),
            gate_up,
            (&mut codes, &mut scales),
            input_scale,
            rows,
            inter,
        )?;
    }
    a4.mark_codes_only_a4(rows, inter, input_scale);
    Ok(())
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
///
/// With `a8` (the projection that reads `out` takes W8A8, [`takes_a8`]): `out` is also quantized
/// into the scratch, which is marked ready for it (`add_rmsnorm_rows_a8`: `sum` and `out` the same
/// bits, the codes and scales `gemm_w8a8_quantize` gives on `out`).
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
    a8: Option<&mut A8Scratch>,
) -> Result<(), ModelError> {
    check_add_rms_norm(
        rows,
        width,
        (a.len(), b.len()),
        weight.len(),
        (sum.len(), out.len()),
    )?;
    let s = gpu.stream();
    let Some(a8) = a8 else {
        return Ok(kernels.add_rmsnorm.add_rmsnorm(
            s,
            (a, b),
            weight,
            sum,
            out,
            rows,
            width,
            eps,
        )?);
    };
    {
        let (mut codes, mut scales) = a8.views(rows, width)?;
        kernels.add_rmsnorm.add_rmsnorm_a8(
            s,
            (a, b),
            weight,
            (sum, out),
            (&mut codes, &mut scales),
            rows,
            width,
            eps,
        )?;
    }
    a8.mark_ready(out, rows, width);
    Ok(())
}

/// [`add_rms_norm`] with `out` also quantized to NVFP4 for the W4A4 product that reads it, with
/// that projection's static `input_scale` (`add_rmsnorm_rows_a4`: the codes and scales
/// `gemm_w4a4_quantize` gives on `out`), into the W4A4 scratch, marked ready for `out` and that
/// input scale ([`A8Scratch::mark_ready_a4`]): [`linear`] then multiplies them as they are.
#[allow(clippy::too_many_arguments)]
pub fn add_rms_norm_a4(
    gpu: &Gpu,
    kernels: &Kernels,
    (a, b): (&DeviceBuffer<Bf16>, &DeviceBuffer<Bf16>),
    weight: &DeviceBuffer<Bf16>,
    (rows, width, eps): (usize, usize, f32),
    sum: &mut DeviceBuffer<Bf16>,
    out: &mut DeviceBuffer<Bf16>,
    input_scale: f32,
    a4: &mut A8Scratch,
) -> Result<(), ModelError> {
    check_add_rms_norm(
        rows,
        width,
        (a.len(), b.len()),
        weight.len(),
        (sum.len(), out.len()),
    )?;
    {
        let (mut codes, mut scales) = a4.a4_views(rows, width)?;
        kernels.add_rmsnorm.add_rmsnorm_a4(
            gpu.stream(),
            (a, b),
            weight,
            (sum, out),
            (&mut codes, &mut scales),
            input_scale,
            rows,
            width,
            eps,
        )?;
    }
    a4.mark_ready_a4(out, rows, width, input_scale);
    Ok(())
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
/// follow `batch.logit_rows()` (a row asked for twice is computed twice: harmless). `indices`
/// are those rows on the device, staged with the batch (`DeviceBatch::logit_rows`): nothing is
/// uploaded or allocated here. Refused when `indices` does not hold one index per logit row.
#[allow(clippy::too_many_arguments)]
pub fn gather_logit_rows(
    gpu: &Gpu,
    kernels: &Kernels,
    src: &DeviceBuffer<Bf16>,
    rows: usize,
    width: usize,
    logit_rows: &[usize],
    indices: &DeviceBuffer<u32>,
    out: &mut DeviceBuffer<Bf16>,
) -> Result<(), ModelError> {
    check_gather_logit_rows(rows, width, logit_rows, src.len(), out.len())?;
    if indices.len() != logit_rows.len() {
        return Err(shape_error(
            "gather_logit_rows",
            format!(
                "{} staged indices for {} logit rows",
                indices.len(),
                logit_rows.len()
            ),
        ));
    }
    if logit_rows.is_empty() {
        return Ok(());
    }
    Ok(kernels
        .embed
        .gather_rows(gpu.stream(), src, width, rows, indices, out)?)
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

/// `y = x . wᵀ` over a BF16 weight that is none of a target layer's projections (an EAGLE-3
/// drafter's, 0.7.0 V11): the route [`linear`] takes, never W8A8 or W4A4.
#[allow(clippy::too_many_arguments)]
pub fn linear_bf16(
    gpu: &Gpu,
    kernels: &Kernels,
    x: &DeviceBuffer<Bf16>,
    w: &DeviceBuffer<Bf16>,
    rows: usize,
    n: usize,
    k: usize,
    y: &mut DeviceBuffer<Bf16>,
) -> Result<(), ModelError> {
    if rows == 0 {
        return Ok(());
    }
    linear_with(gpu, kernels, x, LinearWeight::Bf16(w), None, rows, n, k, y)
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
    // The head is BF16 in every checkpoint this engine reads, FP8 ones included: never W8A8.
    linear_with(
        gpu,
        kernels,
        x,
        LinearWeight::Bf16(w),
        None,
        rows,
        vocab,
        hidden,
        logits,
    )
}
