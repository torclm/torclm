//! The projections: [`linear`] and its decision, [`linear_launch`], with the FP8 activations of
//! the W8A8 product ([`A8Scratch`]). Re-exported by [`blocks`](super).
//!
//! **W8A8** (0.4.0, `gemm_a=fp8`): on FP8 weights, a projection that takes the tensor-core GEMM
//! ([`LinearKernel::Mma`]) and that `kernels.gemm_a` names multiplies FP8 activations
//! (`gemm_w8a8`): every row of every step the GEMM route takes, the reproducible mode's small
//! steps included, never chosen by row count. The GEMV route (decode batches of up to 16 rows
//! by default) keeps BF16 activations (W8A16).
//!
//! The activations' codes and scales live in the workspace's [`A8Scratch`]. The kernel that
//! writes a projection's input can write them too (the fused quantization):
//! [`add_rms_norm`](super::add_rms_norm) given the scratch writes its BF16 output and the codes,
//! and marks the scratch ready for that output, which [`linear`] then multiplies as it is (it
//! otherwise quantizes its input itself, `gemm_w8a8_quantize`); [`swiglu_a8`](super::swiglu_a8)
//! writes only the codes, which [`linear_from_a8`] multiplies. Either way the codes and scales are
//! the same bits.
//!
//! **W4A4** (0.6.0, `gemm_a=fp4`): on NVFP4 weights, a projection that takes the tensor-core GEMM
//! quantizes its BF16 input to NVFP4 with the projection's static `input_scale`
//! (`gemm_w4a4_quantize`, into the scratch made by [`A8Scratch::new_a4`]) and multiplies the
//! codes on the FP4 tensor cores (`gemm_w4a4_mma`). As for W8A8 the route decides, never the
//! kind of row: every step of more than 16 rows (every step, reproducible), and no GEMV step,
//! which keeps BF16 activations (W4A16).

use cuda_core::DeviceBuffer;
use torclm_gpu::Gpu;
use torclm_kernels::Bf16;
use torclm_kernels::gemv::MAX_ROWS as GEMV_MAX_ROWS;
use torclm_kernels::gemv_nvfp4::Nvfp4Weight;
use torclm_kernels::gemv_tc;
use torclm_kernels::registry::{Kernels, LinearRoute, Projection, TcFormats};

use super::{holds, product, shape_error};

mod scratch;

use crate::ModelError;
pub use scratch::A8Scratch;
use scratch::{A8Ready, A8Source, take_mark, take_mark_scaled};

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
    /// The tensor-core decode kernel (`gemv_tc_<format>`), for 1 to `gemv::MAX_ROWS` rows, when
    /// the weight's format is one of the route's and the kernel takes the shape; otherwise the
    /// GEMV of that row count ([`LinearKernel::Gemv`] or [`LinearKernel::GemvRows`]), 0.6.0's
    /// kernels ([`linear_launch`] decides).
    Tc,
}

/// Under [`LinearRoute::TcForDecodeRows`] (the default), 1 to `gemv::MAX_ROWS` (16) rows on the
/// tensor-core decode kernel (where the format and shape have one, [`linear_launch`]), more on
/// the tensor-core GEMM; under [`LinearRoute::GemvForSmallBatches`] (`--exact`), one row on the
/// decode GEMV, 2 to 16 on `gemv_rows`, more on the GEMM; under [`LinearRoute::MmaAlways`], every
/// row count on the GEMM.
pub fn linear_kernel(rows: usize, route: LinearRoute) -> LinearKernel {
    match (rows, route) {
        (1..=GEMV_MAX_ROWS, LinearRoute::TcForDecodeRows { .. }) => LinearKernel::Tc,
        (1, LinearRoute::GemvForSmallBatches) => LinearKernel::Gemv,
        (2..=GEMV_MAX_ROWS, LinearRoute::GemvForSmallBatches) => LinearKernel::GemvRows,
        _ => LinearKernel::Mma,
    }
}

/// The tc formats' bit of a weight format: NVFP4's (0.7.0 V4), FP8's (V9) and BF16's (V12).
fn tc_bit(format: LinearFormat) -> TcFormats {
    match format {
        LinearFormat::Nvfp4 => TcFormats::NVFP4,
        LinearFormat::Fp8 => TcFormats::FP8,
        LinearFormat::Bf16 => TcFormats::BF16,
    }
}

/// True when `route` sends the decode rows of weights in `format` to the tensor-core decode
/// kernel (for the shapes it takes): the start-up line's and the checks' question.
pub fn decode_rows_on_tc(route: LinearRoute, format: LinearFormat) -> bool {
    match route {
        LinearRoute::TcForDecodeRows { formats } => formats.contains(tc_bit(format)),
        _ => false,
    }
}

/// A projection's weight as the checkpoint stores it: BF16, or FP8 e4m3 (one byte a value) with
/// its FP32 scale grid (one scale per 128 × 128 block, `[n / 128][k / 128]`, row-major; a fused
/// weight's grid is its members' grids stacked).
#[derive(Clone, Copy)]
pub enum LinearWeight<'a> {
    /// A BF16 `[n][k]` matrix.
    Bf16(&'a DeviceBuffer<Bf16>),
    /// An FP8 `[n][k]` matrix and its grid. The FP8 kernels with BF16 activations dequantize each
    /// weight to BF16 as `fp8_dequantize` does, then compute as the BF16 kernel of the same
    /// [`LinearKernel`]: the bits of the BF16 path on the dequantized matrix. The W8A8 kernels
    /// multiply the codes with the activations' codes and apply both scales (`gemm_w8a8`).
    Fp8 {
        /// The e4m3 values, row-major.
        w: &'a DeviceBuffer<u8>,
        /// The FP32 scale grid.
        scales: &'a DeviceBuffer<f32>,
    },
    /// An NVFP4 `[n][k]` matrix as ModelOpt stores it (two E2M1 values a byte, E4M3 block scales
    /// per 16 values, one FP32 global scale). The NVFP4 kernels dequantize each weight by
    /// ModelOpt's rule, then compute as the BF16 kernel of the same [`LinearKernel`]: the bits of
    /// the BF16 path on the dequantized matrix (W4A16).
    Nvfp4 {
        /// The packed values, block scales and global scale.
        w: Nvfp4Weight<'a>,
        /// The projection's static FP32 `input_scale` (one per fused region), for FP4
        /// activations (W4A4).
        input_scale: f32,
    },
}

/// A weight's format, as [`linear_launch`] picks the kernel family by it.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum LinearFormat {
    /// BF16 values.
    Bf16,
    /// FP8 e4m3 values with a scale grid.
    Fp8,
    /// NVFP4 values with block and global scales.
    Nvfp4,
}

impl LinearWeight<'_> {
    /// Values of the matrix the buffer holds (BF16 values or FP8 bytes: one a byte; NVFP4: two a
    /// byte).
    pub fn len(&self) -> usize {
        match self {
            LinearWeight::Bf16(w) => w.len(),
            LinearWeight::Fp8 { w, .. } => w.len(),
            LinearWeight::Nvfp4 { w, .. } => w.packed.len().saturating_mul(2),
        }
    }

    /// The weight's format.
    pub fn format(&self) -> LinearFormat {
        match self {
            LinearWeight::Bf16(_) => LinearFormat::Bf16,
            LinearWeight::Fp8 { .. } => LinearFormat::Fp8,
            LinearWeight::Nvfp4 { .. } => LinearFormat::Nvfp4,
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

/// The kernel [`linear`] launches: [`LinearKernel`]'s route, in the weight's format and, on the
/// GEMM route of FP8 weights, the activations' type.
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
    /// `gemm_w8a8` (its configuration for the shape), after the activations' quantization.
    GemmW8a8,
    /// `gemv_nvfp4_reference`.
    GemvNvfp4Reference,
    /// `gemv_nvfp4_rows`.
    GemvNvfp4Rows,
    /// `gemm_mma_nvfp4` (its configuration for the shape).
    GemmMmaNvfp4,
    /// `gemm_w4a4_mma`, after the activations' quantization (`gemm_w4a4_quantize`).
    GemmW4a4,
    /// `gemv_tc_nvfp4` (its split-k entry for the shape, `gemv_tc::splits`).
    GemvTcNvfp4,
    /// `gemv_tc_fp8` (its split-k entry for the shape, `gemv_tc::splits`).
    GemvTcFp8,
    /// `gemv_tc_bf16` (its split-k entry for the shape, `gemv_tc::splits`).
    GemvTcBf16,
}

impl LinearLaunch {
    /// The kernel's name (`gemm_w8a8` for the W8A8 configurations, which `gemm_mma::config`
    /// picks by shape).
    pub fn kernel_name(self) -> &'static str {
        match self {
            LinearLaunch::GemvReference => "gemv_reference",
            LinearLaunch::GemvRows => "gemv_rows",
            LinearLaunch::GemmMma => "gemm_mma",
            LinearLaunch::GemvFp8Reference => "gemv_fp8_reference",
            LinearLaunch::GemvFp8Rows => "gemv_fp8_rows",
            LinearLaunch::GemmMmaFp8 => "gemm_mma_fp8",
            LinearLaunch::GemmW8a8 => "gemm_w8a8",
            LinearLaunch::GemvNvfp4Reference => "gemv_nvfp4_reference",
            LinearLaunch::GemvNvfp4Rows => "gemv_nvfp4_rows",
            LinearLaunch::GemmMmaNvfp4 => "gemm_mma_nvfp4",
            LinearLaunch::GemmW4a4 => "gemm_w4a4",
            LinearLaunch::GemvTcNvfp4 => "gemv_tc_nvfp4",
            LinearLaunch::GemvTcFp8 => "gemv_tc_fp8",
            LinearLaunch::GemvTcBf16 => "gemv_tc_bf16",
        }
    }
}

/// What [`linear`] launches for `rows` rows of an `[n][k]` weight (`(n, k)`) under `route` on a
/// weight of `format`, with
/// quantized activations asked for the projection (`quantized`, `gemm_a.applies_to`) or not: the
/// one decision `linear` dispatches on. The format picks the kernel family, never the route
/// ([`linear_kernel`] is the same for all). Quantized activations apply on the GEMM route only,
/// whatever the row count: every [`LinearKernel::Mma`] step, the reproducible mode's single rows
/// included, and no GEMV step; FP8 (W8A8) to FP8 weights, FP4 (W4A4) to NVFP4 weights, never to
/// BF16 weights (`gemm_a` names one kind, which the precision configuration only allows on its
/// weight format). On [`LinearKernel::Tc`], a format the route does not name, or a shape the tc
/// kernel refuses (`gemv_tc::accepts`, `gemv_tc::accepts_fp8`), takes 0.6.0's GEMV of that row
/// count instead; the tc kernel keeps BF16 activations, as the GEMV does (W8A8 and W4A4 stay on
/// the GEMM route).
pub fn linear_launch(
    rows: usize,
    (n, k): (usize, usize),
    route: LinearRoute,
    format: LinearFormat,
    quantized: bool,
) -> LinearLaunch {
    use LinearFormat as F;
    use LinearKernel as K;
    let kernel = match linear_kernel(rows, route) {
        K::Tc if decode_rows_on_tc(route, format) => match format {
            F::Nvfp4 if gemv_tc::accepts(n, k) => return LinearLaunch::GemvTcNvfp4,
            F::Fp8 if gemv_tc::accepts_fp8(n, k) => return LinearLaunch::GemvTcFp8,
            F::Bf16 if gemv_tc::accepts(n, k) => return LinearLaunch::GemvTcBf16,
            _ if rows == 1 => K::Gemv,
            _ => K::GemvRows,
        },
        K::Tc if rows == 1 => K::Gemv,
        K::Tc => K::GemvRows,
        other => other,
    };
    match (kernel, format) {
        (K::Gemv, F::Bf16) => LinearLaunch::GemvReference,
        (K::GemvRows, F::Bf16) => LinearLaunch::GemvRows,
        (K::Mma, F::Bf16) => LinearLaunch::GemmMma,
        (K::Gemv, F::Fp8) => LinearLaunch::GemvFp8Reference,
        (K::GemvRows, F::Fp8) => LinearLaunch::GemvFp8Rows,
        (K::Mma, F::Fp8) if quantized => LinearLaunch::GemmW8a8,
        (K::Mma, F::Fp8) => LinearLaunch::GemmMmaFp8,
        (K::Gemv, F::Nvfp4) => LinearLaunch::GemvNvfp4Reference,
        (K::GemvRows, F::Nvfp4) => LinearLaunch::GemvNvfp4Rows,
        (K::Mma, F::Nvfp4) if quantized => LinearLaunch::GemmW4a4,
        (K::Mma, F::Nvfp4) => LinearLaunch::GemmMmaNvfp4,
        // Resolved to the tc kernel or a GEMV above.
        (K::Tc, _) => unreachable!("the tc route resolves before the format"),
    }
}

/// True when [`linear`] takes the W8A8 product for `projection` of `rows` rows on weights that
/// are FP8 (`fp8`) or not, under `kernels`' route and `gemm_a`: the producer of the projection's
/// input then quantizes as it writes (the forward asks before it launches the producer).
pub fn takes_a8(kernels: &Kernels, rows: usize, fp8: bool, projection: Projection) -> bool {
    // W8A8 is the GEMM route's alone, whatever the shape (`linear_launch`).
    fp8 && kernels.gemm_a.applies_to(projection)
        && linear_kernel(rows, kernels.linear_route) == LinearKernel::Mma
}

/// True when [`linear`] takes the W4A4 product for `projection` of `rows` rows of `[n][k]` NVFP4
/// weights (`(n, k)`) under `kernels`' route and `gemm_a`: the producer of the projection's input
/// then quantizes as it writes, with the projection's input scale (0.7.0 V4b).
pub fn takes_a4(
    kernels: &Kernels,
    rows: usize,
    (n, k): (usize, usize),
    projection: Projection,
) -> bool {
    let applies = kernels.gemm_a.applies_to(projection);
    linear_launch(
        rows,
        (n, k),
        kernels.linear_route,
        LinearFormat::Nvfp4,
        applies,
    ) == LinearLaunch::GemmW4a4
}

/// `y[r][j] = sum_i x[r][i] * w[j][i]`, rounded once to BF16, for each of `rows` rows of
/// `projection`, on the kernel [`linear_launch`] picks for `kernels.linear_route`, the weight's
/// format and `kernels.gemm_a` (the module documentation): this is where prefill and decode
/// part. FP8 weights take the FP8 kernel of the same route, which gives the bits the BF16 kernel
/// gives on the dequantized weights; with FP8 activations (W8A8), the GEMM route quantizes `x`
/// into `a8` first, unless the producer of `x` did ([`A8Scratch::mark_ready`]), then multiplies
/// on `gemm_w8a8`. The FP8 kernels also refuse an `n` or `k` that is not a multiple of 128, or a
/// grid of another shape (`KernelLaunch`). The tensor-core GEMM refuses a `k` that is not a
/// multiple of 32 (`KernelLaunch`); `a8` must hold `rows x k` values when W8A8 applies
/// ([`ModelError::Shape`] otherwise).
#[allow(clippy::too_many_arguments)]
pub fn linear(
    gpu: &Gpu,
    kernels: &Kernels,
    x: &DeviceBuffer<Bf16>,
    w: LinearWeight<'_>,
    projection: Projection,
    a8: &mut A8Scratch,
    rows: usize,
    n: usize,
    k: usize,
    y: &mut DeviceBuffer<Bf16>,
) -> Result<(), ModelError> {
    linear_with(gpu, kernels, x, w, Some((projection, a8)), rows, n, k, y)
}

/// [`linear`] for a product that is none of the layer's projections (`lm_head`, BF16 in every
/// checkpoint the engine reads): never W8A8.
#[allow(clippy::too_many_arguments)]
pub(super) fn linear_with(
    gpu: &Gpu,
    kernels: &Kernels,
    x: &DeviceBuffer<Bf16>,
    w: LinearWeight<'_>,
    mut a8: Option<(Projection, &mut A8Scratch)>,
    rows: usize,
    n: usize,
    k: usize,
    y: &mut DeviceBuffer<Bf16>,
) -> Result<(), ModelError> {
    use LinearLaunch as L;
    use LinearWeight::{Bf16 as B, Fp8};
    check_linear(rows, n, k, x.len(), w.len(), y.len())?;
    let s = gpu.stream();
    let applies = a8
        .as_ref()
        .is_some_and(|(p, _)| kernels.gemm_a.applies_to(*p));
    let launch = linear_launch(rows, (n, k), kernels.linear_route, w.format(), applies);
    // W4A4 codes are made with the projection's static input scale: a mark names it.
    let scale = match (launch, w) {
        (L::GemmW4a4, LinearWeight::Nvfp4 { input_scale, .. }) => input_scale.to_bits(),
        _ => 0,
    };
    // The mark is taken whatever the route, so it never outlives the product it was made for.
    let ready = match a8.as_mut() {
        Some((_, scratch)) => scratch.take_ready_for(x, rows, k, scale)?,
        None => false,
    };
    match (launch, w) {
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
        (L::GemvNvfp4Reference, LinearWeight::Nvfp4 { w, .. }) => {
            kernels.gemv_nvfp4.reference(s, x, w, n, k, y)?
        }
        (L::GemvNvfp4Rows, LinearWeight::Nvfp4 { w, .. }) => {
            kernels.gemv_nvfp4.rows(s, x, w, rows, n, k, y)?
        }
        (L::GemvTcNvfp4, LinearWeight::Nvfp4 { w, .. }) => {
            kernels.gemv_tc.nvfp4(s, x, w, rows, n, k, y)?
        }
        (L::GemvTcFp8, Fp8 { w, scales }) => kernels.gemv_tc.fp8(s, x, w, scales, rows, n, k, y)?,
        (L::GemvTcBf16, B(w)) => kernels.gemv_tc.bf16(s, x, w, rows, n, k, y)?,
        (L::GemmMmaNvfp4, LinearWeight::Nvfp4 { w, .. }) => {
            kernels.gemm_mma_nvfp4.matmul_t(s, x, w, rows, n, k, y)?
        }
        (L::GemmW4a4, LinearWeight::Nvfp4 { w, input_scale }) => {
            // `applies` is true only with a scratch.
            let Some((_, a4)) = a8 else {
                return Err(shape_error("linear", "W4A4 without a scratch".to_string()));
            };
            if !(input_scale.is_finite() && input_scale > 0.0) {
                return Err(shape_error(
                    "linear",
                    format!(
                        "W4A4 needs a positive input scale, not {input_scale} (a weight-only \
                         NVFP4 checkpoint has none)"
                    ),
                ));
            }
            if rows == 0 {
                return Ok(());
            }
            let (mut packed, mut scales) = a4.a4_views(rows, k)?;
            if !ready {
                kernels
                    .gemm_w4a4
                    .quantize(s, x, rows, k, input_scale, &mut packed, &mut scales)?;
            }
            // ModelOpt's `alpha`: the two FP32 scalars' product, rounded once to FP32.
            let alpha = input_scale * w.global;
            kernels.gemm_w4a4.matmul_t(
                s,
                (&packed, &scales),
                (w.packed, w.scales),
                alpha,
                rows,
                n,
                k,
                y,
            )?;
        }
        (L::GemmW8a8, Fp8 { w, scales: grid }) => {
            // `applies` is true only with a scratch.
            let Some((_, a8)) = a8 else {
                return Err(shape_error("linear", "W8A8 without a scratch".to_string()));
            };
            if rows == 0 {
                return Ok(());
            }
            let (mut codes, mut a_scales) = a8.views(rows, k)?;
            if !ready {
                kernels
                    .gemm_w8a8
                    .quantize(s, x, rows, k, &mut codes, &mut a_scales)?;
            }
            kernels
                .gemm_w8a8
                .matmul_t(s, (&codes, &a_scales), (w, grid), rows, n, k, y)?;
        }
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

/// [`linear`] for `projection` whose input exists only as the scratch's codes and scales, written
/// by a producer that wrote no BF16 copy ([`A8Scratch::mark_codes_only`]: SwiGLU before `down`,
/// [`swiglu_a8`](super::swiglu_a8)): the W8A8 product of those codes. Refused, with nothing
/// launched, unless the scratch is marked for exactly `rows x k` codes and the product is a W8A8
/// one ([`takes_a8`]); the mark is taken either way.
#[allow(clippy::too_many_arguments)]
pub fn linear_from_a8(
    gpu: &Gpu,
    kernels: &Kernels,
    w: LinearWeight<'_>,
    projection: Projection,
    a8: &mut A8Scratch,
    rows: usize,
    n: usize,
    k: usize,
    y: &mut DeviceBuffer<Bf16>,
) -> Result<(), ModelError> {
    let fp8 = matches!(w, LinearWeight::Fp8 { .. });
    let launch = from_a8_checks(
        a8.ready.take(),
        projection,
        (rows, n, k),
        (w.len(), y.len()),
        fp8,
        takes_a8(kernels, rows, true, projection),
    )?;
    let LinearWeight::Fp8 { w, scales: grid } = w else {
        return Err(not_fp8());
    };
    if !launch {
        return Ok(());
    }
    let (codes, a_scales) = a8.views(rows, k)?;
    Ok(kernels
        .gemm_w8a8
        .matmul_t(gpu.stream(), (&codes, &a_scales), (w, grid), rows, n, k, y)?)
}

/// [`linear_from_a8`] for W4A4: the product of NVFP4 codes a producer wrote with no BF16 copy
/// ([`A8Scratch::mark_codes_only_a4`]: SwiGLU before `down`, [`swiglu_a4`](super::swiglu_a4)).
/// Refused, with nothing launched, unless the scratch is marked for exactly `rows x k` codes made
/// with this weight's input scale, the weight is NVFP4 and the product is a W4A4 one
/// ([`takes_a4`]); the mark is taken either way.
#[allow(clippy::too_many_arguments)]
pub fn linear_from_a4(
    gpu: &Gpu,
    kernels: &Kernels,
    w: LinearWeight<'_>,
    projection: Projection,
    a4: &mut A8Scratch,
    rows: usize,
    n: usize,
    k: usize,
    y: &mut DeviceBuffer<Bf16>,
) -> Result<(), ModelError> {
    let mark = a4.ready.take();
    let LinearWeight::Nvfp4 {
        w: weight,
        input_scale,
    } = w
    else {
        return Err(shape_error(
            "linear",
            "the codes of a W4A4 input need NVFP4 weights".to_string(),
        ));
    };
    take_mark_scaled(mark, A8Source::CodesOnly, rows, k, input_scale.to_bits())?;
    check_linear(rows, n, k, product("linear", rows, k)?, w.len(), y.len())?;
    if !takes_a4(kernels, rows, (n, k), projection) {
        return Err(shape_error(
            "linear",
            format!(
                "{} of {rows} rows does not take W4A4 here; its input needs a BF16 copy",
                projection.as_str()
            ),
        ));
    }
    if rows == 0 {
        return Ok(());
    }
    let (packed, scales) = a4.a4_views(rows, k)?;
    // ModelOpt's `alpha`, as in `linear`.
    let alpha = input_scale * weight.global;
    Ok(kernels.gemm_w4a4.matmul_t(
        gpu.stream(),
        (&packed, &scales),
        (weight.packed, weight.scales),
        alpha,
        rows,
        n,
        k,
        y,
    )?)
}

/// [`linear_from_a8`]'s refusals, in its order, with nothing launched: the mark taken first (codes
/// of exactly `rows x k` from a producer that wrote no BF16 copy), then the lengths, FP8 weights
/// (`fp8`), and a product that takes W8A8 here (`takes`, [`takes_a8`]). `Ok(false)` when `rows` is
/// zero (nothing to launch).
fn from_a8_checks(
    mark: Option<A8Ready>,
    projection: Projection,
    (rows, n, k): (usize, usize, usize),
    (w_len, y_len): (usize, usize),
    fp8: bool,
    takes: bool,
) -> Result<bool, ModelError> {
    take_mark(mark, A8Source::CodesOnly, rows, k)?;
    check_linear(rows, n, k, product("linear", rows, k)?, w_len, y_len)?;
    if !fp8 {
        return Err(not_fp8());
    }
    if !takes {
        return Err(shape_error(
            "linear",
            format!(
                "{} of {rows} rows does not take W8A8 here; its input needs a BF16 copy",
                projection.as_str()
            ),
        ));
    }
    Ok(rows != 0)
}

/// The refusal of [`linear_from_a8`] on BF16 weights.
fn not_fp8() -> ModelError {
    shape_error(
        "linear",
        "the codes of a W8A8 input need FP8 weights".to_string(),
    )
}

#[cfg(test)]
mod tests;
