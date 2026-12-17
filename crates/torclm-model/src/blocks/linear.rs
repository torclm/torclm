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

use cuda_core::DeviceBuffer;
use torclm_gpu::{Gpu, GpuError, PrefixMut, prefix_mut};
use torclm_kernels::Bf16;
use torclm_kernels::gemv::MAX_ROWS as GEMV_MAX_ROWS;
use torclm_kernels::registry::{Kernels, LinearRoute, Projection};

use super::{holds, product, shape_error};
use crate::ModelError;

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
        }
    }
}

/// What [`linear`] launches for `rows` rows under `route` on a weight that is FP8 (`fp8`) or
/// not, with FP8 activations asked for the projection (`a8`, `gemm_a.applies_to`) or not: the one
/// decision `linear` dispatches on. The format picks the kernel family, never the route
/// ([`linear_kernel`] is the same for all). FP8 activations apply to FP8 weights on the GEMM
/// route only, whatever the row count: every [`LinearKernel::Mma`] step, the reproducible mode's
/// single rows included, and no GEMV step.
pub fn linear_launch(rows: usize, route: LinearRoute, fp8: bool, a8: bool) -> LinearLaunch {
    match (linear_kernel(rows, route), fp8) {
        (LinearKernel::Gemv, false) => LinearLaunch::GemvReference,
        (LinearKernel::GemvRows, false) => LinearLaunch::GemvRows,
        (LinearKernel::Mma, false) => LinearLaunch::GemmMma,
        (LinearKernel::Gemv, true) => LinearLaunch::GemvFp8Reference,
        (LinearKernel::GemvRows, true) => LinearLaunch::GemvFp8Rows,
        (LinearKernel::Mma, true) if a8 => LinearLaunch::GemmW8a8,
        (LinearKernel::Mma, true) => LinearLaunch::GemmMmaFp8,
    }
}

/// True when [`linear`] takes the W8A8 product for `projection` of `rows` rows on weights that
/// are FP8 (`fp8`) or not, under `kernels`' route and `gemm_a`: the producer of the projection's
/// input then quantizes as it writes (the forward asks before it launches the producer).
pub fn takes_a8(kernels: &Kernels, rows: usize, fp8: bool, projection: Projection) -> bool {
    let a8 = kernels.gemm_a.applies_to(projection);
    linear_launch(rows, kernels.linear_route, fp8, a8) == LinearLaunch::GemmW8a8
}

/// What a producer's codes stand for.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum A8Source {
    /// The BF16 buffer at this device address, which the producer also wrote.
    Buffer(u64),
    /// No BF16 copy: the producer wrote only the codes and scales ([`linear_from_a8`] reads them).
    CodesOnly,
}

/// The input of a W8A8 product, as a producer wrote it: what it stands for, how many rows of how
/// many values.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
struct A8Ready {
    source: A8Source,
    rows: usize,
    k: usize,
}

/// Takes `mark` for a product that reads `want` (`rows x k`): `Ok(true)` when the scratch holds
/// exactly that input, `Ok(false)` when it holds nothing for it (the product quantizes its input
/// itself), refused when it holds codes with no BF16 copy for a product that reads a BF16 buffer,
/// or when a product from the codes finds none (`want` [`A8Source::CodesOnly`]).
fn take_mark(
    mark: Option<A8Ready>,
    want: A8Source,
    rows: usize,
    k: usize,
) -> Result<bool, ModelError> {
    let want = A8Ready {
        source: want,
        rows,
        k,
    };
    match (mark, want.source) {
        (Some(mark), _) if mark == want => Ok(true),
        (Some(mark), A8Source::Buffer(_)) if mark.source == A8Source::CodesOnly => {
            Err(shape_error(
                "a8",
                format!(
                    "the scratch holds the codes of {} x {} values with no BF16 copy, and the next \
                 product reads a BF16 input; only `linear_from_a8` reads such codes",
                    mark.rows, mark.k
                ),
            ))
        }
        (_, A8Source::Buffer(_)) => Ok(false),
        (_, A8Source::CodesOnly) => Err(shape_error(
            "a8",
            format!("no producer wrote the codes of {rows} x {k} values for `linear_from_a8`"),
        )),
    }
}

/// FP8 activations for the W8A8 product: the e4m3 codes (`rows x k`) and the FP32 scales
/// (`[rows][k / 128]`) of a projection's input, in buffers sized once for the most rows of a
/// step and the widest input; each launch takes views of exactly its `rows x k`
/// ([`torclm_gpu::prefix_mut`]), the W8A8 kernels' contract. Empty (and never used) unless
/// [`A8Scratch::new`] made it with room: the workspace's under `gemm_a=fp8`
/// (`Workspace::enable_a8`).
pub struct A8Scratch {
    /// The codes, one byte a value.
    pub codes: DeviceBuffer<u8>,
    /// The scales, one per row and 128 values.
    pub scales: DeviceBuffer<f32>,
    /// Set by a producer that wrote the codes of its output; taken by the next [`linear`].
    ready: Option<A8Ready>,
}

impl A8Scratch {
    /// Bytes of a scratch for `rows` rows of up to `max_k` values: `rows · max_k` codes and
    /// `rows · max_k / 128` FP32 scales. `None` when it overflows.
    pub fn bytes(rows: usize, max_k: usize) -> Option<u64> {
        let codes = (rows as u64).checked_mul(max_k as u64)?;
        codes.checked_add(codes.checked_div(128)?.checked_mul(4)?)
    }

    /// No room: the scratch of a workspace without W8A8 (nothing is allocated).
    pub fn empty(gpu: &Gpu) -> Result<A8Scratch, ModelError> {
        A8Scratch::new(gpu, 0, 0)
    }

    /// A scratch for `rows` rows of up to `max_k` values (`max_k` a multiple of 128; refused
    /// otherwise), zeroed.
    pub fn new(gpu: &Gpu, rows: usize, max_k: usize) -> Result<A8Scratch, ModelError> {
        if !max_k.is_multiple_of(128) {
            return Err(shape_error(
                "a8",
                format!("rows of {max_k} values; W8A8 inputs are multiples of 128"),
            ));
        }
        let codes = product("a8", rows, max_k)?;
        let allocating = || GpuError::driver("allocating the W8A8 scratch");
        Ok(A8Scratch {
            codes: DeviceBuffer::zeroed(gpu.stream(), codes).map_err(allocating())?,
            scales: DeviceBuffer::zeroed(gpu.stream(), codes / 128).map_err(allocating())?,
            ready: None,
        })
    }

    /// The codes and scales of `rows x k` activations: views of exactly `rows · k` codes and
    /// `rows · k / 128` scales. Refused when the scratch is smaller, or `k` is not a multiple of
    /// 128.
    #[allow(clippy::type_complexity)]
    pub fn views(
        &mut self,
        rows: usize,
        k: usize,
    ) -> Result<(PrefixMut<'_, u8>, PrefixMut<'_, f32>), ModelError> {
        if !k.is_multiple_of(128) {
            return Err(shape_error(
                "a8",
                format!("rows of {k} values; W8A8 inputs are multiples of 128"),
            ));
        }
        let values = product("a8", rows, k)?;
        holds("a8", "codes", self.codes.len(), values)?;
        holds("a8", "scales", self.scales.len(), values / 128)?;
        Ok((
            prefix_mut(&mut self.codes, values)?,
            prefix_mut(&mut self.scales, values / 128)?,
        ))
    }

    /// Records that the codes and scales now hold `rows x k` values of `source`, quantized, and
    /// that `source` holds the same values in BF16: what a producer that quantizes as it writes
    /// both calls after its launch.
    pub fn mark_ready(&mut self, source: &DeviceBuffer<Bf16>, rows: usize, k: usize) {
        self.ready = Some(A8Ready {
            source: A8Source::Buffer(source.cu_deviceptr()),
            rows,
            k,
        });
    }

    /// Records that the codes and scales now hold `rows x k` quantized values that no BF16 buffer
    /// holds: what a producer that writes only the codes calls after its launch. Only
    /// [`linear_from_a8`] takes this mark; any other product refuses it.
    pub fn mark_codes_only(&mut self, rows: usize, k: usize) {
        self.ready = Some(A8Ready {
            source: A8Source::CodesOnly,
            rows,
            k,
        });
    }

    /// True (once: the mark is taken) when the scratch holds `x`'s `rows x k` values, quantized;
    /// refused when it holds codes with no BF16 copy.
    fn take_ready_for(
        &mut self,
        x: &DeviceBuffer<Bf16>,
        rows: usize,
        k: usize,
    ) -> Result<bool, ModelError> {
        take_mark(
            self.ready.take(),
            A8Source::Buffer(x.cu_deviceptr()),
            rows,
            k,
        )
    }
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
    // The mark is taken whatever the route, so it never outlives the product it was made for.
    let ready = match a8.as_mut() {
        Some((_, scratch)) => scratch.take_ready_for(x, rows, k)?,
        None => false,
    };
    match (
        linear_launch(rows, kernels.linear_route, w.is_fp8(), applies),
        w,
    ) {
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
mod tests {
    use super::*;

    const ROWS: usize = 17;
    const K: usize = 256;

    fn mark(source: A8Source, rows: usize, k: usize) -> Option<A8Ready> {
        Some(A8Ready { source, rows, k })
    }

    #[test]
    fn a_bf16_mark_is_taken_by_its_own_input_only() {
        let x = A8Source::Buffer(0x1000);
        assert!(take_mark(mark(x, ROWS, K), x, ROWS, K).unwrap());
        // Another buffer, row count or width: the product quantizes its input itself.
        assert!(!take_mark(mark(x, ROWS, K), A8Source::Buffer(0x2000), ROWS, K).unwrap());
        assert!(!take_mark(mark(x, ROWS, K), x, ROWS + 1, K).unwrap());
        assert!(!take_mark(mark(x, ROWS, K), x, ROWS, K + 128).unwrap());
        assert!(!take_mark(None, x, ROWS, K).unwrap());
    }

    #[test]
    fn the_product_from_the_codes_refuses_before_launching() {
        // K6b step 0 review M-2: `linear_from_a8`'s refusals, on the CPU, in its order.
        const N: usize = 128;
        let codes = mark(A8Source::CodesOnly, ROWS, K);
        let lens = (N * K, ROWS * N);
        let checks = |mark, fp8, takes| {
            from_a8_checks(mark, Projection::Down, (ROWS, N, K), lens, fp8, takes)
        };
        assert!(checks(codes, true, true).unwrap());
        // The mark comes first: missing or of another shape, refused whatever else holds.
        for other in [None, mark(A8Source::CodesOnly, ROWS + 1, K)] {
            let refused = checks(other, false, false).unwrap_err().to_string();
            assert!(refused.contains("no producer wrote"), "{refused}");
        }
        let refused = checks(codes, false, true).unwrap_err().to_string();
        assert!(refused.contains("need FP8 weights"), "{refused}");
        let refused = checks(codes, true, false).unwrap_err().to_string();
        assert!(refused.contains("does not take W8A8 here"), "{refused}");
        // Lengths before the weights' format.
        let short = from_a8_checks(
            codes,
            Projection::Down,
            (ROWS, N, K),
            (N * K - 1, ROWS * N),
            false,
            true,
        );
        assert!(short.unwrap_err().to_string().contains("w has"));
        // No rows: nothing to launch.
        let none = mark(A8Source::CodesOnly, 0, K);
        assert!(!from_a8_checks(none, Projection::Down, (0, N, K), lens, true, true).unwrap());
    }

    #[test]
    fn codes_with_no_bf16_copy_are_read_only_from_the_codes() {
        // K6 review M-1: SwiGLU under W8A8 writes only the codes. A product reading a BF16
        // buffer after it (the unwritten activation, say) is refused, never fed stale values.
        let codes = mark(A8Source::CodesOnly, ROWS, K);
        let refused = take_mark(codes, A8Source::Buffer(0x1000), ROWS, K).unwrap_err();
        assert!(refused.to_string().contains("no BF16 copy"), "{refused}");
        assert!(take_mark(codes, A8Source::CodesOnly, ROWS, K).unwrap());
        // The product from the codes needs codes of its own shape, and a producer's mark.
        for other in [
            mark(A8Source::CodesOnly, ROWS + 1, K),
            mark(A8Source::CodesOnly, ROWS, K + 128),
            mark(A8Source::Buffer(0x1000), ROWS, K),
            None,
        ] {
            let refused = take_mark(other, A8Source::CodesOnly, ROWS, K).unwrap_err();
            assert!(
                refused.to_string().contains("no producer wrote"),
                "{refused}"
            );
        }
    }
}
