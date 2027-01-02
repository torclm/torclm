//! Loading the `gemm_w8a8` kernels and launching them: the configuration by shape
//! (`gemm_mma::config`), the host checks, the launch sizes.

use std::sync::Arc;

use cuda_core::{CudaContext, CudaStream, DeviceBuffer, LaunchConfig1D};
use torclm_gpu::{GpuError, KernelResources, kernel_resources};

use super::prompt::PromptModule;
use super::{
    BLOCK, Config, DEEP_SHARED_BYTES, DEEP_TILE_M, INFO, LARGE_SHARED_BYTES, LARGE_TILE_M,
    MAX_ROWS, QUANTIZE_THREADS, REFERENCE_THREADS, REFERENCE_TILE_N, SMALL_THREADS, SMALL_TILE_N,
    TILE_N, TILE_THREADS, config, kernels,
};
use crate::Bf16;
use crate::fp8::grid_cells;
use crate::gemv::{ALIGNMENT, misaligned};

/// The kernel a launch of `m x n x k` runs on.
pub fn kernel_name(m: usize, n: usize, k: usize) -> &'static str {
    match config(m, n, k) {
        Config::Small => "gemm_w8a8_small",
        Config::Large => "gemm_w8a8_large",
        Config::Deep => "gemm_w8a8_deep",
    }
}

/// The W8A8 kernels, loaded on a device.
pub struct GemmW8a8Kernels {
    /// `gemm_w8a8_quantize`, `gemm_w8a8_reference`, `gemm_w8a8_small`.
    module: kernels::LoadedModule,
    /// `gemm_w8a8_large`, `gemm_w8a8_deep`.
    prompt: PromptModule,
}

impl GemmW8a8Kernels {
    /// Loads the kernels compiled into this program (`cargo oxide build`, never JIT).
    pub fn load(ctx: &Arc<CudaContext>) -> Result<Self, GpuError> {
        // SAFETY: the module is this crate's own `#[cuda_module]`, and the artifact that
        // `cargo oxide build` embeds is compiled from exactly this source.
        let module = unsafe { kernels::load(ctx) }.map_err(|e| GpuError::KernelModule {
            detail: e.to_string(),
        })?;
        Ok(Self {
            module,
            prompt: PromptModule::load(ctx)?,
        })
    }

    /// The BF16 input `x` (`m x k`, row-major) quantized for the W8A8 product: each row's every
    /// block of 128 values to e4m3 `codes` (`m x k`) with one FP32 scale in `scales`
    /// (`[m][k / 128]`), by `torclm_reference::fp8_rows`'s rounding. Asynchronous: ordered on
    /// `stream`; with `m` zero nothing is launched.
    ///
    /// Refused ([`GpuError::KernelLaunch`]), with nothing launched, when `k` is zero or not a
    /// multiple of 128, a size overflows or the grid does not fit 32 bits, `x` or `codes` holds
    /// fewer than `m · k` values, `scales` not exactly `m · k / 128` (the product's contract for
    /// the same buffer, so a buffer sized for another `m` or `k` is refused by both: pass a view
    /// of the exact length, `torclm_gpu::prefix_mut`), or `x` does not start on a 16-byte
    /// boundary.
    pub fn quantize(
        &self,
        stream: &CudaStream,
        x: &DeviceBuffer<Bf16>,
        m: usize,
        k: usize,
        codes: &mut DeviceBuffer<u8>,
        scales: &mut DeviceBuffer<f32>,
    ) -> Result<(), GpuError> {
        const KERNEL: &str = "gemm_w8a8_quantize";
        let lens = (x.len(), codes.len(), scales.len());
        let Some(blocks) = quantize_grid(m, k, lens, x.cu_deviceptr()).map_err(fail(KERNEL))?
        else {
            return Ok(());
        };
        let prepared = self
            .module
            .prepare_gemm_w8a8_quantize(LaunchConfig1D::new(blocks, QUANTIZE_THREADS, 0))
            .map_err(text(KERNEL))?;
        crate::launches::record();
        let blocks_of_128 = (m * k / BLOCK) as u64;
        self.module
            .gemm_w8a8_quantize(stream, &prepared, x, blocks_of_128, codes, scales)
            .map_err(text(KERNEL))
    }

    /// `y = a · w^T` by the W8A8 rule (the module documentation): `a` the `[m][k]` e4m3 codes of
    /// the activations with their scales `[m][k / 128]`, `w` the `[n][k]` e4m3 weight with its
    /// grid `[n / 128][k / 128]`, `y` `m x n` BF16, on the configuration `gemm_mma::config`
    /// picks for the shape (a row gets the same bits from all three, and from
    /// [`GemmW8a8Kernels::reference`]). Asynchronous: ordered on `stream`; with `m` zero nothing
    /// is launched.
    ///
    /// Refused ([`GpuError::KernelLaunch`]), with nothing launched, when `n` or `k` is zero or not
    /// a multiple of 128, a size overflows, `m` is above [`MAX_ROWS`], `a` holds fewer than
    /// `m · k` codes, `a_scales` not exactly `m · k / 128` values, `w` fewer than `n · k` codes,
    /// the grid not exactly one cell per 128 x 128 block, `y` fewer than `m · n` values, `a` or
    /// `w` does not start on a 16-byte boundary (the kernels copy 16-byte chunks of both), or the
    /// grid does not fit 32 bits.
    #[allow(clippy::too_many_arguments)]
    pub fn matmul_t(
        &self,
        stream: &CudaStream,
        (a, a_scales): (&DeviceBuffer<u8>, &DeviceBuffer<f32>),
        (w, grid): (&DeviceBuffer<u8>, &DeviceBuffer<f32>),
        m: usize,
        n: usize,
        k: usize,
        y: &mut DeviceBuffer<Bf16>,
    ) -> Result<(), GpuError> {
        let kernel = kernel_name(m, n, k);
        let Some(blocks) =
            checks(Launch::Mma, (a, a_scales), (w, grid), (m, n, k), y).map_err(fail(kernel))?
        else {
            return Ok(());
        };
        let (m, n, k, s) = (m as u64, n as u64, k as u64, stream);
        match config(m as usize, n as usize, k as usize) {
            Config::Small => {
                let launch = LaunchConfig1D::new(blocks, SMALL_THREADS, 0);
                let prepared = self
                    .module
                    .prepare_gemm_w8a8_small(launch)
                    .map_err(text(kernel))?;
                crate::launches::record();
                self.module
                    .gemm_w8a8_small(s, &prepared, a, a_scales, w, grid, m, n, k, y)
            }
            Config::Large => {
                let launch = LaunchConfig1D::new(blocks, TILE_THREADS, LARGE_SHARED_BYTES as u32);
                let module = &self.prompt.module;
                let prepared = module
                    .prepare_gemm_w8a8_large(launch)
                    .map_err(text(kernel))?;
                crate::launches::record();
                module.gemm_w8a8_large(s, &prepared, a, a_scales, w, grid, m, n, k, y)
            }
            Config::Deep => {
                let launch = LaunchConfig1D::new(blocks, TILE_THREADS, DEEP_SHARED_BYTES as u32);
                let module = &self.prompt.module;
                let prepared = module
                    .prepare_gemm_w8a8_deep(launch)
                    .map_err(text(kernel))?;
                crate::launches::record();
                module.gemm_w8a8_deep(s, &prepared, a, a_scales, w, grid, m, n, k, y)
            }
        }
        .map_err(text(kernel))
    }

    /// [`GemmW8a8Kernels::matmul_t`] on `gemm_w8a8_reference`, the readable kernel, whatever the
    /// shape: the bits every configuration must give. The same refusals.
    #[allow(clippy::too_many_arguments)]
    pub fn reference(
        &self,
        stream: &CudaStream,
        (a, a_scales): (&DeviceBuffer<u8>, &DeviceBuffer<f32>),
        (w, grid): (&DeviceBuffer<u8>, &DeviceBuffer<f32>),
        m: usize,
        n: usize,
        k: usize,
        y: &mut DeviceBuffer<Bf16>,
    ) -> Result<(), GpuError> {
        const KERNEL: &str = "gemm_w8a8_reference";
        let Some(blocks) = checks(Launch::Reference, (a, a_scales), (w, grid), (m, n, k), y)
            .map_err(fail(KERNEL))?
        else {
            return Ok(());
        };
        let launch = LaunchConfig1D::new(blocks, REFERENCE_THREADS, 0);
        let prepared = self
            .module
            .prepare_gemm_w8a8_reference(launch)
            .map_err(text(KERNEL))?;
        crate::launches::record();
        let (m, n, k) = (m as u64, n as u64, k as u64);
        self.module
            .gemm_w8a8_reference(stream, &prepared, a, a_scales, w, grid, m, n, k, y)
            .map_err(text(KERNEL))
    }

    /// The registers, local memory and shared memory of each kernel, as [`super::INFO`].
    pub fn resources(&self) -> Result<Vec<(&'static str, KernelResources)>, GpuError> {
        INFO.kernels
            .iter()
            .copied()
            .map(|name| {
                let module = match name {
                    "gemm_w8a8_large" | "gemm_w8a8_deep" => self.prompt.module.as_cuda_module(),
                    _ => self.module.as_cuda_module(),
                };
                Ok((name, kernel_resources(module, name)?))
            })
            .collect()
    }
}

/// A launch error of `kernel` from anything printable.
fn text<E: ToString>(kernel: &'static str) -> impl Fn(E) -> GpuError {
    move |e| GpuError::KernelLaunch {
        kernel,
        detail: e.to_string(),
    }
}

/// A launch error of `kernel` from its detail.
fn fail(kernel: &'static str) -> impl Fn(String) -> GpuError {
    move |detail| GpuError::KernelLaunch { kernel, detail }
}

/// Which kernels a product launch runs on: the configurations, or the reference.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum Launch {
    Mma,
    Reference,
}

/// The host checks of a product launch on device buffers.
fn checks(
    launch: Launch,
    (a, a_scales): (&DeviceBuffer<u8>, &DeviceBuffer<f32>),
    (w, grid): (&DeviceBuffer<u8>, &DeviceBuffer<f32>),
    shape: (usize, usize, usize),
    y: &DeviceBuffer<Bf16>,
) -> Result<Option<u32>, String> {
    product_grid(
        launch,
        shape,
        Lens {
            a: a.len(),
            a_scales: a_scales.len(),
            w: w.len(),
            grid: grid.len(),
            y: y.len(),
        },
        (a.cu_deviceptr(), w.cu_deviceptr()),
    )
}

/// The lengths of a product launch's buffers, in values.
#[derive(Debug, Clone, Copy)]
struct Lens {
    a: usize,
    a_scales: usize,
    w: usize,
    grid: usize,
    y: usize,
}

/// `a · b`, or the error that it overflows.
fn product(a: usize, b: usize) -> Result<usize, String> {
    a.checked_mul(b)
        .ok_or_else(|| format!("{a} x {b} values overflow"))
}

/// The checks of a product launch, in order: `n` and `k`, `m`, the lengths, the alignment of `a`
/// and `w` (device addresses), the grid. Returns the number of blocks, `None` when `m` is zero.
fn product_grid(
    launch: Launch,
    (m, n, k): (usize, usize, usize),
    lens: Lens,
    (a_address, w_address): (u64, u64),
) -> Result<Option<u32>, String> {
    for (name, value) in [("n", n), ("k", k)] {
        if value == 0 || !value.is_multiple_of(BLOCK) {
            return Err(format!(
                "{name} is {value}; it must be a non-zero multiple of {BLOCK}"
            ));
        }
    }
    let nk = product(n, k)?;
    if m > MAX_ROWS {
        return Err(format!("{m} rows; a launch computes at most {MAX_ROWS}"));
    }
    let blocks_k = k / BLOCK;
    for (name, have, need) in [
        ("a", lens.a, product(m, k)?),
        ("w", lens.w, nk),
        ("y", lens.y, product(m, n)?),
    ] {
        if have < need {
            return Err(format!("{name} holds {have} values; it needs {need}"));
        }
    }
    for (name, have, need) in [
        ("a_scales", lens.a_scales, product(m, blocks_k)?),
        ("grid", lens.grid, grid_cells(n, k)),
    ] {
        if have != need {
            return Err(format!(
                "{name} holds {have} values; [{m}][{n}][{k}] has exactly {need}"
            ));
        }
    }
    if m == 0 {
        return Ok(None);
    }
    for (name, address) in [("a", a_address), ("w", w_address)] {
        if misaligned(address) {
            return Err(format!(
                "{name} starts at an address that is not a multiple of {ALIGNMENT}"
            ));
        }
    }
    let blocks = match (launch, config(m, n, k)) {
        (Launch::Reference, _) => m.div_ceil(16).saturating_mul(n / REFERENCE_TILE_N),
        (Launch::Mma, Config::Small) => n / SMALL_TILE_N,
        (Launch::Mma, Config::Large) => m.div_ceil(LARGE_TILE_M).saturating_mul(n / TILE_N),
        (Launch::Mma, Config::Deep) => m.div_ceil(DEEP_TILE_M).saturating_mul(n / TILE_N),
    };
    u32::try_from(blocks)
        .map(Some)
        .map_err(|_| format!("{blocks} blocks do not fit one grid"))
}

/// The checks of a quantize launch (`(x, codes, scales)` lengths, `x`'s address), in order:
/// `k`, the lengths, the alignment, the grid. Returns the number of blocks, `None` when `m` is
/// zero.
fn quantize_grid(
    m: usize,
    k: usize,
    (x_len, codes_len, scales_len): (usize, usize, usize),
    x_address: u64,
) -> Result<Option<u32>, String> {
    if k == 0 || !k.is_multiple_of(BLOCK) {
        return Err(format!(
            "k is {k}; it must be a non-zero multiple of {BLOCK}"
        ));
    }
    let values = product(m, k)?;
    let blocks_k = values / BLOCK;
    for (name, have, need) in [("x", x_len, values), ("codes", codes_len, values)] {
        if have < need {
            return Err(format!("{name} holds {have} values; it needs {need}"));
        }
    }
    if scales_len != blocks_k {
        return Err(format!(
            "scales holds {scales_len} values; [{m}][{k}] has exactly {blocks_k}"
        ));
    }
    if m == 0 {
        return Ok(None);
    }
    if misaligned(x_address) {
        return Err(format!(
            "x starts at an address that is not a multiple of {ALIGNMENT}"
        ));
    }
    let warps_per_block = QUANTIZE_THREADS as usize / 32;
    let blocks = blocks_k.div_ceil(warps_per_block);
    u32::try_from(blocks)
        .map(Some)
        .map_err(|_| format!("{blocks} blocks do not fit one grid"))
}

#[cfg(test)]
mod tests {
    use super::super::{DEEP_SHARED_BYTES, LARGE_SHARED_BYTES, SMALL_SHARED_BYTES};
    use super::*;

    fn lens(m: usize, n: usize, k: usize) -> Lens {
        Lens {
            a: m * k,
            a_scales: m * k / 128,
            w: n * k,
            grid: (n / 128) * (k / 128),
            y: m * n,
        }
    }

    const ALIGNED: (u64, u64) = (1 << 20, 1 << 21);

    #[test]
    fn products_are_refused_or_sized() {
        let run = |m, n, k, l: Lens| product_grid(Launch::Mma, (m, n, k), l, ALIGNED);
        let refused = |m, n, k, l: Lens, why: &str| {
            let err = run(m, n, k, l).unwrap_err();
            assert!(err.contains(why), "{m} {n} {k}: {err}");
        };
        refused(17, 0, 128, lens(17, 128, 128), "n is 0");
        refused(17, 136, 128, lens(17, 128, 128), "n is 136");
        refused(17, 128, 64, lens(17, 128, 128), "k is 64");
        refused(17, 1 << 62, 128, lens(17, 128, 128), "overflow");
        refused(
            MAX_ROWS + 1,
            128,
            128,
            lens(MAX_ROWS + 1, 128, 128),
            "at most",
        );
        let base = lens(17, 256, 256);
        refused(
            17,
            256,
            256,
            Lens {
                a: base.a - 1,
                ..base
            },
            "a holds",
        );
        refused(
            17,
            256,
            256,
            Lens {
                w: base.w - 1,
                ..base
            },
            "w holds",
        );
        refused(
            17,
            256,
            256,
            Lens {
                y: base.y - 1,
                ..base
            },
            "y holds",
        );
        for scales in [base.a_scales - 1, base.a_scales + 1] {
            refused(
                17,
                256,
                256,
                Lens {
                    a_scales: scales,
                    ..base
                },
                "a_scales",
            );
        }
        for grid in [base.grid - 1, base.grid + 1] {
            refused(17, 256, 256, Lens { grid, ..base }, "grid holds");
        }
        for (a, w, name) in [(8, 0, "a starts"), (0, 8, "w starts")] {
            let err = product_grid(
                Launch::Mma,
                (17, 256, 256),
                base,
                (ALIGNED.0 + a, ALIGNED.1 + w),
            )
            .unwrap_err();
            assert!(err.contains(name), "{err}");
        }
        assert_eq!(run(0, 256, 256, lens(0, 256, 256)), Ok(None));
        assert_eq!(run(16, 4096, 4096, lens(16, 4096, 4096)), Ok(Some(128)));
        assert_eq!(run(17, 4096, 4096, lens(17, 4096, 4096)), Ok(Some(32)));
        assert_eq!(
            run(300, 4096, 4096, lens(300, 4096, 4096)),
            Ok(Some(5 * 32))
        );
        assert_eq!(
            run(1143, 4096, 12_288, lens(1143, 4096, 12_288)),
            Ok(Some(18 * 32))
        );
        assert_eq!(
            product_grid(
                Launch::Reference,
                (17, 4096, 4096),
                lens(17, 4096, 4096),
                ALIGNED
            ),
            Ok(Some(2 * 128))
        );
        assert_eq!(kernel_name(16, 4096, 12_288), "gemm_w8a8_small");
        assert_eq!(kernel_name(17, 4096, 12_288), "gemm_w8a8_large");
        assert_eq!(kernel_name(1024, 4096, 12_288), "gemm_w8a8_deep");
    }

    #[test]
    fn quantizes_are_refused_or_sized() {
        let ok = (4 * 256, 4 * 256, 8);
        assert_eq!(quantize_grid(4, 256, ok, 1 << 20), Ok(Some(1)));
        assert_eq!(quantize_grid(0, 256, (0, 0, 0), 1 << 20), Ok(None));
        assert_eq!(
            quantize_grid(
                4096,
                12_288,
                (4096 * 12_288, 4096 * 12_288, 4096 * 96),
                1 << 20
            ),
            Ok(Some(4096 * 96 / 8))
        );
        for (k, l, address, why) in [
            (0, ok, 1 << 20, "k is 0"),
            (192, ok, 1 << 20, "k is 192"),
            (256, (ok.0 - 1, ok.1, ok.2), 1 << 20, "x holds"),
            (256, (ok.0, ok.1 - 1, ok.2), 1 << 20, "codes holds"),
            (256, (ok.0, ok.1, ok.2 - 1), 1 << 20, "scales holds"),
            (256, (ok.0, ok.1, ok.2 + 1), 1 << 20, "exactly 8"),
            (256, ok, (1 << 20) + 8, "x starts"),
        ] {
            let err = quantize_grid(4, k, l, address).unwrap_err();
            assert!(err.contains(why), "{why}: {err}");
        }
    }

    #[test]
    fn the_shared_memory_is_pinned() {
        // gemm_w8a8_small: 4 stages of 16 rows of a and 32 of w, 128 bytes each.
        assert_eq!(SMALL_SHARED_BYTES, 4 * (16 + 32) * 128);
        assert_eq!(SMALL_SHARED_BYTES, 24_576);
        // The prompt configurations' `dynamic_shared`: stages of 64 (large) or 128 (deep) rows of
        // a and 128 of w, 128 bytes each. Two large blocks fit a multiprocessor's 100 KiB.
        assert_eq!(LARGE_SHARED_BYTES, 2 * (64 + 128) * 128);
        assert_eq!(LARGE_SHARED_BYTES, 49_152);
        assert_eq!(DEEP_SHARED_BYTES, 2 * (64 + 128) * 128);
        assert_eq!(DEEP_SHARED_BYTES, 49_152);
    }
}
