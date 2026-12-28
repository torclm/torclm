//! The NVFP4 tensor-core kernels' host side: loading, the launcher and its checks (what it
//! refuses, before anything is launched).

use std::sync::Arc;

use cuda_core::{CudaContext, CudaStream, DeviceBuffer, LaunchConfig1D};
use torclm_gpu::{GpuError, KernelResources, kernel_resources};

use super::kernels;

use super::super::{INFO, MIN_K, PLANT_NONE, SUPER_VALUES, TILE_ROWS, accepts, takes_splits};
use crate::Bf16;
use crate::gemv::{BLOCK_THREADS, MAX_ROWS, misaligned};
use crate::gemv_nvfp4::{Nvfp4Weight, check_matrix};

/// The NVFP4 tensor-core kernels, loaded.
pub(crate) struct Nvfp4Tc {
    module: kernels::LoadedModule,
}

impl Nvfp4Tc {
    /// Loads the kernels compiled into this program.
    pub(crate) fn load(ctx: &Arc<CudaContext>) -> Result<Self, GpuError> {
        // SAFETY: the module is this crate's own `#[cuda_module]`, and the artifact that
        // `cargo oxide build` embeds is compiled from exactly this source.
        let module = unsafe { kernels::load(ctx) }.map_err(|e| GpuError::KernelModule {
            detail: e.to_string(),
        })?;
        Ok(Self { module })
    }

    /// Checks and launches: when `plant` is [`PLANT_NONE`], the entry of the shape's split
    /// count ([`splits`](super::super::splits)), plain or PDL; else the planted entry (plain, unsplit:
    /// the same body at one split). `at_splits` (checks only, with no plant) picks the plain
    /// entry of that count instead of the shape's.
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn launch(
        &self,
        stream: &CudaStream,
        pdl: bool,
        x: &DeviceBuffer<Bf16>,
        w: Nvfp4Weight<'_>,
        (m, n, k): (usize, usize, usize),
        y: &mut DeviceBuffer<Bf16>,
        plant: u32,
        at_splits: Option<usize>,
    ) -> Result<(), GpuError> {
        const KERNEL: &str = "gemv_tc_nvfp4";
        let launch_error = |detail: String| GpuError::KernelLaunch {
            kernel: KERNEL,
            detail,
        };
        let splits = match (plant, at_splits) {
            (PLANT_NONE, Some(s)) if takes_splits(k, s) => s,
            (PLANT_NONE, Some(s)) => {
                return Err(launch_error(format!(
                    "{s} blocks a tile do not take k {k} (1, 2 or 4, a super-chunk a warp)"
                )));
            }
            (_, Some(_)) => {
                return Err(launch_error(
                    "a planted launch takes its own split count".to_string(),
                ));
            }
            (PLANT_NONE, None) => super::super::splits(n, k),
            (_, None) => 1,
        };
        let config = launch_config(KERNEL, (x, m), w, (n, k, splits), y)?;
        let args = (m as u64, n as u64, k as u64);
        if plant != PLANT_NONE {
            let prepared = self
                .module
                .prepare_gemv_tc_nvfp4_planted(config)
                .map_err(|e| launch_error(e.to_string()))?;
            crate::launches::record();
            return self
                .module
                .gemv_tc_nvfp4_planted(
                    stream, &prepared, x, w.packed, w.scales, w.global, args.0, args.1, args.2, y,
                    plant,
                )
                .map_err(|e| launch_error(e.to_string()));
        }
        match splits {
            1 => crate::pdl::launch_entry!(
                self.module,
                pdl,
                config,
                launch_error,
                [prepare_gemv_tc_nvfp4, gemv_tc_nvfp4],
                [prepare_gemv_tc_nvfp4_pdl, gemv_tc_nvfp4_pdl],
                stream,
                (x, w.packed, w.scales, w.global, args.0, args.1, args.2, y,)
            ),
            2 => crate::pdl::launch_entry!(
                self.module,
                pdl,
                config,
                launch_error,
                [prepare_gemv_tc_nvfp4_split2, gemv_tc_nvfp4_split2],
                [prepare_gemv_tc_nvfp4_split2_pdl, gemv_tc_nvfp4_split2_pdl],
                stream,
                (x, w.packed, w.scales, w.global, args.0, args.1, args.2, y,)
            ),
            _ => crate::pdl::launch_entry!(
                self.module,
                pdl,
                config,
                launch_error,
                [prepare_gemv_tc_nvfp4_split4, gemv_tc_nvfp4_split4],
                [prepare_gemv_tc_nvfp4_split4_pdl, gemv_tc_nvfp4_split4_pdl],
                stream,
                (x, w.packed, w.scales, w.global, args.0, args.1, args.2, y,)
            ),
        }
    }

    /// The registers, local memory and shared memory of each NVFP4 kernel of [`INFO`].
    pub(crate) fn resources(&self) -> Result<Vec<(&'static str, KernelResources)>, GpuError> {
        INFO.kernels
            .iter()
            .copied()
            .filter(|name| name.starts_with("gemv_tc_nvfp4"))
            .map(|name| Ok((name, kernel_resources(self.module.as_cuda_module(), name)?)))
            .collect()
    }
}

/// The host checks of a launch, in order: `m`, the shape ([`accepts`]), the matrix
/// (`check_matrix`), the alignments of `packed`, `scales` and `x`, then the lengths of `x` and
/// `y`. Returns `n / 16 · splits` blocks of 256 threads.
fn launch_config(
    kernel: &'static str,
    (x, m): (&DeviceBuffer<Bf16>, usize),
    w: Nvfp4Weight<'_>,
    (n, k, splits): (usize, usize, usize),
    y: &DeviceBuffer<Bf16>,
) -> Result<LaunchConfig1D, GpuError> {
    let launch_error = |detail: String| GpuError::KernelLaunch { kernel, detail };
    if m == 0 || m > MAX_ROWS {
        return Err(launch_error(format!(
            "m is {m}; it must be between 1 and {MAX_ROWS}"
        )));
    }
    if !accepts(n, k) {
        return Err(launch_error(format!(
            "{n} x {k} is not taken: n must be a non-zero multiple of {TILE_ROWS}, k a multiple \
             of {SUPER_VALUES} of at least {}",
            MIN_K
        )));
    }
    check_matrix(kernel, w, n, k)?;
    if misaligned(w.packed.cu_deviceptr()) {
        return Err(launch_error(
            "packed starts at an address that is not a multiple of 16".to_string(),
        ));
    }
    if !w.scales.cu_deviceptr().is_multiple_of(2) {
        return Err(launch_error(
            "scales starts at an address that is not a multiple of 2".to_string(),
        ));
    }
    if misaligned(x.cu_deviceptr()) {
        return Err(launch_error(
            "x starts at an address that is not a multiple of 16".to_string(),
        ));
    }
    // m <= 16 and n · k fits (check_matrix), so m · k and m · n fit too.
    for (name, have, need) in [("x", x.len(), m * k), ("y", y.len(), m * n)] {
        if have < need {
            return Err(launch_error(format!(
                "{name} holds {have} values; it needs {need}"
            )));
        }
    }
    let blocks = u32::try_from(n / TILE_ROWS * splits)
        .map_err(|_| launch_error(format!("{n} rows do not fit one grid")))?;
    Ok(LaunchConfig1D::new(blocks, BLOCK_THREADS, 0))
}
