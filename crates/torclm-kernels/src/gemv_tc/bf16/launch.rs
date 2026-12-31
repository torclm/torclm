//! The BF16 tensor-core kernels' host side: loading, the launcher and its checks (what it refuses,
//! before anything is launched).

use std::sync::Arc;

use cuda_core::{CudaContext, CudaStream, DeviceBuffer, LaunchConfig1D};
use torclm_gpu::{GpuError, KernelResources, kernel_resources};

use super::super::{
    INFO, MIN_K, PLANT_NEXT_SCALE, PLANT_NONE, PLANT_RANK_ORDER, SUPER_VALUES, TILE_ROWS, accepts,
    splits,
};
use super::{SHARED_BYTES, kernels};
use crate::Bf16;
use crate::gemv::{BLOCK_THREADS, MAX_ROWS, misaligned};

/// The BF16 tensor-core kernels, loaded.
pub(crate) struct Bf16Tc {
    module: kernels::LoadedModule,
}

impl Bf16Tc {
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
    /// count ([`splits`]), plain or PDL; else a planted entry (plain): the unsplit one, or for
    /// the rank-order plant the 4-block one (refused unless the shape splits in 4). A BF16
    /// weight has no scale: the next-scale plant is refused.
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn launch(
        &self,
        stream: &CudaStream,
        pdl: bool,
        x: &DeviceBuffer<Bf16>,
        w: &DeviceBuffer<Bf16>,
        (m, n, k): (usize, usize, usize),
        y: &mut DeviceBuffer<Bf16>,
        plant: u32,
    ) -> Result<(), GpuError> {
        const KERNEL: &str = "gemv_tc_bf16";
        let launch_error = |detail: String| GpuError::KernelLaunch {
            kernel: KERNEL,
            detail,
        };
        let splits = match plant {
            PLANT_NONE => splits(n, k),
            PLANT_NEXT_SCALE => {
                return Err(launch_error(
                    "a BF16 weight has no scale to take from the next block".to_string(),
                ));
            }
            PLANT_RANK_ORDER => {
                if accepts(n, k) && splits(n, k) != 4 {
                    return Err(launch_error(format!(
                        "the rank-order plant needs a shape split in 4 blocks, not {n} x {k}"
                    )));
                }
                4
            }
            _ => 1,
        };
        let config = launch_config(KERNEL, (x, m), w, (n, k, splits), y)?;
        let args = (m as u64, n as u64, k as u64);
        if plant == PLANT_RANK_ORDER {
            let prepared = self
                .module
                .prepare_gemv_tc_bf16_planted_split4(config)
                .map_err(|e| launch_error(e.to_string()))?;
            crate::launches::record();
            return self
                .module
                .gemv_tc_bf16_planted_split4(
                    stream, &prepared, x, w, args.0, args.1, args.2, y, plant,
                )
                .map_err(|e| launch_error(e.to_string()));
        }
        if plant != PLANT_NONE {
            let prepared = self
                .module
                .prepare_gemv_tc_bf16_planted(config)
                .map_err(|e| launch_error(e.to_string()))?;
            crate::launches::record();
            return self
                .module
                .gemv_tc_bf16_planted(stream, &prepared, x, w, args.0, args.1, args.2, y, plant)
                .map_err(|e| launch_error(e.to_string()));
        }
        match splits {
            1 => crate::pdl::launch_entry!(
                self.module,
                pdl,
                config,
                launch_error,
                [prepare_gemv_tc_bf16, gemv_tc_bf16],
                [prepare_gemv_tc_bf16_pdl, gemv_tc_bf16_pdl],
                stream,
                (x, w, args.0, args.1, args.2, y,)
            ),
            2 => crate::pdl::launch_entry!(
                self.module,
                pdl,
                config,
                launch_error,
                [prepare_gemv_tc_bf16_split2, gemv_tc_bf16_split2],
                [prepare_gemv_tc_bf16_split2_pdl, gemv_tc_bf16_split2_pdl],
                stream,
                (x, w, args.0, args.1, args.2, y,)
            ),
            _ => crate::pdl::launch_entry!(
                self.module,
                pdl,
                config,
                launch_error,
                [prepare_gemv_tc_bf16_split4, gemv_tc_bf16_split4],
                [prepare_gemv_tc_bf16_split4_pdl, gemv_tc_bf16_split4_pdl],
                stream,
                (x, w, args.0, args.1, args.2, y,)
            ),
        }
    }

    /// The registers, local memory and shared memory of each BF16 kernel of [`INFO`].
    pub(crate) fn resources(&self) -> Result<Vec<(&'static str, KernelResources)>, GpuError> {
        INFO.kernels
            .iter()
            .copied()
            .filter(|name| name.starts_with("gemv_tc_bf16"))
            .map(|name| Ok((name, kernel_resources(self.module.as_cuda_module(), name)?)))
            .collect()
    }
}

/// The host checks of a launch, in order: `m`, the shape ([`accepts`]), the length of `w`, the
/// alignments of `w` and `x` (16 bytes), then the lengths of `x` and `y`. Returns `n / 16 ·
/// splits` blocks of 256 threads with [`SHARED_BYTES`] of dynamic shared memory.
fn launch_config(
    kernel: &'static str,
    (x, m): (&DeviceBuffer<Bf16>, usize),
    w: &DeviceBuffer<Bf16>,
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
             of {SUPER_VALUES} of at least {MIN_K}"
        )));
    }
    let values = n
        .checked_mul(k)
        .ok_or_else(|| launch_error(format!("{n} x {k} overflows")))?;
    if w.len() < values {
        return Err(launch_error(format!(
            "w holds {} values; it needs {values}",
            w.len()
        )));
    }
    if misaligned(w.cu_deviceptr()) {
        return Err(launch_error(
            "w starts at an address that is not a multiple of 16".to_string(),
        ));
    }
    if misaligned(x.cu_deviceptr()) {
        return Err(launch_error(
            "x starts at an address that is not a multiple of 16".to_string(),
        ));
    }
    // m <= 16 and n · k fits, so m · k and m · n fit too.
    for (name, have, need) in [("x", x.len(), m * k), ("y", y.len(), m * n)] {
        if have < need {
            return Err(launch_error(format!(
                "{name} holds {have} values; it needs {need}"
            )));
        }
    }
    let blocks = u32::try_from(n / TILE_ROWS * splits)
        .map_err(|_| launch_error(format!("{n} rows do not fit one grid")))?;
    Ok(LaunchConfig1D::new(
        blocks,
        BLOCK_THREADS,
        SHARED_BYTES as u32,
    ))
}
