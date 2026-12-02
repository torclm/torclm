//! Embedding gather: copies the rows of a table named by a list of token ids.
//!
//! It serves the embedding lookup and, the same way, the choice of the logit rows to keep. It
//! changes no value, so its result must equal the CPU gather bit for bit. The kernel is its own
//! readable reference: a gather has nothing a faster version could do differently yet.

use std::sync::Arc;

use cuda_core::{CudaContext, CudaStream, DeviceBuffer, LaunchConfig1D};
use cuda_device::{DisjointSlice, cuda_module, kernel, launch_contract, thread};
use torclm_gpu::{GpuError, KernelResources, kernel_resources};

use crate::Bf16;
use crate::registry::ModuleInfo;

/// Threads in a block: the kernel's `block = (256, 1, 1)`, kept equal by hand (the attribute
/// takes literals).
pub const BLOCK_THREADS: u32 = 256;

/// This module in the [registry](crate::registry).
pub const INFO: ModuleInfo = ModuleInfo {
    name: "embed",
    kernels: &["embed_gather_rows"],
};

#[cuda_module]
mod kernels {
    use super::*;

    /// One block per output row. Block `r` copies row `ids[r]` of `table` (rows of `width`
    /// values) to row `r` of `out`: thread `t` copies values `t`, `t + 256`, and so on.
    ///
    /// An id at or past `rows_in_table` writes nothing: the CPU has already refused such an
    /// id, and a launch contract cannot see device memory, so the kernel checks it too. The
    /// output row is then left as it was.
    #[kernel]
    #[launch_contract(
        domain = 1,
        block = (256, 1, 1),
        requires = (table.len() >= rows_in_table * width, out.len() >= ids.len() * width)
    )]
    pub fn embed_gather_rows(
        table: &[Bf16],
        width: u64,
        rows_in_table: u64,
        ids: &[u32],
        mut out: DisjointSlice<Bf16>,
    ) {
        let row = thread::blockIdx_x() as usize;
        if row >= ids.len() {
            return;
        }
        // SAFETY: row < ids.len(), checked just above.
        let id = u64::from(unsafe { *ids.get_unchecked(row) });
        if id >= rows_in_table {
            return;
        }
        let (width, src, dst) = (width as usize, (id * width) as usize, row * width as usize);
        let mut j = thread::threadIdx_x() as usize;
        while j < width {
            // SAFETY: id < rows_in_table, so src + j < rows_in_table * width <= table.len()
            // (launch contract); row < ids.len(), so dst + j < ids.len() * width <= out.len().
            // Only this block writes row `row`, and each of its threads different values.
            unsafe { *out.get_unchecked_mut(dst + j) = *table.get_unchecked(src + j) };
            j += BLOCK_THREADS as usize;
        }
    }
}

/// The embedding kernels, loaded on a device.
pub struct EmbedKernels {
    module: kernels::LoadedModule,
}

impl EmbedKernels {
    /// Loads the kernels compiled into this program (`cargo oxide build`, never JIT).
    pub fn load(ctx: &Arc<CudaContext>) -> Result<Self, GpuError> {
        // SAFETY: the module is this crate's own `#[cuda_module]`, and the artifact that
        // `cargo oxide build` embeds is compiled from exactly this source.
        let module = unsafe { kernels::load(ctx) }.map_err(|e| GpuError::KernelModule {
            detail: e.to_string(),
        })?;
        Ok(Self { module })
    }

    /// Copies row `ids[r]` of `table` (`rows_in_table` rows of `width` values) to row `r` of
    /// `out`, for every `r`. Asynchronous: ordered on `stream`.
    ///
    /// Refused ([`GpuError::KernelLaunch`]) when `table` holds fewer than `rows_in_table * width`
    /// values, `out` fewer than `ids.len() * width`, or `width` is zero. An id at or past
    /// `rows_in_table` leaves its output row unwritten (callers refuse such ids first).
    pub fn gather_rows(
        &self,
        stream: &CudaStream,
        table: &DeviceBuffer<Bf16>,
        width: usize,
        rows_in_table: usize,
        ids: &DeviceBuffer<u32>,
        out: &mut DeviceBuffer<Bf16>,
    ) -> Result<(), GpuError> {
        let launch_error = |detail: String| GpuError::KernelLaunch {
            kernel: "embed_gather_rows",
            detail,
        };
        if width == 0 {
            return Err(launch_error("the row width is zero".to_string()));
        }
        let rows = u32::try_from(ids.len())
            .map_err(|_| launch_error(format!("{} ids do not fit one grid", ids.len())))?;
        if rows == 0 {
            return Ok(());
        }
        let config = LaunchConfig1D::new(rows, BLOCK_THREADS, 0);
        let prepared = self
            .module
            .prepare_embed_gather_rows(config)
            .map_err(|e| launch_error(e.to_string()))?;
        self.module
            .embed_gather_rows(
                stream,
                &prepared,
                table,
                width as u64,
                rows_in_table as u64,
                ids,
                out,
            )
            .map_err(|e| launch_error(e.to_string()))
    }

    /// The registers, local memory and shared memory of each kernel, as [`INFO`].
    pub fn resources(&self) -> Result<Vec<(&'static str, KernelResources)>, GpuError> {
        INFO.kernels
            .iter()
            .copied()
            .map(|name| Ok((name, kernel_resources(self.module.as_cuda_module(), name)?)))
            .collect()
    }
}
