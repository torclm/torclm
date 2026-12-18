//! Embedding gather: copies the rows of a table named by a list of token ids.
//!
//! It serves the embedding lookup and, the same way, the choice of the logit rows to keep. It
//! changes no value, so its result must equal the CPU gather bit for bit. The kernel is its own
//! readable reference: a gather has nothing a faster version could do differently yet.

use std::sync::Arc;

use cuda_core::{CudaContext, CudaStream, DeviceBuffer, LaunchConfig2D};
use cuda_device::thread::{Runtime2DIndex, ThreadIndex};
use cuda_device::{
    DisjointSlice, cuda_module, kernel, launch_contract, programmatic_dependent_launch, thread,
};
use cuda_host::RowWidth;
use torclm_gpu::{GpuError, KernelResources, kernel_resources};

use crate::Bf16;
use crate::registry::ModuleInfo;

/// Threads in a block: the kernel's `block = (256, 1, 1)`, kept equal by hand (the attribute
/// takes literals).
pub const BLOCK_THREADS: u32 = 256;

/// Most rows one launch can gather: the grid's y dimension.
pub const MAX_ROWS: u32 = 65_535;

/// This module in the [registry](crate::registry).
pub const INFO: ModuleInfo = ModuleInfo {
    name: "embed",
    kernels: &["embed_gather_rows", "embed_gather_rows_pdl"],
};

#[cuda_module]
mod kernels {
    use super::*;

    /// One thread per output value: the thread at column `c` of row `r` of the grid copies value
    /// `c` of row `ids[r]` of `table` to value `c` of row `r` of `out` (rows of `width` values).
    /// The output is a `DisjointSlice` indexed by (row, column) with the row width bound by the
    /// host, so the write is the safe `get_mut`.
    ///
    /// An id at or past `rows_in_table` writes nothing: the CPU has already refused such an
    /// id, and a launch contract cannot see device memory, so the kernel checks it too. The
    /// output row is then left as it was.
    #[kernel]
    #[launch_contract(
        domain = 2,
        block = (256, 1, 1),
        requires = (table.len() >= rows_in_table * width, out.len() >= ids.len() * width)
    )]
    pub fn embed_gather_rows(
        table: &[Bf16],
        width: u64,
        rows_in_table: u64,
        ids: &[u32],
        mut out: DisjointSlice<Bf16, Runtime2DIndex>,
    ) {
        // The wait before the cell's index: `index_2d_runtime` branches on the output's row
        // width, and a branch the compiler placed before a wait inside the body could skip it.
        crate::pdl::wait();
        let idx = thread::index_2d_runtime(&out);
        body(table, width, rows_in_table, ids, idx, &mut out);
    }

    /// `embed_gather_rows` launched with programmatic dependent launch: the same body.
    #[kernel]
    #[launch_contract(
        domain = 2,
        block = (256, 1, 1),
        requires = (table.len() >= rows_in_table * width, out.len() >= ids.len() * width)
    )]
    #[programmatic_dependent_launch]
    pub fn embed_gather_rows_pdl(
        table: &[Bf16],
        width: u64,
        rows_in_table: u64,
        ids: &[u32],
        mut out: DisjointSlice<Bf16, Runtime2DIndex>,
    ) {
        // The wait before the cell's index: `index_2d_runtime` branches on the output's row
        // width, and a branch the compiler placed before a wait inside the body could skip it.
        crate::pdl::wait();
        let idx = thread::index_2d_runtime(&out);
        body(table, width, rows_in_table, ids, idx, &mut out);
    }

    /// The body of both entries, called right after the wait ([PDL contract](crate::pdl)): lets
    /// the kernel after it start once the value is read. `idx` is the thread's cell, `None` past
    /// the output.
    #[inline(always)]
    fn body(
        table: &[Bf16],
        width: u64,
        rows_in_table: u64,
        ids: &[u32],
        idx: Option<ThreadIndex<'_, Runtime2DIndex>>,
        out: &mut DisjointSlice<Bf16, Runtime2DIndex>,
    ) {
        let Some(idx) = idx else {
            return;
        };
        let (row, col) = (idx.row(), idx.col());
        if row >= ids.len() || col as u64 >= width {
            return;
        }
        // SAFETY: row < ids.len(), checked just above.
        let id = u64::from(unsafe { *ids.get_unchecked(row) });
        if id >= rows_in_table {
            return;
        }
        // SAFETY: id < rows_in_table and col < width, so id * width + col < rows_in_table * width
        // <= table.len() (launch contract).
        let value = unsafe { *table.get_unchecked((id * width) as usize + col) };
        crate::pdl::trigger(crate::pdl::TRIGGER_ROWS);
        // Each thread owns the cell (row, col); `None` past the end of `out`.
        if let Some(cell) = out.get_mut(idx) {
            *cell = value;
        }
    }
}

/// The embedding kernels, loaded on a device.
pub struct EmbedKernels {
    module: kernels::LoadedModule,
    pdl: bool,
}

impl EmbedKernels {
    /// Loads the kernels compiled into this program (`cargo oxide build`, never JIT).
    pub fn load(ctx: &Arc<CudaContext>) -> Result<Self, GpuError> {
        // SAFETY: the module is this crate's own `#[cuda_module]`, and the artifact that
        // `cargo oxide build` embeds is compiled from exactly this source.
        let module = unsafe { kernels::load(ctx) }.map_err(|e| GpuError::KernelModule {
            detail: e.to_string(),
        })?;
        Ok(Self { module, pdl: false })
    }

    /// Launches the PDL entries (`embed_gather_rows_pdl`) from now on when `on`, the plain ones when off (the
    /// default).
    pub fn set_pdl(&mut self, on: bool) {
        self.pdl = on;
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
        // The grid is (blocks across a row, rows); a grid has at most 65,535 rows.
        let rows = u32::try_from(ids.len())
            .ok()
            .filter(|&r| r <= MAX_ROWS)
            .ok_or_else(|| {
                launch_error(format!(
                    "{} ids; a launch holds at most {MAX_ROWS}",
                    ids.len()
                ))
            })?;
        let row_width = u32::try_from(width)
            .map_err(|_| launch_error(format!("row width {width} does not fit 32 bits")))?;
        if rows == 0 {
            return Ok(());
        }
        let blocks_across = row_width.div_ceil(BLOCK_THREADS);
        let config = LaunchConfig2D::new((blocks_across, rows), (BLOCK_THREADS, 1), 0);
        crate::pdl::launch_entry!(
            self.module,
            self.pdl,
            config,
            launch_error,
            [prepare_embed_gather_rows, embed_gather_rows],
            [prepare_embed_gather_rows_pdl, embed_gather_rows_pdl],
            stream,
            (
                table,
                width as u64,
                rows_in_table as u64,
                ids,
                RowWidth::new(out, row_width),
            )
        )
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
