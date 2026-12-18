//! Probe kernels for programmatic dependent launch (PDL): a slow writer, the reader written to
//! the PDL contract, and three planted breaches of it. They exist for the first proofs (0.5.0)
//! and the order checks of later kernels; nothing on the serving path launches them.
//!
//! **The contract** (0.5.0 design §4.1): in a PDL entry, no global load or store of step data, no
//! `return` and no `launch_dependents` before `griddepcontrol.wait`, and every block executes the
//! wait. A kernel launched with PDL may start before the kernel ahead of it on the stream has
//! finished, as soon as every block of that kernel has called `launch_dependents` or exited; its
//! `griddepcontrol.wait` then waits for that kernel's completion and memory flush.
//!
//! - [`pdl_probe_slow_writer`](kernels::pdl_probe_slow_writer) calls `launch_dependents` first,
//!   so its dependent really starts beside it, spins for a number of clock cycles, and only then
//!   copies `src` into `dst`. It reads `src` through a writable slice so the read is an ordinary
//!   coherent load made after the spin (a read-only slice may be loaded early through the
//!   non-coherent path).
//! - [`pdl_probe_reader_pdl`](kernels::pdl_probe_reader_pdl) is the contract form: the wait is its
//!   first statement, the bounds `return` after it.
//! - [`pdl_probe_reader`](kernels::pdl_probe_reader) is the same copy launched plainly.
//! - Planted: [`pdl_probe_early_read_pdl`](kernels::pdl_probe_early_read_pdl) reads before the
//!   wait (it sees the writer's poison), [`pdl_probe_early_store_pdl`](kernels::pdl_probe_early_store_pdl)
//!   stores into the writer's source before the wait (the writer copies the corruption), and
//!   [`pdl_probe_exit_before_wait_pdl`](kernels::pdl_probe_exit_before_wait_pdl) returns from
//!   block 0 before the wait (launched as one block, it completes at once, so the kernel after it
//!   starts while the writer still runs).

use std::sync::Arc;

use cuda_core::{CudaContext, CudaStream, DeviceBuffer, LaunchConfig1D};
use cuda_device::{
    DisjointSlice, cuda_module, debug, fence, grid, kernel, launch_contract,
    programmatic_dependent_launch, thread,
};
use torclm_gpu::{GpuError, KernelResources, kernel_resources};

use crate::registry::ModuleInfo;

/// Threads in a block: every kernel's `block = (256, 1, 1)`, kept equal by hand.
pub const BLOCK_THREADS: u32 = 256;

/// This module in the [registry](crate::registry).
pub const INFO: ModuleInfo = ModuleInfo {
    name: "pdl_probe",
    kernels: &[
        "pdl_probe_slow_writer",
        "pdl_probe_reader_pdl",
        "pdl_probe_reader",
        "pdl_probe_early_read_pdl",
        "pdl_probe_early_store_pdl",
        "pdl_probe_exit_before_wait_pdl",
    ],
};

#[cuda_module]
mod kernels {
    use super::*;

    /// Lets its dependents start at once, spins `delay_cycles` SM clock cycles, then thread `t`
    /// copies `src[t]` to `dst[t]` for `t < n`. Launched plainly: it is the kernel ahead.
    #[kernel]
    #[launch_contract(
        domain = 1,
        block = (256, 1, 1),
        requires = (src.len() >= n, dst.len() >= n)
    )]
    pub fn pdl_probe_slow_writer(
        n: u64,
        delay_cycles: u64,
        mut src: DisjointSlice<u32>,
        mut dst: DisjointSlice<u32>,
    ) {
        // SAFETY: the probe's purpose: a dependent launched with PDL may start now. The
        // dependents it is paired with either wait before touching what this kernel writes (the
        // contract form) or are planted breaches whose race is the thing measured.
        unsafe { grid::dependency::trigger_dependents() };
        let start = debug::clock64();
        while debug::clock64().wrapping_sub(start) < delay_cycles {}
        // Keeps the copy below after the spin: no load of `src` is moved above a fence.
        fence::threadfence();
        let t = thread::index_1d().get();
        if t >= n as usize {
            return;
        }
        // SAFETY: t < n <= src.len() and t < n <= dst.len() (launch contract); each thread
        // touches only slot `t` of each.
        unsafe {
            let v = *src.get_unchecked_mut(t);
            *dst.get_unchecked_mut(t) = v;
        }
    }

    /// The contract form: waits first, then thread `t` copies `src[t]` to `dst[t]` for `t < n`,
    /// then lets its own dependents start.
    #[kernel]
    #[launch_contract(
        domain = 1,
        block = (256, 1, 1),
        requires = (src.len() >= n, dst.len() >= n)
    )]
    #[programmatic_dependent_launch]
    pub fn pdl_probe_reader_pdl(src: &[u32], n: u64, mut dst: DisjointSlice<u32>) {
        let idx = thread::index_1d();
        let t = idx.get();
        // SAFETY: the PDL contract: nothing global is read or written before this wait, and
        // every thread of every block reaches it.
        unsafe { grid::dependency::wait() };
        if t >= n as usize {
            return;
        }
        // SAFETY: t < n <= src.len() (launch contract).
        let v = unsafe { *src.get_unchecked(t) };
        if let Some(slot) = dst.get_mut(idx) {
            *slot = v;
        }
        // SAFETY: after the wait and the copy; the kernel after this one waits for its
        // completion before it reads `dst`.
        unsafe { grid::dependency::trigger_dependents() };
    }

    /// Thread `t` copies `src[t]` to `dst[t]` for `t < n`; launched plainly.
    #[kernel]
    #[launch_contract(
        domain = 1,
        block = (256, 1, 1),
        requires = (src.len() >= n, dst.len() >= n)
    )]
    pub fn pdl_probe_reader(src: &[u32], n: u64, mut dst: DisjointSlice<u32>) {
        let idx = thread::index_1d();
        let t = idx.get();
        if t >= n as usize {
            return;
        }
        // SAFETY: t < n <= src.len() (launch contract).
        let v = unsafe { *src.get_unchecked(t) };
        if let Some(slot) = dst.get_mut(idx) {
            *slot = v;
        }
    }

    /// Planted: reads `src[t]` before the wait, so it can see what the writer has not written
    /// yet. Never on a serving path.
    #[kernel]
    #[launch_contract(
        domain = 1,
        block = (256, 1, 1),
        requires = (src.len() >= n, dst.len() >= n)
    )]
    #[programmatic_dependent_launch]
    pub fn pdl_probe_early_read_pdl(src: &[u32], n: u64, mut dst: DisjointSlice<u32>) {
        let idx = thread::index_1d();
        let t = idx.get();
        let v = if t < n as usize {
            // SAFETY: t < n <= src.len() (launch contract).
            unsafe { *src.get_unchecked(t) }
        } else {
            0
        };
        // SAFETY: planted breach of the PDL contract (the read above); the wait itself is valid.
        unsafe { grid::dependency::wait() };
        if t >= n as usize {
            return;
        }
        if let Some(slot) = dst.get_mut(idx) {
            *slot = v;
        }
    }

    /// Planted: stores `poison` into `victim[t]` (the writer's source) before the wait, so the
    /// writer can copy the poison. Never on a serving path.
    #[kernel]
    #[launch_contract(domain = 1, block = (256, 1, 1), requires = (victim.len() >= n))]
    #[programmatic_dependent_launch]
    pub fn pdl_probe_early_store_pdl(n: u64, poison: u32, mut victim: DisjointSlice<u32>) {
        let t = thread::index_1d().get();
        if t < n as usize {
            // SAFETY: t < n <= victim.len() (launch contract); each thread writes its own slot.
            unsafe { *victim.get_unchecked_mut(t) = poison };
        }
        // SAFETY: planted breach of the PDL contract (the store above); the wait itself is valid.
        unsafe { grid::dependency::wait() };
    }

    /// Planted: block 0 returns before the wait; the other blocks wait, then copy `src[t]` to
    /// `dst[t]` for `t < n`. Launched with one block it waits for nothing and completes at once,
    /// so the kernel after it starts while the kernel before it still runs. Never on a serving path.
    #[kernel]
    #[launch_contract(
        domain = 1,
        block = (256, 1, 1),
        requires = (src.len() >= n, dst.len() >= n)
    )]
    #[programmatic_dependent_launch]
    pub fn pdl_probe_exit_before_wait_pdl(src: &[u32], n: u64, mut dst: DisjointSlice<u32>) {
        if thread::blockIdx_x() == 0 {
            return;
        }
        let idx = thread::index_1d();
        let t = idx.get();
        // SAFETY: planted breach of the PDL contract (the return above); the wait itself is valid.
        unsafe { grid::dependency::wait() };
        if t >= n as usize {
            return;
        }
        // SAFETY: t < n <= src.len() (launch contract).
        let v = unsafe { *src.get_unchecked(t) };
        if let Some(slot) = dst.get_mut(idx) {
            *slot = v;
        }
    }
}

/// The PDL probe kernels, loaded on a device.
pub struct PdlProbeKernels {
    module: kernels::LoadedModule,
}

/// The grid for `n` values, one thread each, refused when `n` is zero or too big.
fn blocks_for(kernel: &'static str, n: usize) -> Result<u32, GpuError> {
    u32::try_from(n.div_ceil(BLOCK_THREADS as usize))
        .ok()
        .filter(|b| *b > 0)
        .ok_or_else(|| GpuError::KernelLaunch {
            kernel,
            detail: format!("{n} values: the probe needs between 1 and one grid of them"),
        })
}

/// Refuses buffers shorter than `n` values.
fn check_len(kernel: &'static str, n: usize, lens: &[usize]) -> Result<(), GpuError> {
    match lens.iter().find(|len| **len < n) {
        Some(len) => Err(GpuError::KernelLaunch {
            kernel,
            detail: format!("a buffer holds {len} values; the probe copies {n}"),
        }),
        None => Ok(()),
    }
}

impl PdlProbeKernels {
    /// Loads the kernels compiled into this program (`cargo oxide build`, never JIT).
    pub fn load(ctx: &Arc<CudaContext>) -> Result<Self, GpuError> {
        // SAFETY: the module is this crate's own `#[cuda_module]`, and the artifact that
        // `cargo oxide build` embeds is compiled from exactly this source.
        let module = unsafe { kernels::load(ctx) }.map_err(|e| GpuError::KernelModule {
            detail: e.to_string(),
        })?;
        Ok(Self { module })
    }

    /// The slow writer: `dst[..n] = src[..n]` after `delay_cycles` SM clock cycles, its
    /// dependents let start at once. Plain launch. Refused when `n` is zero, beyond one grid,
    /// or more than a buffer holds.
    pub fn slow_writer(
        &self,
        stream: &CudaStream,
        src: &mut DeviceBuffer<u32>,
        dst: &mut DeviceBuffer<u32>,
        n: usize,
        delay_cycles: u64,
    ) -> Result<(), GpuError> {
        const K: &str = "pdl_probe_slow_writer";
        check_len(K, n, &[src.len(), dst.len()])?;
        let config = LaunchConfig1D::new(blocks_for(K, n)?, BLOCK_THREADS, 0);
        let prepared = self
            .module
            .prepare_pdl_probe_slow_writer(config)
            .map_err(|e| launch_error(K, e.to_string()))?;
        crate::launches::record();
        self.module
            .pdl_probe_slow_writer(stream, &prepared, n as u64, delay_cycles, src, dst)
            .map_err(|e| launch_error(K, e.to_string()))
    }

    /// `dst[..n] = src[..n]`: the contract-form reader with PDL (`pdl = true`), or the plain
    /// reader. Refused as [`slow_writer`](Self::slow_writer).
    pub fn reader(
        &self,
        stream: &CudaStream,
        src: &DeviceBuffer<u32>,
        dst: &mut DeviceBuffer<u32>,
        n: usize,
        pdl: bool,
    ) -> Result<(), GpuError> {
        let k = if pdl {
            "pdl_probe_reader_pdl"
        } else {
            "pdl_probe_reader"
        };
        check_len(k, n, &[src.len(), dst.len()])?;
        let config = LaunchConfig1D::new(blocks_for(k, n)?, BLOCK_THREADS, 0);
        let launched = if pdl {
            let prepared = self
                .module
                .prepare_pdl_probe_reader_pdl(config)
                .map_err(|e| launch_error(k, e.to_string()))?;
            crate::launches::record();
            self.module
                .pdl_probe_reader_pdl(stream, &prepared, src, n as u64, dst)
        } else {
            let prepared = self
                .module
                .prepare_pdl_probe_reader(config)
                .map_err(|e| launch_error(k, e.to_string()))?;
            crate::launches::record();
            self.module
                .pdl_probe_reader(stream, &prepared, src, n as u64, dst)
        };
        launched.map_err(|e| launch_error(k, e.to_string()))
    }

    /// Planted: `dst[..n] = src[..n]` read before the wait, with PDL. Refused as
    /// [`slow_writer`](Self::slow_writer).
    pub fn early_read(
        &self,
        stream: &CudaStream,
        src: &DeviceBuffer<u32>,
        dst: &mut DeviceBuffer<u32>,
        n: usize,
    ) -> Result<(), GpuError> {
        const K: &str = "pdl_probe_early_read_pdl";
        check_len(K, n, &[src.len(), dst.len()])?;
        let config = LaunchConfig1D::new(blocks_for(K, n)?, BLOCK_THREADS, 0);
        let prepared = self
            .module
            .prepare_pdl_probe_early_read_pdl(config)
            .map_err(|e| launch_error(K, e.to_string()))?;
        crate::launches::record();
        self.module
            .pdl_probe_early_read_pdl(stream, &prepared, src, n as u64, dst)
            .map_err(|e| launch_error(K, e.to_string()))
    }

    /// Planted: `victim[..n] = poison` before the wait, with PDL. Refused as
    /// [`slow_writer`](Self::slow_writer).
    pub fn early_store(
        &self,
        stream: &CudaStream,
        victim: &mut DeviceBuffer<u32>,
        n: usize,
        poison: u32,
    ) -> Result<(), GpuError> {
        const K: &str = "pdl_probe_early_store_pdl";
        check_len(K, n, &[victim.len()])?;
        let config = LaunchConfig1D::new(blocks_for(K, n)?, BLOCK_THREADS, 0);
        let prepared = self
            .module
            .prepare_pdl_probe_early_store_pdl(config)
            .map_err(|e| launch_error(K, e.to_string()))?;
        crate::launches::record();
        self.module
            .pdl_probe_early_store_pdl(stream, &prepared, n as u64, poison, victim)
            .map_err(|e| launch_error(K, e.to_string()))
    }

    /// Planted: block 0 returns before the wait, with PDL; launched with `blocks` blocks (one
    /// makes the whole kernel skip its wait), the others copying `dst[..n] = src[..n]`. Refused
    /// when `blocks` is zero or a buffer holds fewer than `n` values.
    pub fn exit_before_wait(
        &self,
        stream: &CudaStream,
        src: &DeviceBuffer<u32>,
        dst: &mut DeviceBuffer<u32>,
        n: usize,
        blocks: u32,
    ) -> Result<(), GpuError> {
        const K: &str = "pdl_probe_exit_before_wait_pdl";
        check_len(K, n, &[src.len(), dst.len()])?;
        if blocks == 0 {
            return Err(launch_error(K, "zero blocks".into()));
        }
        let config = LaunchConfig1D::new(blocks, BLOCK_THREADS, 0);
        let prepared = self
            .module
            .prepare_pdl_probe_exit_before_wait_pdl(config)
            .map_err(|e| launch_error(K, e.to_string()))?;
        crate::launches::record();
        self.module
            .pdl_probe_exit_before_wait_pdl(stream, &prepared, src, n as u64, dst)
            .map_err(|e| launch_error(K, e.to_string()))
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

fn launch_error(kernel: &'static str, detail: String) -> GpuError {
    GpuError::KernelLaunch { kernel, detail }
}
