//! Probe kernels: read a large buffer once, as fast as the memory allows, and fold what was read
//! into one word per thread so the loads cannot be optimised away.
//!
//! They show that Rust kernels build and run, and they measure the streaming read bandwidth that
//! every decode kernel is held against. Both kernels give the same result: thread `t` of `T`
//! threads folds (XOR) the 16-byte vectors `t`, `t + T`, `t + 2T`, and so on. They differ in
//! how many loads a thread keeps in flight.

use std::sync::Arc;

use cuda_core::{CudaContext, CudaStream, DeviceBuffer, LaunchConfig1D};
use cuda_device::vector::U32x4;
use cuda_device::{DisjointSlice, cuda_module, kernel, launch_contract, thread};
use torclm_gpu::{GpuError, KernelResources, kernel_resources};

use crate::registry::ModuleInfo;

/// Threads in a block. The kernels' `block = (256, 1, 1)` below is this value: the attribute
/// takes literals, so the two must be kept equal by hand. The exact block in the launch contract
/// already bounds the threads per block, so no separate `launch_bounds` is given.
pub const BLOCK_THREADS: u32 = 256;

/// This module in the [registry](crate::registry): its name and the names of its kernels, in the
/// order [`ProbeKernels::resources`] reports them. `cargo xtask gpu-checks` compares the list
/// with the `#[kernel]` functions of this file and with [`STREAMING_KERNELS`].
pub const INFO: ModuleInfo = ModuleInfo {
    name: "probe",
    kernels: &["probe_read_all", "probe_read_unrolled"],
};

/// Prepares a probe kernel for a thread count; see [`ProbeKernels::prepare_read_all`].
pub type Prepare = fn(&ProbeKernels, usize) -> Result<ProbeLaunch, GpuError>;

/// The one table of streaming kernels: name and preparer. Everything that runs every probe
/// kernel (the bandwidth measurement, the checks) goes through it; `cargo xtask gpu-checks`
/// compares its names with [`INFO`].
pub const STREAMING_KERNELS: [(&str, Prepare); 2] = [
    ("probe_read_all", ProbeKernels::prepare_read_all),
    ("probe_read_unrolled", ProbeKernels::prepare_read_unrolled),
];

#[cuda_module]
mod kernels {
    use super::*;

    /// XOR of the four words of a vector.
    #[inline(always)]
    fn fold(v: U32x4) -> u32 {
        let w = v.to_array();
        w[0] ^ w[1] ^ w[2] ^ w[3]
    }

    /// Folds the first `n` vectors of `src`, grid-stride, with one load at a time: thread `t` of
    /// `threads` reads vectors `t`, `t + threads`, ... and writes the XOR of their words to
    /// `out[t]`.
    #[kernel]
    #[launch_contract(domain = 1, block = (256, 1, 1), requires = (src.len() >= n, out.len() >= threads))]
    pub fn probe_read_all(src: &[U32x4], n: u64, threads: u32, mut out: DisjointSlice<u32>) {
        let idx = thread::index_1d();
        let tid = idx.get();
        if tid >= threads as usize {
            return;
        }
        let stride = threads as usize;
        let mut acc = 0u32;
        let mut i = tid;
        while i < n as usize {
            // SAFETY: i < n <= src.len() by the launch contract.
            acc ^= fold(unsafe { *src.get_unchecked(i) });
            i += stride;
        }
        // Each thread writes only the slot of its own index; `None` past the end of `out`.
        if let Some(slot) = out.get_mut(idx) {
            *slot = acc;
        }
    }

    /// The same fold with four independent loads in flight per thread, so the memory system
    /// always has several requests from each thread to work on. The result is identical.
    #[kernel]
    #[launch_contract(domain = 1, block = (256, 1, 1), requires = (src.len() >= n, out.len() >= threads))]
    pub fn probe_read_unrolled(src: &[U32x4], n: u64, threads: u32, mut out: DisjointSlice<u32>) {
        let idx = thread::index_1d();
        let tid = idx.get();
        if tid >= threads as usize {
            return;
        }
        let stride = threads as usize;
        let n = n as usize;
        let mut acc = 0u32;
        let mut i = tid;
        // Four vectors a round: none of the four loads depends on another.
        while i + 3 * stride < n {
            // SAFETY: i + 3 * stride < n <= src.len() by the launch contract.
            let (a, b, c, d) = unsafe {
                (
                    *src.get_unchecked(i),
                    *src.get_unchecked(i + stride),
                    *src.get_unchecked(i + 2 * stride),
                    *src.get_unchecked(i + 3 * stride),
                )
            };
            acc ^= fold(a) ^ fold(b) ^ fold(c) ^ fold(d);
            i += 4 * stride;
        }
        // At most three vectors are left.
        while i < n {
            // SAFETY: i < n <= src.len() by the launch contract.
            acc ^= fold(unsafe { *src.get_unchecked(i) });
            i += stride;
        }
        // Each thread writes only the slot of its own index; `None` past the end of `out`.
        if let Some(slot) = out.get_mut(idx) {
            *slot = acc;
        }
    }
}

/// The probe kernels, loaded on a device.
pub struct ProbeKernels {
    module: kernels::LoadedModule,
}

impl ProbeKernels {
    /// Loads the kernels compiled into this program (`cargo oxide build`, never JIT).
    pub fn load(ctx: &Arc<CudaContext>) -> Result<Self, GpuError> {
        // SAFETY: the module is this crate's own `#[cuda_module]`, and the artifact that
        // `cargo oxide build` embeds is compiled from exactly this source.
        let module = unsafe { kernels::load(ctx) }.map_err(|e| GpuError::KernelModule {
            detail: e.to_string(),
        })?;
        Ok(Self { module })
    }

    /// Folds all of `src` into `out`, one load at a time per thread. One thread per slot of
    /// `out`, whose length is a multiple of [`BLOCK_THREADS`]; slot `t` receives the XOR of the
    /// words of vectors `t`, `t + out.len()`, and so on. Asynchronous: ordered on `stream`.
    pub fn read_all(
        &self,
        stream: &CudaStream,
        src: &DeviceBuffer<U32x4>,
        out: &mut DeviceBuffer<u32>,
    ) -> Result<(), GpuError> {
        self.prepare_read_all(out.len())?.launch(stream, src, out)
    }

    /// The same fold and result as [`read_all`](Self::read_all), with four loads in flight per
    /// thread.
    pub fn read_unrolled(
        &self,
        stream: &CudaStream,
        src: &DeviceBuffer<U32x4>,
        out: &mut DeviceBuffer<u32>,
    ) -> Result<(), GpuError> {
        self.prepare_read_unrolled(out.len())?
            .launch(stream, src, out)
    }

    /// Prepares [`read_all`](Self::read_all) for `threads` threads (one per slot of `out`), so a
    /// timing loop can launch it again without the host cost of preparing it.
    pub fn prepare_read_all(&self, threads: usize) -> Result<ProbeLaunch, GpuError> {
        let config = launch_config("probe_read_all", threads)?;
        let prepared = self
            .module
            .prepare_probe_read_all(config)
            .map_err(|e| launch_error("probe_read_all", &e))?;
        let module = self.module.clone();
        Ok(ProbeLaunch(Box::new(move |stream, src, out| {
            crate::launches::record();
            module
                .probe_read_all(
                    stream,
                    &prepared,
                    src,
                    src.len() as u64,
                    threads as u32,
                    out,
                )
                .map_err(|e| launch_error("probe_read_all", &e))
        })))
    }

    /// Prepares [`read_unrolled`](Self::read_unrolled), like [`prepare_read_all`](Self::prepare_read_all).
    pub fn prepare_read_unrolled(&self, threads: usize) -> Result<ProbeLaunch, GpuError> {
        let config = launch_config("probe_read_unrolled", threads)?;
        let prepared = self
            .module
            .prepare_probe_read_unrolled(config)
            .map_err(|e| launch_error("probe_read_unrolled", &e))?;
        let module = self.module.clone();
        Ok(ProbeLaunch(Box::new(move |stream, src, out| {
            crate::launches::record();
            module
                .probe_read_unrolled(
                    stream,
                    &prepared,
                    src,
                    src.len() as u64,
                    threads as u32,
                    out,
                )
                .map_err(|e| launch_error("probe_read_unrolled", &e))
        })))
    }

    /// The registers, local memory and shared memory of each probe kernel, as [`INFO`].
    pub fn resources(&self) -> Result<Vec<(&'static str, KernelResources)>, GpuError> {
        INFO.kernels
            .iter()
            .copied()
            .map(|name| Ok((name, kernel_resources(self.module.as_cuda_module(), name)?)))
            .collect()
    }
}

/// A probe kernel prepared for a number of threads; launch it as often as needed.
pub struct ProbeLaunch(Box<LaunchFn>);

/// What a prepared launch runs: the source vectors and the output slots on a stream.
type LaunchFn =
    dyn Fn(&CudaStream, &DeviceBuffer<U32x4>, &mut DeviceBuffer<u32>) -> Result<(), GpuError>;

impl ProbeLaunch {
    /// Launches the kernel over all of `src`, writing `threads` slots of `out` (the launch is
    /// refused if `out` is shorter). Asynchronous: ordered on `stream`.
    pub fn launch(
        &self,
        stream: &CudaStream,
        src: &DeviceBuffer<U32x4>,
        out: &mut DeviceBuffer<u32>,
    ) -> Result<(), GpuError> {
        (self.0)(stream, src, out)
    }
}

fn launch_error(kernel: &'static str, error: &dyn std::fmt::Display) -> GpuError {
    GpuError::KernelLaunch {
        kernel,
        detail: error.to_string(),
    }
}

/// One thread per slot: a non-zero multiple of [`BLOCK_THREADS`] that fits 32 bits.
fn launch_config(kernel: &'static str, threads: usize) -> Result<LaunchConfig1D, GpuError> {
    let threads = u32::try_from(threads)
        .ok()
        .filter(|t| *t > 0 && t % BLOCK_THREADS == 0)
        .ok_or_else(|| {
            launch_error(
                kernel,
                &format!(
                    "{threads} threads; it needs a non-zero multiple of {BLOCK_THREADS} that fits 32 bits"
                ),
            )
        })?;
    Ok(LaunchConfig1D::new(
        threads / BLOCK_THREADS,
        BLOCK_THREADS,
        0,
    ))
}
