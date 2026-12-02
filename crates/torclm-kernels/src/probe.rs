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
use cuda_device::{DisjointSlice, cuda_module, kernel, launch_bounds, launch_contract, thread};
use torclm_gpu::{GpuError, KernelResources, kernel_resources};

/// Threads in a block: the blocks the probes launch, and the limit they are compiled for.
pub const BLOCK_THREADS: u32 = 256;

/// The names of the probe kernels, in the order [`ProbeKernels::resources`] reports them.
pub const KERNEL_NAMES: [&str; 2] = ["probe_read_all", "probe_read_unrolled"];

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
    #[launch_bounds(256)]
    #[launch_contract(domain = 1, block = (256, 1, 1), requires = (src.len() >= n, out.len() >= threads))]
    pub fn probe_read_all(src: &[U32x4], n: u64, threads: u32, mut out: DisjointSlice<u32>) {
        let tid = thread::index_1d().get();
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
        // SAFETY: tid < threads <= out.len() by the launch contract; each thread writes only its
        // own slot.
        unsafe { *out.get_unchecked_mut(tid) = acc };
    }

    /// The same fold with four independent loads in flight per thread, so the memory system
    /// always has several requests from each thread to work on. The result is identical.
    #[kernel]
    #[launch_bounds(256)]
    #[launch_contract(domain = 1, block = (256, 1, 1), requires = (src.len() >= n, out.len() >= threads))]
    pub fn probe_read_unrolled(src: &[U32x4], n: u64, threads: u32, mut out: DisjointSlice<u32>) {
        let tid = thread::index_1d().get();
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
        // SAFETY: tid < threads <= out.len() by the launch contract; each thread writes only its
        // own slot.
        unsafe { *out.get_unchecked_mut(tid) = acc };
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
        let (n, threads, config) = launch_shape(src, out, "probe_read_all")?;
        let launch = |e: &dyn std::fmt::Display| GpuError::KernelLaunch {
            kernel: "probe_read_all",
            detail: e.to_string(),
        };
        let prepared = self
            .module
            .prepare_probe_read_all(config)
            .map_err(|e| launch(&e))?;
        self.module
            .probe_read_all(stream, &prepared, src, n, threads, out)
            .map_err(|e| launch(&e))
    }

    /// The same fold and result as [`read_all`](Self::read_all), with four loads in flight per
    /// thread.
    pub fn read_unrolled(
        &self,
        stream: &CudaStream,
        src: &DeviceBuffer<U32x4>,
        out: &mut DeviceBuffer<u32>,
    ) -> Result<(), GpuError> {
        let (n, threads, config) = launch_shape(src, out, "probe_read_unrolled")?;
        let launch = |e: &dyn std::fmt::Display| GpuError::KernelLaunch {
            kernel: "probe_read_unrolled",
            detail: e.to_string(),
        };
        let prepared = self
            .module
            .prepare_probe_read_unrolled(config)
            .map_err(|e| launch(&e))?;
        self.module
            .probe_read_unrolled(stream, &prepared, src, n, threads, out)
            .map_err(|e| launch(&e))
    }

    /// The registers, local memory and shared memory of each probe kernel, as [`KERNEL_NAMES`].
    pub fn resources(&self) -> Result<Vec<(&'static str, KernelResources)>, GpuError> {
        KERNEL_NAMES
            .into_iter()
            .map(|name| Ok((name, kernel_resources(self.module.as_cuda_module(), name)?)))
            .collect()
    }
}

/// `(n, threads, launch configuration)` for a probe over `src` with one thread per slot of `out`.
fn launch_shape(
    src: &DeviceBuffer<U32x4>,
    out: &DeviceBuffer<u32>,
    kernel: &'static str,
) -> Result<(u64, u32, LaunchConfig1D), GpuError> {
    let refuse = |detail: String| GpuError::KernelLaunch { kernel, detail };
    let threads = u32::try_from(out.len())
        .ok()
        .filter(|t| *t > 0 && t % BLOCK_THREADS == 0)
        .ok_or_else(|| {
            refuse(format!(
                "the output has {} slots; it needs a non-zero multiple of {BLOCK_THREADS} that fits 32 bits",
                out.len()
            ))
        })?;
    let config = LaunchConfig1D::new(threads / BLOCK_THREADS, BLOCK_THREADS, 0);
    Ok((src.len() as u64, threads, config))
}
