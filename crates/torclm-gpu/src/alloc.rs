//! The device allocations of the engine's crates, counted.
//!
//! `torclm-model`, `torclm-kernels`, `torclm-engine` and the model families allocate device
//! memory only through [`zeroed`] and [`from_host`] (`cargo xtask rules`,
//! `device-alloc-through-torclm-gpu`), so [`device_allocations`] counts every allocation they
//! make. A step must make none: its inputs go into buffers allocated once
//! ([`FixedInput`](crate::staging::FixedInput)), and the GPU check `engine_steps_allocate_nothing`
//! reads the counter around a thousand steps of varied batches.

use std::sync::atomic::{AtomicU64, Ordering};

use cuda_core::{CudaStream, DeviceBuffer, DeviceCopy};

use crate::GpuError;

/// Device allocations made through this module since the process started.
static ALLOCATIONS: AtomicU64 = AtomicU64::new(0);

/// The number of device allocations made through [`zeroed`] and [`from_host`] in this process
/// (an empty buffer allocates nothing and is not counted).
pub fn device_allocations() -> u64 {
    ALLOCATIONS.load(Ordering::Relaxed)
}

fn count<T>(len: usize) {
    if len > 0 && std::mem::size_of::<T>() > 0 {
        ALLOCATIONS.fetch_add(1, Ordering::Relaxed);
    }
}

/// `len` zeroed values on the device (cuda-core's `DeviceBuffer::zeroed`), counted.
pub fn zeroed<T: DeviceCopy>(stream: &CudaStream, len: usize) -> Result<DeviceBuffer<T>, GpuError> {
    count::<T>(len);
    DeviceBuffer::zeroed(stream, len).map_err(GpuError::driver("allocating device memory"))
}

/// `host` copied into a new device allocation, the copy waited for (cuda-core's
/// `DeviceBuffer::from_host`), counted.
pub fn from_host<T: DeviceCopy>(
    stream: &CudaStream,
    host: &[T],
) -> Result<DeviceBuffer<T>, GpuError> {
    count::<T>(host.len());
    DeviceBuffer::from_host(stream, host)
        .map_err(GpuError::driver("uploading to new device memory"))
}
