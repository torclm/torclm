//! Opening the GPU: the device check and what the device reports about itself.

use std::sync::Arc;

use cuda_core::{CudaContext, CudaStream, DriverError};

use crate::GpuError;

/// The only supported compute capability.
const REQUIRED_COMPUTE_CAPABILITY: (u32, u32) = (12, 1);
/// The oldest supported driver, as the CUDA version it reports (`major * 1000 + minor * 10`): 13.0.
const REQUIRED_DRIVER_CUDA_VERSION: u32 = 13000;

/// Accepts compute capability 12.1 with a CUDA 13.0 driver or newer, refuses anything else.
pub fn check_device(cc: (u32, u32), driver_cuda_version: u32) -> Result<(), GpuError> {
    if cc != REQUIRED_COMPUTE_CAPABILITY {
        return Err(GpuError::UnsupportedDevice { found: cc });
    }
    if driver_cuda_version < REQUIRED_DRIVER_CUDA_VERSION {
        return Err(GpuError::DriverTooOld {
            found: driver_cuda_version,
            required: REQUIRED_DRIVER_CUDA_VERSION,
        });
    }
    Ok(())
}

/// What the device reports about itself.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct DeviceInfo {
    /// The name the driver gives the device.
    pub name: String,
    /// `(major, minor)` compute capability.
    pub compute_capability: (u32, u32),
    /// The newest CUDA version the driver supports (`major * 1000 + minor * 10`).
    pub driver_cuda_version: u32,
    /// Number of streaming multiprocessors.
    pub sm_count: u32,
    /// L2 cache size in bytes.
    pub l2_bytes: u64,
}

/// An open, checked GPU: its context, one stream and what it reports.
pub struct Gpu {
    context: Arc<CudaContext>,
    stream: Arc<CudaStream>,
    info: DeviceInfo,
}

impl Gpu {
    /// Opens device `ordinal` and refuses it unless [`check_device`] accepts it.
    pub fn open(ordinal: usize) -> Result<Gpu, GpuError> {
        let context = CudaContext::new(ordinal).map_err(GpuError::driver("opening the device"))?;
        let (major, minor) = context
            .compute_capability()
            .map_err(GpuError::driver("reading the compute capability"))?;
        let driver_cuda_version = driver_cuda_version()?;
        let compute_capability = (major.max(0) as u32, minor.max(0) as u32);
        check_device(compute_capability, driver_cuda_version)?;

        let info = DeviceInfo {
            name: context
                .device_name()
                .map_err(GpuError::driver("reading the device name"))?,
            compute_capability,
            driver_cuda_version,
            sm_count: context
                .multiprocessor_count()
                .map_err(GpuError::driver("reading the multiprocessor count"))?,
            l2_bytes: context
                .l2_cache_size_bytes()
                .map_err(GpuError::driver("reading the L2 cache size"))?
                as u64,
        };
        let stream = context
            .new_stream()
            .map_err(GpuError::driver("creating a stream"))?;
        Ok(Gpu {
            context,
            stream,
            info,
        })
    }

    /// What the device reports.
    pub fn info(&self) -> &DeviceInfo {
        &self.info
    }

    /// The stream every runtime operation is ordered on.
    pub fn stream(&self) -> &Arc<CudaStream> {
        &self.stream
    }

    /// The device's context.
    pub fn context(&self) -> &Arc<CudaContext> {
        &self.context
    }

    /// `(free, total)` device memory in bytes, as `cudaMemGetInfo` reports it.
    ///
    /// Information only: on a unified-memory GPU such as the GB10 the figures do not describe
    /// what a run can use. Plan from [`mem_available_bytes`](crate::mem_available_bytes).
    pub fn memory_info(&self) -> Result<(u64, u64), GpuError> {
        self.context
            .bind_to_thread()
            .map_err(GpuError::driver("binding the context"))?;
        let (mut free, mut total) = (0usize, 0usize);
        // SAFETY: `free` and `total` are valid, writable `size_t` for the duration of the call,
        // and the device context is bound to this thread just above.
        let result = unsafe { cuda_core::sys::cuMemGetInfo_v2(&mut free, &mut total) };
        if result != cuda_core::sys::cudaError_enum_CUDA_SUCCESS {
            return Err(GpuError::Driver {
                context: "reading the device memory figures",
                source: DriverError(result),
            });
        }
        Ok((free as u64, total as u64))
    }
}

/// The newest CUDA version the installed driver supports.
fn driver_cuda_version() -> Result<u32, GpuError> {
    let mut version: std::ffi::c_int = 0;
    // SAFETY: `version` is a valid, writable int for the duration of the call, and
    // `cuDriverGetVersion` needs no context.
    let result = unsafe { cuda_core::sys::cuDriverGetVersion(&mut version) };
    if result != cuda_core::sys::cudaError_enum_CUDA_SUCCESS {
        return Err(GpuError::Driver {
            context: "reading the driver version",
            source: DriverError(result),
        });
    }
    Ok(version.max(0) as u32)
}
