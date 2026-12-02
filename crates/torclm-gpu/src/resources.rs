//! What a compiled kernel costs per thread and per block, read back from the driver.

use std::sync::Arc;

use cuda_core::CudaModule;

use crate::GpuError;

/// The resources `ptxas` gave a kernel. The resource gate pins these per kernel: a change to
/// the kernel, the compiler or the toolchain that moves one of them fails the gate.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct KernelResources {
    /// Registers per thread (`CU_FUNC_ATTRIBUTE_NUM_REGS`).
    pub registers: u32,
    /// Local memory per thread in bytes, which is where spilled registers go
    /// (`CU_FUNC_ATTRIBUTE_LOCAL_SIZE_BYTES`).
    pub local_bytes: u32,
    /// Statically allocated shared memory per block in bytes
    /// (`CU_FUNC_ATTRIBUTE_SHARED_SIZE_BYTES`).
    pub shared_bytes: u32,
}

/// Reads the resources of the kernel `name` in the loaded `module`.
pub fn kernel_resources(module: &Arc<CudaModule>, name: &str) -> Result<KernelResources, GpuError> {
    let function = module
        .load_function(name)
        .map_err(GpuError::driver("looking up a kernel"))?;
    let read = GpuError::driver;
    Ok(KernelResources {
        registers: function
            .num_registers()
            .map_err(read("reading a kernel's register count"))?,
        local_bytes: function
            .local_size_bytes()
            .map_err(read("reading a kernel's local memory size"))?,
        shared_bytes: function
            .static_shared_memory_bytes()
            .map_err(read("reading a kernel's shared memory size"))?,
    })
}
