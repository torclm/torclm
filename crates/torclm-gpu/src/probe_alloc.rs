//! How much device memory the CUDA driver will actually hand out, found by asking for it.
//!
//! The memory plan leads with `MemAvailable` (on a unified-memory machine the operating system
//! knows best), but the driver can refuse earlier than that figure promises: its own limits, other
//! processes' device allocations. Before loading a model the engine asks the driver for the
//! bytes it is about to use, in chunks, then gives them back: the plan takes the smaller of the
//! two figures ([`plan_with_device`](crate::plan_with_device)). Asking is the only figure the
//! driver does not misreport here: `cudaMemGetInfo` does, on GB10.
//!
//! The loop is [`probe_with`], a pure function of an allocator, so how it stops is tested without
//! a GPU; [`probe_allocatable`] gives it `cuMemAlloc`.

use cuda_core::{DriverError, memory, sys};

use crate::{Gpu, GpuError};

/// What one allocation attempt of the probe gave.
pub enum Attempt<T> {
    /// The bytes were obtained; dropping the value frees them.
    Held(T),
    /// The allocator has no more memory to give: the probe stops here, without an error.
    OutOfMemory,
}

/// Allocates `chunk` bytes at a time (the last chunk smaller) through `alloc` until `wanted`
/// bytes are held or an attempt is [`Attempt::OutOfMemory`]; then calls `while_held` with the
/// bytes obtained, frees everything, and returns those bytes. Any other error is returned (the
/// memory held is freed first). Refused when `chunk` is zero.
pub fn probe_with<T>(
    wanted: u64,
    chunk: u64,
    mut alloc: impl FnMut(u64) -> Result<Attempt<T>, GpuError>,
    while_held: impl FnOnce(u64),
) -> Result<u64, GpuError> {
    if chunk == 0 {
        return Err(GpuError::MemoryProbe {
            detail: "a chunk of zero bytes".to_string(),
        });
    }
    let mut held = Vec::new();
    let mut obtained = 0u64;
    while obtained < wanted {
        let size = chunk.min(wanted - obtained);
        match alloc(size)? {
            Attempt::Held(buffer) => {
                held.push(buffer);
                obtained += size;
            }
            Attempt::OutOfMemory => break,
        }
    }
    while_held(obtained);
    drop(held);
    Ok(obtained)
}

/// [`probe_allocatable_then`] with nothing to do while the memory is held.
pub fn probe_allocatable(gpu: &Gpu, wanted: u64, chunk: u64) -> Result<u64, GpuError> {
    probe_allocatable_then(gpu, wanted, chunk, |_| {})
}

/// The bytes, up to `wanted`, the CUDA driver allocates on `gpu` in buffers of `chunk` bytes
/// (1 GiB in the engine; the last one smaller): [`probe_with`] over `cuMemAlloc`. An allocation
/// refused for lack of memory stops the probe (it is the answer, not an error); any other driver
/// error is an error. Everything is freed, synchronously, before it returns. `while_held` runs while the bytes
/// are held (the checks read `MemAvailable` there).
pub fn probe_allocatable_then(
    gpu: &Gpu,
    wanted: u64,
    chunk: u64,
    while_held: impl FnOnce(u64),
) -> Result<u64, GpuError> {
    let context = gpu.context();
    context
        .bind_to_thread()
        .map_err(GpuError::driver("binding the device for the memory probe"))?;
    let alloc = |bytes: u64| {
        let len = usize::try_from(bytes).map_err(|_| GpuError::MemoryProbe {
            detail: format!("{bytes} bytes do not fit the address space"),
        })?;
        // SAFETY: the device context is bound to this thread just above. A request larger than
        // the device can back is refused by the driver with CUDA_ERROR_OUT_OF_MEMORY, which the
        // probe expects and reports as the end of the probe.
        match unsafe { memory::malloc_sync(len) } {
            Ok(ptr) => Ok(Attempt::Held(Probed(ptr))),
            Err(e) if is_out_of_memory(e) => Ok(Attempt::OutOfMemory),
            Err(source) => Err(GpuError::Driver {
                context: "allocating for the memory probe",
                source,
            }),
        }
    };
    probe_with(wanted, chunk, alloc, while_held)
}

/// One chunk the probe holds, freed with `cuMemFree` on this thread when dropped. Not a
/// `DeviceBuffer`: cuda-core retires a buffer's memory on a worker thread, after its drop returns,
/// so the probe's memory could still be held when the engine allocates the weights. The probe's
/// promise is that everything is given back before it returns; this keeps it.
struct Probed(cuda_core::sys::CUdeviceptr);

impl Drop for Probed {
    fn drop(&mut self) {
        // SAFETY: the pointer is a `cuMemAlloc` allocation of the context bound to this thread
        // (the probe binds it and runs on one thread), owned only by this value, and no work on
        // the device ever referenced it. A failed free leaks the chunk, which the next plan
        // reads as less memory: nothing unsound.
        let _ = unsafe { memory::free_sync(self.0) };
    }
}

/// True for the driver's "out of memory".
fn is_out_of_memory(e: DriverError) -> bool {
    e.0 == sys::cudaError_enum_CUDA_ERROR_OUT_OF_MEMORY
}
