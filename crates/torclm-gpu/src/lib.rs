//! TorcLM GPU runtime: the device check, the memory plan, one arena of device memory, and
//! synchronized, chunked copies of a file into it.
//!
//! The machine is described by what it must offer (compute capability 12.1, a CUDA 13.0 driver
//! or newer), never by a product name. Memory is planned from `MemAvailable` in `/proc/meminfo`:
//! `cudaMemGetInfo` misreports on a unified-memory machine and is never used for planning.
//!
//! Layers, each in its own file: [`memory`] and [`arena`] are pure arithmetic and bookkeeping
//! (testable without a GPU); [`device`], [`arena::Arena`], [`copy`], [`resources`],
//! [`probe_alloc`], [`prefix`], [`upload`], [`pinned`], [`staging`], [`alloc`], [`graph`] and
//! [`carving`] are the only places that call the CUDA driver.

pub mod alloc;
pub mod arena;
pub mod carving;
pub mod copy;
pub mod device;
mod error;
pub mod graph;
pub mod memory;
pub mod pinned;
pub mod prefix;
pub mod probe_alloc;
pub mod resources;
mod segments;
pub mod staging;
pub mod upload;

pub use arena::{
    ALIGNMENT, Arena, ArenaError, ArenaLayout, Region, RegionView, padded_size, typed_len,
};
pub use carving::Carving;
pub use copy::{CopyStats, copy_buffer_to_region, copy_file_to_device, copy_to_host, gb_per_s};
pub use device::{DeviceInfo, Gpu, check_device};
pub use error::{GpuError, cuda_version};
pub use graph::{
    Baked, BakedGraph, DeviceData, EdgeType, Fingerprint, Graph, GraphKeep, Kept, KernelModules,
    capture, capture_baked,
};
pub use memory::{
    DEFAULT_HOST_RESERVE_BYTES, MemoryPlan, MemoryRequest, PlanError, mem_available_bytes,
    mem_total_bytes, parse_mem_available, parse_mem_total, plan, plan_with_device,
};
pub use pinned::PinnedBuffer;
pub use prefix::{Prefix, PrefixMut, cast, cast_mut, prefix, prefix_mut, range, range_mut};
pub use probe_alloc::{probe_allocatable, probe_allocatable_then};
pub use resources::{KernelResources, kernel_resources};
pub use segments::{Segment, Stager};
pub use staging::{FixedInput, Staging, StagingArea};
pub use upload::UploadBuffer;
