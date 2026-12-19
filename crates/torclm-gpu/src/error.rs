//! The runtime's error type.

use cuda_core::DriverError;

/// What can go wrong in the GPU runtime. Messages say what is required and what was found.
#[derive(Debug, thiserror::Error)]
pub enum GpuError {
    /// The GPU's compute capability is not the supported one.
    #[error(
        "this GPU has compute capability {}.{}; TorcLM needs compute capability 12.1",
        .found.0, .found.1
    )]
    UnsupportedDevice {
        /// The `(major, minor)` capability found.
        found: (u32, u32),
    },

    /// The installed CUDA driver is older than the supported one.
    #[error(
        "the CUDA driver supports up to CUDA {}; TorcLM needs a CUDA {} driver or newer",
        cuda_version(*.found), cuda_version(*.required)
    )]
    DriverTooOld {
        /// The version the driver reports (`major * 1000 + minor * 10`).
        found: u32,
        /// The version required, in the same encoding.
        required: u32,
    },

    /// There is no usable NVIDIA GPU: no driver library, no device, or the driver cannot start.
    #[error(
        "no supported GPU found ({detail}); TorcLM needs a GPU with compute capability 12.1 \
         and a CUDA 13.0 driver or newer"
    )]
    NoGpu {
        /// What was found instead.
        detail: String,
    },

    /// A CUDA driver call failed.
    #[error("CUDA driver call failed while {context}: {source}")]
    Driver {
        /// What the runtime was doing.
        context: &'static str,
        /// The driver's error.
        #[source]
        source: DriverError,
    },

    /// The module of compiled kernels could not be loaded.
    #[error("cannot load the kernel module: {detail}")]
    KernelModule {
        /// What went wrong.
        detail: String,
    },

    /// A kernel launch was refused (a contract was not met) or failed.
    #[error("launch of kernel `{kernel}` failed: {detail}")]
    KernelLaunch {
        /// The kernel.
        kernel: &'static str,
        /// What went wrong.
        detail: String,
    },

    /// A kernel was configured with values it cannot work with (a setup error, not a launch
    /// that failed).
    #[error("kernel `{kernel}` cannot be configured: {detail}")]
    LaunchConfig {
        /// The kernel.
        kernel: &'static str,
        /// What is wrong with the configuration.
        detail: String,
    },

    /// A graph was not replayed: what it keeps no longer has the device addresses its captured
    /// launches use (a buffer replaced since the capture).
    #[error("graph `{name}` not replayed: {detail}")]
    GraphKeepMoved {
        /// The graph's name.
        name: String,
        /// Which address changed.
        detail: String,
    },

    /// A kernel ran but its result is wrong (a check of the result failed, not the launch).
    #[error("kernel `{kernel}` gave a wrong result: {detail}")]
    ResultMismatch {
        /// The kernel.
        kernel: &'static str,
        /// What was found and what was expected.
        detail: String,
    },

    /// An arena made for one [`Gpu`](crate::Gpu) was used with another.
    #[error("the arena belongs to another GPU context than the one it was used with")]
    ArenaFromAnotherGpu,

    /// A staging buffer made for one [`Gpu`](crate::Gpu) was used with another.
    #[error("the staging buffer belongs to another GPU context than the one it was used with")]
    StagerFromAnotherGpu,

    /// A region is not a whole number of elements of the type it is viewed as, or does not start
    /// on an element boundary.
    #[error(
        "region of {bytes} bytes at offset {offset} is not a whole, aligned number of \
         {elem}-byte elements"
    )]
    RegionNotTyped {
        /// The region's offset.
        offset: u64,
        /// The region's size.
        bytes: u64,
        /// The element size.
        elem: u64,
    },

    /// The device allocation behind the arena failed.
    #[error("cannot allocate {bytes} bytes of device memory for the arena: {driver_message}")]
    ArenaAllocation {
        /// The size requested.
        bytes: u64,
        /// The driver's message.
        driver_message: String,
    },

    /// A region does not lie inside the arena it is used with.
    #[error("region of {bytes} bytes at offset {offset} does not fit an arena of {capacity} bytes")]
    RegionOutsideArena {
        /// The region's offset.
        offset: u64,
        /// The region's size.
        bytes: u64,
        /// The arena's capacity.
        capacity: u64,
    },

    /// A part a carving does not have (`Carving::part`).
    #[error("the carving has {parts} parts; there is no part {index}")]
    NoSuchPart {
        /// The part asked for.
        index: usize,
        /// The parts of the carving.
        parts: usize,
    },

    /// A copy of the first `len` elements of a buffer that holds fewer.
    #[error("cannot copy the first {len} elements of a buffer that holds {available}")]
    CopyRange {
        /// The number of elements asked for.
        len: usize,
        /// The number of elements the buffer holds.
        available: usize,
    },

    /// A step input was staged while a view of the values staged before was still alive: the
    /// caller drops the last step's views first (`staging`).
    #[error("a fixed input was staged while a view of its last values was still alive")]
    StagedViewAlive,

    /// The device memory probe was asked for something it cannot do.
    #[error("the device memory probe cannot run: {detail}")]
    MemoryProbe {
        /// What is wrong.
        detail: String,
    },

    /// `/proc/meminfo` could not be read or has no `MemAvailable` line.
    #[error("cannot read MemAvailable from /proc/meminfo: {detail}")]
    MemInfo {
        /// What went wrong.
        detail: String,
    },

    /// The file range to copy does not exist as a number: `offset + bytes` overflows.
    #[error("file range of {bytes} bytes at offset {offset} overflows a 64-bit offset")]
    FileRangeOverflow {
        /// The file offset requested.
        offset: u64,
        /// The number of bytes requested.
        bytes: u64,
    },

    /// A list of segments to copy is out of order or overlaps.
    #[error("invalid copy segments: {detail}")]
    InvalidSegments {
        /// What is wrong.
        detail: String,
    },

    /// The file ends before the requested range does.
    #[error("the file is {file_len} bytes long; cannot read {requested} bytes at offset {offset}")]
    FileTooShort {
        /// The file offset requested.
        offset: u64,
        /// The number of bytes requested in all.
        requested: u64,
        /// The file's length.
        file_len: u64,
    },

    /// Reading the file failed.
    #[error("cannot read the file at offset {offset}: {source}")]
    FileRead {
        /// The file offset of the failed read.
        offset: u64,
        /// The operating system's error.
        #[source]
        source: std::io::Error,
    },
}

impl GpuError {
    /// Wraps a driver error with what the runtime was doing: `.map_err(GpuError::driver("..."))`.
    pub fn driver(context: &'static str) -> impl FnOnce(DriverError) -> Self {
        move |source| Self::Driver { context, source }
    }
}

/// A CUDA version in the driver's encoding (`major * 1000 + minor * 10`) as text: `13000` as
/// `13.0`.
pub fn cuda_version(v: u32) -> String {
    format!("{}.{}", v / 1000, (v % 1000) / 10)
}
