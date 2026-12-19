//! The memory plan: what the machine has, what a run needs, and the refusal when it does not fit.
//!
//! Memory is planned from `MemAvailable` in `/proc/meminfo` minus a reserve kept for the system.
//! `cudaMemGetInfo` misreports free memory on a unified-memory GPU and is not used here.

use crate::GpuError;

/// Memory kept for the system and other processes unless the caller says otherwise: 8 GiB.
pub const DEFAULT_HOST_RESERVE_BYTES: u64 = 8 << 30;

const GIB: f64 = (1u64 << 30) as f64;

/// What a run asks for, in bytes.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct MemoryRequest {
    /// Model weights.
    pub weights: u64,
    /// Per-sequence state (the KV cache and similar).
    pub state: u64,
    /// Scratch space for activations.
    pub workspace: u64,
    /// The captured CUDA graphs of the decode steps (0 when they are off).
    pub graphs: u64,
}

impl MemoryRequest {
    /// The sum of the four parts, saturating.
    pub fn total(&self) -> u64 {
        self.weights
            .saturating_add(self.state)
            .saturating_add(self.workspace)
            .saturating_add(self.graphs)
    }
}

/// An accepted request with the numbers it was judged against.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct MemoryPlan {
    /// `MemAvailable` when the plan was made.
    pub available: u64,
    /// Memory kept for the system.
    pub reserve: u64,
    /// `available - reserve` (zero if the reserve is larger), or the device figure when lower.
    pub usable: u64,
    /// The request that fits.
    pub request: MemoryRequest,
    /// The device figure the plan was limited by (`plan_with_device`), when there was one.
    pub device: Option<u64>,
}

/// The request does not fit.
#[derive(Debug, Clone, Copy, PartialEq, Eq, thiserror::Error)]
pub enum PlanError {
    /// More is needed than is usable.
    #[error(
        "needs {:.1} GiB but only {:.1} GiB usable ({:.1} GiB kept for the system{})",
        *.needed as f64 / GIB, *.usable as f64 / GIB, *.reserve as f64 / GIB,
        device_note(*.device)
    )]
    DoesNotFit {
        /// Bytes the request needs.
        needed: u64,
        /// Bytes usable: available minus the reserve.
        usable: u64,
        /// Bytes kept for the system.
        reserve: u64,
        /// The device figure that limited the plan, when there was one.
        device: Option<u64>,
    },
}

fn device_note(device: Option<u64>) -> String {
    device.map_or_else(String::new, |d| {
        format!("; the device reports {:.1} GiB", d as f64 / GIB)
    })
}

/// Accepts `request` if it fits in `available - reserve`, otherwise refuses with the numbers.
pub fn plan(available: u64, reserve: u64, request: MemoryRequest) -> Result<MemoryPlan, PlanError> {
    judge(available, reserve, None, request)
}

/// Like [`plan`], also limited by `device`, the memory the CUDA device reports it can use:
/// usable is `min(available - reserve, device)`. On a unified-memory machine `MemAvailable`
/// leads and the device figure only lowers the limit, never raises it.
pub fn plan_with_device(
    available: u64,
    reserve: u64,
    device: u64,
    request: MemoryRequest,
) -> Result<MemoryPlan, PlanError> {
    judge(available, reserve, Some(device), request)
}

fn judge(
    available: u64,
    reserve: u64,
    device: Option<u64>,
    request: MemoryRequest,
) -> Result<MemoryPlan, PlanError> {
    let from_host = available.saturating_sub(reserve);
    let usable = device.map_or(from_host, |d| from_host.min(d));
    let needed = request.total();
    if needed > usable {
        return Err(PlanError::DoesNotFit {
            needed,
            usable,
            reserve,
            device,
        });
    }
    Ok(MemoryPlan {
        available,
        reserve,
        usable,
        request,
        device,
    })
}

/// The `MemAvailable` line of a `/proc/meminfo` text, in bytes (the file counts in kB = KiB).
pub fn parse_mem_available(meminfo: &str) -> Option<u64> {
    meminfo_bytes(meminfo, "MemAvailable:")
}

/// The `MemTotal` line of a `/proc/meminfo` text, in bytes.
pub fn parse_mem_total(meminfo: &str) -> Option<u64> {
    meminfo_bytes(meminfo, "MemTotal:")
}

fn meminfo_bytes(meminfo: &str, key: &str) -> Option<u64> {
    let line = meminfo.lines().find_map(|l| l.strip_prefix(key))?;
    let kib: u64 = line.trim().strip_suffix("kB")?.trim().parse().ok()?;
    kib.checked_mul(1024)
}

/// `MemTotal` right now, read from `/proc/meminfo`: all the memory of the machine, which on a
/// unified-memory machine is the device's too.
pub fn mem_total_bytes() -> Result<u64, GpuError> {
    let text = std::fs::read_to_string("/proc/meminfo").map_err(|e| GpuError::MemInfo {
        detail: e.to_string(),
    })?;
    parse_mem_total(&text).ok_or_else(|| GpuError::MemInfo {
        detail: "no MemTotal line".to_string(),
    })
}

/// `MemAvailable` right now, read from `/proc/meminfo`.
pub fn mem_available_bytes() -> Result<u64, GpuError> {
    let text = std::fs::read_to_string("/proc/meminfo").map_err(|e| GpuError::MemInfo {
        detail: e.to_string(),
    })?;
    parse_mem_available(&text).ok_or_else(|| GpuError::MemInfo {
        detail: "no MemAvailable line".to_string(),
    })
}
