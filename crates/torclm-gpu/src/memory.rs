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
}

impl MemoryRequest {
    /// The sum of the three parts, saturating.
    pub fn total(&self) -> u64 {
        self.weights
            .saturating_add(self.state)
            .saturating_add(self.workspace)
    }
}

/// An accepted request with the numbers it was judged against.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct MemoryPlan {
    /// `MemAvailable` when the plan was made.
    pub available: u64,
    /// Memory kept for the system.
    pub reserve: u64,
    /// `available - reserve` (zero if the reserve is larger).
    pub usable: u64,
    /// The request that fits.
    pub request: MemoryRequest,
}

/// The request does not fit.
#[derive(Debug, Clone, Copy, PartialEq, Eq, thiserror::Error)]
pub enum PlanError {
    /// More is needed than is usable.
    #[error(
        "needs {:.1} GiB but only {:.1} GiB usable ({:.1} GiB kept for the system)",
        *.needed as f64 / GIB, *.usable as f64 / GIB, *.reserve as f64 / GIB
    )]
    DoesNotFit {
        /// Bytes the request needs.
        needed: u64,
        /// Bytes usable: available minus the reserve.
        usable: u64,
        /// Bytes kept for the system.
        reserve: u64,
    },
}

/// Accepts `request` if it fits in `available - reserve`, otherwise refuses with the numbers.
pub fn plan(available: u64, reserve: u64, request: MemoryRequest) -> Result<MemoryPlan, PlanError> {
    let usable = available.saturating_sub(reserve);
    let needed = request.total();
    if needed > usable {
        return Err(PlanError::DoesNotFit {
            needed,
            usable,
            reserve,
        });
    }
    Ok(MemoryPlan {
        available,
        reserve,
        usable,
        request,
    })
}

/// The `MemAvailable` line of a `/proc/meminfo` text, in bytes (the file counts in kB = KiB).
pub fn parse_mem_available(meminfo: &str) -> Option<u64> {
    let line = meminfo
        .lines()
        .find_map(|l| l.strip_prefix("MemAvailable:"))?;
    let kib: u64 = line.trim().strip_suffix("kB")?.trim().parse().ok()?;
    kib.checked_mul(1024)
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
