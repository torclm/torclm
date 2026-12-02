//! Every kernel module in one place: the names the gate checks, and the loaded kernels.
//!
//! To add a module: write `src/<module>.rs` with `pub const INFO: ModuleInfo`, add `<module>::INFO`
//! to [`MODULES`], add a field to [`Kernels`] and extend `load` and `resources`, and pin each
//! kernel in `resources.toml`. The gate (`cargo xtask gpu-checks`, and the unit tests of
//! `torclm-gpu-checks`) fails if any of these is missing.

use std::sync::Arc;

use cuda_core::CudaContext;
use torclm_gpu::{GpuError, KernelResources};

use crate::probe::{self, ProbeKernels};
use crate::view::{self, ViewKernels};

/// What a kernel module declares about itself.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct ModuleInfo {
    /// The module's name: its file stem, and the prefix of its kernels' names.
    pub name: &'static str,
    /// The names of its `#[kernel]` functions.
    pub kernels: &'static [&'static str],
}

/// Every kernel module.
pub const MODULES: &[ModuleInfo] = &[probe::INFO, view::INFO];

/// Every module's kernels, loaded on one device.
pub struct Kernels {
    /// The probe kernels.
    pub probe: ProbeKernels,
    /// The word-copy kernel that exercises arena views.
    pub view: ViewKernels,
}

impl Kernels {
    /// Loads every module from the artifact compiled into this program.
    pub fn load(ctx: &Arc<CudaContext>) -> Result<Self, GpuError> {
        Ok(Self {
            probe: ProbeKernels::load(ctx)?,
            view: ViewKernels::load(ctx)?,
        })
    }

    /// The registers, local and shared memory of every kernel of every module.
    pub fn resources(&self) -> Result<Vec<(&'static str, KernelResources)>, GpuError> {
        let mut all = self.probe.resources()?;
        all.extend(self.view.resources()?);
        // Later modules: `all.extend(self.<module>.resources()?);`
        Ok(all)
    }
}
