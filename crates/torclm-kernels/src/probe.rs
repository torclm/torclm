//! Probe kernels: small kernels that check the toolchain and, later, measure the hardware.

use cuda_device::{DisjointSlice, cuda_module, kernel, thread};

/// The probe kernels and their generated host launchers.
#[cuda_module]
pub mod kernels {
    use super::*;

    /// Copy `src` into `dst`, one element per thread.
    #[kernel]
    pub fn probe_copy(src: &[f32], mut dst: DisjointSlice<f32>) {
        let i = thread::index_1d();
        let at = i.get();
        if let Some(out) = dst.get_mut(i) {
            *out = src[at];
        }
    }
}
