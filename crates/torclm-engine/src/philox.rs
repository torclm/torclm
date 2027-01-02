//! Philox 4x32 with 10 rounds, the counter-based generator of Salmon et al. ("Parallel random
//! numbers: as easy as 1, 2, 3", SC 2011), as cuRAND, PyTorch and JAX use it, and the sampler's
//! 53-bit uniform.
//!
//! One definition for the host and the device (0.9.0 W7): the code lives beside the device
//! sampler (`torclm_kernels::sample::draw`), which computes exactly this function inside its
//! kernel; this module re-exports it. The known answers of Random123's `kat_vectors` are in
//! `tests/sample.rs`.

pub use torclm_kernels::sample::draw::{philox4x32_10, uniform, unit_from_bits};
