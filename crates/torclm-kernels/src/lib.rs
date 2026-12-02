//! TorcLM GPU kernels, written in Rust and compiled ahead of time for `sm_121a` by cuda-oxide,
//! and the host code that loads and launches them.
//!
//! Each module holds the kernels of one area; every `#[kernel]` function is named
//! `<module>_<what>` (checked by `cargo xtask rules`). The resources `ptxas` gives each kernel
//! (registers, local and shared memory) are pinned in `resources.toml` and checked by
//! `cargo xtask gpu-checks`.

pub mod bandwidth;
pub mod probe;
