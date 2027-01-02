//! TorcLM GPU kernels, written in Rust and compiled ahead of time for `sm_121a` by cuda-oxide,
//! and the host code that loads and launches them.
//!
//! Each module holds the kernels of one area; every `#[kernel]` function is named
//! `<module>_<what>` (checked by `cargo xtask rules`). The resources `ptxas` gives each kernel
//! (registers, local and shared memory) are pinned in `resources.toml` and checked by
//! `cargo xtask gpu-checks`.
//!
//! Every module with kernels lists itself in the [`registry`]; adding a kernel module is one
//! file, one `INFO`, one `MODULES` entry and one field of [`registry::Kernels`], and the checks
//! refuse a kernel that is missing from any of them.

pub mod add;
pub mod add_rmsnorm;
pub mod argmax;
pub mod attention;
pub mod attention_decode;
pub mod attention_prefill;
pub mod attention_prefill_mma;
pub mod bandwidth;
mod bf16;
pub mod embed;
pub mod fp4mma;
pub mod fp4mma_probe;
pub mod fp8;
pub mod gemm;
pub mod gemm_mma;
pub mod gemm_mma_fp8;
pub mod gemm_mma_nvfp4;
pub mod gemm_w4a4;
pub mod gemm_w8a8;
pub mod gemv;
pub mod gemv_fp8;
pub mod gemv_nvfp4;
pub mod gemv_tc;
mod graph_modules;
pub mod kv_fp8;
pub mod launches;
pub mod mma_probe;
pub mod mma_tile;
pub mod paged;
pub mod pdl;
pub mod pdl_probe;
pub mod probe;
pub mod qk_norm_rope;
pub mod registry;
pub mod rmsnorm;
pub mod rope;
pub mod sample;
pub mod strided;
pub mod swiglu;
pub mod view;

pub use bf16::Bf16;
pub use strided::Strided;
