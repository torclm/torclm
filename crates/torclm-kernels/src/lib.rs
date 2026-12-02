//! TorcLM GPU kernels, written in Rust and compiled ahead of time for `sm_121a` by cuda-oxide.
//!
//! Each module holds the kernels of one area; every `#[kernel]` function is named
//! `<module>_<what>` (checked by `cargo xtask rules`).

pub mod probe;
