//! Float64 references for TorcLM's kernels, and the one comparator that checks them.
//!
//! A kernel is correct when its BF16 output stays within a bound of the float64 result computed
//! here, from the same BF16 inputs, rounding to BF16 at exactly the points the kernels do (see
//! the precision rules in `docs/kernels.md`). The bounds are derived, not tuned: they are the
//! functions in [`compare::bounds`], and they are never loosened to make a test pass.
//!
//! Everything here is plain CPU code with no GPU and no `unsafe`.

pub mod bf16;
pub mod compare;
pub mod fp8;
pub mod fp8_rows;
pub mod mma_accumulation;
pub mod ops;
pub mod rope_match;
pub mod w4a4;
pub mod w8a8;
