//! The tensor-core GEMM on FP8 weights (W8A16): `y = x . w^T` with `x` BF16 (`m x k`), `w` an
//! `[n][k]` e4m3 matrix (one byte a value, row-major, as the checkpoint stores it) with its FP32
//! scale grid (one scale per 128 × 128 block, `[n / 128][k / 128]`), and `y` BF16 (`m x n`).
//! `gemm_mma`'s three configurations, chosen by the same [`gemm_mma::config`], with the same
//! tiles, rings, block order and MMA instruction; only the weight's way into the tensor cores
//! changes.
//!
//! Not written yet (M4b F4: the checks first).

use crate::gemm_mma;
use crate::registry::ModuleInfo;

/// This module in the [registry](crate::registry).
pub const INFO: ModuleInfo = ModuleInfo {
    name: "gemm_mma_fp8",
    kernels: &[
        "gemm_mma_fp8_small",
        "gemm_mma_fp8_large",
        "gemm_mma_fp8_deep",
    ],
};

/// The configuration a launch of `m x n x k` runs on: `gemm_mma`'s, for the same shape.
pub use gemm_mma::{Config, config};

mod launch;
pub use launch::GemmMmaFp8Kernels;
