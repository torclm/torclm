//! The loaded-kernel structs a CUDA graph may keep (`torclm_gpu::KernelModules`).
//!
//! Each struct holds its loaded module in a private field, with no interior mutability and no
//! method that replaces or unloads it, so a graph that keeps one (behind `&`, `Rc` or `Arc`)
//! keeps the module its function handles point into.

use torclm_gpu::KernelModules;

macro_rules! kernel_modules {
    ($($ty:path),* $(,)?) => {
        $(
            // SAFETY: the struct's loaded module is private, never replaced after `load`, and
            // reachable through no `Cell`, `RefCell` or lock; it is unloaded only when the struct
            // is dropped, which a graph keeping it prevents.
            unsafe impl KernelModules for $ty {}
        )*
    };
}

kernel_modules!(
    crate::add::AddKernels,
    crate::add_rmsnorm::AddRmsnormKernels,
    crate::argmax::ArgmaxKernels,
    crate::attention::AttentionKernels,
    crate::attention_decode::AttentionDecodeKernels,
    crate::attention_prefill::AttentionPrefillKernels,
    crate::attention_prefill_mma::AttentionPrefillMmaKernels,
    crate::embed::EmbedKernels,
    crate::fp4mma_probe::Fp4mmaProbeKernels,
    crate::fp8::Fp8Kernels,
    crate::gemm::GemmKernels,
    crate::gemm_mma::GemmMmaKernels,
    crate::gemm_mma_fp8::GemmMmaFp8Kernels,
    crate::gemm_mma_nvfp4::GemmMmaNvfp4Kernels,
    crate::gemm_w4a4::GemmW4a4Kernels,
    crate::gemm_w8a8::GemmW8a8Kernels,
    crate::gemv::GemvKernels,
    crate::gemv_fp8::GemvFp8Kernels,
    crate::gemv_nvfp4::GemvNvfp4Kernels,
    crate::gemv_tc::GemvTc,
    crate::kv_fp8::KvFp8Kernels,
    crate::mma_probe::MmaProbeKernels,
    crate::mma_probe::accumulation::AccumulationKernels,
    crate::pdl_probe::PdlProbeKernels,
    crate::probe::ProbeKernels,
    crate::qk_norm_rope::QkNormRopeKernels,
    crate::rmsnorm::RmsnormKernels,
    crate::rope::RopeKernels,
    crate::swiglu::SwigluKernels,
    crate::view::ViewKernels,
);

// SAFETY: every module field is one of the structs above (each keeping its module); the other
// public fields are plain enums that hold no module. A graph keeps `Kernels` behind `&`, `Rc` or
// `Arc` (`KernelModules` for `Kept` only ever gives `&Kernels`), so no field can be replaced.
unsafe impl KernelModules for crate::registry::Kernels {}
