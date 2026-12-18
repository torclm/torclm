//! Programmatic dependent launch (PDL) on the decode path (0.5.0).
//!
//! A kernel launched with PDL may start while the kernel ahead of it on the stream still runs, as
//! soon as every block of that kernel has let its dependents start (`launch_dependents`) or
//! exited; its `griddepcontrol.wait` then waits for that kernel's completion and memory flush.
//! The launch overhead and the ramp of one kernel hide behind the tail of the one before.
//!
//! **The contract** (design §4.1): in a PDL entry, no global load or store of step data, no
//! `return` and no `launch_dependents` before `griddepcontrol.wait`, and every block executes the
//! wait. Each kernel of [`PDL_KERNELS`] keeps it in this form: its body's first statement is
//! [`wait`], unconditionally; the index arithmetic of the launch and the refusals come after it;
//! [`trigger`] comes after the main loop, before the stores of the result. A block that returns
//! early has waited first, so the kernel after it never starts before the kernel before it is
//! done (an exit before the wait lets it start early on GB10: `pdl_probe`).
//!
//! **Two entries a kernel.** The pinned cuda-oxide makes PDL a property of the entry
//! (`#[programmatic_dependent_launch]` on the `#[kernel]`, the generated launcher always sets the
//! launch attribute), so each kernel has a twin, `<name>_pdl`: both are thin entries over one
//! `#[inline(always)]` body, and the launcher picks the twin when its module's switch is on
//! ([`Kernels::set_pdl`](crate::registry::Kernels::set_pdl)). In a plain launch the wait returns
//! at once and the trigger does nothing, so the plain entry is the 0.4.0 kernel (`--no-pdl`).
//!
//! The check that the form holds in the compiled code is the SASS gate of the GPU checks
//! (`pdl_sass_gate`: no load, store or exit above the wait in any `_pdl` entry), and its dynamic
//! counterpart the order checks (`pdl_order_<kernel>`: behind a slow writer that fills the
//! kernel's inputs late, the PDL entry gives the plain entry's bits).

/// The kernels launched with PDL when it is on: the decode path's own kernels (the embedding and
/// the logit gather, the norms, the GEMV of up to 16 rows, the fused norm, RoPE and KV store,
/// the decode attention, SwiGLU and the residual add). The tensor-core GEMM route (prompt rows,
/// more than 16 rows, the reproducible mode) stays plain.
pub const PDL_KERNELS: &[&str] = &[
    "embed_gather_rows",
    "rmsnorm_rows",
    "add_rmsnorm_rows",
    "add_rmsnorm_rows_a8",
    "gemv_reference",
    "gemv_rows",
    "gemv_fp8_reference",
    "gemv_fp8_rows",
    "qk_norm_rope_store",
    "qk_norm_rope_store_fp8",
    "attention_decode_split",
    "attention_decode_split_fp8",
    "attention_decode_merge",
    "swiglu_apply",
    "swiglu_apply_a8",
    "add_apply",
];

/// The suffix of a PDL kernel's twin entry.
pub const TWIN_SUFFIX: &str = "_pdl";

/// The name of the PDL entry of `kernel` (one of [`PDL_KERNELS`]): `<kernel>_pdl`.
pub fn twin(kernel: &str) -> String {
    format!("{kernel}{TWIN_SUFFIX}")
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::registry::MODULES;

    #[test]
    fn every_pdl_kernel_has_both_entries() {
        let names: Vec<&str> = MODULES.iter().flat_map(|m| m.kernels).copied().collect();
        for kernel in PDL_KERNELS {
            assert!(names.contains(kernel), "{kernel} is not registered");
            assert!(
                names.contains(&twin(kernel).as_str()),
                "{kernel} has no PDL entry {}",
                twin(kernel)
            );
        }
        // No other kernel of the decode path has a twin by accident; the probe's planted
        // entries are the PDL proofs' own.
        for name in names.iter().filter(|n| n.ends_with(TWIN_SUFFIX)) {
            let plain = name.trim_end_matches(TWIN_SUFFIX);
            assert!(
                PDL_KERNELS.contains(&plain) || name.starts_with("pdl_probe_"),
                "{name} is a PDL entry of no kernel of PDL_KERNELS"
            );
        }
    }

    #[test]
    fn the_twin_is_named_after_its_kernel() {
        assert_eq!(twin("gemv_rows"), "gemv_rows_pdl");
        assert_eq!(PDL_KERNELS.len(), 16);
    }
}
