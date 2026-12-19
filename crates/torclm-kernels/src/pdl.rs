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
//! at once and the trigger does nothing, so the plain entry (`--no-pdl`) computes 0.4.0's bits.
//! It is not 0.4.0's machine code: it carries the wait and the trigger, and seven kernels' register
//! counts moved with the body (`resources.toml`).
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

/// Whether the row kernels (the embedding gather, the norms, SwiGLU, the residual add) let their
/// dependents start after their main loop, or only when they exit (T4 Step 3 measures both).
pub(crate) const TRIGGER_ROWS: bool = true;

/// As [`TRIGGER_ROWS`], for the GEMV kernels (BF16 and FP8 weights).
pub(crate) const TRIGGER_GEMV: bool = true;

/// As [`TRIGGER_ROWS`], for the decode attention (the split kernels, the merge) and the fused
/// norm, RoPE and KV store before it.
pub(crate) const TRIGGER_ATTENTION: bool = true;

/// The wait of the [contract](self): the first statement of every body of a [`PDL_KERNELS`]
/// kernel, executed by every thread. Returns at once in a plain launch.
#[inline(always)]
pub(crate) fn wait() {
    // SAFETY: `griddepcontrol.wait` only blocks until the grids this one depends on have
    // completed and their memory is visible; it touches no memory itself. In a launch without
    // the PDL attribute there is nothing to wait for and it returns at once.
    unsafe { cuda_device::grid::dependency::wait() };
}

/// Lets the kernel after this one start when `on` (one of the `TRIGGER_*` choices): called after
/// [`wait`] and after the main loop, never before the wait. The dependent waits for this kernel's
/// completion before it touches anything, so what this kernel writes after the trigger is still
/// seen.
#[inline(always)]
pub(crate) fn trigger(on: bool) {
    if on {
        // SAFETY: called after `wait` (the contract's form); the kernels after this one each wait
        // for its completion and memory flush before they read or write step data.
        unsafe { cuda_device::grid::dependency::trigger_dependents() };
    }
}

/// Launches a kernel or its PDL twin: `launch_entry!(module, pdl, config, fail,
/// [prepare_plain, plain], [prepare_twin, twin], stream, (args...))`, recording the launch
/// ([`launches`](crate::launches)) and mapping a driver error through `fail`. With a trailing
/// `prefetch(map)` (the GEMVs, [`prefetch`](crate::prefetch)), the twin takes the weight's tensor
/// map first, by value: `map` is a `Result` evaluated only when the twin is launched.
macro_rules! launch_entry {
    (
        $module:expr, $pdl:expr, $config:expr, $fail:expr,
        [$prepare:ident, $launch:ident], [$prepare_pdl:ident, $launch_pdl:ident],
        $stream:expr, ($($arg:expr),* $(,)?), prefetch($map:expr)
    ) => {{
        if $pdl {
            let map = $map?;
            let prepared = $module.$prepare_pdl($config).map_err(|e| $fail(e.to_string()))?;
            crate::launches::record();
            crate::launches::record_pdl();
            // SAFETY: the generated launcher is unsafe only for its grid-constant parameter, the
            // tensor map: it holds the address and shape of the weight passed beside it (encoded
            // from that buffer by the launcher), so it is valid exactly as long as that argument
            // is, and the kernel only prefetches through it (`prefetch::weight_rows`), never
            // loads.
            unsafe { $module.$launch_pdl($stream, &prepared, map, $($arg),*) }
                .map_err(|e| $fail(e.to_string()))
        } else {
            let prepared = $module.$prepare($config).map_err(|e| $fail(e.to_string()))?;
            crate::launches::record();
            $module
                .$launch($stream, &prepared, $($arg),*)
                .map_err(|e| $fail(e.to_string()))
        }
    }};
    (
        $module:expr, $pdl:expr, $config:expr, $fail:expr,
        [$prepare:ident, $launch:ident], [$prepare_pdl:ident, $launch_pdl:ident],
        $stream:expr, ($($arg:expr),* $(,)?)
    ) => {{
        if $pdl {
            let prepared = $module.$prepare_pdl($config).map_err(|e| $fail(e.to_string()))?;
            crate::launches::record();
            crate::launches::record_pdl();
            $module
                .$launch_pdl($stream, &prepared, $($arg),*)
                .map_err(|e| $fail(e.to_string()))
        } else {
            let prepared = $module.$prepare($config).map_err(|e| $fail(e.to_string()))?;
            crate::launches::record();
            $module
                .$launch($stream, &prepared, $($arg),*)
                .map_err(|e| $fail(e.to_string()))
        }
    }};
}
pub(crate) use launch_entry;

/// A full unroll of the loop it opens: what `#[unroll]` expands to in a `#[kernel]` (the marker
/// call cuda-oxide's importer reads). The kernels' bodies are plain `#[inline(always)]`
/// functions, which the attribute does not reach, so they put `unroll!();` first in the loop.
macro_rules! unroll {
    () => {
        ::cuda_device::thread::__unroll_config(const { ::cuda_device::thread::__unroll_factor(0) })
    };
}
pub(crate) use unroll;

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
