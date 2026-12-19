//! The first proofs of 0.5.0 (CUDA graphs, programmatic dependent launch, pinned copies), each
//! run before the engine relies on what it proves (design §7):
//!
//! - [`graph`]: a captured graph of typed launches replays the eager launches' bits after its
//!   inputs change in place; a thread-local capture succeeds while another thread allocates,
//!   copies and frees; a panic while recording ends the capture and leaves the stream usable;
//!   and what a small graph costs in memory (information for the reserve).
//! - [`pdl`]: a PDL reader in the contract form, behind a slow writer that really overlaps it,
//!   gives the plain pair's bits and never sees the writer's poison, while each planted breach
//!   goes wrong (a read before the wait sees the poison, a store before the wait corrupts the
//!   writer's input, an exit before the wait lets the kernel after it start while the writer
//!   runs); the programmatic edge survives capture and the same holds inside a replayed graph.
//! - [`copy`]: basalt's stale-read test on this machine with pinned staging, two areas used in
//!   turn and an event before each rewrite: no synchronize per copy, and no stale read.
//! - `pdl_sass_gate`: the [SASS gate](crate::sass) over the `sass` stage's listing: the probe's
//!   entries and the `_pdl` entry of every kernel of `PDL_KERNELS` (0.5.0 T4).

mod copy;
mod graph;
mod pdl;

use std::path::Path;

use torclm_gpu::Gpu;
use torclm_kernels::pdl::{PDL_KERNELS, twin};

use crate::checks::Check;
use crate::sass;

/// Every proof, in the order they run.
pub fn all() -> Vec<Check> {
    vec![
        (
            "proof_graph_replay_changed_inputs",
            graph::replay_changed_inputs,
        ),
        (
            "proof_graph_refuses_moved_buffer",
            graph::refuses_moved_buffer,
        ),
        ("proof_graph_memory", graph::memory),
        (
            "proof_capture_beside_retirement",
            graph::capture_beside_retirement,
        ),
        (
            "proof_capture_panic_ends_capture",
            graph::panic_ends_capture,
        ),
        (
            "proof_pdl_probe_refusals_launch_nothing",
            pdl::probe_refusals_launch_nothing,
        ),
        ("proof_pdl_pair_equals_plain", pdl::pair_equals_plain),
        ("proof_pdl_order_slow_writer", pdl::order_slow_writer),
        ("proof_pdl_planted_early_read", pdl::planted_early_read),
        ("proof_pdl_planted_early_store", pdl::planted_early_store),
        ("proof_pdl_planted_exit_chain", pdl::planted_exit_chain),
        (
            "proof_pdl_edge_survives_capture",
            pdl::edge_survives_capture,
        ),
        (
            "proof_pdl_order_in_replayed_graph",
            pdl::order_in_replayed_graph,
        ),
        ("proof_pinned_copy_fresh", copy::pinned_copy_fresh),
        ("pdl_sass_gate", pdl_sass_gate),
    ]
}

/// The folder below the scratch directory where the `sass` stage of `cargo xtask gpu-checks`
/// writes one `cuobjdump -sass` listing per embedded cubin.
pub const SASS_DIR: &str = "sass";

/// The SASS gate over the listings in `<scratch>/sass`: every planted entry shows its breach, the
/// contract-form reader and every other PDL entry none. Prints one line per checked entry and the
/// SASS spelling of the wait and the trigger in the contract-form reader.
fn pdl_sass_gate(_gpu: &Gpu, scratch: &Path) -> Result<(), String> {
    let text = sass::read_dir(&scratch.join(SASS_DIR))?;
    // Every PDL entry of the decode path, named, so a missing one fails the gate.
    let twins: Vec<String> = PDL_KERNELS.iter().map(|k| twin(k)).collect();
    let extra: Vec<&str> = twins.iter().map(String::as_str).collect();
    let (problems, lines) = sass::gate(&text, &extra);
    for line in &lines {
        println!("INFO pdl_sass_gate {line}");
    }
    if let Some((_, body)) = sass::functions(&text)
        .into_iter()
        .find(|(name, _)| name == sass::CONTRACT_FORM)
    {
        for opcode in sass::WAIT_OPCODES.iter().chain(sass::TRIGGER_OPCODES) {
            let spelled = body
                .lines()
                .filter(|l| l.contains(opcode))
                .map(str::trim)
                .collect::<Vec<_>>();
            println!(
                "INFO pdl_sass_gate {} in {}: {spelled:?}",
                opcode,
                sass::CONTRACT_FORM
            );
        }
    }
    if problems.is_empty() {
        Ok(())
    } else {
        Err(problems.join("; "))
    }
}
