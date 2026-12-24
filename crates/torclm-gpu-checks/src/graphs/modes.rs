//! The graph checks around a step rather than through many: what a prompt step leaves in the
//! step inputs, the pool outside the padding blocks, the mode changes, the PDL edges, a failed
//! capture.
//!
//! - `padding_entries_are_restaged_after_a_prompt_step` (design Review Focus 2): a prompt step
//!   of 300 rows writes deep into the fixed inputs; the next decode step of 3 rows replays the
//!   bucket of 4 and must not read the prompt's leftovers in its padding entry.
//! - `graph_pool_outside_padding_unchanged` (Review Focus 4): the whole planned pool, every
//!   layer, before and after a padded replay: only the real rows' slots changed.
//! - `reproducible_toggle_recaptures` (Review Focus 1): default, reproducible, default, PDL off,
//!   PDL on; after each change the graphs are captured for the new kernel choice and a replay
//!   equals that mode's eager step.
//! - `graph_replay_keeps_pdl_order`: the captured decode graph holds one programmatic edge for
//!   every PDL launch of the step behind its first kernel (none lost), the same kernels as the
//!   eager step, and none with PDL off. (The order of each PDL kernel inside a graph is
//!   `pdl_order_<kernel>`'s graph form, the five that read index structures included.)
//! - `capture_failure_runs_eager` (Review Focus 5): a session whose capture fails (the check
//!   hook) says so on its launch line, replays nothing, and gives the bits a session with graphs
//!   gives.

use std::path::Path;

use torclm_engine::launch::LaunchOptions;
use torclm_engine::{Session, SessionOptions, Step};
use torclm_gpu::{DEFAULT_HOST_RESERVE_BYTES, EdgeType, Gpu};
use torclm_kernels::launches;
use torclm_kernels::registry::LinearRoute;
use torclm_model::graphs::GraphKey;
use torclm_model::{HfOverrides, KvHost};

use super::cases::{
    Blocks, Case, Conversation, fill_history, graphs_equal_eager, prompt, run, step,
};
use crate::kernels_rows::text;
use crate::oracle_match::open_session;

/// `rows` conversations from about `from`, one step of all of them (`rows` real rows).
fn one_step(blocks: &mut Blocks, rows: usize, from: u32, label: &str) -> Result<Case, String> {
    let mut conversations: Vec<Conversation> = (0..rows)
        .map(|r| blocks.conversation(from + 5 * r as u32))
        .collect::<Result<_, _>>()?;
    let who: Vec<(usize, u32)> = (0..rows).map(|c| (c, 1)).collect();
    let (batch, slots) = step(&mut conversations, &who, u64::from(from))?;
    Ok(Case {
        label: label.to_string(),
        steps: vec![batch],
        slots,
        replayed: 1,
    })
}

/// `padding_entries_are_restaged_after_a_prompt_step`.
pub(super) fn restaged(session: &mut Session<'_>, blocks: &mut Blocks) -> Result<(), String> {
    let mut x = blocks.fresh(20)?;
    let (prefill, mut slots) = prompt(&mut x, 300, 31)?;
    let mut conversations = vec![x, blocks.conversation(700)?, blocks.conversation(900)?];
    let (decode, more) = step(&mut conversations, &[(0, 1), (1, 1), (2, 1)], 32)?;
    slots.extend(more);
    let case = Case {
        label: "300 prompt rows, then 3 decode rows".to_string(),
        steps: vec![prefill, decode],
        slots,
        replayed: 1,
    };
    let (steps, slots) = graphs_equal_eager(session, &[case])?;
    println!(
        "INFO padding_entries_are_restaged_after_a_prompt_step: {steps} steps, {slots} KV slots \
         identical"
    );
    Ok(())
}

/// The planned pool's slots of every layer as bytes a slot (keys, values, scales).
fn slot_bytes(host: &KvHost, slots: usize, kv_heads: usize, head_dim: usize) -> Vec<Vec<u8>> {
    let w = kv_heads * head_dim;
    (0..slots)
        .map(|s| match host {
            KvHost::Bf16 { k, v } => k[s * w..][..w]
                .iter()
                .chain(&v[s * w..][..w])
                .flat_map(|x| x.to_le_bytes())
                .collect(),
            KvHost::Fp8 {
                k,
                k_scales,
                v,
                v_scales,
            } => {
                let h = kv_heads;
                let mut b = k[s * w..][..w].to_vec();
                b.extend(&v[s * w..][..w]);
                for x in k_scales[s * h..][..h].iter().chain(&v_scales[s * h..][..h]) {
                    b.extend(x.to_bits().to_le_bytes());
                }
                b
            }
        })
        .collect()
}

/// `graph_pool_outside_padding_unchanged`.
pub(super) fn pool_unchanged(session: &mut Session<'_>, blocks: &mut Blocks) -> Result<(), String> {
    let case = one_step(blocks, 3, 1200, "3 rows padded to 4")?;
    let shape = *session.shape();
    let planned = session.padding_first_block() as usize * 16;
    let read = |session: &Session<'_>, layer| -> Result<Vec<Vec<u8>>, String> {
        let host = session.kv_layer_to_host(layer).map_err(text)?;
        Ok(slot_bytes(&host, planned, shape.kv_heads, shape.head_dim))
    };
    let before: Vec<Vec<Vec<u8>>> = (0..shape.layers)
        .map(|l| read(session, l))
        .collect::<Result<_, _>>()?;
    let pass = run(session, &case)?;
    if pass.replays != 1 {
        return Err(format!(
            "the step did not replay ({})",
            session.launch_line()
        ));
    }
    let mut changed = 0;
    for (layer, old) in before.iter().enumerate() {
        let new = read(session, layer)?;
        for (slot, (a, b)) in old.iter().zip(&new).enumerate() {
            if a != b {
                if !case.slots.contains(&(slot as u32)) {
                    return Err(format!(
                        "layer {layer}: slot {slot} of the planned pool changed, and no real row \
                         wrote it"
                    ));
                }
                changed += 1;
            }
        }
    }
    println!(
        "INFO graph_pool_outside_padding_unchanged: {planned} planned slots x {} layers \
         compared; {changed} slot-layers changed, all at the 3 real rows' slots",
        shape.layers
    );
    Ok(())
}

/// The mode the session's graphs were captured for, as a line.
fn mode(session: &Session<'_>) -> Result<(LinearRoute, bool), String> {
    let graphs = session
        .decode_graphs()
        .ok_or_else(|| format!("no graphs after a mode change: {}", session.launch_line()))?;
    let choice = graphs.choice();
    Ok((choice.route, choice.pdl))
}

/// `reproducible_toggle_recaptures`.
pub(super) fn toggles(session: &mut Session<'_>, blocks: &mut Blocks) -> Result<(), String> {
    let pdl = session.launch_mode().pdl;
    let steps: [(&str, bool, bool); 5] = [
        ("default", false, pdl),
        ("reproducible", true, pdl),
        ("default again", false, pdl),
        ("PDL off", false, false),
        ("PDL on", false, true),
    ];
    for (i, (label, reproducible, pdl_on)) in steps.into_iter().enumerate() {
        session.set_reproducible(reproducible);
        session.set_pdl(pdl_on);
        // The precision's route (W4A4 keeps the GEMV for decode rows, 0.7.0 V4b).
        let route = session.precision().route(reproducible);
        if mode(session)? != (route, pdl_on) {
            return Err(format!(
                "{label}: the graphs are captured for {:?}, the session should run {route:?} \
                 with PDL {pdl_on}",
                mode(session)?
            ));
        }
        let case = one_step(blocks, 3, 1400 + 100 * i as u32, label)?;
        graphs_equal_eager(session, &[case]).map_err(|e| format!("{label}: {e}"))?;
    }
    session.set_pdl(pdl);
    println!(
        "INFO reproducible_toggle_recaptures: default, reproducible, default, PDL off, PDL on: \
         each recaptured for its kernel choice, each replay equal to its eager step"
    );
    Ok(())
}

/// The programmatic and other edges of the graph of `key`.
fn edges(session: &Session<'_>, key: GraphKey) -> Result<(usize, usize, usize), String> {
    let graph = session
        .decode_graphs()
        .and_then(|g| g.graph(key))
        .ok_or_else(|| format!("no graph of {key:?}"))?;
    let edges = graph.edge_types().map_err(text)?;
    let programmatic = edges
        .iter()
        .filter(|e| **e == EdgeType::Programmatic)
        .count();
    let nodes = graph.kernel_nodes().map_err(text)?;
    Ok((programmatic, edges.len() - programmatic, nodes))
}

/// `graph_replay_keeps_pdl_order`.
pub(super) fn pdl_edges(session: &mut Session<'_>, blocks: &mut Blocks) -> Result<(), String> {
    session.set_pdl(true);
    // The eager step of 4 rows (its key's shape, no padding): its launches and PDL launches.
    let case = one_step(blocks, 4, 1900, "4 rows")?;
    let batch = &case.steps[0];
    let key = GraphKey {
        rows: 4,
        splits: 4,
        weights: session.weight_format(),
    };
    session.set_graphs(false);
    let (all, pdl) = (launches::count(), launches::pdl_count());
    let stepped = session.step(batch).map_err(text);
    let (all, pdl) = (launches::count() - all, launches::pdl_count() - pdl);
    session.set_graphs(true);
    stepped?;
    let (programmatic, full, nodes) = edges(session, key)?;
    // The embedding gather is the first launch, and a PDL one: every other PDL launch is
    // behind a node of the graph.
    if nodes as u64 != all || programmatic as u64 + 1 != pdl {
        return Err(format!(
            "the graph of {key:?} holds {nodes} kernels and {programmatic} programmatic edges; \
             the eager step launched {all} kernels, {pdl} with PDL (want {} edges)",
            pdl.saturating_sub(1)
        ));
    }
    session.set_pdl(false);
    let off = edges(session, key);
    session.set_pdl(true);
    let (off_programmatic, _, off_nodes) = off?;
    if off_programmatic != 0 || off_nodes != nodes {
        return Err(format!(
            "with PDL off the graph holds {off_programmatic} programmatic edges and {off_nodes} \
             kernels (want 0 and {nodes})"
        ));
    }
    println!(
        "INFO graph_replay_keeps_pdl_order: the graph of {key:?} holds {nodes} kernels, \
         {programmatic} programmatic and {full} full edges, for an eager step of {all} launches, \
         {pdl} with PDL; with PDL off, no programmatic edge"
    );
    Ok(())
}

/// `capture_failure_runs_eager`: a session whose capture fails (the hook) against one with
/// graphs, the same steps from the same history.
pub(super) fn capture_failure(gpu: &Gpu, model_dir: &Path) -> Result<(), String> {
    // A context of the pool's 1,024 positions: the history (512) and three conversations of
    // 10 steps from 300, 340 and 380.
    const CONTEXT: usize = 1024;
    let (history, pool) = (32u32, 64u32);
    let opened = |fail: bool| -> Result<Session<'_>, String> {
        let options = SessionOptions {
            context: CONTEXT,
            kv_tokens: pool as usize * 16,
            step_rows: 512,
            max_running: 8,
            reserve: DEFAULT_HOST_RESERVE_BYTES,
            reproducible: false,
            precision: crate::precision(),
            launch: LaunchOptions {
                fail_capture_for_test: fail,
                ..crate::launch_options()
            },
        };
        let none = HfOverrides::default();
        let family = || torclm_families::open_with(model_dir, &none).map_err(text);
        let mut session = open_session(gpu, model_dir, &family, &options)?;
        fill_history(&mut session, history, 512)?;
        Ok(session)
    };
    let case = |blocks: &mut Blocks| -> Result<Case, String> {
        let mut conversations: Vec<Conversation> = (0..3)
            .map(|r| blocks.conversation(300 + 40 * r))
            .collect::<Result<_, _>>()?;
        let mut case = Case {
            label: "3 rows, 10 steps".to_string(),
            ..Case::default()
        };
        for s in 0..10 {
            let (batch, slots) = step(&mut conversations, &[(0, 1), (1, 1), (2, 1)], s)?;
            case.steps.push(batch);
            case.slots.extend(slots);
        }
        Ok(case)
    };
    let failed = {
        let mut session = opened(true)?;
        let line = session.launch_line();
        if session.decode_graphs().is_some() || !line.contains("graphs off: the capture failed") {
            return Err(format!("with the hook the launch line is `{line}`"));
        }
        println!("INFO capture_failure_runs_eager: with the hook: `{line}`");
        run(
            &mut session,
            &case(&mut Blocks::new(history, pool, CONTEXT))?,
        )?
    };
    let mut session = opened(false)?;
    let graphed = run(
        &mut session,
        &case(&mut Blocks::new(history, pool, CONTEXT))?,
    )?;
    if failed.replays != 0 || graphed.replays != 10 {
        return Err(format!(
            "{} steps replayed with the hook (want 0), {} with graphs (want 10)",
            failed.replays, graphed.replays
        ));
    }
    let mut reference = case(&mut Blocks::new(history, pool, CONTEXT))?;
    reference.replayed = 10;
    match super::cases::differ(&reference, &graphed, &failed) {
        None => Ok(()),
        Some(d) => Err(d),
    }
}
