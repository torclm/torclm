//! The verify step of speculative decoding (0.7.0 V5) on the checkpoint: `k + 1` decode rows of
//! one request at consecutive positions, every row a logit row, in one step, against the same
//! rows run one step each. Bound zero: the same greedy ids (chosen on the device) and the same
//! logits, bit for bit, with graphs replayed and with every step eager. The device's ids are the
//! host's choice over the logits. Run in the process's precision (the default route, or
//! `--exact`), so the bench's default and exact passes cover both.

use torclm_engine::greedy::argmax_lowest_id;
use torclm_engine::{Session, Step, StepOut};
use torclm_model::{SeqBlocks, StepBatch, Tables};

use super::cases::{Blocks, step};
use crate::kernels_rows::text;

/// Rows of the verify steps: one (plain decoding), the graph buckets and the counts padded to
/// them, up to 16.
const ROWS: [usize; 9] = [1, 2, 3, 4, 5, 8, 9, 13, 16];

/// Positions the verify steps start at: a short context and a long one (another split bucket).
const STARTS: [u32; 2] = [700, 20_000];

/// One step through `step_argmax`, its logits asked for.
fn run(session: &mut Session<'_>, batch: &StepBatch) -> Result<StepOut, String> {
    let out = session
        .step_argmax(&batch.clone().want_logits(true))
        .map_err(text)?;
    match &out.logits {
        Some(rows) if rows.len() == out.ids.len() && rows.len() == batch.logit_rows().len() => {
            Ok(out)
        }
        _ => Err(format!(
            "a step of {} logit rows returned {} ids and {:?} rows of logits",
            batch.logit_rows().len(),
            out.ids.len(),
            out.logits.as_ref().map(Vec::len)
        )),
    }
}

/// The first value where two rows of logits differ, bit for bit.
fn first_difference(a: &[f32], b: &[f32]) -> Option<(usize, f32, f32)> {
    a.iter()
        .zip(b)
        .position(|(x, y)| x.to_bits() != y.to_bits())
        .map(|i| (i, a[i], b[i]))
}

/// `verify_step_logits_equal_one_row_steps`.
pub(super) fn equal_one_row_steps(
    session: &mut Session<'_>,
    blocks: &mut Blocks,
) -> Result<(), String> {
    let mut compared = 0usize;
    for graphs in [true, false] {
        session.set_graphs(graphs);
        if graphs && session.decode_graphs().is_none() {
            return Err(format!(
                "graphs asked for, none captured: {}",
                session.launch_line()
            ));
        }
        for (s, &start) in STARTS.iter().enumerate() {
            for (i, &n) in ROWS.iter().enumerate() {
                let seed = 0x5_0000 + (s * 100 + i) as u64;
                let mut conv = [blocks.conversation(start)?];
                let (verify, _) = step(&mut conv, &[(0, n as u32)], seed)?;
                let label = format!(
                    "{n} rows from {start} (graphs {})",
                    if graphs { "on" } else { "off" }
                );
                let replays = session.replays();
                let together = run(session, &verify)?;
                if graphs && session.replays() != replays + 1 {
                    return Err(format!("{label}: the verify step did not replay a graph"));
                }
                let Tables::Explicit(tables) = verify.tables() else {
                    return Err(format!("{label}: a verify step without its table"));
                };
                let table: &SeqBlocks = &tables[0];
                for (r, row) in verify.rows().iter().enumerate() {
                    let alone = StepBatch::with_tables(vec![*row], vec![0], vec![table.clone()])
                        .map_err(text)?;
                    let one = run(session, &alone)?;
                    let got = &together.logits.as_ref().ok_or("no logits")?[r];
                    let want = &one.logits.as_ref().ok_or("no logits")?[0];
                    if let Some((at, a, b)) = first_difference(got, want) {
                        return Err(format!(
                            "{label}: row {r} logit {at} is {a} in the verify step, {b} alone"
                        ));
                    }
                    if together.ids[r] != one.ids[0] {
                        return Err(format!(
                            "{label}: row {r} chose {} in the verify step, {} alone",
                            together.ids[r], one.ids[0]
                        ));
                    }
                    let host = argmax_lowest_id(got).map_err(text)?;
                    if host != together.ids[r] {
                        return Err(format!(
                            "{label}: row {r}: the device chose {}, the host {host}",
                            together.ids[r]
                        ));
                    }
                    compared += 1;
                }
            }
        }
    }
    session.set_graphs(true);
    println!(
        "INFO verify_step_logits_equal_one_row_steps: {compared} rows (verify steps of {ROWS:?} \
         rows from positions {STARTS:?}, graphs on and off) equal to one-row steps, ids and \
         logits bit for bit; the device's ids are the host's choice"
    );
    Ok(())
}

/// `verify_graphs_within_their_reserve`: the session of `max_running` 8 captured the verify
/// bucket of 16 rows with its row buckets (a capture over the plan's reserve turns graphs off,
/// so captured is within it), and the start-up line names rows 1-16.
pub(super) fn within_reserve(session: &mut Session<'_>) -> Result<(), String> {
    let graphs = session
        .decode_graphs()
        .ok_or_else(|| format!("no graphs captured: {}", session.launch_line()))?;
    let rows: Vec<usize> = {
        let mut rows: Vec<usize> = graphs.captured().map(|k| k.rows).collect();
        rows.dedup();
        rows
    };
    if rows != [1, 2, 4, 8, 16] {
        return Err(format!("captured row buckets {rows:?}, not 1, 2, 4, 8, 16"));
    }
    let line = session.launch_line();
    if !line.contains("rows 1-16") {
        return Err(format!("the start-up line does not say rows 1-16: {line}"));
    }
    println!(
        "INFO verify_graphs_within_their_reserve: {} graphs, {line}",
        graphs.len()
    );
    Ok(())
}
