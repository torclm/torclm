//! `graphs_equal_eager_at_bucket_edges`: the split buckets' edges, the row buckets changing
//! mid-conversation, and, with `max_running` 32, the bucket above 16 and a step above the top
//! bucket (eager).

use std::path::Path;

use torclm_engine::Session;
use torclm_gpu::Gpu;
use torclm_model::HfOverrides;

use super::cases::{Blocks, Case, Conversation, graphs_equal_eager, step};
use super::open;

/// One conversation of one row from `from` for 20 steps: across the split edge it straddles.
fn crossing(blocks: &mut Blocks, from: u32, label: &str) -> Result<Case, String> {
    let mut conv = vec![blocks.conversation(from)?];
    let mut case = Case {
        label: label.to_string(),
        replayed: 20,
        ..Case::default()
    };
    for s in 0..20 {
        let (batch, slots) = step(&mut conv, &[(0, 1)], 500 + s)?;
        case.steps.push(batch);
        case.slots.extend(slots);
    }
    Ok(case)
}

/// Steps of `counts[s]` rows of the first conversations of `conversations` (one row each,
/// `extra` more for the first), `replayed` of them expected to replay.
fn varying(
    mut conversations: Vec<Conversation>,
    counts: &[usize],
    extra: u32,
    (label, replayed): (&str, u64),
) -> Result<Case, String> {
    let mut case = Case {
        label: label.to_string(),
        replayed,
        ..Case::default()
    };
    for (s, &rows) in counts.iter().enumerate() {
        let who: Vec<(usize, u32)> = (0..rows)
            .map(|c| (c, 1 + if c == 0 { extra } else { 0 }))
            .collect();
        let (batch, slots) = step(&mut conversations, &who, 900 + s as u64)?;
        case.steps.push(batch);
        case.slots.extend(slots);
    }
    Ok(case)
}

/// The check: on the main session (`max_running` 8), then on one of `max_running` 32.
pub(super) fn run(
    gpu: &Gpu,
    model_dir: &Path,
    session: &mut Session<'_>,
    blocks: &mut Blocks,
) -> Result<(), String> {
    // Contexts 507 to 526 (511, 512 and 513 among them, splits 1 then 2), 1,015 to 1,034
    // (2 then 4), 32,759 to 32,778 (64 then 80).
    let mut cases = vec![
        crossing(blocks, 506, "contexts 507 to 526")?,
        crossing(blocks, 1014, "contexts 1,015 to 1,034")?,
        crossing(blocks, 32_758, "contexts 32,759 to 32,778")?,
    ];
    // The rows change bucket every step: 2, 3 (padded to 4), 5, 8, 1, 4, 7, 3, 6, 2.
    let conversations = (0..8)
        .map(|r| blocks.conversation(2000 + 7 * r))
        .collect::<Result<_, _>>()?;
    let counts = [2, 3, 5, 8, 1, 4, 7, 3, 6, 2];
    cases.push(varying(
        conversations,
        &counts,
        0,
        ("rows changing bucket", 10),
    )?);
    let (steps, slots) = graphs_equal_eager(session, &cases)?;
    println!(
        "INFO graphs_equal_eager_at_bucket_edges: split edges 512, 1,024 and 32,768, rows \
         changing bucket: {steps} steps, {slots} KV slots identical"
    );
    // max_running 32: 17 rows padded to 32 (the GEMM route of 17 to 32), then 33 rows (32
    // requests, one recomputing two tokens) above the top bucket, eager.
    let (history, pool) = (255, 256 + 256);
    let mut wide = open(
        gpu,
        model_dir,
        &HfOverrides::default(),
        (4096, 32, pool, history),
    )?;
    let mut blocks = Blocks::new(history, pool, 4096);
    let conversations = (0..32)
        .map(|r| blocks.conversation(3000 + 3 * r))
        .collect::<Result<_, _>>()?;
    let counts = [17, 17, 20, 32, 32, 17];
    let mut cases = vec![varying(conversations, &counts, 0, ("17 to 32 rows", 6))?];
    let conversations = (0..32)
        .map(|r| blocks.conversation(3100 + 3 * r))
        .collect::<Result<_, _>>()?;
    cases.push(varying(conversations, &[32, 32], 1, ("33 rows, eager", 0))?);
    let (steps, slots) = graphs_equal_eager(&mut wide, &cases)?;
    println!(
        "INFO graphs_equal_eager_at_bucket_edges: max_running 32, 17 rows padded to 32 and 33 \
         rows eager: {steps} steps, {slots} KV slots identical"
    );
    Ok(())
}
