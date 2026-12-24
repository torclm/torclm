//! `graphs_tiny_replay_equals_eager`: the tiny random model (`write_tiny_checkpoint`) through a
//! session with graphs, two keys (rows 1 and 2, one split: 64 positions), against the same
//! steps eager. Small enough for the sanitizer, which runs it to look at replayed steps.

use std::path::Path;

use torclm_engine::{Session, SessionOptions};
use torclm_gpu::{DEFAULT_HOST_RESERVE_BYTES, Gpu};
use torclm_model::PrecisionConfig;

use super::cases::{Blocks, Case, graphs_equal_eager, step};
use crate::checks::{Check, PrivateDir};
use crate::kernels_rows::text;

/// Every check of this module.
pub(super) fn all() -> Vec<Check> {
    vec![("graphs_tiny_replay_equals_eager", replay_equals_eager)]
}

fn replay_equals_eager(gpu: &Gpu, scratch: &Path) -> Result<(), String> {
    if !crate::launch_options().graphs {
        println!("INFO graphs_tiny_replay_equals_eager: --enforce-eager, nothing to compare");
        return Ok(());
    }
    let dir = PrivateDir::new(scratch)?;
    torclm_families::write_tiny_checkpoint(dir.path())?;
    let family = torclm_families::open(dir.path()).map_err(text)?;
    let options = SessionOptions {
        context: 64,
        kv_tokens: 16 * 16,
        step_rows: 64,
        max_running: 2,
        reserve: DEFAULT_HOST_RESERVE_BYTES,
        reproducible: false,
        // The tiny model's weights are BF16: the default precision, whatever the run's flags
        // resolve to for the checkpoint under test.
        precision: PrecisionConfig::default(),
        launch: crate::launch_options(),
    };
    let mut session = Session::open(gpu, dir.path(), family, &options).map_err(text)?;
    let keys = session.decode_graphs().map_or(0, |g| g.len());
    // Row buckets 1 and 2, and the verify buckets 4, 8 and 16 (0.7.0), one split bucket.
    if keys != 5 {
        return Err(format!(
            "{keys} graphs ({}); 5 expected",
            session.launch_line()
        ));
    }
    let mut blocks = Blocks::new(0, 16, 64);
    let mut conversations = vec![blocks.fresh(4)?, blocks.fresh(4)?];
    let mut case = Case {
        label: "tiny, 1 and 2 rows".to_string(),
        replayed: 12,
        ..Case::default()
    };
    for s in 0..12 {
        let who: &[(usize, u32)] = if s % 3 == 0 {
            &[(0, 1)]
        } else {
            &[(0, 1), (1, 1)]
        };
        let (batch, slots) = step(&mut conversations, who, s)?;
        case.steps.push(batch);
        case.slots.extend(slots);
    }
    let (steps, slots) = graphs_equal_eager(&mut session, &[case])?;
    println!(
        "INFO graphs_tiny_replay_equals_eager: {}; {steps} steps, {slots} KV slots identical",
        session.launch_line()
    );
    Ok(())
}
