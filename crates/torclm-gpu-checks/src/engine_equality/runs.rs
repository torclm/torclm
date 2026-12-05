//! Runs on a kept core: several runs one after the other, each finding what the ones before it
//! left in the prefix cache (cleared first when a run asks), and the check every run ends with:
//! no block held once idle.

use torclm_engine::{EngineCore, Step};

use super::{Outcome, Submission, drive, no_cancel};

impl Outcome {
    /// Prompt tokens taken from the prefix cache, all admissions together.
    pub(super) fn hit_tokens(&self) -> usize {
        self.hits.iter().map(|&(_, n)| n).sum()
    }
}

/// Refuses an idle pool that holds a block, or whose free and cached blocks are not the pool, or
/// whose invariants broke (a leak, a double free, a block both free and named).
pub(super) fn idle_pool(outcome: &Outcome) -> Result<(), String> {
    if let Err(e) = &outcome.pool {
        return Err(format!("the pool once idle: {e}"));
    }
    if outcome.referenced_blocks != 0
        || outcome.free_blocks + outcome.cached_blocks != outcome.total_blocks
    {
        return Err(format!(
            "once idle: {} blocks held, {} free + {} cached of {}",
            outcome.referenced_blocks,
            outcome.free_blocks,
            outcome.cached_blocks,
            outcome.total_blocks
        ));
    }
    Ok(())
}

/// One run of [`warm_runs`]: its submissions, and whether the prefix cache is cleared first.
#[derive(Debug, Clone)]
pub(crate) struct Run {
    pub(super) submissions: Vec<Submission>,
    pub(super) clear_before: bool,
}

/// Runs `runs` on `core` one after the other (see `Bench::warm`); each must end idle with no
/// block held.
pub(crate) fn warm_runs<S: Step>(
    core: &mut EngineCore<S>,
    runs: &[Run],
) -> Result<Vec<Outcome>, String> {
    let mut outcomes = Vec::with_capacity(runs.len());
    for (i, run) in runs.iter().enumerate() {
        if run.clear_before {
            core.clear_prefix_cache()
                .map_err(|e| format!("run {i}: clearing the prefix cache: {e}"))?;
        }
        let outcome =
            drive(core, &run.submissions, &mut no_cancel).map_err(|e| format!("run {i}: {e}"))?;
        idle_pool(&outcome).map_err(|e| format!("run {i}: {e}"))?;
        outcomes.push(outcome);
    }
    Ok(outcomes)
}
