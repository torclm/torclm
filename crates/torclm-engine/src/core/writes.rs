//! The write guard of a step (prefix cache): no row may land in a shared or named block.

use torclm_cache::{BLOCK_SIZE, BlockAllocator};

use crate::EngineError;
use crate::request::Queue;
use crate::scheduler::Plan;

/// Refuses a plan that would write a block another request holds or a name covers: the rows of
/// each entry, at positions `start .. start + rows`, must land in blocks with a count of 1 and no
/// name. The scheduler never plans one (a hit stops at a block boundary and a request writes only
/// at or after its `computed`); this makes the rule a checked one, before any launch.
pub(super) fn check_writes(
    queue: &Queue,
    plan: &Plan,
    alloc: &BlockAllocator,
) -> Result<(), EngineError> {
    for entry in &plan.entries {
        // `build_batch` refuses both cases first; a guard does not pass what it cannot see.
        let Some(seq) = queue.running.iter().find(|s| s.id == entry.id) else {
            return Err(EngineError::Stopped(format!(
                "request {} is planned but not running",
                entry.id.0
            )));
        };
        let first = entry.start / BLOCK_SIZE;
        let last = (entry.start + entry.rows).div_ceil(BLOCK_SIZE);
        let Some(written) = seq.table.blocks().get(first..last) else {
            return Err(EngineError::Stopped(format!(
                "request {} would write past its table of {} blocks",
                entry.id.0,
                seq.table.blocks().len()
            )));
        };
        for &block in written {
            if alloc.ref_count(block) != 1 || alloc.is_published(block) {
                return Err(EngineError::Stopped(format!(
                    "request {} would write block {block}, which is shared or in the prefix \
                     cache",
                    entry.id.0
                )));
            }
        }
    }
    Ok(())
}
