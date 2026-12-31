//! The draft pass's index inputs and id tables (0.8.0 W5, V11's review minor M2).
//!
//! A pass gathers rows by index four times: its input rows (the target's aux rows, or the slots
//! of a chain), the `[en | hn]` and `[gate | up]` interleaves, the rows asked, and the rows kept
//! in the requests' slots. 0.7.0 uploaded each index list with a fresh allocation, and kept a
//! slot's row with one upload and one launch per row asked. Here the lists that change between
//! passes are staged into fixed inputs (`torclm_gpu::staging`: pinned, stream-ordered, no wait,
//! no allocation), the interleave is computed once, and the rows asked are kept with **one**
//! gather over every slot: a slot not written this pass gets an index past the rows
//! ([`KEEP`]), which the gather leaves as it was (`embed_gather_rows` writes nothing for an id
//! at or past its table).
//!
//! For the graphed chain the ids of a pass come from the pass before on the device: the argmax
//! words of the rows (a draft id each, `argmax::decode`'s word, the not-finite flag a high bit)
//! are turned into target ids by one more gather over [`DraftInputs::d2t`], the target id of each
//! draft id as a `u32`, read as two BF16 words (the gather copies bits, it does no arithmetic).
//! A not-finite word is past the table, so its row keeps the id it had (a valid id), and the host
//! stops that request's drafts there, as the eager chain does.

use cuda_core::DeviceBuffer;
use torclm_gpu::{FixedInput, Gpu, Staging};

use crate::ModelError;

/// The index of a slot the pass does not write: past every row, so the gather leaves it.
pub(super) const KEEP: u32 = u32::MAX;

/// Passes one graphed chain holds at most: a verify step checks at most 15 drafts (16 rows), the
/// first from the frontier, so 14 chained passes.
pub const MAX_CHAIN_PASSES: usize = torclm_kernels::gemv::MAX_ROWS - 2;

/// The views of the last staged indices.
pub(super) struct Indices {
    /// Aux rows (three a row, `[a2 | a18 | a33]`), or the slots a chain pass reads.
    pub(super) source: DeviceBuffer<u32>,
    /// The rows asked, in order.
    pub(super) outs: DeviceBuffer<u32>,
    /// For each slot, the row of the asked ones it keeps, or [`KEEP`].
    pub(super) scatter: DeviceBuffer<u32>,
}

/// The fixed index inputs of the draft passes and the id tables of the chain.
pub(super) struct DraftInputs {
    staging: Staging,
    aux: FixedInput<u32>,
    slots_in: FixedInput<u32>,
    outs: FixedInput<u32>,
    scatter: FixedInput<u32>,
    pub(super) staged: Option<Indices>,
    /// `[0, chunk, 1, chunk + 1, ...]`: plane 0's row `i`, then plane 1's.
    pub(super) interleave: DeviceBuffer<u32>,
    /// `0, 1, 2, ...`: the rows of a graphed pass, all asked.
    pub(super) iota: DeviceBuffer<u32>,
    /// The target id of each draft id (`u32::MAX` where `d2t` gives none).
    pub(super) d2t: DeviceBuffer<u32>,
    /// The ids of a mapped pass, one a row.
    pub(super) mapped: DeviceBuffer<u32>,
    /// The words of each chained pass, `[pass][slots]`.
    pub(super) chain_words: DeviceBuffer<u32>,
}

/// The 32-bit words of the inputs of a pass of `chunk` rows, `slots` slots and a draft
/// vocabulary of `vocab`: the four staged inputs (device and two staging areas), the
/// interleave, the row indices, the id table, the mapped ids and the chain's words.
pub(super) fn words(chunk: usize, slots: usize, vocab: usize) -> usize {
    let staged = 3 * chunk + chunk + 2 * slots;
    3 * staged + 2 * chunk + chunk.max(slots) + vocab + slots + MAX_CHAIN_PASSES * slots
}

impl DraftInputs {
    /// The inputs of passes of `chunk` rows over `slots` slots, the target id of draft id `i`
    /// being `target[i]`.
    pub(super) fn new(
        gpu: &Gpu,
        chunk: usize,
        slots: usize,
        target: &[u32],
    ) -> Result<DraftInputs, ModelError> {
        let s = gpu.stream();
        let fixed = |n: usize| FixedInput::<u32>::new(s, n.max(1)).map_err(ModelError::from);
        let up = |v: &[u32]| torclm_gpu::alloc::from_host(s, v).map_err(ModelError::from);
        let c = chunk as u32;
        let interleave: Vec<u32> = (0..c).flat_map(|i| [i, c + i]).collect();
        let iota: Vec<u32> = (0..chunk.max(slots) as u32).collect();
        let staged = 3 * chunk + chunk + 2 * slots;
        Ok(DraftInputs {
            staging: Staging::new(gpu.context(), staged)?,
            aux: fixed(3 * chunk)?,
            slots_in: fixed(chunk)?,
            outs: fixed(slots)?,
            scatter: fixed(slots)?,
            staged: None,
            interleave: up(&interleave)?,
            iota: up(&iota)?,
            d2t: up(target)?,
            mapped: torclm_gpu::alloc::zeroed(s, slots.max(1))?,
            chain_words: torclm_gpu::alloc::zeroed(s, (MAX_CHAIN_PASSES * slots).max(1))?,
        })
    }

    /// Stages a pass's indices: its `source` (aux rows when `aux`, else slots), the rows asked
    /// `outs`, and each slot's row or [`KEEP`] (`scatter`, one a slot). Queued on the GPU's
    /// stream ahead of the pass's launches, not waited for.
    pub(super) fn stage(
        &mut self,
        gpu: &Gpu,
        aux: bool,
        source: &[u32],
        outs: &[u32],
        scatter: &[u32],
    ) -> Result<(), ModelError> {
        self.staged = None;
        let s = gpu.stream();
        let mut area = self.staging.next()?;
        let input = if aux {
            &mut self.aux
        } else {
            &mut self.slots_in
        };
        let staged = Indices {
            source: input.stage(s, &mut area, source)?,
            outs: self.outs.stage(s, &mut area, outs)?,
            scatter: self.scatter.stage(s, &mut area, scatter)?,
        };
        area.close(s)?;
        self.staged = Some(staged);
        Ok(())
    }

    /// Lists the fixed inputs and the tables (what a captured chain pass bakes in).
    pub(super) fn fingerprint<'a>(&'a self, fp: &mut torclm_gpu::Fingerprint<'a>) {
        fp.fixed(&self.aux)
            .fixed(&self.slots_in)
            .fixed(&self.outs)
            .fixed(&self.scatter)
            .buffer(&self.interleave)
            .buffer(&self.iota)
            .buffer(&self.d2t)
            .buffer(&self.mapped)
            .buffer(&self.chain_words);
    }
}

/// For each slot below `slots`, the index of the asked row it keeps (`outs[at] = (row, slot)`
/// gives `at`), or [`KEEP`]. A slot asked twice keeps its last row, as 0.7.0's one copy a row
/// in order did.
pub(super) fn scatter(outs: &[(usize, usize)], slots: usize) -> Vec<u32> {
    let mut s = vec![KEEP; slots];
    for (at, &(_, slot)) in outs.iter().enumerate() {
        if let Some(x) = s.get_mut(slot) {
            *x = at as u32;
        }
    }
    s
}

/// The target id of each of `vocab` draft ids under `d2t` (`i + d2t[i]`), `u32::MAX` where it
/// is negative or does not fit.
pub(super) fn target_ids(d2t: &[i64]) -> Vec<u32> {
    d2t.iter()
        .enumerate()
        .map(|(i, &o)| {
            (i as i64)
                .checked_add(o)
                .and_then(|t| u32::try_from(t).ok())
                .unwrap_or(u32::MAX)
        })
        .collect()
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn scatter_keeps_every_slot_not_asked() {
        assert_eq!(scatter(&[(3, 2), (0, 0)], 4), vec![1, KEEP, 0, KEEP]);
        // A slot asked twice keeps its last row, as the copies in order did.
        assert_eq!(scatter(&[(1, 1), (2, 1)], 2), vec![KEEP, 1]);
        assert_eq!(scatter(&[], 2), vec![KEEP, KEEP]);
    }

    #[test]
    fn target_ids_add_the_offsets() {
        assert_eq!(target_ids(&[0, 5, -1, -10]), vec![0, 6, 1, u32::MAX]);
    }

    #[test]
    fn chain_passes_fit_a_verify_step() {
        // k drafts verify in k + 1 rows (at most 16); the first draft is the frontier's.
        assert_eq!(MAX_CHAIN_PASSES + 2, 16);
    }
}
