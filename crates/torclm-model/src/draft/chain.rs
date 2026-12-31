//! The graphed EAGLE-3 chain (0.8.0 W5).
//!
//! Between the plan and the verify step, draft `j + 1` of each speculating request runs one pass
//! after draft `j`'s, with draft `j`'s id (`core::spec`'s chain). Eager, each pass uploads its
//! batch, launches about thirty kernels and waits for its ids, so a chain of k − 1 passes waits
//! k − 1 times. Graphed, a pass is one captured graph, and the passes follow each other on the
//! stream with no wait: pass `j + 1` takes its ids from pass `j`'s argmax words on the device
//! ([`PassIds::Mapped`], through the id table of `inputs`), and the words of every pass are
//! read once, at the end.
//!
//! **The keys.** A pass's launches depend on its rows (filled to a row bucket, as the decode
//! steps are: `row_bucket`) and on where its ids come from: the first chained pass reads the
//! staged ids (the frontier's drafts, [`PassIds::Staged`]), the others the mapped ones. So one
//! graph a ([`ChainKey`]) pair: 2 × the row buckets (8 at `max_running` 8), whatever k. The
//! chain is these graphs replayed in turn, each after its pass's inputs are staged (positions,
//! tables and slots change from pass to pass; the staging is stream-ordered and does not wait).
//! Every pass launches the scratch's widest decode-attention grid: a grid wider than a row's
//! context is bit-neutral (`attention_decode::split_bucket`). Keyed by split bucket instead (0.8.0
//! W5's bounded try), the chain was no faster.
//!
//! **Off in serving** (`LaunchOptions::draft_chain_graphs`): measured, a graphed chain of two
//! passes was not faster than the eager one, so serving runs the chain pass by pass. The checks
//! turn it on and keep it equal to the eager chain.
//!
//! **Rows.** Row `i` of every pass is the same request, so pass `j + 1`'s row `i` reads pass
//! `j`'s word `i`. A request whose chain is shorter than the longest (the budget gave it fewer
//! drafts) is a padding row in the passes past its own: a row of the padding request on the
//! padding blocks, which writes nothing a request reads. Padding rows read slot 0 (any slot:
//! reading changes nothing) and keep nothing.
//!
//! **Bits.** A real row of a graphed pass computes what the same row of the eager pass computes:
//! the same launches over the same values, its row count padded within the same route
//! (`padding`: 1 stays 1, 2 to 16 stay on the batched GEMV), its ids the same target ids (the
//! table holds `i + d2t[i]`; the gather copies them), its grid wider (bit-neutral). A draft that
//! is not finite stops its request's chain, as the eager chain does: the host reads the passes
//! after it and drops them (the device kept running the row with the id it had).

use std::collections::BTreeMap;

use cuda_core::DeviceBuffer;
use torclm_gpu::{BakedGraph, Fingerprint, Gpu, capture_baked, cast, cast_mut, prefix, range_mut};
use torclm_kernels::Bf16;
use torclm_kernels::attention_decode::{check_decode_grid, max_splits};
use torclm_kernels::registry::Kernels;

use super::inputs::{KEEP, MAX_CHAIN_PASSES};
use super::{DraftHead, PassBatch, shape_error};
use crate::eagle3::DraftWeights;
use crate::graphs::KernelChoice;
use crate::{
    KvDtype, ModelError, PADDING_REQUEST, RequestId, Row, RowKind, SeqBlocks, StepBatch,
    row_buckets,
};

/// Where a pass's token ids come from.
#[derive(Clone, Copy, PartialEq, Eq, Hash, PartialOrd, Ord, Debug)]
pub enum PassIds {
    /// The staged batch's ids (an eager pass, or the chain's first: the frontier's drafts).
    Staged,
    /// The target ids of the last pass's argmax words, on the device (a chained pass).
    Mapped,
}

/// The shape of a captured chain pass: its rows (a row bucket), where its ids come from, and
/// how the head's projections are held (their launches differ: BF16 or FP8 kernels, 0.8.0 W6).
#[derive(Clone, Copy, PartialEq, Eq, Hash, PartialOrd, Ord, Debug)]
pub struct ChainKey {
    /// Rows, padding rows included.
    pub rows: usize,
    /// Where its ids come from.
    pub ids: PassIds,
    /// The head's projections.
    pub weights: DraftWeights,
}

impl ChainKey {
    /// Every key a session of `max_running` requests can need: each row bucket, both ids. Every
    /// pass launches the widest grid, so the grid is no part of the key (keyed by every split
    /// bucket, 0.8.0 W5's bounded try, the chain was no faster).
    pub fn keys(max_running: usize, weights: DraftWeights) -> Vec<ChainKey> {
        row_buckets(max_running)
            .into_iter()
            .flat_map(|rows| {
                [PassIds::Staged, PassIds::Mapped].map(|ids| ChainKey { rows, ids, weights })
            })
            .collect()
    }
}

/// One request's chain: its first chained row at `start` (the verify step's first row, the
/// position of its last token) with the frontier's draft `first`, `drafts` drafts in all
/// (`drafts − 1` chained passes), its output kept in `slot`, its block table `table`.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ChainRow {
    /// The request.
    pub request: RequestId,
    /// Its draft slot.
    pub slot: usize,
    /// The position of its first chained row.
    pub start: usize,
    /// Its drafts, the frontier's included.
    pub drafts: usize,
    /// The frontier's draft: the id of its first chained row.
    pub first: u32,
    /// Its block table.
    pub table: Vec<u32>,
}

/// The captured chain passes of a draft head, for one [`KernelChoice`].
pub struct ChainGraphs {
    choice: KernelChoice,
    weights: DraftWeights,
    graphs: BTreeMap<ChainKey, BakedGraph>,
}

impl ChainGraphs {
    /// Graphs captured.
    pub fn len(&self) -> usize {
        self.graphs.len()
    }

    /// Whether none was captured.
    pub fn is_empty(&self) -> bool {
        self.graphs.is_empty()
    }

    /// The captured keys, in order.
    pub fn captured(&self) -> impl Iterator<Item = ChainKey> + '_ {
        self.graphs.keys().copied()
    }

    /// The row bucket a chain of `rows` requests replays under, if both
    /// its graphs were captured.
    pub fn bucket(&self, rows: usize, max_running: usize) -> Option<usize> {
        let rows = crate::row_bucket(rows, max_running)?;
        [PassIds::Staged, PassIds::Mapped]
            .iter()
            .all(|&ids| {
                self.graphs.contains_key(&ChainKey {
                    rows,
                    ids,
                    weights: self.weights,
                })
            })
            .then_some(rows)
    }
}

impl DraftHead {
    /// The host's seconds in the last graphed chain before its one wait: staging its passes,
    /// and all of it (staging, replays, copies queued); for the timing check.
    pub fn last_chain_host(&self) -> (f64, f64) {
        self.chain_host
    }

    /// The chain's own step inputs, held when the head was bound for graphed chains.
    fn chain_inputs(&self) -> Result<&crate::DeviceBatch, ModelError> {
        self.chain_batch
            .as_ref()
            .ok_or_else(|| shape_error("the head holds no chain inputs".to_string()))
    }

    /// The widest decode grid the chain's scratch holds.
    fn chain_max_splits(&self) -> Result<usize, ModelError> {
        let scratch = self.chain_inputs()?.decode_scratch()?.len();
        Ok(max_splits(self.shape.heads, scratch))
    }

    /// Stages pass `rows` (filled to its bucket) into the chain's step inputs, with its slots
    /// and which slot each row keeps (`scatter`): the checks of `Workspace::upload_batch`
    /// first, then the copies, queued and not waited for.
    fn stage_chain_pass(
        &mut self,
        gpu: &Gpu,
        batch: &StepBatch,
        slots: &[u32],
        scatter: &[u32],
        splits: usize,
    ) -> Result<(), ModelError> {
        let end = batch.rows().iter().map(|r| r.position as usize + 1).max();
        check_decode_grid(end.unwrap_or(0), splits, self.chain_max_splits()?)
            .map_err(|detail| shape_error(format!("a chain pass's grid: {detail}")))?;
        let pool = self.kv.slots();
        batch.check_fits(pool.planned)?;
        batch.check_tokens(self.shape.vocab)?;
        if batch.rows().len() > self.dims.slots {
            return Err(shape_error(format!(
                "a chain pass of {} rows; it holds {}",
                batch.rows().len(),
                self.dims.slots
            )));
        }
        if let Some(x) = slots.iter().find(|&&x| x as usize >= self.dims.slots) {
            return Err(shape_error(format!("slot {x} of {}", self.dims.slots)));
        }
        self.chain_batch
            .as_mut()
            .ok_or_else(|| shape_error("the head holds no chain inputs".to_string()))?
            .replace(gpu, batch, pool, (self.shape.max_positions, Some(splits)))?;
        let rows: Vec<u32> = (0..batch.rows().len() as u32).collect();
        self.inputs.stage(gpu, false, slots, &rows, scatter)
    }

    /// Lists everything a chain pass reads or writes: the drafter's arena, the target's
    /// embedding table when it is shared, the draft KV pool, the pass's buffers, the chain's
    /// step inputs and scratch, the index inputs and tables, the RoPE table.
    fn chain_fingerprint<'a>(
        &'a self,
        target_embed: Option<&'a DeviceBuffer<Bf16>>,
    ) -> Fingerprint<'a> {
        let mut fp = Fingerprint::new();
        fp.arena(&self.arena);
        if let Some(e) = target_embed {
            fp.buffer(e);
        }
        self.kv.fingerprint(&mut fp);
        self.buffers.fingerprint(&mut fp);
        if let Some(b) = &self.chain_batch {
            b.fingerprint(&mut fp);
        }
        self.inputs.fingerprint(&mut fp);
        fp.buffer(&self.rope);
        fp
    }

    /// A pass of `rows` padding rows: what a capture stages. It writes only the padding blocks
    /// and keeps no slot.
    fn padding_pass(&self, rows: usize) -> Result<StepBatch, ModelError> {
        let padding = self.kv.padding();
        let all = (0..rows as u32)
            .map(|position| Row {
                request: PADDING_REQUEST,
                position,
                token: 0,
                kind: RowKind::Decode,
            })
            .collect();
        Ok(StepBatch::with_tables(
            all,
            Vec::new(),
            vec![SeqBlocks {
                request: PADDING_REQUEST,
                blocks: padding.table(),
            }],
        )?)
    }

    /// Captures a graph of one chain pass for each of `keys`, for the kernel choice of
    /// `kernels`: per key, a pass of padding rows is staged, launched once eagerly (a warm-up),
    /// then its launches are recorded ([`DraftHead::launch`], the eager pass's body). Stops at
    /// the first error, dropping what it captured. `target_embed` is the target's embedding
    /// table when the drafter shares it.
    pub fn capture_chain(
        &mut self,
        gpu: &Gpu,
        kernels: &Kernels,
        target_embed: Option<&DeviceBuffer<Bf16>>,
        keys: &[ChainKey],
    ) -> Result<ChainGraphs, ModelError> {
        let choice = KernelChoice::of(kernels, KvDtype::Bf16);
        let mut graphs = BTreeMap::new();
        for &key in keys {
            if key.weights != self.weights {
                return Err(shape_error(format!(
                    "a chain key for {} drafter weights; the head holds {}",
                    key.weights.name(),
                    self.weights.name()
                )));
            }
            if key.rows == 0 || key.rows > self.dims.slots {
                return Err(shape_error(format!(
                    "a chain key of {} rows; the head holds {}",
                    key.rows, self.dims.slots
                )));
            }
            let batch = self.padding_pass(key.rows)?;
            self.stage_chain_pass(
                gpu,
                &batch,
                &vec![0; key.rows],
                &vec![KEEP; self.dims.slots],
                self.chain_max_splits()?,
            )?;
            let rows = (key.rows, key.rows);
            // The warm-up, then the recording of the same launches.
            self.launch(
                gpu,
                kernels,
                PassBatch::Chain,
                None,
                key.ids,
                target_embed,
                rows,
            )?;
            let baked = self.chain_fingerprint(target_embed).into_baked();
            let graph = capture_baked(gpu.stream(), baked, |_| {
                self.launch(
                    gpu,
                    kernels,
                    PassBatch::Chain,
                    None,
                    key.ids,
                    target_embed,
                    rows,
                )
            })?;
            graphs.insert(
                key,
                graph.named(format!("draft chain rows {} ids {:?}", key.rows, key.ids)),
            );
        }
        Ok(ChainGraphs {
            choice,
            weights: self.weights,
            graphs,
        })
    }

    /// The chain of `rows` (one a speculating request, in a fixed order) on `graphs`: each
    /// chained pass staged and its graph replayed, with no wait, then the words of every pass
    /// read once. For each row, its drafts after the first (`drafts − 1` of them), the target
    /// id or `None` where a draft is not finite (the host stops the request's drafts there).
    /// `None` (nothing launched) when `graphs` has no bucket for the rows, or the chain is
    /// longer than [`MAX_CHAIN_PASSES`]: the caller runs it eager. Refused when `kernels`
    /// launch another [`KernelChoice`] than the graphs were captured for, or an allocation they
    /// baked in has moved.
    pub fn chain(
        &mut self,
        gpu: &Gpu,
        kernels: &Kernels,
        graphs: &ChainGraphs,
        target_embed: Option<&DeviceBuffer<Bf16>>,
        rows: &[ChainRow],
    ) -> Result<Option<Vec<Vec<Option<u32>>>>, ModelError> {
        if self.chain_batch.is_none() {
            return Ok(None);
        }
        let started = std::time::Instant::now();
        let mut staging = std::time::Duration::ZERO;
        let longest = rows.iter().map(|r| r.drafts).max().unwrap_or(0);
        let passes = longest.saturating_sub(1);
        let slots = self.dims.slots;
        // The widest grid for every pass: wider than a row needs is bit-neutral (`split_bucket`).
        let splits = self.chain_max_splits()?;
        let Some(bucket) = graphs.bucket(rows.len(), slots) else {
            return Ok(None);
        };
        if passes == 0 || passes > MAX_CHAIN_PASSES {
            return Ok(None);
        }
        let now = KernelChoice::of(kernels, KvDtype::Bf16);
        if now != graphs.choice {
            return Err(shape_error(format!(
                "the chain graphs were captured for {:?}; the kernels now launch {now:?}",
                graphs.choice
            )));
        }
        // Rows in order of their drafts, longest first (stable): a request whose chain ends
        // before the last pass becomes a padding row, and padding rows must form one
        // contiguous run (`StepBatch::with_tables` refuses a request split by them).
        let order = chain_order(rows);
        let sorted: Vec<&ChainRow> = order.iter().map(|&i| &rows[i]).collect();
        // Every pass's batch is built before anything is launched: a batch the checks refuse
        // falls back to the eager chain instead of failing the step.
        let mut built = Vec::with_capacity(passes);
        for j in 1..=passes {
            match pass_batch(&sorted, j, bucket, slots, self.kv.padding()) {
                Ok(p) => built.push(p),
                Err(_) => return Ok(None),
            }
        }
        for (j, (batch, source, scatter)) in (1..=passes).zip(built) {
            let staged = std::time::Instant::now();
            self.stage_chain_pass(gpu, &batch, &source, &scatter, splits)?;
            staging += staged.elapsed();
            let key = ChainKey {
                rows: bucket,
                ids: if j == 1 {
                    PassIds::Staged
                } else {
                    PassIds::Mapped
                },
                weights: self.weights,
            };
            let graph = graphs
                .graphs
                .get(&key)
                .ok_or_else(|| shape_error(format!("no chain graph for {key:?}")))?;
            graph.launch(gpu.stream(), &self.chain_fingerprint(target_embed))?;
            // The pass's words into the chain's, at pass j's row (two BF16 words a word).
            let inputs = &mut self.inputs;
            let words = cast::<u32, Bf16>(&self.buffers.words)?;
            let mut out = cast_mut::<u32, Bf16>(&mut inputs.chain_words)?;
            kernels.embed.gather_rows(
                gpu.stream(),
                &words,
                2,
                slots,
                &*prefix(&inputs.iota, bucket)?,
                &mut *range_mut(&mut *out, (j - 1) * slots * 2, bucket * 2)?,
            )?;
        }
        self.chain_host = (staging.as_secs_f64(), started.elapsed().as_secs_f64());
        let words =
            torclm_gpu::copy::buffer_prefix_to_host(gpu, &self.inputs.chain_words, passes * slots)?;
        let mut out = vec![Vec::new(); rows.len()];
        for (at, &i) in order.iter().enumerate() {
            out[i] = (1..rows[i].drafts)
                .map(|j| self.draft_of(words[(j - 1) * slots + at]))
                .collect();
        }
        Ok(Some(out))
    }
}

/// The order a chain's rows take in its passes: by drafts, longest first, ties in the caller's
/// order. A row whose chain ended is then after every row still drafting.
fn chain_order(rows: &[ChainRow]) -> Vec<usize> {
    let mut order: Vec<usize> = (0..rows.len()).collect();
    order.sort_by_key(|&i| std::cmp::Reverse(rows[i].drafts));
    order
}

/// Pass `j` of the chain of `rows` (in pass order) filled to `bucket` rows: its batch, each
/// row's slot to read, and each of `slots` slots' row to keep or [`KEEP`].
fn pass_batch(
    rows: &[&ChainRow],
    j: usize,
    bucket: usize,
    slots: usize,
    padding: crate::PaddingBlocks,
) -> Result<(StepBatch, Vec<u32>, Vec<u32>), ModelError> {
    let mut all = Vec::with_capacity(bucket);
    let mut tables: Vec<SeqBlocks> = Vec::new();
    let mut source = Vec::with_capacity(bucket);
    let mut scatter = vec![KEEP; slots];
    let mut pad = 0u32;
    for i in 0..bucket {
        match rows.get(i).filter(|r| r.drafts > j) {
            Some(r) => {
                all.push(Row {
                    request: r.request,
                    position: u32::try_from(r.start + j - 1).unwrap_or(u32::MAX),
                    token: r.first,
                    kind: RowKind::Decode,
                });
                if !tables.iter().any(|t| t.request == r.request) {
                    tables.push(SeqBlocks {
                        request: r.request,
                        blocks: r.table.clone(),
                    });
                }
                source.push(r.slot as u32);
                if let Some(x) = scatter.get_mut(r.slot) {
                    *x = i as u32;
                }
            }
            None => {
                all.push(Row {
                    request: PADDING_REQUEST,
                    position: pad,
                    token: 0,
                    kind: RowKind::Decode,
                });
                pad += 1;
                source.push(0);
            }
        }
    }
    if pad > 0 {
        tables.push(SeqBlocks {
            request: PADDING_REQUEST,
            blocks: padding.table(),
        });
    }
    Ok((
        StepBatch::with_tables(all, Vec::new(), tables)?,
        source,
        scatter,
    ))
}

#[cfg(test)]
mod tests {
    use super::*;

    fn rows(drafts: &[usize]) -> Vec<ChainRow> {
        drafts
            .iter()
            .enumerate()
            .map(|(i, &d)| ChainRow {
                request: RequestId(i as u64),
                slot: i,
                start: 40 + i,
                drafts: d,
                first: 7,
                table: vec![
                    10 * i as u32,
                    10 * i as u32 + 1,
                    10 * i as u32 + 2,
                    10 * i as u32 + 3,
                ],
            })
            .collect()
    }

    /// Every pass of uneven chains builds (the padding a contiguous suffix), and each real row
    /// keeps its slot.
    fn passes_build(drafts: &[usize], bucket: usize) {
        let r = rows(drafts);
        let order = chain_order(&r);
        let sorted: Vec<&ChainRow> = order.iter().map(|&i| &r[i]).collect();
        let longest = drafts.iter().copied().max().unwrap();
        for j in 1..longest {
            let (batch, source, scatter) = pass_batch(
                &sorted,
                j,
                bucket,
                8,
                crate::PaddingBlocks { first_block: 100 },
            )
            .unwrap_or_else(|e| panic!("{drafts:?} pass {j}: {e}"));
            assert_eq!(batch.rows().len(), bucket);
            assert_eq!(source.len(), bucket);
            for (at, row) in sorted.iter().enumerate() {
                let real = row.drafts > j;
                assert_eq!(batch.rows()[at].request == row.request, real);
                assert_eq!(scatter[row.slot] == at as u32, real);
            }
        }
    }

    #[test]
    fn uneven_chains_put_their_ended_rows_last() {
        passes_build(&[3, 2, 3], 4);
        passes_build(&[2, 3, 2, 2, 2], 8);
        passes_build(&[2, 4, 3, 2], 4);
        assert_eq!(chain_order(&rows(&[3, 2, 3])), vec![0, 2, 1]);
        assert_eq!(chain_order(&rows(&[2, 3, 2, 2, 2])), vec![1, 0, 2, 3, 4]);
    }

    #[test]
    fn unsorted_uneven_chains_are_what_the_batch_refuses() {
        // The bug the order fixes: in the caller's order, [3, 2, 3]'s second pass puts a padding
        // row between two requests, then a padding row after them.
        let r = rows(&[3, 2, 3, 2]);
        let unsorted: Vec<&ChainRow> = r.iter().collect();
        assert!(
            pass_batch(
                &unsorted,
                2,
                4,
                8,
                crate::PaddingBlocks { first_block: 100 }
            )
            .is_err()
        );
    }
}
