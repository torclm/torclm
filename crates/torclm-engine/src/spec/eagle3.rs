//! The EAGLE-3 drafter on the host side (0.7.0 V11): which rows each draft pass computes.
//!
//! The draft head runs on the model ([`Step::draft`](crate::Step::draft), a
//! [`torclm_model::draft::DraftHead`] in a [`crate::Session`]). Its passes, between two steps:
//!
//! - **Catch-up**, at the start of a step, over the rows the last step computed and kept for
//!   each speculating request: a prompt chunk, a decode row, or a verify step's last token and
//!   kept drafts. Row `p` of a request runs with the id that follows it (`tokens[p + 1]`, known
//!   once the step's ids are emitted) and the target's aux rows of that step row. Its last row's
//!   output is the request's *frontier*: kept in the request's slot, and its draft is the first
//!   draft of the request's next verify step. The draft prefill over a prompt is the catch-up of
//!   its chunks; the catch-up after a verify step overwrites the draft cache's slots of the
//!   rejected drafts, as the next verify step overwrites the target's.
//! - **Chain**, once the scheduler planned the step (so the verify rows' blocks exist): draft
//!   `j + 1` of a request runs the row after draft `j`'s at the next position, with the id of
//!   draft `j` and the output kept in the request's slot (the drafter's own row instead of the
//!   target's), k − 1 passes for k drafts, every speculating request in each.
//!
//! A request without rows in a step (a prompt chunk's turn) keeps its frontier for the next one.

use torclm_model::{BatchError, RequestId, Row, RowKind, SeqBlocks, StepBatch};

pub use torclm_model::draft::DraftSource;

/// What a model's draft head holds: rows a pass, and slots for the requests' frontiers.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct DraftLimits {
    /// The most rows of one pass.
    pub rows: usize,
    /// Slots that keep a request's last output (at least the engine's running requests).
    pub slots: usize,
}

/// One draft pass: its rows (each a position and the id that follows it there, with the
/// requests' tables), where their input rows come from, and the `(row, slot)` whose output is
/// kept in `slot` and whose draft is returned.
#[derive(Debug, Clone)]
pub struct DraftPass {
    /// The rows and tables.
    pub batch: StepBatch,
    /// The target's aux rows of the last step, or the slots of a chain.
    pub source: DraftSource,
    /// The rows asked: `(row of the batch, slot)`.
    pub outs: Vec<(usize, usize)>,
}

/// The rows a step computed for a speculating request: its rows `first_row..first_row + rows`
/// of the step at positions from `start`.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) struct StepRows {
    pub id: RequestId,
    pub first_row: usize,
    pub start: usize,
    pub rows: usize,
}

/// The rows of `r` the request kept, from its first: positions below `computed` (a rejected
/// draft's is not) whose next id is known (`tokens` ids so far).
pub(crate) fn kept(r: &StepRows, computed: usize, tokens: usize) -> usize {
    let end = computed.min(tokens.saturating_sub(1));
    end.saturating_sub(r.start).min(r.rows)
}

/// One catch-up row: the step row whose aux rows it reads, and the request's slot.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) struct CatchUp {
    pub row: Row,
    pub aux_row: u32,
    pub slot: usize,
}

/// The catch-up `rows` (grouped by request, positions in order) in passes of at most `cap`
/// rows, each request's table from `table`. A pass asks the output of each request whose last
/// row it holds.
pub(crate) fn catch_up_passes(
    rows: &[CatchUp],
    cap: usize,
    table: &dyn Fn(RequestId) -> Vec<u32>,
) -> Result<Vec<DraftPass>, BatchError> {
    let cap = cap.max(1);
    rows.chunks(cap)
        .enumerate()
        .map(|(c, chunk)| {
            let mut outs = Vec::new();
            for (i, r) in chunk.iter().enumerate() {
                let next = rows.get(c * cap + i + 1);
                if next.is_none_or(|n| n.row.request != r.row.request) {
                    outs.push((i, r.slot));
                }
            }
            let source = DraftSource::Aux(chunk.iter().map(|r| r.aux_row).collect());
            Ok(DraftPass {
                batch: with_tables(chunk.iter().map(|r| r.row).collect(), table)?,
                source,
                outs,
            })
        })
        .collect()
}

/// One chain pass: for each `(request, slot, position, id)`, the row at `position` with `id`,
/// its input the output kept in `slot`, its output kept there again.
pub(crate) fn chain_pass(
    rows: &[(RequestId, usize, usize, u32)],
    table: &dyn Fn(RequestId) -> Vec<u32>,
) -> Result<DraftPass, BatchError> {
    let batch = with_tables(
        rows.iter()
            .map(|&(request, _, position, token)| Row {
                request,
                position: u32::try_from(position).unwrap_or(u32::MAX),
                token,
                kind: RowKind::Decode,
            })
            .collect(),
        table,
    )?;
    Ok(DraftPass {
        batch,
        source: DraftSource::Slots(rows.iter().map(|r| r.1 as u32).collect()),
        outs: rows.iter().enumerate().map(|(i, r)| (i, r.1)).collect(),
    })
}

/// `rows` with the table of each request they name, once.
fn with_tables(
    rows: Vec<Row>,
    table: &dyn Fn(RequestId) -> Vec<u32>,
) -> Result<StepBatch, BatchError> {
    let mut tables: Vec<SeqBlocks> = Vec::new();
    for r in &rows {
        if !tables.iter().any(|t| t.request == r.request) {
            tables.push(SeqBlocks {
                request: r.request,
                blocks: table(r.request),
            });
        }
    }
    StepBatch::with_tables(rows, Vec::new(), tables)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn kept_rows_stop_at_the_first_rejected_draft() {
        let r = StepRows {
            id: RequestId(1),
            first_row: 4,
            start: 10,
            rows: 4,
        };
        // A verify step of the last token at 10 and drafts at 11-13: two kept, `computed` 13,
        // ids up to 13 known (tokens 14): rows 10, 11, 12.
        assert_eq!(kept(&r, 13, 14), 3);
        // All kept, the bonus id pushed: 4 rows.
        assert_eq!(kept(&r, 14, 15), 4);
        // A prompt chunk before its last row's next id is known: all but the last.
        let p = StepRows {
            id: RequestId(2),
            first_row: 0,
            start: 0,
            rows: 8,
        };
        assert_eq!(kept(&p, 8, 8), 7);
        assert_eq!(kept(&p, 8, 9), 8);
        // A request that ended before its rows were kept.
        assert_eq!(kept(&r, 10, 11), 0);
    }

    fn row(request: u64, position: u32) -> CatchUp {
        CatchUp {
            row: Row {
                request: RequestId(request),
                position,
                token: 7,
                kind: RowKind::Prompt,
            },
            aux_row: position,
            slot: request as usize,
        }
    }

    #[test]
    fn catch_up_passes_ask_each_requests_last_row_once() {
        let rows: Vec<CatchUp> = (0..5)
            .map(|p| row(1, p))
            .chain((0..2).map(|p| row(2, p)))
            .collect();
        let table = |_: RequestId| vec![0u32];
        let passes = catch_up_passes(&rows, 3, &|id| {
            table(id).iter().map(|b| b + id.0 as u32).collect()
        })
        .unwrap();
        assert_eq!(passes.len(), 3);
        assert_eq!(passes[0].outs, vec![]);
        // Request 1 ends at row 1 of the second pass, request 2 starts there.
        assert_eq!(passes[1].outs, vec![(1, 1)]);
        assert_eq!(passes[2].outs, vec![(0, 2)]);
        assert_eq!(passes[1].batch.rows().len(), 3);
        assert_eq!(passes[1].source, DraftSource::Aux(vec![3, 4, 0]));
    }

    #[test]
    fn chain_pass_reads_and_keeps_the_slots() {
        let p = chain_pass(
            &[(RequestId(3), 1, 40, 9), (RequestId(5), 0, 12, 8)],
            // Three blocks each (position 40 is in the third), none shared.
            &|id| (0..3).map(|b| id.0 as u32 * 3 + b).collect(),
        )
        .unwrap();
        assert_eq!(p.source, DraftSource::Slots(vec![1, 0]));
        assert_eq!(p.outs, vec![(0, 1), (1, 0)]);
        assert_eq!(p.batch.rows()[1].position, 12);
        assert_eq!(p.batch.rows()[0].token, 9);
    }
}
