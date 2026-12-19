//! The graph checks' steps: conversations on a pool whose history is a real prompt's keys and
//! values, run once replaying graphs and once eager, then compared bit for bit.
//!
//! A session's pool starts with a **history**: one prompt of random tokens prefilled over the
//! first blocks (eagerly, in chunks), so a decode row far into a context attends over real keys
//! and values, and a grid that skipped a split would change its bits. A **conversation** is a
//! request whose table is the history's first blocks (read, never written) then three blocks of
//! its own, where its decode rows write: up to 20 positions past its start. A **case** is a list
//! of steps of conversations, built once and run twice: with graphs (each step must replay), and
//! with graphs off (every step eager). Each run returns every step's logits; after each pass the
//! KV slots the cases wrote are read back, every layer.

use torclm_engine::{Session, Step};
use torclm_model::{KvHost, RequestId, Row, RowKind, SeqBlocks, StepBatch};

use crate::kernels_rows::text;

/// Blocks a conversation owns past the history: 20 positions from any start fit 3 blocks.
pub(super) const OWN_BLOCKS: u32 = 3;

/// The request that prefills the history.
const HISTORY: RequestId = RequestId(1 << 40);

/// A token id from a seed: below 1,000, an id of every vocabulary the checks load (the tiny
/// model's has 1,024).
pub(super) fn token(seed: u64) -> u32 {
    let mut state = seed ^ 0x5eed_9a11;
    (crate::kit::splitmix(&mut state) % 1000) as u32
}

/// Prefills the history: `blocks` blocks of random tokens, as prompt rows of one request, in
/// chunks of `chunk` rows (eager: prompt rows never replay).
pub(super) fn fill_history(
    session: &mut Session<'_>,
    blocks: u32,
    chunk: usize,
) -> Result<(), String> {
    let table = SeqBlocks {
        request: HISTORY,
        blocks: (0..blocks).collect(),
    };
    let positions = blocks as usize * 16;
    let mut first = 0;
    while first < positions {
        let n = chunk.min(positions - first);
        let rows = (first..first + n)
            .map(|p| Row {
                request: HISTORY,
                position: p as u32,
                token: token(p as u64),
                kind: RowKind::Prompt,
            })
            .collect();
        let batch = StepBatch::with_tables(rows, vec![n - 1], vec![table.clone()]).map_err(text)?;
        session.step(&batch).map_err(text)?;
        first += n;
    }
    Ok(())
}

/// A request decoding from `position` over the history's first blocks and three of its own.
#[derive(Clone)]
pub(super) struct Conversation {
    request: RequestId,
    table: Vec<u32>,
    position: u32,
}

/// Hands out conversations: request numbers and blocks of their own, past the history.
pub(super) struct Blocks {
    next_block: u32,
    next_request: u64,
    /// The history's blocks.
    history: u32,
    /// The planned pool's blocks.
    pool: u32,
    /// Entries of a table: the session's stride, `ceil(context / 16)`.
    entries: u32,
}

impl Blocks {
    /// Conversations past a history of `history` blocks, in a planned pool of `pool` blocks, for
    /// a session of `context` positions (no table wider than its stride).
    pub(super) fn new(history: u32, pool: u32, context: usize) -> Blocks {
        Blocks {
            next_block: history,
            next_request: 1,
            history,
            pool,
            entries: torclm_model::StepInputs::table_stride(context) as u32,
        }
    }

    /// A conversation from position 0 on `blocks` blocks of its own (no history): for a prompt
    /// step ([`prompt`]) before its decode rows.
    pub(super) fn fresh(&mut self, blocks: u32) -> Result<Conversation, String> {
        if self.next_block + blocks > self.pool {
            return Err(format!("the pool of {} blocks is used up", self.pool));
        }
        let table = (self.next_block..self.next_block + blocks).collect();
        self.next_block += blocks;
        self.next_request += 1;
        Ok(Conversation {
            request: RequestId(self.next_request),
            table,
            position: 0,
        })
    }

    /// A conversation whose first decode row is at `position`: the history's blocks below it,
    /// then three of its own (fewer at the end of the context: a table is never wider than the
    /// stride). Refused when the history is too short or the pool too small.
    pub(super) fn conversation(&mut self, position: u32) -> Result<Conversation, String> {
        let shared = position / 16;
        if shared > self.history {
            return Err(format!(
                "a conversation at {position} needs {shared} history blocks; there are {}",
                self.history
            ));
        }
        let own = OWN_BLOCKS.min(self.entries.saturating_sub(shared));
        if own == 0 || self.next_block + own > self.pool {
            return Err(format!(
                "no room for a conversation at {position} (pool of {} blocks, tables of {})",
                self.pool, self.entries
            ));
        }
        let mut table: Vec<u32> = (0..shared).collect();
        table.extend(self.next_block..self.next_block + own);
        self.next_block += own;
        self.next_request += 1;
        Ok(Conversation {
            request: RequestId(self.next_request),
            table,
            position,
        })
    }
}

/// A step's rows: `rows[i]` decode rows of the conversation `who[i]`, each advanced past them;
/// every row's logits asked for. Returns the batch and the slots it writes.
pub(super) fn step(
    conversations: &mut [Conversation],
    who: &[(usize, u32)],
    seed: u64,
) -> Result<(StepBatch, Vec<u32>), String> {
    let mut rows = Vec::new();
    let mut tables = Vec::new();
    let mut slots = Vec::new();
    for &(c, count) in who {
        let conv = &mut conversations[c];
        for _ in 0..count {
            let p = conv.position;
            let block = *conv
                .table
                .get(p as usize / 16)
                .ok_or_else(|| format!("position {p} is past its conversation's blocks"))?;
            slots.push(block * 16 + p % 16);
            rows.push(Row {
                request: conv.request,
                position: p,
                token: token(seed ^ (u64::from(p) << 20) ^ conv.request.0),
                kind: RowKind::Decode,
            });
            conv.position += 1;
        }
        tables.push(SeqBlocks {
            request: conv.request,
            blocks: conv.table.clone(),
        });
    }
    let logit_rows = (0..rows.len()).collect();
    let batch = StepBatch::with_tables(rows, logit_rows, tables).map_err(text)?;
    Ok((batch, slots))
}

/// A prompt step of `rows` rows of `conv` from its position (advanced past them), the last
/// row's logits asked for. Returns the batch and the slots it writes.
pub(super) fn prompt(
    conv: &mut Conversation,
    rows: u32,
    seed: u64,
) -> Result<(StepBatch, Vec<u32>), String> {
    let mut all = Vec::new();
    let mut slots = Vec::new();
    for p in conv.position..conv.position + rows {
        let block = *conv
            .table
            .get(p as usize / 16)
            .ok_or_else(|| format!("position {p} is past its conversation's blocks"))?;
        slots.push(block * 16 + p % 16);
        all.push(Row {
            request: conv.request,
            position: p,
            token: token(seed ^ u64::from(p)),
            kind: RowKind::Prompt,
        });
    }
    conv.position += rows;
    let table = SeqBlocks {
        request: conv.request,
        blocks: conv.table.clone(),
    };
    let batch = StepBatch::with_tables(all, vec![rows as usize - 1], vec![table]).map_err(text)?;
    Ok((batch, slots))
}

/// Steps to run twice, and the slots they write.
#[derive(Default)]
pub(super) struct Case {
    pub(super) label: String,
    pub(super) steps: Vec<StepBatch>,
    pub(super) slots: Vec<u32>,
    /// How many of the steps must replay with graphs on.
    pub(super) replayed: u64,
}

/// What a pass gave: each step's logits, and the steps that replayed.
pub(super) struct Pass {
    pub(super) logits: Vec<Vec<Vec<f32>>>,
    pub(super) replays: u64,
}

/// Runs `case`'s steps on `session` as it is (graphs on or off).
pub(super) fn run(session: &mut Session<'_>, case: &Case) -> Result<Pass, String> {
    let before = session.replays();
    let mut logits = Vec::with_capacity(case.steps.len());
    for (i, batch) in case.steps.iter().enumerate() {
        logits.push(
            session
                .step(batch)
                .map_err(|e| format!("{} step {i}: {e}", case.label))?,
        );
    }
    Ok(Pass {
        logits,
        replays: session.replays() - before,
    })
}

/// The bytes of each of `slots` in every layer of the pool: codes then scales (FP8), or the
/// values' bits (BF16), keys then values.
pub(super) fn read_slots(session: &Session<'_>, slots: &[u32]) -> Result<Vec<Vec<u8>>, String> {
    let shape = *session.shape();
    let width = shape.kv_heads * shape.head_dim;
    let mut layers = Vec::with_capacity(shape.layers);
    for layer in 0..shape.layers {
        let host = session.kv_layer_to_host(layer).map_err(text)?;
        let mut bytes = Vec::new();
        for &slot in slots {
            let (s, w, h) = (slot as usize, width, shape.kv_heads);
            match &host {
                KvHost::Bf16 { k, v } => {
                    for x in k[s * w..][..w].iter().chain(&v[s * w..][..w]) {
                        bytes.extend(x.to_le_bytes());
                    }
                }
                KvHost::Fp8 {
                    k,
                    k_scales,
                    v,
                    v_scales,
                } => {
                    bytes.extend(&k[s * w..][..w]);
                    bytes.extend(&v[s * w..][..w]);
                    for x in k_scales[s * h..][..h].iter().chain(&v_scales[s * h..][..h]) {
                        bytes.extend(x.to_bits().to_le_bytes());
                    }
                }
            }
        }
        layers.push(bytes);
    }
    Ok(layers)
}

/// The first difference between a pass with graphs and one without, if any: the replays, then
/// each step's logits by their bits.
pub(super) fn differ(case: &Case, graphs: &Pass, eager: &Pass) -> Option<String> {
    if graphs.replays != case.replayed || eager.replays != 0 {
        return Some(format!(
            "{}: {} of {} steps replayed with graphs (want {}), {} without",
            case.label,
            graphs.replays,
            case.steps.len(),
            case.replayed,
            eager.replays
        ));
    }
    for (s, (a, b)) in graphs.logits.iter().zip(&eager.logits).enumerate() {
        for (r, (x, y)) in a.iter().zip(b).enumerate() {
            if let Some(j) = x
                .iter()
                .zip(y)
                .position(|(p, q)| p.to_bits() != q.to_bits())
            {
                return Some(format!(
                    "{} step {s}, logit row {r}, id {j}: {:e} replayed, {:e} eager",
                    case.label, x[j], y[j]
                ));
            }
        }
        if a.len() != b.len() {
            return Some(format!(
                "{} step {s}: {} logit rows, {}",
                case.label,
                a.len(),
                b.len()
            ));
        }
    }
    None
}

/// The first layer whose bytes differ between two reads of the same slots, if any.
pub(super) fn differ_kv(graphs: &[Vec<u8>], eager: &[Vec<u8>]) -> Option<String> {
    let layer = graphs.iter().zip(eager).position(|(a, b)| a != b)?;
    let at = graphs[layer]
        .iter()
        .zip(&eager[layer])
        .position(|(a, b)| a != b)
        .unwrap_or(0);
    Some(format!(
        "the KV slots written differ in layer {layer}, at byte {at} of {}",
        graphs[layer].len()
    ))
}

/// Runs `cases` with graphs (each must replay as it says), reads their slots, then without
/// graphs, reads them again, and compares; graphs are back on at the end. Returns the steps
/// and slots compared.
pub(super) fn graphs_equal_eager(
    session: &mut Session<'_>,
    cases: &[Case],
) -> Result<(usize, usize), String> {
    if session.decode_graphs().is_none() {
        return Err(format!("no graphs to compare: {}", session.launch_line()));
    }
    let slots: Vec<u32> = cases.iter().flat_map(|c| c.slots.iter().copied()).collect();
    let mut with = Vec::new();
    for case in cases {
        with.push(run(session, case)?);
    }
    let kv_with = read_slots(session, &slots)?;
    session.set_graphs(false);
    let mut without = Vec::new();
    for case in cases {
        without.push(run(session, case));
    }
    let kv_without = read_slots(session, &slots);
    session.set_graphs(true);
    let (kv_without, steps) = (kv_without?, cases.iter().map(|c| c.steps.len()).sum());
    for ((case, w), wo) in cases.iter().zip(&with).zip(without) {
        if let Some(d) = differ(case, w, &wo?) {
            return Err(d);
        }
    }
    if let Some(d) = differ_kv(&kv_with, &kv_without) {
        return Err(d);
    }
    Ok((steps, slots.len()))
}

#[cfg(test)]
mod tests {
    use super::*;

    /// The engine's table stride for a context: `ceil(context / 16)` (`StepInputs::table_stride`).
    fn stride(context: usize) -> usize {
        torclm_model::StepInputs::table_stride(context)
    }

    #[test]
    fn a_conversation_at_the_last_position_fits_the_stride() {
        // The 8B's context: a conversation whose 20 rows end at position 40,959 needs entries up
        // to 2,559, and its table must not be wider than the stride of 2,560.
        let mut blocks = Blocks::new(2559, 4000, 40_960);
        let conv = blocks.conversation(40_940).unwrap();
        assert!(
            conv.table.len() <= stride(40_960),
            "{} entries",
            conv.table.len()
        );
        assert!(conv.table.len() > 40_959 / 16);
        // Away from the edge a conversation keeps its three blocks.
        let conv = blocks.conversation(1000).unwrap();
        assert_eq!(conv.table.len(), 1000 / 16 + OWN_BLOCKS as usize);
    }
}
