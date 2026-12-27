//! A paged fake model for the engine's tests (and the server's, through the `testing` feature).
//!
//! [`PagedFake`] keeps a pool of token slots as the device keeps K and V: each row's token is
//! written to the slot its request's table gives (`table[p / 16] × 16 + p % 16`), every row of
//! the step before any is read, as RoPE-and-store runs before attention. A logits row at
//! position `p` reads the request's tokens at positions `0..=p` back through its table and
//! favours `(1 + Σ tokens) mod vocab`. So the answers depend on every token the request holds,
//! through its blocks: a wrong slot or a wrong table changes them.
//!
//! As real K and V depend on every token before them, each slot also keeps a digest chained over
//! the prefix it was computed after (its writer's slots for positions `0..p`, read through the
//! writer's table, and each row's kind), and [`PagedFake::misreads`] counts every read of a slot
//! that holds another position, or K and V computed after a prefix other than the slots the
//! reader's table leads to. A block shared by requests with the same prefix (the prefix cache)
//! reads correctly; one shared after a different prefix does not.
//!
//! What it cannot see: the fake knows the reader's tokens only through its table, so a table
//! that points, from block 0, at a self-consistent chain of another conversation is not a
//! misread here. The answers (warm = cold) and the property test's per-position identity check
//! catch that case.

use std::time::{Duration, Instant};

use torclm_cache::BLOCK_SIZE;
use torclm_model::{RequestId, RowKind, StepBatch, Tables};

pub use crate::thread::{Hooks, spawn_with_hooks};
use crate::{EngineError, Step, StepChoices, StepPhases};

/// The favoured id's logit; every other id has 0. At temperature 0.6 over 32 ids the favoured
/// one has a probability of about 0.15, so sampled draws really depend on their keys.
const FAVOURED: f32 = 1.0;

/// One slot's content: what its K and V would be computed from.
#[derive(Debug, Clone, Copy)]
struct Written {
    position: u32,
    token: u32,
    kind: RowKind,
    digest: u64,
}

/// The digest of a prefix ending in `token` of `kind`, after a prefix of digest `before`.
fn chain(before: u64, token: u32, kind: RowKind) -> u64 {
    let mut z = before ^ (u64::from(token) << 1 | u64::from(kind == RowKind::Decode));
    z = z.wrapping_add(0x9e37_79b9_7f4a_7c15);
    z = (z ^ (z >> 30)).wrapping_mul(0xbf58_476d_1ce4_e5b9);
    z = (z ^ (z >> 27)).wrapping_mul(0x94d0_49bb_1331_11eb);
    z ^ (z >> 31)
}

/// Sleeps `d` unless it is zero (a step with no delay makes no system call for it).
fn nap(d: Duration) {
    if !d.is_zero() {
        std::thread::sleep(d);
    }
}

/// A fake model over a paged pool (see the module documentation).
#[derive(Debug, Clone)]
pub struct PagedFake {
    vocab: usize,
    capacity: usize,
    max_rows: usize,
    /// Per slot, what wrote it last: position, token, kind, and digest of the prefix up to it.
    slots: Vec<Option<Written>>,
    fail_at: Option<u64>,
    delay: Duration,
    steps: u64,
    argmax_steps: u64,
    misreads: u64,
    highest: Option<u32>,
    last: StepPhases,
}

impl PagedFake {
    /// A model with a vocabulary of `vocab`, a context cap of `capacity`, a pool of
    /// `pool_blocks` blocks and steps of at most `max_rows` rows.
    pub fn new(vocab: usize, capacity: usize, pool_blocks: usize, max_rows: usize) -> PagedFake {
        PagedFake {
            vocab,
            capacity,
            max_rows,
            slots: vec![None; pool_blocks * BLOCK_SIZE],
            fail_at: None,
            delay: Duration::ZERO,
            steps: 0,
            argmax_steps: 0,
            misreads: 0,
            highest: None,
            last: StepPhases::default(),
        }
    }

    /// Fails step `step` (1-based) as a device would, and every step after it.
    pub fn failing_at(mut self, step: u64) -> PagedFake {
        self.fail_at = Some(step);
        self
    }

    /// Sleeps `delay` in every step (so a burst of submissions outruns the engine).
    pub fn with_delay(mut self, delay: Duration) -> PagedFake {
        self.delay = delay;
        self
    }

    /// Steps run (failed ones included).
    pub fn steps(&self) -> u64 {
        self.steps
    }

    /// Steps run through [`Step::step_choices`] (the greedy ids, as a session's device choice),
    /// counted in [`steps`](Self::steps) too.
    pub fn argmax_steps(&self) -> u64 {
        self.argmax_steps
    }

    /// Reads of a slot holding another position, or K and V computed after another prefix.
    pub fn misreads(&self) -> u64 {
        self.misreads
    }

    /// The highest position any step wrote (`None` before the first step): a verify step's
    /// rows must not write a position plain decoding never computes.
    pub fn highest_position(&self) -> Option<u32> {
        self.highest
    }

    /// The id the fake favours after `tokens` (a request's tokens up to the logits row): what a
    /// greedy run chooses.
    pub fn favoured(&self, tokens: &[u32]) -> u32 {
        let sum: u64 = tokens.iter().map(|&t| u64::from(t)).sum();
        ((1 + sum) % self.vocab as u64) as u32
    }

    fn slot(tables: &Tables, request: RequestId, position: u32) -> Result<usize, EngineError> {
        let Tables::Explicit(tables) = tables else {
            return Err(EngineError::Shape(
                "the paged fake needs explicit block tables".to_string(),
            ));
        };
        let table = tables
            .iter()
            .find(|t| t.request == request)
            .ok_or_else(|| EngineError::Shape(format!("no table for request {}", request.0)))?;
        let p = position as usize;
        let block = table.blocks.get(p / BLOCK_SIZE).ok_or_else(|| {
            EngineError::Shape(format!(
                "position {p} of request {} is past its table",
                request.0
            ))
        })?;
        Ok(*block as usize * BLOCK_SIZE + p % BLOCK_SIZE)
    }
}

impl Step for PagedFake {
    fn step_choices(&mut self, batch: &StepBatch) -> Result<StepChoices, EngineError> {
        self.argmax_steps += 1;
        let logits = self.step(batch)?;
        let choices = logits
            .iter()
            .map(|row| match crate::greedy::argmax_lowest_id(row) {
                Ok(id) => Ok(Ok(id)),
                Err(EngineError::NonFinite { index, .. }) => Ok(Err(index)),
                Err(e) => Err(e),
            })
            .collect::<Result<Vec<_>, EngineError>>()?;
        Ok(StepChoices {
            choices,
            logits: batch.wants_logits().then_some(logits),
        })
    }

    fn step(&mut self, batch: &StepBatch) -> Result<Vec<Vec<f32>>, EngineError> {
        self.steps += 1;
        if self.fail_at.is_some_and(|at| self.steps >= at) {
            return Err(EngineError::Shape(format!(
                "the fake's planted device failure at step {}",
                self.steps
            )));
        }
        // The delay is slept in three parts, one a phase it reports (`last_phases`).
        let third = self.delay / 3;
        let started = Instant::now();
        nap(third);
        if batch.rows().len() > self.max_rows {
            return Err(EngineError::Shape(format!(
                "a step of {} rows; the model holds {}",
                batch.rows().len(),
                self.max_rows
            )));
        }
        batch.check_tokens(self.vocab)?;
        if let Some(row) = batch
            .rows()
            .iter()
            .find(|r| r.position as usize >= self.capacity)
        {
            return Err(EngineError::Shape(format!(
                "position {} is past the context of {}",
                row.position, self.capacity
            )));
        }
        // Every row's K and V first, as RoPE-and-store does before attention (in row order, so
        // a request's earlier row of this step is written before its next one reads it).
        for row in batch.rows() {
            let before = match row.position.checked_sub(1) {
                None => 0,
                Some(p) => {
                    let slot = Self::slot(batch.tables(), row.request, p)?;
                    match self.slots[slot] {
                        Some(w) if w.position == p => w.digest,
                        _ => {
                            self.misreads += 1;
                            0
                        }
                    }
                }
            };
            let slot = Self::slot(batch.tables(), row.request, row.position)?;
            let cell = self
                .slots
                .get_mut(slot)
                .ok_or_else(|| EngineError::Shape(format!("slot {slot} is outside the pool")))?;
            self.highest = self.highest.max(Some(row.position));
            *cell = Some(Written {
                position: row.position,
                token: row.token,
                kind: row.kind,
                digest: chain(before, row.token, row.kind),
            });
        }
        let staged = Instant::now();
        nap(third);
        let mut out = Vec::with_capacity(batch.logit_rows().len());
        for &r in batch.logit_rows() {
            let row = batch.rows()[r];
            let mut sum: u64 = 0;
            let mut digest = 0;
            for p in 0..=row.position {
                let slot = Self::slot(batch.tables(), row.request, p)?;
                match self.slots[slot] {
                    Some(w) => {
                        // The digest the reader's own slots chain to, up to this one.
                        digest = chain(digest, w.token, w.kind);
                        if w.position != p || w.digest != digest {
                            self.misreads += 1;
                        }
                        sum += u64::from(w.token);
                    }
                    None => self.misreads += 1,
                }
            }
            let mut logits = vec![0.0_f32; self.vocab];
            logits[((1 + sum) % self.vocab as u64) as usize] = FAVOURED;
            out.push(logits);
        }
        let launched = Instant::now();
        nap(third);
        self.last = StepPhases {
            stage: staged - started,
            launch: launched - staged,
            wait: launched.elapsed(),
            replayed: false,
        };
        Ok(out)
    }

    fn last_phases(&self) -> Option<StepPhases> {
        Some(self.last)
    }

    fn capacity(&self) -> usize {
        self.capacity
    }

    fn max_rows(&self) -> usize {
        self.max_rows
    }

    fn pool_blocks(&self) -> usize {
        self.slots.len() / BLOCK_SIZE
    }

    fn vocab(&self) -> usize {
        self.vocab
    }
}
