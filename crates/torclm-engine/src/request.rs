//! A request's state on the engine side, and the queue of requests waiting and running.

use std::collections::VecDeque;

use torclm_cache::{BLOCK_SIZE, BlockAllocator, BlockHash, BlockTable, CacheError, CacheSalt};
use torclm_model::{RequestId, RowKind};

/// One request: its tokens (prompt, then the tokens generated so far), how many of them the KV
/// cache holds, and the blocks that hold them.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Seq {
    /// The request.
    pub id: RequestId,
    /// The prompt, then every generated token, in order.
    pub tokens: Vec<u32>,
    /// Tokens of the prompt: the rows at index `prompt_len` and after are
    /// [`RowKind::Decode`], also when they are recomputed after a preemption.
    pub prompt_len: usize,
    /// Tokens whose K and V are in the cache (the next row to compute is at this position).
    pub computed: usize,
    /// The request's blocks, covering at least its `computed` tokens.
    pub table: BlockTable,
    /// The names of the prompt's full blocks (the prefix cache's chain), computed once, at the
    /// request's first admission with the prefix cache on; `None` before, or with it off.
    pub prompt_names: Option<Vec<BlockHash>>,
    /// The leading blocks of `table` the prefix index already knows of: taken as a cache hit,
    /// or published by [`publish`](Seq::publish) (or found named by another copy). The blocks
    /// from here on are the request's own, written by no one else.
    pub published: usize,
    /// Prompt tokens found in the prefix cache at the request's first admission (`None` before
    /// it; 0 for a miss or with the cache off).
    pub cached_tokens: Option<usize>,
    /// The request's prefix-cache salt: its chain starts from the pool's root salted with it, so
    /// it shares blocks only with requests of the same salt.
    pub cache_salt: Option<CacheSalt>,
    /// Ids drafted to follow `tokens` for the next step to verify (speculative decoding): not
    /// part of the context; empty unless the engine drafted for this step. The step computes
    /// them as decode rows after the last token, and the engine keeps those the model agrees
    /// with; a rejected draft's K and V are overwritten by a later step and never published.
    pub drafts: Vec<u32>,
    /// Whether the request speculates (speculation on and its settings allow it): the scheduler
    /// never puts it in a step with a prompt chunk while it decodes.
    pub speculates: bool,
}

impl Seq {
    /// A request with `prompt` and nothing computed. The prompt must not be empty (the engine
    /// refuses an empty prompt before it gets here).
    pub fn new(id: RequestId, prompt: Vec<u32>) -> Seq {
        Seq {
            id,
            prompt_len: prompt.len(),
            tokens: prompt,
            computed: 0,
            table: BlockTable::new(),
            prompt_names: None,
            published: 0,
            cached_tokens: None,
            cache_salt: None,
            drafts: Vec::new(),
            speculates: false,
        }
    }

    /// Rows still to compute: every token not yet in the cache.
    pub fn remaining(&self) -> usize {
        self.tokens.len().saturating_sub(self.computed)
    }

    /// The kind of the row at `position`: prompt before `prompt_len`, decode after.
    pub fn kind(&self, position: usize) -> RowKind {
        if position < self.prompt_len {
            RowKind::Prompt
        } else {
            RowKind::Decode
        }
    }

    /// Gives the request's blocks back to `alloc` and empties its table.
    ///
    /// Blocks are always released from the request's own table, through this method, never from
    /// a copy: the table is cleared only once `alloc` accepted the blocks, so a refused release
    /// ([`CacheError::NotAllocated`]) loses nothing and leaves the table as it was. A refusal is
    /// a bug (a table holding a block the allocator does not count as allocated); do not retry.
    ///
    /// The pool releases the table last block first: with the prefix cache on, the request's
    /// published blocks stay cached, its tail evicted first.
    pub fn release(&mut self, alloc: &mut BlockAllocator) -> Result<(), CacheError> {
        alloc.release(self.table.blocks())?;
        self.table.take();
        self.published = 0;
        Ok(())
    }

    /// Publishes, in `alloc`'s prefix index, the request's blocks completed as prompt rows since
    /// the last call: block `i` once its 16 positions are all computed and all before
    /// `prompt_len` (a block holding a generated token is never published: in the reproducible
    /// mode a decode row's K and V are not a prompt row's bits). Call it after a step advanced
    /// `computed`. Returns the blocks newly named (a block whose name another block already
    /// holds stays private). Does nothing with the prefix cache off.
    ///
    /// A refusal is a bug (a table holding a block the pool does not count, or a block named
    /// twice); do not retry.
    pub fn publish(&mut self, alloc: &mut BlockAllocator) -> Result<usize, CacheError> {
        let Some(names) = &self.prompt_names else {
            return Ok(0);
        };
        let done = (self.computed.min(self.prompt_len) / BLOCK_SIZE)
            .min(names.len())
            .min(self.table.blocks().len());
        if self.published >= done {
            // Nothing new (a decoding request, or a chunk that did not complete a block).
            return Ok(0);
        }
        let mut named = 0;
        let blocks = &self.table.blocks()[..done];
        for (&block, &name) in blocks.iter().zip(names).skip(self.published) {
            named += usize::from(alloc.publish(block, name)?);
        }
        self.published = self.published.max(done);
        Ok(named)
    }
}

/// The requests the engine holds: waiting ones (first come, first served; a preempted request
/// goes back to the front) and running ones, in admission order. A waiting request holds no
/// blocks and has nothing computed; a running one holds the blocks of what it computed (with the
/// prefix cache on, the leading ones possibly shared with other requests).
#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub struct Queue {
    /// Requests not admitted yet, or preempted, in the order they are admitted.
    pub waiting: VecDeque<Seq>,
    /// Admitted requests, in admission order (the last one is the first preempted).
    pub running: Vec<Seq>,
    /// With a speculating request decoding, whether the next step is the chunks' turn (the
    /// scheduler alternates decode steps and chunk steps; see [`crate::scheduler`]).
    pub chunk_turn: bool,
}

impl Queue {
    /// An empty queue.
    pub fn new() -> Queue {
        Queue::default()
    }

    /// Adds a new request behind every waiting one.
    pub fn push_waiting(&mut self, seq: Seq) {
        self.waiting.push_back(seq);
    }

    /// Takes the request out, waiting or running. Its blocks are still in its table: release
    /// them with [`Seq::release`].
    pub fn remove(&mut self, id: RequestId) -> Option<Seq> {
        if let Some(at) = self.running.iter().position(|s| s.id == id) {
            return Some(self.running.remove(at));
        }
        let at = self.waiting.iter().position(|s| s.id == id)?;
        self.waiting.remove(at)
    }

    /// Whether no request waits or runs.
    pub fn is_empty(&self) -> bool {
        self.waiting.is_empty() && self.running.is_empty()
    }
}
