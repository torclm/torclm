//! The block pool: which blocks are free, which requests hold each block (a reference count),
//! and, with the prefix cache on, which blocks hold a named prefix that a later request may reuse.
//!
//! # States and invariants
//!
//! Every block of the pool is in exactly one state:
//!
//! - **free**: no reference, no name, on the free list;
//! - **cached**: no reference, a name in the prefix index, on the LRU queue (its K and V are
//!   still valid and findable by name, and it may be evicted);
//! - **referenced**: held by one or more requests (its count), on neither list, named or not.
//!
//! The index and the names are inverse maps (a name names one block, a block has at most one
//! name); the LRU queue holds exactly the cached blocks. A referenced block is never evicted:
//! eviction only takes the LRU queue's head, which is unreferenced by the invariants and asserted
//! so. [`check`](BlockAllocator::check) verifies all of it; debug builds run it after every
//! operation that changes the pool.
//!
//! # With the prefix cache off
//!
//! [`BlockAllocator::new`] has no index: nothing is ever named, so the LRU queue stays empty,
//! [`lookup`](BlockAllocator::lookup) finds nothing, [`publish`](BlockAllocator::publish) does
//! nothing, counts never exceed 1, and allocation and release touch the free list exactly as the
//! M3 allocator did (same blocks, same order).

use std::collections::{BTreeMap, HashMap};

use crate::BLOCK_SIZE;
use crate::hash::BlockHash;

/// Why an operation on the pool is refused.
#[derive(Debug, Clone, Copy, PartialEq, Eq, thiserror::Error)]
pub enum CacheError {
    /// Fewer blocks available (free, plus cached ones that may be evicted) than asked for.
    #[error("{wanted} blocks wanted, {available} available (free or cached)")]
    Exhausted {
        /// Blocks asked for.
        wanted: u32,
        /// Blocks available: free, plus cached and unreferenced (evictable).
        available: u32,
    },
    /// A block that is not allocated: freed twice, not a block of the pool, or published while
    /// no request holds it.
    #[error("block {block} is not allocated")]
    NotAllocated {
        /// The block.
        block: u32,
    },
    /// A block taken as a prefix-cache hit that has no name in the index (or listed twice).
    #[error("block {block} is not in the prefix cache")]
    NotCached {
        /// The block.
        block: u32,
    },
    /// A block published under a name while it already has another one.
    #[error("block {block} already has another name")]
    Renamed {
        /// The block.
        block: u32,
    },
    /// The prefix cache cleared while requests still hold blocks.
    #[error("the prefix cache cannot be cleared while {referenced} blocks are held")]
    InUse {
        /// Blocks held by at least one request.
        referenced: u32,
    },
}

/// The prefix index: names of blocks, and the LRU queue of cached, unreferenced blocks.
#[derive(Debug, Clone)]
struct PrefixIndex {
    /// The root every request's chain starts from.
    root: BlockHash,
    /// Name to block.
    by_name: HashMap<BlockHash, u32>,
    /// Block to name (`None`: not in the index).
    names: Vec<Option<BlockHash>>,
    /// Cached, unreferenced blocks by the time they became so: the first is the least recently
    /// used, evicted first.
    lru: BTreeMap<u64, u32>,
    /// Block to its key in `lru` (`None`: not queued).
    queued: Vec<Option<u64>>,
    /// The next key of `lru`.
    clock: u64,
    /// Cached blocks evicted since the pool was made (their names dropped to make room).
    evictions: u64,
}

impl PrefixIndex {
    fn queue(&mut self, block: u32) {
        self.lru.insert(self.clock, block);
        self.queued[block as usize] = Some(self.clock);
        self.clock += 1;
    }

    fn unqueue(&mut self, block: u32) {
        if let Some(key) = self.queued[block as usize].take() {
            self.lru.remove(&key);
        }
    }
}

/// A pool of blocks with reference counts and, optionally, a prefix index (see the module
/// documentation). The free list is last in, first out, so the same sequence of calls always
/// yields the same blocks.
#[derive(Debug, Clone)]
pub struct BlockAllocator {
    free: Vec<u32>,
    refs: Vec<u32>,
    index: Option<PrefixIndex>,
}

impl BlockAllocator {
    /// A pool of `blocks` blocks, all free, the prefix cache off; the first allocation returns
    /// block 0, then 1, and so on.
    pub fn new(blocks: u32) -> BlockAllocator {
        BlockAllocator {
            free: (0..blocks).rev().collect(),
            refs: vec![0; blocks as usize],
            index: None,
        }
    }

    /// A pool of `blocks` blocks, all free, with the prefix cache on: every request's chain of
    /// block names starts from `root` ([`BlockHash::root`]).
    pub fn with_prefix_cache(blocks: u32, root: BlockHash) -> BlockAllocator {
        BlockAllocator {
            index: Some(PrefixIndex {
                root,
                by_name: HashMap::new(),
                names: vec![None; blocks as usize],
                lru: BTreeMap::new(),
                queued: vec![None; blocks as usize],
                clock: 0,
                evictions: 0,
            }),
            ..BlockAllocator::new(blocks)
        }
    }

    /// The root of the block names, when the prefix cache is on.
    pub fn chain_root(&self) -> Option<BlockHash> {
        self.index.as_ref().map(|ix| ix.root)
    }

    /// `n` new blocks, each with a count of 1, all or nothing: free blocks first (most recently
    /// freed first), then, when the free list runs out, the least recently used cached blocks,
    /// evicted (their names leave the index). Refused when fewer than `n` are available.
    pub fn allocate(&mut self, n: u32) -> Result<Vec<u32>, CacheError> {
        let available = self.available_blocks();
        if n > available {
            return Err(CacheError::Exhausted {
                wanted: n,
                available,
            });
        }
        let from_free = (n as usize).min(self.free.len());
        let at = self.free.len() - from_free;
        let mut taken = self.free.split_off(at);
        // Most recently freed first.
        taken.reverse();
        for _ in from_free..n as usize {
            taken.push(self.evict());
        }
        for &block in &taken {
            self.refs[block as usize] = 1;
        }
        if n > 0 {
            self.debug_check();
        }
        Ok(taken)
    }

    /// Takes the least recently used cached block out of the index. Only called when the free
    /// list is empty and the LRU queue is not (`allocate` counted them).
    fn evict(&mut self) -> u32 {
        let ix = self
            .index
            .as_mut()
            .expect("blocks to evict were counted in the LRU queue, which needs the index");
        let (_, block) = ix
            .lru
            .pop_first()
            .expect("allocate counted the cached blocks it evicts");
        ix.queued[block as usize] = None;
        // The one invariant that matters: a block some request holds is never evicted.
        assert_eq!(
            self.refs[block as usize], 0,
            "block {block} is referenced but was queued for eviction"
        );
        if let Some(name) = ix.names[block as usize].take() {
            ix.by_name.remove(&name);
        }
        ix.evictions += 1;
        block
    }

    /// Empties the prefix index: every cached block becomes free, and the pool is as
    /// [`with_prefix_cache`](BlockAllocator::with_prefix_cache) made it (the same root, the free
    /// list in its first order, so the same calls yield the same blocks again). Refused, with
    /// nothing changed, while any block is held ([`CacheError::InUse`]): a held block may be named
    /// and read by its holders. With the prefix cache off, nothing to clear.
    pub fn clear_prefix_cache(&mut self) -> Result<(), CacheError> {
        let referenced = self.referenced_blocks();
        if referenced > 0 {
            return Err(CacheError::InUse { referenced });
        }
        let blocks = self.total_blocks();
        if let Some(ix) = self.index.as_mut() {
            ix.by_name.clear();
            ix.names.fill(None);
            ix.lru.clear();
            ix.queued.fill(None);
            ix.clock = 0;
        }
        self.free = (0..blocks).rev().collect();
        self.debug_check();
        Ok(())
    }

    /// Cached blocks evicted since the pool was made (0 with the prefix cache off). Clearing the
    /// cache is not an eviction.
    pub fn evictions(&self) -> u64 {
        self.index.as_ref().map_or(0, |ix| ix.evictions)
    }

    /// Gives `blocks` back: each one's count is lowered; a block reaching zero goes to the free
    /// list (unnamed, in the order listed, as in M3) or, named, to the tail of the LRU queue,
    /// **last listed first**, so a request's tail (the least likely to be shared) is evicted
    /// first. Every block is checked first (held, listed once): on the first that is not,
    /// [`CacheError::NotAllocated`] is returned and nothing changes.
    ///
    /// Release a request's blocks from its own table, and empty the table only once this
    /// succeeded (borrow, release, then clear), so a refusal loses nothing. A refusal means a
    /// table and the pool disagree: a bug, not a call to retry.
    pub fn release(&mut self, blocks: &[u32]) -> Result<(), CacheError> {
        let mut listed = vec![false; self.refs.len()];
        for &block in blocks {
            let held = self.refs.get(block as usize).is_some_and(|&r| r > 0);
            if !held || listed[block as usize] {
                return Err(CacheError::NotAllocated { block });
            }
            listed[block as usize] = true;
        }
        for &block in blocks {
            self.refs[block as usize] -= 1;
        }
        for &block in blocks {
            if self.refs[block as usize] == 0 && !self.is_published(block) {
                self.free.push(block);
            }
        }
        if let Some(ix) = self.index.as_mut() {
            for &block in blocks.iter().rev() {
                if self.refs[block as usize] == 0 && ix.names[block as usize].is_some() {
                    ix.queue(block);
                }
            }
        }
        self.debug_check();
        Ok(())
    }

    /// The blocks of the longest cached prefix of `names` (a request's chain, block 0 first),
    /// at most `max_blocks`: the walk stops at the first name not in the index. Nothing changes;
    /// take the blocks with [`acquire`](BlockAllocator::acquire). Empty with the prefix cache off.
    pub fn lookup(&self, names: &[BlockHash], max_blocks: usize) -> Vec<u32> {
        let Some(ix) = self.index.as_ref() else {
            return Vec::new();
        };
        names
            .iter()
            .take(max_blocks)
            .map_while(|name| ix.by_name.get(name).copied())
            .collect()
    }

    /// Takes the cache hit `hit` (blocks [`lookup`](BlockAllocator::lookup) just returned) and
    /// `new` new blocks, all or nothing; returns the new blocks. Each hit block's count is raised,
    /// and an unreferenced one leaves the LRU queue first, so it is not evicted for the new
    /// blocks: it counts as consumed, and `new` must fit in what is left (free, plus the cached
    /// blocks other than the hit). Refused, with nothing changed, when it does not
    /// ([`CacheError::Exhausted`]) or when a hit block is not in the index or listed twice
    /// ([`CacheError::NotCached`]). With an empty hit it is [`allocate`](BlockAllocator::allocate).
    pub fn acquire(&mut self, hit: &[u32], new: u32) -> Result<Vec<u32>, CacheError> {
        let mut evictable_hits = 0_u32;
        let mut listed = vec![false; self.refs.len()];
        for &block in hit {
            if !self.is_published(block) || listed[block as usize] {
                return Err(CacheError::NotCached { block });
            }
            listed[block as usize] = true;
            evictable_hits += u32::from(self.refs[block as usize] == 0);
        }
        let available = self.available_blocks() - evictable_hits;
        if new > available {
            return Err(CacheError::Exhausted {
                wanted: new,
                available,
            });
        }
        if let Some(ix) = self.index.as_mut() {
            for &block in hit {
                ix.unqueue(block);
                self.refs[block as usize] += 1;
            }
        }
        // Cannot fail: `new` fits in what is left once the hit is out of the LRU queue.
        self.allocate(new)
    }

    /// Names `block` (held by the caller, its 16 positions computed as prompt rows) `name` in the
    /// prefix index, so later requests find it. `Ok(false)` when nothing changed: the prefix
    /// cache is off, or another block already has the name (two requests computed the same
    /// prefix at once; this copy stays private and is freed with its request), or `block`
    /// already has that name. Refused for a block no request holds
    /// ([`CacheError::NotAllocated`]) or one that already has another name
    /// ([`CacheError::Renamed`]).
    pub fn publish(&mut self, block: u32, name: BlockHash) -> Result<bool, CacheError> {
        if !self.refs.get(block as usize).is_some_and(|&r| r > 0) {
            return Err(CacheError::NotAllocated { block });
        }
        let Some(ix) = self.index.as_mut() else {
            return Ok(false);
        };
        match ix.names[block as usize] {
            Some(current) if current == name => return Ok(false),
            Some(_) => return Err(CacheError::Renamed { block }),
            None => {}
        }
        if ix.by_name.contains_key(&name) {
            return Ok(false);
        }
        ix.by_name.insert(name, block);
        ix.names[block as usize] = Some(name);
        self.debug_check();
        Ok(true)
    }

    /// Whether `block` has a name in the prefix index (so no request may write it again).
    pub fn is_published(&self, block: u32) -> bool {
        self.index
            .as_ref()
            .and_then(|ix| ix.names.get(block as usize))
            .is_some_and(Option::is_some)
    }

    /// The requests holding `block` (0: free or cached; also 0 for a block outside the pool).
    pub fn ref_count(&self, block: u32) -> u32 {
        self.refs.get(block as usize).copied().unwrap_or(0)
    }

    /// Blocks free now: no reference, no name. With the prefix cache off, every block not
    /// allocated.
    pub fn free_blocks(&self) -> u32 {
        self.free.len() as u32
    }

    /// Blocks cached and unreferenced: still findable by name, evictable.
    pub fn cached_blocks(&self) -> u32 {
        self.index.as_ref().map_or(0, |ix| ix.lru.len() as u32)
    }

    /// Blocks an allocation may take: free plus cached ([`free_blocks`](Self::free_blocks) +
    /// [`cached_blocks`](Self::cached_blocks)).
    pub fn available_blocks(&self) -> u32 {
        self.free_blocks() + self.cached_blocks()
    }

    /// Blocks held by at least one request.
    pub fn referenced_blocks(&self) -> u32 {
        self.total_blocks() - self.available_blocks()
    }

    /// Blocks in the pool.
    pub fn total_blocks(&self) -> u32 {
        self.refs.len() as u32
    }

    /// Token slots in the pool.
    pub fn total_tokens(&self) -> usize {
        self.refs.len() * BLOCK_SIZE
    }

    /// Verifies the invariants of the module documentation; the first one broken is described.
    /// Debug builds run it after every operation that changes the pool.
    pub fn check(&self) -> Result<(), String> {
        let total = self.refs.len();
        let mut on_free = vec![false; total];
        for &block in &self.free {
            let b = block as usize;
            if b >= total || on_free[b] {
                return Err(format!(
                    "block {block} is on the free list twice or past the pool"
                ));
            }
            on_free[b] = true;
            if self.refs[b] != 0 || self.is_published(block) {
                return Err(format!("free block {block} is referenced or named"));
            }
        }
        let Some(ix) = self.index.as_ref() else {
            // Off: every block is free or held once.
            if let Some(b) = self.refs.iter().position(|&r| r > 1) {
                return Err(format!(
                    "block {b} has {} references, cache off",
                    self.refs[b]
                ));
            }
            if self.refs.iter().filter(|&&r| r == 0).count() != self.free.len() {
                return Err("an unreferenced block is not on the free list".to_string());
            }
            return Ok(());
        };
        if ix.names.len() != total || ix.queued.len() != total {
            return Err("the index does not cover the pool".to_string());
        }
        if ix.by_name.len() != ix.names.iter().flatten().count() {
            return Err("the index and the names disagree in size".to_string());
        }
        for (name, &block) in &ix.by_name {
            if ix.names.get(block as usize) != Some(&Some(*name)) {
                return Err(format!(
                    "the index names block {block}, which has another name"
                ));
            }
        }
        for (&key, &block) in &ix.lru {
            let b = block as usize;
            if b >= total || ix.queued[b] != Some(key) {
                return Err(format!("block {block} is queued under a stale key"));
            }
            if self.refs[b] != 0 || ix.names[b].is_none() {
                return Err(format!("queued block {block} is referenced or unnamed"));
            }
        }
        if ix.queued.iter().flatten().count() != ix.lru.len() {
            return Err("a block is marked queued but is not in the LRU queue".to_string());
        }
        for (b, (&refs, &free)) in self.refs.iter().zip(&on_free).enumerate() {
            let state = (refs > 0, free, ix.queued[b].is_some());
            if !matches!(
                state,
                (true, false, false) | (false, true, false) | (false, false, true)
            ) {
                return Err(format!(
                    "block {b} is not in exactly one state (referenced, free, cached): {state:?}"
                ));
            }
        }
        Ok(())
    }

    fn debug_check(&self) {
        debug_assert!(
            self.check().is_ok(),
            "block pool invariant: {:?}",
            self.check()
        );
    }
}
