//! The block allocator: which blocks of the pool are free.

use crate::BLOCK_SIZE;

/// Why an allocation or a release is refused.
#[derive(Debug, Clone, Copy, PartialEq, Eq, thiserror::Error)]
pub enum CacheError {
    /// Fewer free blocks than asked for.
    #[error("{wanted} blocks wanted, {free} free")]
    Exhausted {
        /// Blocks asked for.
        wanted: u32,
        /// Blocks free.
        free: u32,
    },
    /// A block that is not allocated: freed twice, or not a block of the pool.
    #[error("block {block} is not allocated")]
    NotAllocated {
        /// The block.
        block: u32,
    },
}

/// A pool of `total` blocks, each either free or allocated. The free list is last in, first out,
/// so the same sequence of calls always yields the same blocks.
#[derive(Debug, Clone)]
pub struct BlockAllocator {
    free: Vec<u32>,
    allocated: Vec<bool>,
}

impl BlockAllocator {
    /// A pool of `blocks` blocks, all free; the first allocation returns block 0, then 1, and so on.
    pub fn new(blocks: u32) -> BlockAllocator {
        BlockAllocator {
            free: (0..blocks).rev().collect(),
            allocated: vec![false; blocks as usize],
        }
    }

    /// `n` blocks, all or nothing: when fewer than `n` are free, nothing is taken.
    pub fn allocate(&mut self, n: u32) -> Result<Vec<u32>, CacheError> {
        let free = self.free_blocks();
        if n > free {
            return Err(CacheError::Exhausted { wanted: n, free });
        }
        let at = self.free.len() - n as usize;
        let mut taken = self.free.split_off(at);
        // Most recently freed first.
        taken.reverse();
        for &block in &taken {
            self.allocated[block as usize] = true;
        }
        Ok(taken)
    }

    /// Gives `blocks` back. Every block is checked first (allocated, listed once): on the first
    /// that is not, [`CacheError::NotAllocated`] is returned and nothing is freed.
    pub fn release(&mut self, blocks: &[u32]) -> Result<(), CacheError> {
        for (i, &block) in blocks.iter().enumerate() {
            let held = self.allocated.get(block as usize).copied().unwrap_or(false);
            if !held || blocks[..i].contains(&block) {
                return Err(CacheError::NotAllocated { block });
            }
        }
        for &block in blocks {
            self.allocated[block as usize] = false;
            self.free.push(block);
        }
        Ok(())
    }

    /// Blocks free now.
    pub fn free_blocks(&self) -> u32 {
        self.free.len() as u32
    }

    /// Blocks in the pool.
    pub fn total_blocks(&self) -> u32 {
        self.allocated.len() as u32
    }

    /// Token slots in the pool.
    pub fn total_tokens(&self) -> usize {
        self.allocated.len() * BLOCK_SIZE
    }
}
