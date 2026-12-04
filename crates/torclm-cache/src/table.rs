//! The block table of one request: its blocks, in order.

use crate::BLOCK_SIZE;

/// The blocks that hold one request's tokens, in order: block `i` holds positions
/// `i * 16 .. (i + 1) * 16`.
#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub struct BlockTable {
    blocks: Vec<u32>,
}

impl BlockTable {
    /// An empty table.
    pub fn new() -> BlockTable {
        BlockTable::default()
    }

    /// The blocks, in order.
    pub fn blocks(&self) -> &[u32] {
        &self.blocks
    }

    /// The token positions the table covers (`blocks x 16`).
    pub fn tokens(&self) -> usize {
        self.blocks.len() * BLOCK_SIZE
    }

    /// The pool slot of `position`: `table[p / 16] * 16 + p % 16`; `None` past the table (or when
    /// the slot index would not fit a `u32`).
    pub fn slot(&self, position: u32) -> Option<u32> {
        let size = BLOCK_SIZE as u32;
        let block = *self.blocks.get((position / size) as usize)?;
        block.checked_mul(size)?.checked_add(position % size)
    }

    /// Appends `blocks` after the table's last block.
    pub fn extend(&mut self, blocks: Vec<u32>) {
        self.blocks.extend(blocks);
    }

    /// Empties the table and returns its blocks. To give blocks back to the pool, release
    /// [`blocks`](BlockTable::blocks) first and take only once the release succeeded, so a
    /// refused release does not lose the table.
    pub fn take(&mut self) -> Vec<u32> {
        std::mem::take(&mut self.blocks)
    }
}
