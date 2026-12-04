//! Paged KV cache bookkeeping, on the CPU and without a GPU.
//!
//! The KV cache is a pool of fixed-size blocks of [`BLOCK_SIZE`] token slots. A
//! [`BlockAllocator`] hands blocks out and takes them back; a [`BlockTable`] lists the blocks of
//! one request in order, so token position `p` lives in slot `table[p / 16] * 16 + p % 16` of the
//! pool. Nothing here touches device memory: the engine uploads the tables, the kernels read them.

mod allocator;
mod table;

pub use allocator::{BlockAllocator, CacheError};
pub use table::BlockTable;

/// Token slots per block. The one definition of the block size on the host; the kernels keep a
/// copy for device code, and a test asserts the two are equal.
pub const BLOCK_SIZE: usize = 16;

/// The blocks needed to hold `tokens` token slots (the ceiling of `tokens / BLOCK_SIZE`; never
/// overflows).
pub fn blocks_for(tokens: usize) -> usize {
    tokens / BLOCK_SIZE + usize::from(!tokens.is_multiple_of(BLOCK_SIZE))
}
