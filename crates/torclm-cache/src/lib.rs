//! Paged KV cache bookkeeping, on the CPU and without a GPU.
//!
//! The KV cache is a pool of fixed-size blocks of [`BLOCK_SIZE`] token slots. A
//! [`BlockAllocator`] hands blocks out and takes them back, counting the requests that hold each
//! one; a [`BlockTable`] lists the blocks of one request in order, so token position `p` lives in
//! slot `table[p / 16] * 16 + p % 16` of the pool. Nothing here touches device memory: the engine
//! uploads the tables, the kernels read them.
//!
//! With the prefix cache on ([`BlockAllocator::with_prefix_cache`]), a full block computed from a
//! prompt is published under a name chained over everything before it ([`BlockHash`]), and a
//! later request whose prompt starts the same way takes those blocks instead of computing them
//! again. Released blocks that hold a name stay cached, least recently used evicted first.

mod allocator;
mod hash;
mod table;

pub use allocator::{BlockAllocator, CacheError};
pub use hash::{BlockHash, CacheSalt, MAX_CACHE_SALT_CHARS, RootParts, chain_hashes};
pub use table::BlockTable;

/// Token slots per block. The one definition of the block size on the host; the kernels keep a
/// copy for device code, and a test asserts the two are equal.
pub const BLOCK_SIZE: usize = 16;

/// The blocks needed to hold `tokens` token slots (the ceiling of `tokens / BLOCK_SIZE`; never
/// overflows).
pub fn blocks_for(tokens: usize) -> usize {
    tokens / BLOCK_SIZE + usize::from(!tokens.is_multiple_of(BLOCK_SIZE))
}
