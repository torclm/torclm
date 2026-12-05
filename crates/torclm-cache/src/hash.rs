//! Block names for the prefix cache: a SHA-256 chain over full blocks of tokens.
//!
//! Block `i` of a prompt is named `h(i) = SHA-256(h(i - 1) ‖ its 16 token ids)`, so two blocks
//! share a name only if every token before them is the same too. The chain's root, `h(-1)`, names
//! everything else that changes a token's K and V: the checkpoint, the RoPE settings, the dtype
//! and the reproducible mode ([`RootParts`]). Only full blocks are named; a prompt's last, partial
//! block has no name and is never shared.
//!
//! A name never leaves the engine: [`BlockHash`]'s `Debug` prints no bytes, and nothing here
//! formats one.

use std::fmt;

use sha2::{Digest, Sha256};

use crate::BLOCK_SIZE;

/// Tells a chain root from any other SHA-256 input of this crate (a block's input is 96 bytes
/// with no such prefix), and versions the encoding: a change of encoding changes every name.
const ROOT_TAG: &[u8] = b"torclm prefix cache root v1\0";

/// The name of a full block of [`BLOCK_SIZE`] tokens and of everything before it, or the root of
/// a chain. Its `Debug` output is redacted: a name is never logged.
#[derive(Clone, Copy, PartialEq, Eq, Hash)]
pub struct BlockHash([u8; 32]);

impl fmt::Debug for BlockHash {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str("BlockHash(..)")
    }
}

/// What a chain's root names: everything besides the tokens that changes a token's K and V.
/// Two sessions whose parts differ in anything never share a block.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct RootParts<'a> {
    /// The checkpoint: its hub id and revision, or its folder and the hash of its `config.json`.
    pub checkpoint: &'a str,
    /// The RoPE settings (plain, or YaRN and its factor), as the engine spells them.
    pub rope: &'a str,
    /// The KV cache's element type.
    pub dtype: &'a str,
    /// Whether the session runs in the reproducible mode (its prompt rows' K and V are not the
    /// default mode's bits).
    pub reproducible: bool,
}

impl BlockHash {
    /// The root of the chain for `parts`: SHA-256 of a tag, then each part as its length
    /// (8 bytes, little-endian) and its bytes, then the reproducible flag as one byte. The
    /// lengths keep the encoding unambiguous: no two different `parts` give one input.
    pub fn root(parts: &RootParts<'_>) -> BlockHash {
        let mut h = Sha256::new();
        h.update(ROOT_TAG);
        for part in [parts.checkpoint, parts.rope, parts.dtype] {
            h.update((part.len() as u64).to_le_bytes());
            h.update(part.as_bytes());
        }
        h.update([u8::from(parts.reproducible)]);
        BlockHash(h.finalize().into())
    }

    /// The name's 32 bytes (for a known-answer test, or a later on-disk index). Never log them.
    pub fn to_bytes(self) -> [u8; 32] {
        self.0
    }

    /// The name of the full block `tokens` that follows the block (or root) named `self`:
    /// SHA-256 of `self`'s 32 bytes, then each token id as 4 bytes, little-endian.
    pub fn chain(&self, tokens: &[u32; BLOCK_SIZE]) -> BlockHash {
        let mut h = Sha256::new();
        h.update(self.0);
        for token in tokens {
            h.update(token.to_le_bytes());
        }
        BlockHash(h.finalize().into())
    }
}

/// The names of the full blocks of `tokens` (the last, partial block has none), chained from
/// `root`: `tokens.len() / 16` names, block 0 first.
pub fn chain_hashes(root: BlockHash, tokens: &[u32]) -> Vec<BlockHash> {
    let mut names = Vec::with_capacity(tokens.len() / BLOCK_SIZE);
    let mut parent = root;
    for block in tokens.as_chunks::<BLOCK_SIZE>().0 {
        parent = parent.chain(block);
        names.push(parent);
    }
    names
}
