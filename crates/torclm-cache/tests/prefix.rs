//! The prefix cache's pool: block names chained from a root, lookup to the first miss, reference
//! counts, LRU eviction with tail-first release, never evicting a referenced block, honest
//! accounting of a hit's blocks, and publication rules.

use torclm_cache::{
    BLOCK_SIZE, BlockAllocator, BlockHash, CacheError, CacheSalt, MAX_CACHE_SALT_CHARS, RootParts,
    chain_hashes,
};

const PARTS: RootParts<'static> = RootParts {
    checkpoint: "org/model@0123abcd",
    rope: "plain",
    dtype: "bf16",
    precision: "attention_p=bf16",
    route: "tc (nvfp4)",
    reproducible: false,
};

fn root() -> BlockHash {
    BlockHash::root(&PARTS)
}

fn hex(bytes: [u8; 32]) -> String {
    bytes.iter().map(|b| format!("{b:02x}")).collect()
}

/// `blocks` full blocks of distinct tokens, starting at `salt`.
fn tokens(blocks: usize, salt: u32) -> Vec<u32> {
    (0..(blocks * BLOCK_SIZE) as u32)
        .map(|t| t + salt)
        .collect()
}

/// A pool with the cache on, holding one request's `n` blocks, each published under `names`.
fn published(pool: &mut BlockAllocator, names: &[BlockHash]) -> Vec<u32> {
    let blocks = pool.allocate(names.len() as u32).unwrap();
    for (&b, &name) in blocks.iter().zip(names) {
        assert_eq!(pool.publish(b, name), Ok(true));
    }
    blocks
}

#[test]
fn names_are_a_chain_from_the_root() {
    // Known answers, computed with Python's hashlib from the encoding the docs describe: a change
    // of encoding (which a later on-disk cache would depend on) fails here.
    assert_eq!(
        hex(root().to_bytes()),
        "22104a369c2688715e88f11b4f2fcc0544c7cefd449c89ad25b48b4cd9ddd2af"
    );
    let first: Vec<u32> = (0..16).collect();
    assert_eq!(
        hex(chain_hashes(root(), &first)[0].to_bytes()),
        "690e6cef437766e14f32439956baade0670ba5e7350c5fd7c755147fefdedc7f"
    );

    // Every part of the root counts, and the encoding is unambiguous.
    let variants = [
        RootParts {
            checkpoint: "org/model@0123abce",
            ..PARTS
        },
        RootParts {
            rope: "yarn factor=4",
            ..PARTS
        },
        RootParts {
            dtype: "fp16",
            ..PARTS
        },
        RootParts {
            precision: "attention_p=f32",
            ..PARTS
        },
        RootParts {
            dtype: "bf16attention_p=bf16",
            precision: "",
            ..PARTS
        },
        RootParts {
            reproducible: true,
            ..PARTS
        },
        RootParts {
            route: "gemv",
            ..PARTS
        },
        RootParts {
            precision: "attention_p=bf16tc (nvfp4)",
            route: "",
            ..PARTS
        },
        RootParts {
            checkpoint: "org/model@0123abcdplain",
            rope: "",
            ..PARTS
        },
    ];
    for parts in variants {
        assert_ne!(BlockHash::root(&parts), root(), "{parts:?}");
    }

    // Only full blocks are named, each after everything before it.
    let t = tokens(2, 0);
    assert_eq!(chain_hashes(root(), &t[..15]).len(), 0);
    assert_eq!(chain_hashes(root(), &t[..31]).len(), 1);
    let names = chain_hashes(root(), &t);
    assert_eq!(names.len(), 2);
    assert_eq!(chain_hashes(root(), &t[..16]), names[..1]);
    let mut late = t.clone();
    late[20] += 1;
    let late = chain_hashes(root(), &late);
    assert_eq!(late[0], names[0]);
    assert_ne!(late[1], names[1]);
    let mut early = t.clone();
    early[0] += 1;
    let early = chain_hashes(root(), &early);
    assert_ne!(early[0], names[0]);
    assert_ne!(early[1], names[1], "block 1 names block 0 too");
    let other_root = BlockHash::root(&RootParts {
        reproducible: true,
        ..PARTS
    });
    assert!(
        chain_hashes(other_root, &t)
            .iter()
            .zip(&names)
            .all(|(a, b)| a != b)
    );
    // A name is never printed.
    assert_eq!(format!("{:?}", names[0]), "BlockHash(..)");
}

#[test]
fn lookup_stops_at_the_first_miss_and_at_the_cap() {
    let names = chain_hashes(root(), &tokens(3, 0));
    let mut pool = BlockAllocator::with_prefix_cache(8, root());
    let blocks = pool.allocate(3).unwrap();
    pool.publish(blocks[0], names[0]).unwrap();
    pool.publish(blocks[2], names[2]).unwrap();
    assert_eq!(pool.lookup(&names, 10), vec![blocks[0]], "stops at block 1");
    assert_eq!(pool.lookup(&names, 0), Vec::<u32>::new());
    pool.publish(blocks[1], names[1]).unwrap();
    assert_eq!(pool.lookup(&names, 10), blocks);
    assert_eq!(pool.lookup(&names, 2), blocks[..2]);
    // Another prefix: nothing.
    assert!(
        pool.lookup(&chain_hashes(root(), &tokens(3, 1)), 10)
            .is_empty()
    );
    pool.check().unwrap();
}

#[test]
fn reference_counts_follow_the_holders() {
    let names = chain_hashes(root(), &tokens(2, 0));
    let mut pool = BlockAllocator::with_prefix_cache(4, root());
    let a = published(&mut pool, &names);
    assert_eq!(pool.ref_count(a[0]), 1);
    // B hits both blocks while A holds them: the counts rise, nothing is evicted.
    let hit = pool.lookup(&names, 2);
    let b_new = pool.acquire(&hit, 1).unwrap();
    assert_eq!(pool.ref_count(a[0]), 2);
    assert_eq!(pool.ref_count(a[1]), 2);
    assert_eq!(pool.referenced_blocks(), 3);
    // A leaves: the blocks stay referenced by B.
    pool.release(&a).unwrap();
    assert_eq!(pool.ref_count(a[0]), 1);
    assert_eq!(pool.cached_blocks(), 0);
    // B leaves: its published blocks are cached, its own block free.
    let mut b = hit.clone();
    b.extend(&b_new);
    pool.release(&b).unwrap();
    assert_eq!(pool.ref_count(a[0]), 0);
    assert_eq!(pool.cached_blocks(), 2);
    assert_eq!(pool.free_blocks(), 2);
    assert_eq!(pool.lookup(&names, 2), a, "still findable");
    // A third release is refused, and changes nothing.
    assert_eq!(
        pool.release(&b),
        Err(CacheError::NotAllocated { block: hit[0] })
    );
    assert_eq!(pool.cached_blocks(), 2);
    pool.check().unwrap();
}

#[test]
fn lru_evicts_the_oldest_and_a_request_tail_first() {
    let a_names = chain_hashes(root(), &tokens(3, 0));
    let b_names = chain_hashes(root(), &tokens(1, 100));
    let mut pool = BlockAllocator::with_prefix_cache(4, root());
    let a = published(&mut pool, &a_names);
    let b = published(&mut pool, &b_names);
    // A is released first, then B: the queue is A's tail first (a2, a1, a0), then b0.
    pool.release(&a).unwrap();
    pool.release(&b).unwrap();
    assert_eq!(pool.free_blocks(), 0);
    assert_eq!(pool.cached_blocks(), 4);
    let evicted = |pool: &mut BlockAllocator| {
        let block = pool.allocate(1).unwrap()[0];
        assert!(!pool.is_published(block), "an evicted block loses its name");
        block
    };
    assert_eq!(evicted(&mut pool), a[2]);
    assert_eq!(pool.lookup(&a_names, 3), a[..2], "A's head survives");
    assert_eq!(evicted(&mut pool), a[1]);
    // A hit moves a block out of the queue; released again, it goes to the tail.
    let hit = pool.lookup(&a_names, 3);
    assert_eq!(hit, vec![a[0]]);
    pool.acquire(&hit, 0).unwrap();
    pool.release(&hit).unwrap();
    assert_eq!(evicted(&mut pool), b[0], "b0 is now the oldest");
    assert_eq!(evicted(&mut pool), a[0]);
    assert_eq!(
        pool.allocate(1),
        Err(CacheError::Exhausted {
            wanted: 1,
            available: 0
        })
    );
    pool.check().unwrap();
}

#[test]
fn free_blocks_go_before_cached_ones() {
    let names = chain_hashes(root(), &tokens(1, 0));
    let mut pool = BlockAllocator::with_prefix_cache(2, root());
    let a = published(&mut pool, &names);
    pool.release(&a).unwrap();
    // One free, one cached: an allocation of one takes the free block, the cache survives.
    let other = pool.allocate(1).unwrap();
    assert_ne!(other, a);
    assert_eq!(pool.lookup(&names, 1), a);
    pool.check().unwrap();
}

#[test]
fn a_referenced_block_is_never_evicted() {
    let names = chain_hashes(root(), &tokens(2, 0));
    let mut pool = BlockAllocator::with_prefix_cache(3, root());
    let a = published(&mut pool, &names);
    let _c = pool.allocate(1).unwrap();
    // Every block is held: nothing to evict, though two of them are named.
    assert_eq!(
        pool.allocate(1),
        Err(CacheError::Exhausted {
            wanted: 1,
            available: 0
        })
    );
    assert_eq!(pool.lookup(&names, 2), a);
    pool.check().unwrap();
}

#[test]
fn a_hit_counts_its_own_blocks_as_taken() {
    // Three blocks: A's two published blocks are cached, one is free.
    let names = chain_hashes(root(), &tokens(2, 0));
    let mut pool = BlockAllocator::with_prefix_cache(3, root());
    let a = published(&mut pool, &names);
    pool.release(&a).unwrap();
    assert_eq!(pool.available_blocks(), 3);
    let hit = pool.lookup(&names, 2);
    // Free + evictable is 3, but taking the hit consumes two of them: two new blocks do not fit.
    assert_eq!(
        pool.acquire(&hit, 2),
        Err(CacheError::Exhausted {
            wanted: 2,
            available: 1
        })
    );
    assert_eq!(pool.cached_blocks(), 2, "a refusal changes nothing");
    assert_eq!(pool.ref_count(a[0]), 0);
    let new = pool.acquire(&hit, 1).unwrap();
    assert_eq!(new.len(), 1);
    assert!(!a.contains(&new[0]));
    assert_eq!(pool.available_blocks(), 0);
    assert_eq!(pool.ref_count(a[1]), 1);
    // A hit that is not in the index, or listed twice, is refused.
    let mut twice = BlockAllocator::with_prefix_cache(3, root());
    let b = published(&mut twice, &names);
    assert_eq!(
        twice.acquire(&[b[0], b[0]], 0),
        Err(CacheError::NotCached { block: b[0] })
    );
    let free = twice.allocate(1).unwrap()[0];
    assert_eq!(
        twice.acquire(&[free], 0),
        Err(CacheError::NotCached { block: free })
    );
    pool.check().unwrap();
    twice.check().unwrap();
}

#[test]
fn publication_rules() {
    let names = chain_hashes(root(), &tokens(2, 0));
    let mut pool = BlockAllocator::with_prefix_cache(4, root());
    let a = pool.allocate(2).unwrap();
    let b = pool.allocate(2).unwrap();
    assert_eq!(pool.publish(a[0], names[0]), Ok(true));
    assert_eq!(pool.publish(a[0], names[0]), Ok(false), "already so named");
    assert_eq!(
        pool.publish(a[0], names[1]),
        Err(CacheError::Renamed { block: a[0] })
    );
    // B computed the same prefix at the same time: its copy stays private.
    assert_eq!(pool.publish(b[0], names[0]), Ok(false));
    assert!(!pool.is_published(b[0]));
    pool.release(&b).unwrap();
    assert_eq!(pool.free_blocks(), 2, "B's copy is free, not cached");
    assert_eq!(pool.cached_blocks(), 0);
    // A block nobody holds cannot be published.
    assert_eq!(
        pool.publish(b[0], names[1]),
        Err(CacheError::NotAllocated { block: b[0] })
    );
    assert_eq!(
        pool.publish(99, names[1]),
        Err(CacheError::NotAllocated { block: 99 })
    );
    pool.check().unwrap();
}

#[test]
fn off_names_nothing() {
    let names = chain_hashes(root(), &tokens(2, 0));
    let mut pool = BlockAllocator::new(4);
    assert_eq!(pool.chain_root(), None);
    let a = pool.allocate(2).unwrap();
    assert_eq!(pool.publish(a[0], names[0]), Ok(false));
    assert!(!pool.is_published(a[0]));
    assert!(pool.lookup(&names, 2).is_empty());
    assert_eq!(
        pool.acquire(&[a[0]], 0),
        Err(CacheError::NotCached { block: a[0] })
    );
    pool.release(&a).unwrap();
    assert_eq!(pool.free_blocks(), 4);
    assert_eq!(pool.cached_blocks(), 0);
    // Released in table order, last in first out: as M3.
    assert_eq!(pool.allocate(2).unwrap(), vec![a[1], a[0]]);
    pool.check().unwrap();
}

#[test]
fn clearing_empties_the_index_and_is_refused_while_a_block_is_held() {
    let names = chain_hashes(root(), &tokens(3, 0));
    let mut pool = BlockAllocator::with_prefix_cache(4, root());
    let fresh = BlockAllocator::with_prefix_cache(4, root())
        .allocate(4)
        .unwrap();
    let a = published(&mut pool, &names);
    assert_eq!(
        pool.clear_prefix_cache(),
        Err(CacheError::InUse { referenced: 3 })
    );
    assert_eq!(pool.lookup(&names, 3), a, "a refusal changes nothing");
    pool.release(&a).unwrap();
    // Two evictions to make room for two blocks past the one free.
    let b = pool.allocate(3).unwrap();
    assert_eq!(pool.evictions(), 2);
    pool.release(&b).unwrap();
    assert_eq!(pool.cached_blocks(), 1);
    pool.clear_prefix_cache().unwrap();
    assert_eq!(pool.lookup(&names, 3), Vec::<u32>::new());
    assert_eq!((pool.free_blocks(), pool.cached_blocks()), (4, 0));
    assert_eq!(pool.evictions(), 2, "clearing is not evicting");
    // Cleared, the pool hands blocks out as a new one does.
    assert_eq!(pool.allocate(4).unwrap(), fresh);
    pool.check().unwrap();
    // Off: nothing to clear, nothing evicted.
    let mut off = BlockAllocator::new(2);
    assert_eq!(off.clear_prefix_cache(), Ok(()));
    assert_eq!(off.evictions(), 0);
}

#[test]
fn a_salt_names_a_chain_of_its_own() {
    let salt = |s: &str| CacheSalt::new(s.to_string()).unwrap();
    let (a, b) = (
        root().salted(&salt("tenant a")),
        root().salted(&salt("tenant b")),
    );
    assert_ne!(a, root());
    assert_ne!(a, b);
    assert_eq!(a, root().salted(&salt("tenant a")));
    let tokens = tokens(2, 0);
    let names = |r| chain_hashes(r, &tokens);
    assert!(
        names(a)
            .iter()
            .all(|n| !names(root()).contains(n) && !names(b).contains(n))
    );
    // Checked when made, and never printed.
    assert!(CacheSalt::new(String::new()).is_err());
    assert!(CacheSalt::new("é".repeat(MAX_CACHE_SALT_CHARS)).is_ok());
    let long = CacheSalt::new("x".repeat(MAX_CACHE_SALT_CHARS + 1)).unwrap_err();
    assert!(!long.contains("xxx"), "{long}");
    assert_eq!(format!("{:?}", salt("secret")), "CacheSalt(..)");
}
