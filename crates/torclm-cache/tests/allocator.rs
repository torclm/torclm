//! The block allocator and tables: all-or-nothing, double-free safe, deterministic.

use torclm_cache::{BLOCK_SIZE, BlockAllocator, BlockTable, CacheError, blocks_for};

#[test]
fn allocate_is_all_or_nothing() {
    let mut pool = BlockAllocator::new(4);
    assert_eq!(
        pool.allocate(5),
        Err(CacheError::Exhausted {
            wanted: 5,
            available: 4
        })
    );
    assert_eq!(pool.free_blocks(), 4);
    assert_eq!(pool.allocate(4).unwrap().len(), 4);
    assert_eq!(pool.free_blocks(), 0);
    assert_eq!(pool.total_blocks(), 4);
}

#[test]
fn release_refuses_double_free() {
    let mut pool = BlockAllocator::new(4);
    let blocks = pool.allocate(3).unwrap();
    assert_eq!(blocks, vec![0, 1, 2]);
    pool.release(&[1]).unwrap();
    assert_eq!(pool.free_blocks(), 2);
    assert_eq!(
        pool.release(&[1]),
        Err(CacheError::NotAllocated { block: 1 })
    );
    assert_eq!(pool.free_blocks(), 2);
    // Nothing is freed when one block of the list is refused; a block out of range is refused.
    assert_eq!(
        pool.release(&[0, 9]),
        Err(CacheError::NotAllocated { block: 9 })
    );
    assert_eq!(
        pool.release(&[0, 0]),
        Err(CacheError::NotAllocated { block: 0 })
    );
    assert_eq!(pool.free_blocks(), 2);
    // The freed block comes back first (last in, first out).
    assert_eq!(pool.allocate(1).unwrap(), vec![1]);
}

#[test]
fn same_history_same_blocks() {
    let run = || {
        let mut pool = BlockAllocator::new(8);
        let a = pool.allocate(3).unwrap();
        let b = pool.allocate(2).unwrap();
        pool.release(&a).unwrap();
        let c = pool.allocate(4).unwrap();
        (a, b, c)
    };
    assert_eq!(run(), run());
}

#[test]
fn slot_arithmetic() {
    let mut table = BlockTable::new();
    assert_eq!(table.slot(0), None);
    table.extend(vec![7, 2]);
    assert_eq!(table.tokens(), 32);
    assert_eq!(table.slot(0), Some(112));
    assert_eq!(table.slot(15), Some(127));
    assert_eq!(table.slot(16), Some(32));
    assert_eq!(table.slot(32), None);
    assert_eq!(table.take(), vec![7, 2]);
    assert!(table.blocks().is_empty());
}

#[test]
fn blocks_round_up_without_overflow() {
    assert_eq!(BLOCK_SIZE, 16);
    assert_eq!(blocks_for(0), 0);
    assert_eq!(blocks_for(1), 1);
    assert_eq!(blocks_for(16), 1);
    assert_eq!(blocks_for(17), 2);
    assert_eq!(blocks_for(usize::MAX), usize::MAX / 16 + 1);
}
