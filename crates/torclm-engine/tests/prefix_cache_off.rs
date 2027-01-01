//! Pins the scheduler's and the allocator's behaviour with the prefix cache off: the plans and
//! the blocks every step hands out, over random workloads with preemptions and cancels, hash to
//! the value they had before the prefix cache existed (`0fb3b2c`, where this test was first run
//! to get it).

use torclm_cache::{BLOCK_SIZE, BlockAllocator};
use torclm_engine::{EngineConfig, Plan, Queue, Seq, schedule};
use torclm_model::RequestId;

/// splitmix64.
struct Rng(u64);

impl Rng {
    fn next(&mut self) -> u64 {
        self.0 = self.0.wrapping_add(0x9e37_79b9_7f4a_7c15);
        let mut z = self.0;
        z = (z ^ (z >> 30)).wrapping_mul(0xbf58_476d_1ce4_e5b9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94d0_49bb_1331_11eb);
        z ^ (z >> 31)
    }

    fn range(&mut self, lo: usize, hi: usize) -> usize {
        lo + (self.next() % (hi - lo + 1) as u64) as usize
    }
}

/// FNV-1a over 64-bit words.
struct Fnv(u64);

impl Fnv {
    fn word(&mut self, w: u64) {
        for b in w.to_le_bytes() {
            self.0 ^= u64::from(b);
            self.0 = self.0.wrapping_mul(0x0000_0100_0000_01b3);
        }
    }
}

fn trace(seed: u64, alloc: &mut BlockAllocator, digest: &mut Fnv, events: &mut [usize; 2]) {
    let mut rng = Rng(seed);
    let max_running = rng.range(1, 10);
    let step_rows = rng.range(max_running, 300);
    let config = EngineConfig {
        max_running,
        step_rows,
        prompt_rows_alone: step_rows,
        prefill_cap: rng.range(1, 200).min(step_rows),
        ..EngineConfig::default()
    };
    let pool_tokens = alloc.total_blocks() as usize * BLOCK_SIZE;
    let mut queue = Queue::new();
    let mut lengths = Vec::new();
    for id in 0..rng.range(1, 12) {
        let len = rng.range(1, pool_tokens.min(400));
        let generate = rng.range(0, (pool_tokens - len).min(30));
        let tokens = (0..len).map(|_| rng.range(0, 3) as u32).collect();
        queue.push_waiting(Seq::new(RequestId(id as u64), tokens));
        lengths.push(len + generate);
    }
    let mut steps = 0;
    while !queue.is_empty() {
        let plan: Plan = schedule(&mut queue, alloc, &config);
        for e in &plan.entries {
            digest.word(e.id.0);
            digest.word(e.start as u64);
            digest.word(e.rows as u64);
        }
        for id in &plan.preempted {
            digest.word(1000 + id.0);
        }
        events[0] += plan.preempted.len();
        for seq in &queue.running {
            for &b in seq.table.blocks() {
                digest.word(u64::from(b));
            }
        }
        digest.word(u64::from(alloc.free_blocks()));
        for e in &plan.entries {
            let seq = queue.running.iter_mut().find(|s| s.id == e.id).unwrap();
            seq.computed += e.rows;
            if e.wants_logits {
                seq.tokens.push(7);
            }
        }
        // A random cancel now and then, so releases in the middle of a run are pinned too.
        if rng.range(0, 9) == 0
            && let Some(seq) = queue.running.first()
        {
            let id = seq.id;
            let mut seq = queue.remove(id).unwrap();
            seq.release(alloc).unwrap();
            events[1] += 1;
        }
        let done: Vec<RequestId> = queue
            .running
            .iter()
            .filter(|s| s.tokens.len() > lengths[s.id.0 as usize])
            .map(|s| s.id)
            .collect();
        for id in done {
            let mut seq = queue.remove(id).unwrap();
            seq.release(alloc).unwrap();
        }
        steps += 1;
        assert!(steps < 100_000);
    }
}

#[test]
fn off_allocates_as_before_the_prefix_cache() {
    let mut digest = Fnv(0xcbf2_9ce4_8422_2325);
    let mut events = [0; 2];
    for seed in 0..500 {
        let blocks = Rng(seed ^ 0xabcd).range(1, 40) as u32;
        // One allocator across the seed's run: its free list order carries over.
        let mut alloc = BlockAllocator::new(blocks);
        trace(seed, &mut alloc, &mut digest, &mut events);
        assert_eq!(alloc.free_blocks(), alloc.total_blocks());
    }
    let [preemptions, cancels] = events;
    assert!(preemptions > 100 && cancels > 100, "{events:?}");
    // Computed on `0fb3b2c`, the commit before the prefix cache, with this same test.
    assert_eq!(digest.0, 0x7a37_6cf6_f526_5175, "got {:#018x}", digest.0);
}
