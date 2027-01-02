//! A property test of the prefix cache over random workloads: requests sharing prefixes are
//! submitted, stepped, cancelled, preempted and finished in random order on small pools, and
//! after every operation the pool's invariants hold, every block's count is the number of tables
//! holding it, a request's own blocks are written by no one else, and every position a step reads
//! holds the K and V of the reader's own prefix (never another conversation's).
//!
//! The K and V of a slot are modelled by a digest of everything they depend on: the tokens of the
//! prefix up to the slot's position and each row's kind (prompt or decode).

use std::collections::HashMap;

use torclm_cache::{BLOCK_SIZE, BlockAllocator, BlockHash, RootParts, blocks_for};
use torclm_engine::{EngineConfig, Queue, Seq, build_batch, schedule};
use torclm_model::{RequestId, RowKind};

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

    /// Uniform in `lo..=hi`.
    fn range(&mut self, lo: usize, hi: usize) -> usize {
        lo + (self.next() % (hi - lo + 1) as u64) as usize
    }
}

/// The digest of a prefix ending in `token` of `kind`, after a prefix of digest `before`.
fn chain(before: u64, token: u32, kind: RowKind) -> u64 {
    Rng(before ^ (u64::from(token) << 1 | u64::from(kind == RowKind::Decode))).next()
}

/// The digests of `seq`'s positions `0..end`: what its K and V there must be computed from.
fn identities(seq: &Seq, end: usize) -> Vec<u64> {
    let mut digest = 0;
    (0..end)
        .map(|p| {
            digest = chain(digest, seq.tokens[p], seq.kind(p));
            digest
        })
        .collect()
}

#[derive(Debug, Default)]
struct Counts {
    ops: usize,
    steps: usize,
    hits: usize,
    hit_tokens: usize,
    evictions: usize,
    preemptions: usize,
    cancels: usize,
    finishes: usize,
}

struct Sim {
    rng: Rng,
    config: EngineConfig,
    alloc: BlockAllocator,
    queue: Queue,
    /// Per slot of the pool: the digest of the K and V written there last.
    slots: Vec<Option<u64>>,
    /// Per request: the token count at which it finishes.
    targets: HashMap<RequestId, usize>,
    /// Prefixes requests start from, so that they share blocks.
    bases: Vec<Vec<u32>>,
    prompts: Vec<Vec<u32>>,
    next_id: u64,
    counts: Counts,
    /// Every step's plan and tables, hashed, for the determinism check.
    trace: u64,
}

impl Sim {
    fn new(seed: u64) -> Sim {
        let mut rng = Rng(seed);
        let max_running = rng.range(1, 6);
        let step_rows = rng.range(max_running, 120);
        let config = EngineConfig {
            max_running,
            step_rows,
            prompt_rows_alone: step_rows,
            prefill_cap: rng.range(1, 64).min(step_rows),
            ..EngineConfig::default()
        };
        let blocks = rng.range(2, 24);
        let root = BlockHash::root(&RootParts {
            checkpoint: "test/property@0",
            rope: "plain",
            dtype: "bf16",
            precision: "attention_p=bf16",
            route: "tc (nvfp4)",
            reproducible: seed.is_multiple_of(2),
        });
        // A small vocabulary, so different requests also meet the same blocks by chance.
        let bases = (0..3)
            .map(|_| {
                (0..rng.range(0, 80))
                    .map(|_| rng.range(0, 2) as u32)
                    .collect()
            })
            .collect();
        Sim {
            rng,
            config,
            alloc: BlockAllocator::with_prefix_cache(blocks as u32, root),
            queue: Queue::new(),
            slots: vec![None; blocks * BLOCK_SIZE],
            targets: HashMap::new(),
            bases,
            prompts: Vec::new(),
            next_id: 0,
            counts: Counts::default(),
            trace: 0,
        }
    }

    fn pool_tokens(&self) -> usize {
        self.alloc.total_tokens()
    }

    fn submit(&mut self) {
        let pool = self.pool_tokens();
        let prompt: Vec<u32> = if !self.prompts.is_empty() && self.rng.range(0, 4) == 0 {
            // The same prompt again.
            let at = self.rng.range(0, self.prompts.len() - 1);
            self.prompts[at].clone()
        } else {
            let base = &self.bases[self.rng.range(0, self.bases.len() - 1)];
            let keep = self.rng.range(0, base.len());
            let mut p = base[..keep].to_vec();
            for _ in 0..self.rng.range(0, 40) {
                p.push(self.rng.range(0, 2) as u32);
            }
            // Often a whole number of blocks: the hit cap then matters.
            if p.len() >= BLOCK_SIZE && self.rng.range(0, 2) == 0 {
                p.truncate(p.len() / BLOCK_SIZE * BLOCK_SIZE);
            }
            if p.is_empty() {
                p.push(1);
            }
            p.truncate(pool);
            p
        };
        // A request alone always fits: prompt and reply within the pool.
        let target = prompt.len() + self.rng.range(0, (pool - prompt.len()).min(24));
        let id = RequestId(self.next_id);
        self.next_id += 1;
        self.targets.insert(id, target);
        self.prompts.push(prompt.clone());
        self.queue.push_waiting(Seq::new(id, prompt));
    }

    fn step(&mut self) {
        let named_before: Vec<bool> = (0..self.alloc.total_blocks())
            .map(|b| self.alloc.is_published(b))
            .collect();
        let plan = schedule(&mut self.queue, &mut self.alloc, &self.config);
        assert!(plan.never_fits.is_empty(), "every request fits alone");
        self.counts.steps += 1;
        self.counts.preemptions += plan.preempted.len();
        self.counts.hits += plan.cached.len();
        self.counts.hit_tokens += plan.cached.iter().map(|c| c.1).sum::<usize>();
        // A block loses its name only when evicted.
        self.counts.evictions += named_before
            .iter()
            .enumerate()
            .filter(|&(b, &named)| named && !self.alloc.is_published(b as u32))
            .count();
        let rows: usize = plan.entries.iter().map(|e| e.rows).sum();
        assert!(rows <= self.config.step_rows);
        if plan.entries.is_empty() {
            assert!(self.queue.is_empty(), "work left, nothing planned");
            return;
        }
        // The relaxed batch rule accepts every plan.
        build_batch(&self.queue, &plan).expect("the scheduler's batch");
        for entry in &plan.entries {
            let seq = self
                .queue
                .running
                .iter()
                .find(|s| s.id == entry.id)
                .unwrap();
            for (id, tokens) in &plan.cached {
                if *id == entry.id {
                    assert_eq!(entry.start, *tokens, "a hit starts the request after it");
                    assert!(*tokens < seq.tokens.len(), "a hit leaves one token");
                    assert_eq!(tokens % BLOCK_SIZE, 0);
                }
            }
            // Written blocks: held by this request alone, named by no one.
            let first = entry.start / BLOCK_SIZE;
            let last = (entry.start + entry.rows).div_ceil(BLOCK_SIZE);
            for &block in &seq.table.blocks()[first..last] {
                assert_eq!(self.alloc.ref_count(block), 1, "a written block is shared");
                assert!(!self.alloc.is_published(block), "a written block is named");
            }
            self.trace = chain(self.trace, entry.id.0 as u32, RowKind::Prompt);
            self.trace = chain(self.trace, entry.start as u32, RowKind::Prompt);
            for &block in seq.table.blocks() {
                self.trace = chain(self.trace, block, RowKind::Decode);
            }
        }
        // Writes, then reads: every position up to each row holds the reader's own prefix.
        for entry in &plan.entries {
            let seq = self
                .queue
                .running
                .iter()
                .find(|s| s.id == entry.id)
                .unwrap();
            let want = identities(seq, entry.start + entry.rows);
            for (p, &digest) in want.iter().enumerate().skip(entry.start) {
                let slot = seq.table.slot(p as u32).unwrap() as usize;
                self.slots[slot] = Some(digest);
            }
        }
        for entry in &plan.entries {
            let seq = self
                .queue
                .running
                .iter()
                .find(|s| s.id == entry.id)
                .unwrap();
            let want = identities(seq, entry.start + entry.rows);
            for (p, &digest) in want.iter().enumerate() {
                let slot = seq.table.slot(p as u32).unwrap() as usize;
                assert_eq!(
                    self.slots[slot],
                    Some(digest),
                    "request {} reads position {p} computed after another prefix",
                    seq.id.0
                );
            }
        }
        // The engine's part: rows computed, blocks published, a token where logits were wanted.
        for entry in &plan.entries {
            let token = self.rng.range(0, 2) as u32;
            let seq = self
                .queue
                .running
                .iter_mut()
                .find(|s| s.id == entry.id)
                .unwrap();
            seq.computed += entry.rows;
            seq.publish(&mut self.alloc).unwrap();
            if entry.wants_logits {
                seq.tokens.push(token);
            }
        }
        let done: Vec<RequestId> = self
            .queue
            .running
            .iter()
            .filter(|s| s.tokens.len() > self.targets[&s.id])
            .map(|s| s.id)
            .collect();
        for id in done {
            self.remove(id);
            self.counts.finishes += 1;
        }
    }

    fn remove(&mut self, id: RequestId) {
        let mut seq = self.queue.remove(id).unwrap();
        seq.release(&mut self.alloc).unwrap();
    }

    fn cancel(&mut self) {
        let ids: Vec<RequestId> = self
            .queue
            .running
            .iter()
            .chain(&self.queue.waiting)
            .map(|s| s.id)
            .collect();
        if ids.is_empty() {
            return;
        }
        let at = self.rng.range(0, ids.len() - 1);
        self.remove(ids[at]);
        self.counts.cancels += 1;
    }

    /// Preempts a random running request as the scheduler does: its blocks released, nothing
    /// computed, at the front of the waiting queue.
    fn preempt(&mut self) {
        if self.queue.running.is_empty() {
            return;
        }
        let at = self.rng.range(0, self.queue.running.len() - 1);
        let mut seq = self.queue.running.remove(at);
        seq.release(&mut self.alloc).unwrap();
        seq.computed = 0;
        self.queue.waiting.push_front(seq);
        self.counts.preemptions += 1;
    }

    /// The invariants, after every operation.
    fn check(&self) {
        self.alloc.check().unwrap();
        let mut holders = vec![0_u32; self.alloc.total_blocks() as usize];
        for seq in &self.queue.waiting {
            assert!(
                seq.table.blocks().is_empty(),
                "a waiting request holds blocks"
            );
            assert_eq!(seq.computed, 0);
        }
        for seq in &self.queue.running {
            let blocks = seq.table.blocks();
            let mut sorted = blocks.to_vec();
            sorted.sort_unstable();
            sorted.dedup();
            assert_eq!(sorted.len(), blocks.len(), "a block twice in one table");
            assert!(blocks.len() >= blocks_for(seq.computed));
            assert!(seq.published * BLOCK_SIZE <= seq.computed.min(seq.prompt_len));
            for (i, &block) in blocks.iter().enumerate() {
                holders[block as usize] += 1;
                // Past what the index knows of, the blocks are the request's own.
                if i >= seq.published {
                    assert_eq!(self.alloc.ref_count(block), 1);
                    assert!(!self.alloc.is_published(block));
                }
            }
        }
        for (block, &n) in holders.iter().enumerate() {
            assert_eq!(
                self.alloc.ref_count(block as u32),
                n,
                "block {block}'s count is not its holders"
            );
        }
        let referenced = holders.iter().filter(|&&n| n > 0).count() as u32;
        assert_eq!(self.alloc.referenced_blocks(), referenced);
    }

    /// `ops` random operations, then the queue drained.
    fn run(mut self, ops: usize) -> Sim {
        for _ in 0..ops {
            match self.rng.range(0, 9) {
                0..=2 => self.submit(),
                3..=7 => self.step(),
                8 => self.cancel(),
                _ => self.preempt(),
            }
            self.counts.ops += 1;
            self.check();
        }
        let mut steps = 0;
        while !self.queue.is_empty() {
            self.step();
            self.counts.ops += 1;
            self.check();
            steps += 1;
            assert!(steps < 100_000, "the queue does not drain");
        }
        assert_eq!(self.alloc.referenced_blocks(), 0);
        assert_eq!(
            self.alloc.free_blocks() + self.alloc.cached_blocks(),
            self.alloc.total_blocks()
        );
        self
    }
}

#[test]
fn random_workloads_keep_the_invariants() {
    let mut total = Counts::default();
    let seeds = 400;
    for seed in 0..seeds {
        let sim = Sim::new(seed).run(150);
        let c = sim.counts;
        total.ops += c.ops;
        total.steps += c.steps;
        total.hits += c.hits;
        total.hit_tokens += c.hit_tokens;
        total.evictions += c.evictions;
        total.preemptions += c.preemptions;
        total.cancels += c.cancels;
        total.finishes += c.finishes;
    }
    println!("{seeds} workloads: {total:?}");
    // The workloads do reach what they test.
    assert!(total.hits > 1000, "{total:?}");
    assert!(total.evictions > 1000, "{total:?}");
    assert!(total.preemptions > 1000, "{total:?}");
    assert!(total.cancels > 1000, "{total:?}");
    assert!(total.finishes > 1000, "{total:?}");
}

#[test]
fn the_same_workload_gives_the_same_blocks() {
    for seed in 0..30 {
        assert_eq!(
            Sim::new(seed).run(150).trace,
            Sim::new(seed).run(150).trace,
            "seed {seed}"
        );
    }
}
