//! The scheduler's policy on hand-built queues and on random ones: one row budget, the prefill
//! chunk cap, first-come-first-served admission, blocks on demand, preemption of the last admitted
//! request by recompute, and the rows a plan turns into.

use torclm_cache::{BLOCK_SIZE, BlockAllocator, BlockHash, RootParts, blocks_for};
use torclm_engine::{
    ConfigError, EngineConfig, MAX_PROMPT_ROWS_ALONE, Plan, Queue, Seq, SessionOptions,
    build_batch, schedule,
};
use torclm_model::{
    BatchError, BatchLayout, PADDING_REQUEST, PaddingBlocks, PrecisionConfig, RequestId, RowKind,
    StepInputs, Tables, pad_decode_batch, row_bucket,
};

/// The token the fake engine appends when a plan entry wants logits.
const NEXT: u32 = 7;

/// A request with a prompt of `len` tokens, nothing computed.
fn prompt(id: u64, len: usize) -> Seq {
    Seq::new(RequestId(id), (0..len as u32).map(|t| t % 1000).collect())
}

/// A request decoding: a prompt of `prompt_len` and `generated` tokens, every token computed but
/// the last, its table holding exactly the blocks of the computed tokens.
fn decoding(id: u64, prompt_len: usize, generated: usize, alloc: &mut BlockAllocator) -> Seq {
    let mut seq = prompt(id, prompt_len);
    seq.tokens.extend(std::iter::repeat_n(NEXT, generated));
    seq.computed = seq.tokens.len() - 1;
    let blocks = alloc.allocate(blocks_for(seq.computed) as u32).unwrap();
    seq.table.extend(blocks);
    seq
}

/// What the engine does after a step: the rows are computed, and a token is appended where logits
/// were wanted.
fn apply(queue: &mut Queue, plan: &Plan) {
    for entry in &plan.entries {
        let seq = queue.running.iter_mut().find(|s| s.id == entry.id).unwrap();
        assert_eq!(seq.computed, entry.start);
        seq.computed += entry.rows;
        if entry.wants_logits {
            seq.tokens.push(NEXT);
        }
    }
}

fn ids(seqs: impl IntoIterator<Item = u64>) -> Vec<RequestId> {
    seqs.into_iter().map(RequestId).collect()
}

fn planned(plan: &Plan) -> Vec<(u64, usize)> {
    plan.entries.iter().map(|e| (e.id.0, e.rows)).collect()
}

/// Every block is free or in exactly one table, and each table covers its request's work.
fn check_blocks(queue: &Queue, alloc: &BlockAllocator, plan: &Plan) {
    let mut held: Vec<u32> = queue
        .running
        .iter()
        .chain(&queue.waiting)
        .flat_map(|s| s.table.blocks().iter().copied())
        .collect();
    let in_tables = held.len();
    held.sort_unstable();
    held.dedup();
    assert_eq!(held.len(), in_tables, "a block is in two tables");
    assert_eq!(
        in_tables as u32 + alloc.free_blocks(),
        alloc.total_blocks(),
        "a block is lost"
    );
    for seq in &queue.waiting {
        assert!(
            seq.table.blocks().is_empty(),
            "a waiting request holds blocks"
        );
        assert_eq!(seq.computed, 0);
    }
    for entry in &plan.entries {
        let seq = queue.running.iter().find(|s| s.id == entry.id).unwrap();
        assert_eq!(
            seq.table.blocks().len(),
            blocks_for(entry.start + entry.rows),
            "blocks are allocated for exactly the rows computed"
        );
    }
}

#[test]
fn defaults_are_the_approved_ones() {
    let config = EngineConfig::default();
    assert_eq!(config.max_running, 8);
    assert_eq!(config.step_rows, 2048);
    assert_eq!(config.prefill_cap, 512);
    assert_eq!(config.control_capacity, 64);
    assert_eq!(config.block_limit, None);
    assert!(config.check().is_ok());
    let zero = EngineConfig {
        prefill_cap: 0,
        ..EngineConfig::default()
    };
    assert!(zero.check().is_err());
    let too_many = EngineConfig {
        max_running: 65,
        ..EngineConfig::default()
    };
    assert!(
        too_many.check().is_err(),
        "every running request may want logits"
    );
}

#[test]
fn config_prompt_rows_alone_default() {
    let config = EngineConfig::default();
    assert_eq!(config.prompt_rows_alone, 4096);
    assert!(config.prompt_rows_alone >= config.step_rows);
    assert_eq!(config.model_rows(), config.prompt_rows_alone);
    assert!(config.check().is_ok());
    for alone in [2048, 4096, 8192] {
        let config = EngineConfig {
            prompt_rows_alone: alone,
            ..EngineConfig::default()
        };
        assert!(config.check().is_ok(), "{alone}");
        assert_eq!(config.model_rows(), alone);
    }
    // A budget the default is a multiple of takes it; any other keeps one budget.
    assert_eq!(EngineConfig::prompt_rows_alone_for(2048), 4096);
    assert_eq!(EngineConfig::prompt_rows_alone_for(1024), 4096);
    assert_eq!(EngineConfig::prompt_rows_alone_for(4096), 4096);
    assert_eq!(EngineConfig::prompt_rows_alone_for(40_960), 40_960);
    assert_eq!(EngineConfig::prompt_rows_alone_for(3000), 3000);
}

#[test]
fn config_prompt_rows_alone_refuses_not_multiple() {
    for alone in [1024, 3072, 6000] {
        let config = EngineConfig {
            prompt_rows_alone: alone,
            ..EngineConfig::default()
        };
        assert_eq!(
            config.check(),
            Err(ConfigError::PromptRowsAlone {
                prompt_rows_alone: alone,
                step_rows: 2048,
                max: MAX_PROMPT_ROWS_ALONE
            }),
            "{alone}"
        );
    }
    let zero = EngineConfig {
        prompt_rows_alone: 0,
        ..EngineConfig::default()
    };
    assert!(zero.check().is_err());
}

#[test]
fn config_prompt_rows_alone_refuses_above_8192() {
    let config = EngineConfig {
        prompt_rows_alone: 16_384,
        ..EngineConfig::default()
    };
    assert!(matches!(
        config.check(),
        Err(ConfigError::PromptRowsAlone {
            prompt_rows_alone: 16_384,
            ..
        })
    ));
    // A step budget above the bound keeps one budget (the chat's whole-context step).
    let whole = EngineConfig {
        max_running: 1,
        step_rows: 40_960,
        prefill_cap: 40_960,
        prompt_rows_alone: 40_960,
        ..EngineConfig::default()
    };
    assert!(whole.check().is_ok());
}

/// Review Focus 1: a request alone gets the large chunk; a second request arriving mid-prompt
/// brings the next step back to `step_rows` (its chunk then 0.8.0's), and once both run, the
/// prompt's chunks are capped at `prefill_cap`.
#[test]
fn scheduler_chunk_alone_vs_mixed() {
    let large = EngineConfig {
        prompt_rows_alone: 8192,
        ..EngineConfig::default()
    };
    let old = EngineConfig {
        prompt_rows_alone: 2048,
        ..EngineConfig::default()
    };
    let mut alloc = BlockAllocator::new(4096);
    let mut queue = Queue::new();
    queue.push_waiting(prompt(0, 32_000));
    // Alone from admission: 8,192 rows, twice.
    for start in [0, 8192] {
        let plan = schedule(&mut queue, &mut alloc, &large);
        assert_eq!(planned(&plan), vec![(0, 8192)]);
        assert_eq!(plan.entries[0].start, start);
        check_blocks(&queue, &alloc, &plan);
        apply(&mut queue, &plan);
    }
    // A second request arrives: the next step is 0.8.0's (the same plan as with one budget).
    queue.push_waiting(prompt(1, 100));
    let (mut q_old, mut a_old) = (queue.clone(), alloc.clone());
    let plan = schedule(&mut queue, &mut alloc, &large);
    let plan_old = schedule(&mut q_old, &mut a_old, &old);
    assert_eq!(plan, plan_old);
    assert_eq!(planned(&plan), vec![(0, 2048)]);
    check_blocks(&queue, &alloc, &plan);
    apply(&mut queue, &plan);

    // Two running: the short one admitted with the long one, then the long prompt's chunks are
    // capped at 512 rows while the short one decodes.
    let mut alloc = BlockAllocator::new(4096);
    let mut queue = Queue::new();
    queue.push_waiting(prompt(1, 10));
    queue.push_waiting(prompt(0, 32_000));
    let plan = schedule(&mut queue, &mut alloc, &large);
    assert_eq!(planned(&plan), vec![(1, 10), (0, 512)]);
    apply(&mut queue, &plan);
    let plan = schedule(&mut queue, &mut alloc, &large);
    assert_eq!(planned(&plan), vec![(1, 1), (0, 512)]);
    apply(&mut queue, &plan);
    // The short one leaves: alone again, the large chunk comes back.
    let done = queue.running.iter().position(|s| s.id.0 == 1).unwrap();
    let mut seq = queue.running.remove(done);
    seq.release(&mut alloc).unwrap();
    let plan = schedule(&mut queue, &mut alloc, &large);
    assert_eq!(planned(&plan), vec![(0, 8192)]);
    // The last chunk is the prompt's rest.
    apply(&mut queue, &plan);
    let left = 32_000 - 1024 - 8192;
    let mut rows = Vec::new();
    loop {
        let plan = schedule(&mut queue, &mut alloc, &large);
        let (id, n) = planned(&plan)[0];
        assert_eq!(id, 0);
        rows.push(n);
        let last = plan.entries[0].wants_logits;
        apply(&mut queue, &plan);
        if last {
            break;
        }
    }
    assert_eq!(rows.iter().sum::<usize>(), left);
    assert_eq!(rows, vec![8192, 8192, left - 16_384]);
}

/// The verify step's 16 rows bound one request's logit rows, not the running requests: 64 run
/// (a step of more than 16 logit rows takes the device's choice too, one block a row).
#[test]
fn max_running_64_is_still_accepted() {
    let config = EngineConfig {
        max_running: 64,
        step_rows: 2048,
        prompt_rows_alone: 2048,
        ..EngineConfig::default()
    };
    assert!(config.check().is_ok());
}

#[test]
fn decoding_rows_come_first() {
    let mut alloc = BlockAllocator::new(64);
    let mut queue = Queue::new();
    // P was admitted first and is still prefilling; D1 and D2 decode.
    let mut p = prompt(0, 100);
    p.table.extend(alloc.allocate(2).unwrap());
    p.computed = 32;
    queue.running.push(p);
    queue.running.push(decoding(1, 5, 3, &mut alloc));
    queue.running.push(decoding(2, 20, 1, &mut alloc));
    let plan = schedule(&mut queue, &mut alloc, &EngineConfig::default());
    assert_eq!(planned(&plan), vec![(1, 1), (2, 1), (0, 68)]);
    let batch = build_batch(&queue, &plan).unwrap();
    let kinds: Vec<RowKind> = batch.rows().iter().map(|r| r.kind).collect();
    assert_eq!(&kinds[..2], &[RowKind::Decode, RowKind::Decode]);
    assert!(kinds[2..].iter().all(|&k| k == RowKind::Prompt));
    // Logit rows in plan order: D1's row, D2's row, P's last row.
    assert_eq!(batch.logit_rows(), &[0, 1, 69]);
}

#[test]
fn chunk_capped_while_others_run() {
    let mut alloc = BlockAllocator::new(1024);
    let mut queue = Queue::new();
    queue.running.push(decoding(0, 10, 2, &mut alloc));
    queue.push_waiting(prompt(1, 4000));
    let config = EngineConfig::default();
    let plan = schedule(&mut queue, &mut alloc, &config);
    assert_eq!(planned(&plan), vec![(0, 1), (1, 512)]);
    assert!(!plan.entries[1].wants_logits);
    apply(&mut queue, &plan);
    // Running now, B still gets capped chunks while A runs.
    let plan = schedule(&mut queue, &mut alloc, &config);
    assert_eq!(planned(&plan), vec![(0, 1), (1, 512)]);
    assert_eq!(plan.entries[1].start, 512);
}

#[test]
fn lone_prompt_takes_the_whole_budget() {
    let mut alloc = BlockAllocator::new(256);
    let mut queue = Queue::new();
    queue.push_waiting(prompt(1, 4000));
    let config = EngineConfig {
        // 0.8.0's lone budget (W2's larger chunk: scheduler_chunk_alone_vs_mixed).
        prompt_rows_alone: 2048,
        ..EngineConfig::default()
    };
    let plan = schedule(&mut queue, &mut alloc, &config);
    assert_eq!(planned(&plan), vec![(1, 2048)]);
    assert!(!plan.entries[0].wants_logits);
    apply(&mut queue, &plan);
    let plan = schedule(&mut queue, &mut alloc, &config);
    assert_eq!(planned(&plan), vec![(1, 1952)]);
    assert_eq!(plan.entries[0].start, 2048);
    assert!(plan.entries[0].wants_logits);
    check_blocks(&queue, &alloc, &plan);
}

#[test]
fn fcfs_up_to_max_running() {
    let mut alloc = BlockAllocator::new(64);
    let mut queue = Queue::new();
    for id in 0..10 {
        queue.push_waiting(prompt(id, 10));
    }
    let plan = schedule(&mut queue, &mut alloc, &EngineConfig::default());
    let running: Vec<RequestId> = queue.running.iter().map(|s| s.id).collect();
    let waiting: Vec<RequestId> = queue.waiting.iter().map(|s| s.id).collect();
    assert_eq!(running, ids(0..8));
    assert_eq!(waiting, ids(8..10));
    assert_eq!(
        planned(&plan),
        (0..8).map(|id| (id, 10)).collect::<Vec<_>>()
    );
    assert!(plan.entries.iter().all(|e| e.wants_logits));
}

#[test]
fn blocks_on_demand() {
    let mut alloc = BlockAllocator::new(8);
    let mut queue = Queue::new();
    let mut seq = prompt(0, 17);
    seq.table.extend(alloc.allocate(1).unwrap());
    seq.computed = 15;
    queue.running.push(seq);
    let free = alloc.free_blocks();
    let plan = schedule(&mut queue, &mut alloc, &EngineConfig::default());
    assert_eq!(planned(&plan), vec![(0, 2)]);
    assert_eq!(free - alloc.free_blocks(), 1, "exactly one new block");
    assert_eq!(queue.running[0].table.blocks().len(), 2);
    check_blocks(&queue, &alloc, &plan);
}

/// A, B, C decode on a pool with no free block left; A's next token starts a new block.
fn exhausted_pool() -> (Queue, BlockAllocator) {
    let mut alloc = BlockAllocator::new(5);
    let mut queue = Queue::new();
    // A: 17 tokens, 16 computed: one block, needs a second.
    queue.running.push(decoding(0, 10, 7, &mut alloc));
    // B: 10 tokens, 9 computed: one block, room left in it.
    queue.running.push(decoding(1, 8, 2, &mut alloc));
    // C: 40 tokens, 39 computed: three blocks; 5 of its tokens were generated.
    queue.running.push(decoding(2, 35, 5, &mut alloc));
    assert_eq!(alloc.free_blocks(), 0);
    (queue, alloc)
}

#[test]
fn preempts_last_admitted() {
    let (mut queue, mut alloc) = exhausted_pool();
    queue.push_waiting(prompt(3, 4));
    let c_tokens = queue.running[2].tokens.clone();
    let plan = schedule(&mut queue, &mut alloc, &EngineConfig::default());
    assert_eq!(plan.preempted, ids([2]));
    assert_eq!(planned(&plan), vec![(0, 1), (1, 1)]);
    let running: Vec<RequestId> = queue.running.iter().map(|s| s.id).collect();
    assert_eq!(running, ids([0, 1]));
    // C: blocks freed (three, one now A's), nothing computed, generated tokens kept, at the front.
    let c = &queue.waiting[0];
    assert_eq!(c.id, RequestId(2));
    assert_eq!(c.computed, 0);
    assert!(c.table.blocks().is_empty());
    assert_eq!(c.tokens, c_tokens);
    assert_eq!(c.prompt_len, 35);
    assert_eq!(queue.waiting[1].id, RequestId(3));
    assert_eq!(alloc.free_blocks(), 2);
    check_blocks(&queue, &alloc, &plan);
}

#[test]
fn preemption_takes_back_the_victims_rows() {
    // The victim was already planned this step (it decodes, the requester prefills after it).
    let mut alloc = BlockAllocator::new(3);
    let mut queue = Queue::new();
    let mut a = prompt(0, 40);
    a.table.extend(alloc.allocate(1).unwrap());
    a.computed = 16;
    queue.running.push(a);
    queue.running.push(decoding(1, 20, 1, &mut alloc));
    assert_eq!(alloc.free_blocks(), 0);
    let plan = schedule(&mut queue, &mut alloc, &EngineConfig::default());
    // B's row was planned, then B was preempted for A's chunk: its entry is gone.
    assert_eq!(plan.preempted, ids([1]));
    assert_eq!(planned(&plan), vec![(0, 24)]);
    check_blocks(&queue, &alloc, &plan);
}

#[test]
fn requester_preempts_itself_when_last() {
    // A was admitted last and has nobody after it: it is the one preempted.
    let mut alloc = BlockAllocator::new(2);
    let mut queue = Queue::new();
    queue.running.push(decoding(0, 5, 1, &mut alloc));
    queue.running.push(decoding(1, 10, 7, &mut alloc));
    assert_eq!(alloc.free_blocks(), 0);
    let plan = schedule(&mut queue, &mut alloc, &EngineConfig::default());
    assert_eq!(plan.preempted, ids([1]));
    assert_eq!(planned(&plan), vec![(0, 1)]);
    assert_eq!(queue.waiting[0].id, RequestId(1));
    check_blocks(&queue, &alloc, &plan);
}

#[test]
fn a_preempting_step_admits_nobody() {
    // A needs a block; B (two blocks) is preempted. B's first 16-row chunk would fit in the block
    // left over, but it is not readmitted in the step that preempted it.
    let mut alloc = BlockAllocator::new(3);
    let mut queue = Queue::new();
    queue.running.push(decoding(0, 10, 7, &mut alloc));
    queue.running.push(decoding(1, 20, 1, &mut alloc));
    let config = EngineConfig {
        prefill_cap: 16,
        ..EngineConfig::default()
    };
    let plan = schedule(&mut queue, &mut alloc, &config);
    assert_eq!(plan.preempted, ids([1]));
    assert_eq!(planned(&plan), vec![(0, 1)]);
    assert_eq!(alloc.free_blocks(), 1);
    apply(&mut queue, &plan);
    // The next step readmits it, its chunk capped while A runs.
    let plan = schedule(&mut queue, &mut alloc, &config);
    assert!(plan.preempted.is_empty());
    assert_eq!(planned(&plan), vec![(0, 1), (1, 16)]);
    check_blocks(&queue, &alloc, &plan);
}

#[test]
fn a_lone_request_past_the_pool_never_fits() {
    // Two blocks (32 tokens); the request breaks the contract and grows past them.
    let mut alloc = BlockAllocator::new(2);
    let mut queue = Queue::new();
    queue.push_waiting(prompt(0, 20));
    let config = EngineConfig::default();
    for _ in 0..100 {
        let plan = schedule(&mut queue, &mut alloc, &config);
        if !plan.never_fits.is_empty() {
            assert_eq!(plan.never_fits, ids([0]));
            assert!(plan.entries.is_empty());
            assert!(plan.preempted.is_empty(), "not preempted to come back");
            assert!(queue.is_empty(), "out of the queue");
            assert_eq!(alloc.free_blocks(), 2, "its blocks released");
            return;
        }
        assert!(plan.preempted.is_empty());
        apply(&mut queue, &plan);
    }
    panic!("the request looped instead of being reported");
}

#[test]
fn resumed_rows_keep_decode_kind() {
    let (mut queue, mut alloc) = exhausted_pool();
    let plan = schedule(&mut queue, &mut alloc, &EngineConfig::default());
    assert_eq!(plan.preempted, ids([2]));
    // A and B finish; their blocks go back from their own tables.
    for id in [0, 1] {
        let mut seq = queue.remove(RequestId(id)).unwrap();
        seq.release(&mut alloc).unwrap();
    }
    assert_eq!(alloc.free_blocks(), 5);
    let plan = schedule(&mut queue, &mut alloc, &EngineConfig::default());
    assert_eq!(planned(&plan), vec![(2, 40)]);
    assert!(plan.entries[0].wants_logits);
    let batch = build_batch(&queue, &plan).unwrap();
    let kinds: Vec<RowKind> = batch.rows().iter().map(|r| r.kind).collect();
    assert!(kinds[..35].iter().all(|&k| k == RowKind::Prompt));
    assert!(kinds[35..].iter().all(|&k| k == RowKind::Decode));
    assert_eq!(batch.logit_rows(), &[39]);
    let positions: Vec<u32> = batch.rows().iter().map(|r| r.position).collect();
    assert_eq!(positions, (0..40).collect::<Vec<u32>>());
}

#[test]
fn admission_waits_for_blocks() {
    let mut alloc = BlockAllocator::new(4);
    let mut queue = Queue::new();
    // A holds three blocks, one is free; B's first chunk needs two.
    queue.running.push(decoding(0, 40, 2, &mut alloc));
    queue.push_waiting(prompt(1, 20));
    queue.push_waiting(prompt(2, 1));
    let a_blocks = queue.running[0].table.blocks().to_vec();
    let plan = schedule(&mut queue, &mut alloc, &EngineConfig::default());
    assert_eq!(planned(&plan), vec![(0, 1)]);
    assert!(plan.preempted.is_empty());
    // B waits; C, behind it, is not admitted ahead of it.
    let waiting: Vec<RequestId> = queue.waiting.iter().map(|s| s.id).collect();
    assert_eq!(waiting, ids([1, 2]));
    assert_eq!(queue.running[0].table.blocks(), &a_blocks[..]);
    check_blocks(&queue, &alloc, &plan);
}

#[test]
fn lone_request_always_progresses() {
    let context = 32_768;
    let mut alloc = BlockAllocator::new((context / BLOCK_SIZE) as u32);
    let mut queue = Queue::new();
    queue.push_waiting(prompt(0, 3000));
    let config = EngineConfig {
        // 0.8.0's lone budget (W2's larger chunk: scheduler_chunk_alone_vs_mixed).
        prompt_rows_alone: 2048,
        ..EngineConfig::default()
    };
    let mut steps = 0;
    loop {
        let plan = schedule(&mut queue, &mut alloc, &config);
        assert!(plan.preempted.is_empty(), "preempted while alone");
        assert_eq!(plan.entries.len(), 1, "no progress at step {steps}");
        let entry = plan.entries[0];
        apply(&mut queue, &plan);
        steps += 1;
        // The engine stops when the next position would be the context cap.
        if entry.start + entry.rows == context {
            break;
        }
    }
    assert_eq!(
        alloc.free_blocks(),
        0,
        "the whole pool is in use at the cap"
    );
    // Two prefill chunks, then one step per generated token.
    assert_eq!(steps, 2 + (context - 3000));
}

/// splitmix64: a small deterministic generator for the random queues.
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

/// A random configuration, pool and set of requests (each fits the pool alone), with the number
/// of positions each request computes before it finishes.
fn random_setup(seed: u64) -> (EngineConfig, BlockAllocator, Queue, Vec<usize>) {
    let mut rng = Rng(seed);
    let max_running = rng.range(1, 10);
    let step_rows = rng.range(max_running, 300);
    let config = EngineConfig {
        max_running,
        step_rows,
        // A cap above the budget is refused by `EngineConfig::check`; the same draws, clamped.
        prefill_cap: rng.range(1, 200).min(step_rows),
        // 0.9.0 W2: one, two or three budgets for a request alone, from the seed (the draws
        // stay those of 0.8.0's setups).
        prompt_rows_alone: step_rows * (1 + (seed % 3) as usize),
        ..EngineConfig::default()
    };
    let blocks = rng.range(1, 40);
    let pool_tokens = blocks * BLOCK_SIZE;
    let alloc = BlockAllocator::new(blocks as u32);
    let mut queue = Queue::new();
    let mut lengths = Vec::new();
    for id in 0..rng.range(1, 12) {
        let len = rng.range(1, pool_tokens.min(400));
        // A request finishes once `len + generate` positions are computed: at most the pool.
        let generate = rng.range(0, (pool_tokens - len).min(30));
        queue.push_waiting(prompt(id as u64, len));
        lengths.push(len + generate);
    }
    (config, alloc, queue, lengths)
}

/// Runs a random setup to the end: every step within budget and consistent, every request
/// finished (none refused, none stuck), and returns the plans.
fn drain(seed: u64) -> Vec<Plan> {
    let (config, mut alloc, mut queue, lengths) = random_setup(seed);
    let mut plans = Vec::new();
    while !(queue.running.is_empty() && queue.waiting.is_empty()) {
        let before: Vec<RequestId> = queue.running.iter().map(|s| s.id).collect();
        let alone = queue.running.len() + queue.waiting.len() == 1;
        let plan = schedule(&mut queue, &mut alloc, &config);
        let rows: usize = plan.entries.iter().map(|e| e.rows).sum();
        // The larger budget only for a request alone (0.9.0 W2).
        let budget = if alone {
            config.model_rows()
        } else {
            config.step_rows
        };
        assert!(rows <= budget, "seed {seed}: {rows} rows");
        // Every victim was the last admitted at the time: they come off the end, in order.
        assert!(
            plan.never_fits.is_empty(),
            "seed {seed}: every request fits alone"
        );
        let last_admitted: Vec<RequestId> = before.iter().rev().copied().collect();
        assert_eq!(
            plan.preempted[..],
            last_admitted[..plan.preempted.len()],
            "seed {seed}"
        );
        // A chunk past the cap only for a request alone when planned: the first entry, the
        // first running request.
        for (i, entry) in plan.entries.iter().enumerate() {
            if entry.rows > config.prefill_cap {
                assert_eq!(i, 0, "seed {seed}: chunk of {} rows", entry.rows);
                assert_eq!(entry.id, queue.running[0].id, "seed {seed}");
            }
        }
        assert!(queue.running.len() <= config.max_running, "seed {seed}");
        check_blocks(&queue, &alloc, &plan);
        if !plan.entries.is_empty() {
            build_batch(&queue, &plan).unwrap();
        }
        apply(&mut queue, &plan);
        // A request that reached its length finishes: removed, its blocks released.
        let done: Vec<RequestId> = queue
            .running
            .iter()
            .filter(|s| s.tokens.len() > lengths[s.id.0 as usize])
            .map(|s| s.id)
            .collect();
        for id in done {
            let mut seq = queue.remove(id).unwrap();
            seq.release(&mut alloc).unwrap();
        }
        plans.push(plan);
        assert!(plans.len() < 100_000, "seed {seed}: no end in sight");
    }
    assert_eq!(alloc.free_blocks(), alloc.total_blocks(), "seed {seed}");
    plans
}

#[test]
fn budget_is_never_exceeded() {
    let mut preemptions = 0;
    let mut idle_steps = 0;
    for seed in 0..1000 {
        for plan in drain(seed) {
            preemptions += plan.preempted.len();
            idle_steps += usize::from(plan.entries.is_empty());
        }
    }
    // The random queues do reach the pool's limits.
    assert!(preemptions > 100, "{preemptions} preemptions");
    assert!(idle_steps == 0, "a step with work left planned nothing");
}

#[test]
fn same_queue_same_plan() {
    for seed in 0..50 {
        assert_eq!(drain(seed), drain(seed), "seed {seed}");
    }
}

#[test]
fn remove_finds_waiting_and_running() {
    let mut alloc = BlockAllocator::new(8);
    let mut queue = Queue::new();
    queue.running.push(decoding(0, 20, 1, &mut alloc));
    queue.push_waiting(prompt(1, 3));
    assert_eq!(queue.remove(RequestId(1)).unwrap().id, RequestId(1));
    let mut running = queue.remove(RequestId(0)).unwrap();
    assert!(queue.remove(RequestId(0)).is_none());
    assert_eq!(alloc.free_blocks(), 6);
    running.release(&mut alloc).unwrap();
    assert!(running.table.blocks().is_empty());
    assert_eq!(alloc.free_blocks(), 8);
    // Releasing again is a no-op: the table is empty.
    running.release(&mut alloc).unwrap();
    assert_eq!(alloc.free_blocks(), 8);
}

#[test]
fn build_batch_refuses_an_unknown_request() {
    let mut alloc = BlockAllocator::new(8);
    let mut queue = Queue::new();
    queue.push_waiting(prompt(0, 3));
    let plan = schedule(&mut queue, &mut alloc, &EngineConfig::default());
    // A stale plan, past the request's tokens, is refused, not a panic.
    queue.running[0].tokens.truncate(2);
    assert!(matches!(
        build_batch(&queue, &plan),
        Err(BatchError::PastContext {
            position: 2,
            capacity: 2
        })
    ));
    let mut seq = queue.remove(RequestId(0)).unwrap();
    seq.release(&mut alloc).unwrap();
    assert!(matches!(
        build_batch(&queue, &plan),
        Err(BatchError::MissingTable { .. })
    ));
}

/// Review focus 4 (0.5.0): the padding blocks sit past the planned pool, and nothing that hands
/// out or names blocks ever reaches them. Random workloads under pressure (preemptions, the
/// pool's last block in use), with and without the prefix cache: every table of every step names
/// blocks below the allocator's total, a step holds at most `max_running` tables (what the step
/// inputs' table matrix is sized for), the pool's invariants hold, and every decode step padded
/// to its bucket keeps its real tables and puts its padding rows on the two blocks past the pool.
#[test]
fn padding_blocks_are_outside_the_allocator() {
    let (mut padded_steps, mut preemptions, mut last_block_used) = (0, 0, 0);
    for seed in 0..400 {
        let (config, alloc, mut queue, lengths) = random_setup(seed);
        let total = alloc.total_blocks();
        let mut alloc = if seed % 2 == 0 {
            alloc
        } else {
            let root = BlockHash::root(&RootParts {
                checkpoint: "test/padding@0",
                rope: "plain",
                dtype: "bf16",
                precision: "attention_p=bf16",
                route: "tc (nvfp4)",
                reproducible: false,
            });
            BlockAllocator::with_prefix_cache(total, root)
        };
        let padding = PaddingBlocks { first_block: total };
        // The session such an engine runs on: its step inputs hold `step_rows` rows and
        // `max_running` tables at the stride of the context cap (here the whole pool).
        let pool_tokens = total as usize * BLOCK_SIZE;
        let session = SessionOptions {
            context: pool_tokens,
            kv_tokens: pool_tokens,
            step_rows: config.model_rows(),
            max_running: config.max_running,
            reserve: 0,
            reproducible: false,
            precision: PrecisionConfig::default(),
            launch: torclm_engine::launch::LaunchOptions::default(),
        };
        let geometry = session.step_geometry();
        let stride = StepInputs::table_stride(geometry.max_model_len);
        let fits = |batch: &torclm_model::StepBatch| {
            let layout = BatchLayout::of(batch, pool_tokens, stride).unwrap();
            StepInputs::check(geometry, &layout, batch.logit_rows().len())
        };
        let mut steps = 0;
        while !(queue.running.is_empty() && queue.waiting.is_empty()) {
            let plan = schedule(&mut queue, &mut alloc, &config);
            preemptions += plan.preempted.len();
            alloc.check().unwrap();
            if !plan.entries.is_empty() {
                let batch = build_batch(&queue, &plan).unwrap();
                let Tables::Explicit(tables) = batch.tables() else {
                    panic!("seed {seed}: the engine's steps carry explicit tables")
                };
                assert!(tables.len() <= config.max_running, "seed {seed}");
                for &block in tables.iter().flat_map(|t| &t.blocks) {
                    assert!(block < total, "seed {seed}: block {block} of {total}");
                    last_block_used += usize::from(block == total - 1);
                }
                assert!(
                    fits(&batch).is_ok(),
                    "seed {seed}: a step past the step inputs"
                );
                let rows = batch.rows().len();
                let decode_only = batch.rows().iter().all(|r| r.kind == RowKind::Decode);
                if let (true, Some(bucket)) = (decode_only, row_bucket(rows, config.max_running)) {
                    let padded = pad_decode_batch(&batch, bucket, padding).unwrap();
                    assert_eq!(padded.rows().len(), bucket);
                    assert_eq!(padded.check_fits(total as usize * BLOCK_SIZE), Ok(()));
                    assert!(
                        fits(&padded).is_ok(),
                        "seed {seed}: {rows} rows padded to {bucket} past the step inputs \
                         (max_running {}, step_rows {})",
                        config.max_running,
                        config.step_rows
                    );
                    let Tables::Explicit(padded_tables) = padded.tables() else {
                        panic!("seed {seed}: padded tables are explicit")
                    };
                    let (real, pad) = padded_tables.split_at(tables.len());
                    assert_eq!(real, &tables[..], "seed {seed}");
                    if bucket > rows {
                        assert_eq!(pad.len(), 1);
                        assert_eq!(pad[0].request, PADDING_REQUEST);
                        assert_eq!(pad[0].blocks, vec![total, total + 1]);
                        padded_steps += 1;
                    }
                }
            }
            apply(&mut queue, &plan);
            let done: Vec<RequestId> = queue
                .running
                .iter()
                .filter(|s| s.tokens.len() > lengths[s.id.0 as usize])
                .map(|s| s.id)
                .collect();
            for id in done {
                let mut seq = queue.remove(id).unwrap();
                seq.release(&mut alloc).unwrap();
            }
            alloc.check().unwrap();
            assert_eq!(alloc.total_blocks(), total, "seed {seed}");
            steps += 1;
            assert!(steps < 100_000, "seed {seed}: no end in sight");
        }
    }
    // The workloads do reach the pool's limits and pad steps.
    assert!(preemptions > 20, "{preemptions} preemptions");
    assert!(last_block_used > 0);
    assert!(padded_steps > 100, "{padded_steps} padded steps");
}

/// A decoding request that speculates, holding `drafts` for the next step.
fn speculating(id: u64, drafts: &[u32], alloc: &mut BlockAllocator) -> Seq {
    let mut seq = decoding(id, 20, 2, alloc);
    seq.speculates = true;
    seq.drafts = drafts.to_vec();
    seq
}

/// What the engine does after a step with verify entries: each keeps its last token only (every
/// draft rejected) and appends one id; drafts are cleared, as the engine clears them.
fn apply_rejecting(queue: &mut Queue, plan: &Plan) {
    for entry in &plan.entries {
        let seq = queue.running.iter_mut().find(|s| s.id == entry.id).unwrap();
        assert_eq!(seq.computed, entry.start);
        seq.computed += entry.rows - entry.drafts;
        if entry.wants_logits {
            seq.tokens.push(NEXT);
        }
    }
    for seq in &mut queue.running {
        seq.drafts.clear();
    }
}

#[test]
fn drafts_never_wait_on_another_request() {
    let mut alloc = BlockAllocator::new(256);
    let mut queue = Queue::new();
    let config = EngineConfig::default();
    // Three speculating decoders (one without drafts this step), one plain decoder, and a long
    // prompt waiting.
    queue.running.push(speculating(1, &[4, 5, 6], &mut alloc));
    queue.running.push(speculating(2, &[], &mut alloc));
    queue.running.push(decoding(3, 9, 1, &mut alloc));
    queue.running.push(speculating(4, &[8], &mut alloc));
    queue.push_waiting(prompt(5, 700));
    // A decode step: every speculating request verifies its own drafts in it, whatever the others
    // hold; no chunk, no admission.
    let plan = schedule(&mut queue, &mut alloc, &config);
    assert_eq!(planned(&plan), vec![(1, 4), (2, 1), (3, 1), (4, 2)]);
    assert_eq!(
        plan.entries.iter().map(|e| e.drafts).collect::<Vec<_>>(),
        [3, 0, 0, 1]
    );
    assert_eq!(queue.waiting.len(), 1);
    let batch = build_batch(&queue, &plan).unwrap();
    assert!(batch.rows().iter().all(|r| r.kind == RowKind::Decode));
    assert_eq!(batch.logit_rows(), &[0, 1, 2, 3, 4, 5, 6, 7]);
    check_blocks(&queue, &alloc, &plan);
    apply_rejecting(&mut queue, &plan);
    // The chunks' turn: the admission and the plain decoder; the speculating decoders sit out.
    queue.running[0].drafts = vec![9];
    let plan = schedule(&mut queue, &mut alloc, &config);
    assert_eq!(planned(&plan), vec![(3, 1), (5, 512)]);
    check_blocks(&queue, &alloc, &plan);
    apply_rejecting(&mut queue, &plan);
    // Then decoding again (request 5 is still prefilling: it waits for the next chunk step).
    queue.running[0].drafts = vec![9, 9];
    let plan = schedule(&mut queue, &mut alloc, &config);
    assert_eq!(planned(&plan), vec![(1, 3), (2, 1), (3, 1), (4, 1)]);
    apply_rejecting(&mut queue, &plan);
    let plan = schedule(&mut queue, &mut alloc, &config);
    assert_eq!(planned(&plan), vec![(3, 1), (5, 188)]);
    apply_rejecting(&mut queue, &plan);
    // No chunk work left: decode steps only.
    for _ in 0..3 {
        let plan = schedule(&mut queue, &mut alloc, &config);
        assert_eq!(planned(&plan), vec![(1, 1), (2, 1), (3, 1), (4, 1), (5, 1)]);
        apply_rejecting(&mut queue, &plan);
    }
}

#[test]
fn a_blocked_chunk_turn_lets_the_decoders_run() {
    // Two blocks: the decoder holds them; the waiting prompt cannot be admitted.
    let mut alloc = BlockAllocator::new(2);
    let mut queue = Queue::new();
    queue.running.push(speculating(1, &[3], &mut alloc));
    queue.push_waiting(prompt(2, 40));
    let config = EngineConfig::default();
    for _ in 0..4 {
        let plan = schedule(&mut queue, &mut alloc, &config);
        assert_eq!(planned(&plan)[0].0, 1, "{plan:?}");
        assert_eq!(queue.waiting.len(), 1);
        apply_rejecting(&mut queue, &plan);
        queue.running[0].drafts = vec![3];
    }
}

#[test]
fn a_speculating_prompt_mixes_as_before() {
    // A speculating request still prefilling is a chunk: with nobody speculating in decode, the
    // step is 0.6.0's, decoders and chunk together.
    let mut alloc = BlockAllocator::new(64);
    let mut queue = Queue::new();
    queue.running.push(decoding(1, 5, 3, &mut alloc));
    let mut p = prompt(2, 100);
    p.speculates = true;
    queue.push_waiting(p);
    let plan = schedule(&mut queue, &mut alloc, &EngineConfig::default());
    assert_eq!(planned(&plan), vec![(1, 1), (2, 100)]);
    assert!(!queue.chunk_turn);
}

/// A prefilling request with `computed` of its `len` prompt tokens in its blocks.
fn prefilling(id: u64, len: usize, computed: usize, alloc: &mut BlockAllocator) -> Seq {
    let mut seq = prompt(id, len);
    seq.computed = computed;
    seq.table
        .extend(alloc.allocate(blocks_for(computed) as u32).unwrap());
    seq
}

/// An exhausted pool, a speculating decoder needing a block and a multi-chunk prefill: whichever
/// was admitted last is preempted, and the other still runs in the same step (never an empty plan
/// beside a running request), for both admission orders and both turns.
#[test]
fn an_exhausted_pool_never_gives_an_empty_plan() {
    let config = EngineConfig {
        prefill_cap: 16,
        ..EngineConfig::default()
    };
    for spec_first in [true, false] {
        for chunk_turn in [false, true] {
            let mut alloc = BlockAllocator::new(8);
            let mut queue = Queue::new();
            // The decoder: 32 tokens computed (2 blocks), its next row needs a third.
            let mut d = speculating(1, &[5, 6], &mut alloc);
            d.tokens.truncate(20);
            d.tokens.extend(std::iter::repeat_n(NEXT, 13));
            d.computed = 32;
            // The prefill: 96 of 100 tokens computed, the rest of the pool.
            let free = alloc.free_blocks() as usize;
            let p = prefilling(2, 100, 16 * free, &mut alloc);
            assert_eq!(alloc.free_blocks(), 0);
            if spec_first {
                queue.running.push(d);
                queue.running.push(p);
            } else {
                queue.running.push(p);
                queue.running.push(d);
            }
            queue.chunk_turn = chunk_turn;
            let plan = schedule(&mut queue, &mut alloc, &config);
            assert!(
                !plan.entries.is_empty(),
                "spec first {spec_first}, chunk turn {chunk_turn}: {plan:?}"
            );
            assert_eq!(plan.preempted.len(), 1, "{plan:?}");
            let last = if spec_first { 2 } else { 1 };
            assert_eq!(plan.preempted[0].0, last);
            check_blocks(&queue, &alloc, &plan);
        }
    }
}

/// A step that preempts and then finds its last running request can never fit: nobody runs, so
/// the preempted request is admitted again in the same call, never an empty plan with a request
/// waiting (which the engine would take for a stuck queue).
#[test]
fn a_preemption_then_never_fits_still_admits() {
    let mut alloc = BlockAllocator::new(3);
    let mut queue = Queue::new();
    // A: 32 of a 100-token prompt computed (2 blocks); its next chunk needs 5 blocks of 3.
    queue.running.push(prefilling(1, 100, 32, &mut alloc));
    // B: decoding in its one block.
    queue.running.push(decoding(2, 5, 3, &mut alloc));
    assert_eq!(alloc.free_blocks(), 0);
    let plan = schedule(&mut queue, &mut alloc, &EngineConfig::default());
    assert_eq!(plan.preempted, ids([2]));
    assert_eq!(plan.never_fits, ids([1]));
    assert_eq!(planned(&plan), vec![(2, 8)], "{plan:?}");
    check_blocks(&queue, &alloc, &plan);
}
