//! The prefix cache in the scheduler and the engine: lookup at admission with the hit capped to
//! leave one token, admission counting a hit's blocks as taken, publication of prompt blocks
//! only, preemption leaving blocks cached, and, on the paged fake, warm runs equal to cold ones.

mod common;

use common::*;
use tokio::sync::mpsc;
use torclm_cache::{BlockAllocator, BlockHash, CacheSalt, RootParts};
use torclm_engine::testing::PagedFake;
use torclm_engine::{
    EngineConfig, EngineCore, Event, FinishReason, Plan, Queue, RequestOptions, Seq, Step,
    StepReport, schedule,
};
use torclm_model::{RequestId, Row, RowKind, SeqBlocks, StepBatch};

fn root() -> BlockHash {
    BlockHash::root(&RootParts {
        checkpoint: "test/fake@0",
        rope: "plain",
        dtype: "bf16",
        precision: "attention_p=bf16",
        route: "tc (nvfp4)",
        reproducible: false,
    })
}

/// A request whose prompt is `prefix` then `tail`.
fn seq(id: u64, prefix: &[u32], tail: &[u32]) -> Seq {
    Seq::new(RequestId(id), [prefix, tail].concat())
}

/// What the engine does after a step: rows computed, a token appended where logits were wanted,
/// completed prompt blocks published.
fn apply(queue: &mut Queue, alloc: &mut BlockAllocator, plan: &Plan) {
    for entry in &plan.entries {
        let seq = queue.running.iter_mut().find(|s| s.id == entry.id).unwrap();
        assert_eq!(seq.computed, entry.start);
        seq.computed += entry.rows;
        seq.publish(alloc).unwrap();
        if entry.wants_logits {
            seq.tokens.push(7);
        }
    }
}

/// Runs until every running request has computed its prompt (and chose one token).
fn prefill(queue: &mut Queue, alloc: &mut BlockAllocator, config: &EngineConfig) {
    while queue.running.iter().any(|s| s.computed < s.prompt_len) || !queue.waiting.is_empty() {
        let plan = schedule(queue, alloc, config);
        assert!(!plan.entries.is_empty(), "no progress");
        apply(queue, alloc, &plan);
    }
}

fn finish(queue: &mut Queue, alloc: &mut BlockAllocator, id: u64) {
    let mut seq = queue.remove(RequestId(id)).unwrap();
    seq.release(alloc).unwrap();
}

fn ids(n: impl IntoIterator<Item = u64>) -> Vec<RequestId> {
    n.into_iter().map(RequestId).collect()
}

#[test]
fn the_hit_leaves_one_token_to_compute() {
    let prompt: Vec<u32> = (0..32).collect();
    let config = EngineConfig::default();
    let mut alloc = BlockAllocator::with_prefix_cache(16, root());
    let mut queue = Queue::new();
    queue.push_waiting(seq(0, &prompt, &[]));
    prefill(&mut queue, &mut alloc, &config);
    finish(&mut queue, &mut alloc, 0);
    assert_eq!(alloc.cached_blocks(), 2);

    // The same 32 tokens: both blocks are cached, but the hit stops at one so token 31 is
    // computed (its logits choose the next token).
    queue.push_waiting(seq(1, &prompt, &[]));
    let plan = schedule(&mut queue, &mut alloc, &config);
    assert_eq!(plan.cached, vec![(RequestId(1), 16)]);
    assert_eq!((plan.entries[0].start, plan.entries[0].rows), (16, 16));
    assert_eq!(queue.running[0].cached_tokens, Some(16));
    finish(&mut queue, &mut alloc, 1);

    // 33 tokens sharing the 32: both blocks hit, one row to compute.
    queue.push_waiting(seq(2, &prompt, &[99]));
    let plan = schedule(&mut queue, &mut alloc, &config);
    assert_eq!(plan.cached, vec![(RequestId(2), 32)]);
    assert_eq!((plan.entries[0].start, plan.entries[0].rows), (32, 1));
    assert!(plan.entries[0].wants_logits);
    // The hit blocks lead the table; the new block follows.
    let table = queue.running[0].table.blocks().to_vec();
    assert_eq!(table.len(), 3);
    assert!(alloc.is_published(table[0]) && alloc.is_published(table[1]));
    assert!(!alloc.is_published(table[2]));
    assert_eq!(alloc.ref_count(table[0]), 1);
    alloc.check().unwrap();
}

#[test]
fn a_short_prompt_never_hits() {
    // A prompt of 16 tokens or fewer has nothing to reuse: its only block holds its last token.
    let config = EngineConfig::default();
    let mut alloc = BlockAllocator::with_prefix_cache(8, root());
    let mut queue = Queue::new();
    let prompt: Vec<u32> = (0..16).collect();
    for id in 0..2 {
        queue.push_waiting(seq(id, &prompt, &[]));
        let plan = schedule(&mut queue, &mut alloc, &config);
        assert!(plan.cached.is_empty());
        assert_eq!(plan.entries[0].rows, 16);
        apply(&mut queue, &mut alloc, &plan);
        finish(&mut queue, &mut alloc, id);
    }
}

#[test]
fn admission_counts_the_hit_blocks_as_taken() {
    // Four blocks. A's two prompt blocks are cached after it finished; B holds the other two.
    let prefix: Vec<u32> = (0..32).collect();
    let config = EngineConfig::default();
    let mut alloc = BlockAllocator::with_prefix_cache(4, root());
    let mut queue = Queue::new();
    queue.push_waiting(seq(0, &prefix, &[1]));
    prefill(&mut queue, &mut alloc, &config);
    finish(&mut queue, &mut alloc, 0);
    assert_eq!((alloc.cached_blocks(), alloc.free_blocks()), (2, 2));
    queue.push_waiting(seq(1, &(100..120).collect::<Vec<u32>>(), &[]));
    prefill(&mut queue, &mut alloc, &config);
    assert_eq!(alloc.available_blocks(), 2, "the two cached blocks");

    // C shares the 32-token prefix and needs one more block. Free + evictable is 2, but the
    // two cached blocks are C's hit: taking them leaves nothing for the new block. C waits;
    // B is not preempted (admission never preempts).
    queue.push_waiting(seq(2, &prefix, &[5, 6]));
    let plan = schedule(&mut queue, &mut alloc, &config);
    assert_eq!(
        plan.entries.iter().map(|e| e.id).collect::<Vec<_>>(),
        ids([1])
    );
    assert!(plan.cached.is_empty() && plan.preempted.is_empty());
    assert_eq!(queue.waiting[0].id, RequestId(2));
    assert_eq!(alloc.cached_blocks(), 2, "the hit was not taken");
    // B finishes: C is admitted with its hit, one row... and two (34 tokens, 32 hit).
    apply(&mut queue, &mut alloc, &plan);
    finish(&mut queue, &mut alloc, 1);
    let plan = schedule(&mut queue, &mut alloc, &config);
    assert_eq!(plan.cached, vec![(RequestId(2), 32)]);
    assert_eq!((plan.entries[0].start, plan.entries[0].rows), (32, 2));
    alloc.check().unwrap();
}

#[test]
fn only_prompt_rows_are_published() {
    // A 20-token prompt: block 0 is prompt rows; block 1 holds 4 prompt tokens, then generated
    // ones. Only block 0 is ever published, also once block 1 is full.
    let config = EngineConfig::default();
    let mut alloc = BlockAllocator::with_prefix_cache(8, root());
    let mut queue = Queue::new();
    queue.push_waiting(seq(0, &(0..20).collect::<Vec<u32>>(), &[]));
    for _ in 0..40 {
        let plan = schedule(&mut queue, &mut alloc, &config);
        apply(&mut queue, &mut alloc, &plan);
    }
    let table = queue.running[0].table.blocks().to_vec();
    assert_eq!(queue.running[0].computed, 59);
    assert_eq!(table.len(), 4);
    let named: Vec<bool> = table.iter().map(|&b| alloc.is_published(b)).collect();
    assert_eq!(named, vec![true, false, false, false]);
    assert_eq!(queue.running[0].published, 1);
    finish(&mut queue, &mut alloc, 0);
    assert_eq!((alloc.cached_blocks(), alloc.free_blocks()), (1, 7));
}

#[test]
fn a_preempted_request_finds_its_prompt_again() {
    // Four blocks, chunks of 16 while two run. B (15 tokens) is admitted first, then A (40
    // tokens, three blocks). At step 3 B's growth takes the last free block and A, the last
    // admitted, lacks its third: A is preempted, its two prompt blocks stay cached. It waits
    // (its hit would leave nothing for its third block) until B finishes, then is readmitted
    // with both blocks hit.
    let config = EngineConfig {
        prefill_cap: 16,
        ..EngineConfig::default()
    };
    let mut alloc = BlockAllocator::with_prefix_cache(4, root());
    let mut queue = Queue::new();
    queue.push_waiting(seq(1, &(200..215).collect::<Vec<u32>>(), &[]));
    queue.push_waiting(seq(0, &(0..40).collect::<Vec<u32>>(), &[]));
    let mut preempted_at = None;
    for step in 1..100 {
        let plan = schedule(&mut queue, &mut alloc, &config);
        if plan.preempted == ids([0]) {
            preempted_at = Some(step);
            assert_eq!(
                alloc.cached_blocks(),
                2,
                "A's two prompt blocks stay cached"
            );
            assert_eq!(queue.waiting[0].computed, 0);
        }
        if let Some(&(id, tokens)) = plan.cached.first() {
            assert_eq!(preempted_at, Some(3));
            assert_eq!((id, tokens), (RequestId(0), 32));
            assert_eq!((plan.entries[0].start, plan.entries[0].rows), (32, 8));
            alloc.check().unwrap();
            return;
        }
        apply(&mut queue, &mut alloc, &plan);
        if queue
            .running
            .iter()
            .any(|s| s.id == RequestId(1) && s.tokens.len() >= 20)
        {
            finish(&mut queue, &mut alloc, 1);
        }
        alloc.check().unwrap();
    }
    panic!("A was not readmitted with a hit (preempted at {preempted_at:?})");
}

/// A shared system prefix of 48 tokens, then a different question each.
fn shared_prefix_requests(n: u32, len: usize) -> Vec<Vec<u32>> {
    let system: Vec<u32> = (0..48).map(|i| (i * 5 + 1) % VOCAB as u32).collect();
    (0..n)
        .map(|k| [&system[..], &prompt(len, k + 1)].concat())
        .collect()
}

fn cached_config(cfg: EngineConfig) -> EngineConfig {
    EngineConfig {
        prefix_cache: Some(root()),
        ..cfg
    }
}

#[test]
fn warm_equals_cold_on_fake() {
    // Warm runs on a small pool (evictions and preemptions), against each request alone on an
    // engine without the cache.
    let cfg = config(4, 16, 8);
    let prompts = shared_prefix_requests(5, 9);
    let requests: Vec<_> = prompts
        .iter()
        .enumerate()
        .map(|(i, p)| {
            let options = if i % 2 == 0 {
                greedy(Some(20))
            } else {
                sampled(Some(20), i as u64)
            };
            (p.clone(), options)
        })
        .collect();
    // Nine blocks: each request needs five alone, four running share three and need two more
    // each.
    let cold = solo(cfg.clone(), 128, 9, &requests);
    let mut warm = core(cached_config(cfg.clone()), 128, 9);
    // The first request alone warms the cache, then all of them together, then all again.
    let (first, _) = run(&mut warm, &requests[..1]);
    assert_eq!(first[0], cold[0]);
    for _ in 0..2 {
        let (replies, reports) = run_ids(&mut warm, &requests);
        assert_eq!(replies.iter().map(as_cold).collect::<Vec<_>>(), cold);
        let hits: usize = reports.iter().map(|r| r.cached.len()).sum();
        let preempted: usize = reports.iter().map(|r| r.preempted.len()).sum();
        assert!(hits >= 3, "{hits} hits");
        assert!(preempted >= 1, "no preemption");
    }
    assert_eq!(warm.model_mut().misreads(), 0);
    assert_eq!(warm.referenced_blocks(), 0);
    assert_eq!(
        warm.free_blocks() + warm.cached_blocks(),
        warm.total_blocks()
    );
    assert!(warm.cached_blocks() > 0);
}

/// `reply` with its end's `cached_tokens` set to 0: what a cold run of the same request ends with.
fn as_cold(reply: &Reply) -> Reply {
    let mut reply = reply.clone();
    if let Some(Event::Finished { cached_tokens, .. }) = reply.end.as_mut() {
        *cached_tokens = 0;
    }
    reply
}

/// [`run`], with request ids that do not collide with an earlier run on the same engine.
fn run_ids(
    core: &mut EngineCore<PagedFake>,
    requests: &[(Vec<u32>, RequestOptions)],
) -> (Vec<Reply>, Vec<StepReport>) {
    static NEXT: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(1000);
    let mut rxs = Vec::new();
    for (p, o) in requests {
        let id = NEXT.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
        let (tx, rx) = mpsc::unbounded_channel();
        core.submit(RequestId(id), p.clone(), o.clone(), tx)
            .unwrap();
        rxs.push(rx);
    }
    let reports = run_to_idle(core);
    let replies = rxs
        .iter_mut()
        .map(|rx| {
            let mut reply = Reply::default();
            drain(rx, &mut reply);
            reply
        })
        .collect();
    (replies, reports)
}

#[test]
fn the_same_prompt_twice_hits_all_but_its_last_token() {
    let cfg = cached_config(config(4, 64, 64));
    let p = prompt(50, 3);
    let mut c = core(cfg.clone(), 128, 16);
    let (once, reports) = run_ids(&mut c, &[(p.clone(), greedy(Some(5)))]);
    assert!(reports.iter().all(|r| r.cached.is_empty()), "a cold cache");
    let (twice, reports) = run_ids(&mut c, &[(p.clone(), greedy(Some(5)))]);
    assert_eq!(once, vec![as_cold(&twice[0])]);
    let hits: Vec<usize> = reports
        .iter()
        .flat_map(|r| &r.cached)
        .map(|h| h.1)
        .collect();
    // 50 tokens: three full blocks, all hit (48 < 50).
    assert_eq!(hits, vec![48]);
    assert_eq!(
        twice[0].end,
        Some(Event::Finished {
            reason: FinishReason::MaxTokens,
            prompt_tokens: 50,
            completion_tokens: 5,
            cached_tokens: 48,
            spec: None,
        })
    );
    assert_eq!(c.model_mut().misreads(), 0);
}

#[test]
fn a_cancel_keeps_the_prompt_cached() {
    let cfg = cached_config(config(4, 64, 64));
    let p = prompt(40, 1);
    let mut c = core(cfg.clone(), 128, 16);
    let (tx, mut rx) = mpsc::unbounded_channel();
    c.submit(RequestId(1), p.clone(), greedy(None), tx).unwrap();
    c.step().unwrap();
    c.cancel(RequestId(1));
    let mut reply = Reply::default();
    drain(&mut rx, &mut reply);
    assert_eq!(reply.end, finished(FinishReason::Cancelled, 40, 1));
    assert_eq!(c.referenced_blocks(), 0);
    assert_eq!(c.cached_blocks(), 2);
    let (_, reports) = run_ids(&mut c, &[(p, greedy(Some(2)))]);
    let hits: Vec<usize> = reports
        .iter()
        .flat_map(|r| &r.cached)
        .map(|h| h.1)
        .collect();
    assert_eq!(hits, vec![32]);
    assert_eq!(c.model_mut().misreads(), 0);
}

#[test]
fn the_fake_sees_a_prefix_computed_after_another_one() {
    // Request 1 writes positions 0..32 into blocks 0, 1. Request 2's prompt differs in block 0
    // but its table wrongly reuses request 1's block 1: its K and V were computed after another
    // prefix, and the fake counts the read.
    let mut fake = PagedFake::new(VOCAB, 64, 8, 64);
    let rows = |request: u64, tokens: &[u32], from: u32| -> Vec<Row> {
        tokens
            .iter()
            .enumerate()
            .map(|(i, &token)| Row {
                request: RequestId(request),
                position: from + i as u32,
                token,
                kind: RowKind::Prompt,
            })
            .collect()
    };
    let a: Vec<u32> = (0..32).map(|t| t % 7).collect();
    let mut b = a.clone();
    b[3] += 1;
    let table = |request: u64, blocks: &[u32]| SeqBlocks {
        request: RequestId(request),
        blocks: blocks.to_vec(),
    };
    let batch = StepBatch::with_tables(rows(1, &a, 0), vec![31], vec![table(1, &[0, 1])]).unwrap();
    fake.step(&batch).unwrap();
    assert_eq!(fake.misreads(), 0);
    // The same prefix through the shared blocks: read correctly.
    let mut a2 = a.clone();
    a2.push(4);
    let batch = StepBatch::with_tables(rows(3, &a2[32..], 32), vec![0], vec![table(3, &[0, 1, 3])])
        .unwrap();
    fake.step(&batch).unwrap();
    assert_eq!(fake.misreads(), 0);
    // Block 0 computed for B, block 1 borrowed from A: the read of block 1 is wrong.
    let batch = StepBatch::with_tables(rows(2, &b[..16], 0), vec![], vec![table(2, &[2])]).unwrap();
    fake.step(&batch).unwrap();
    let batch =
        StepBatch::with_tables(rows(2, &[9], 32), vec![0], vec![table(2, &[2, 1, 4])]).unwrap();
    fake.step(&batch).unwrap();
    assert!(
        fake.misreads() > 0,
        "a block computed after another prefix went unseen"
    );
}

#[test]
fn off_is_the_default() {
    assert_eq!(EngineConfig::default().prefix_cache, None);
    let mut c = core(config(4, 64, 64), 128, 16);
    let p = prompt(40, 1);
    run_ids(&mut c, &[(p.clone(), greedy(Some(2)))]);
    let (_, reports) = run_ids(&mut c, &[(p, greedy(Some(2)))]);
    assert!(reports.iter().all(|r| r.cached.is_empty()));
    assert_eq!(c.cached_blocks(), 0);
    assert_eq!(c.free_blocks(), c.total_blocks());
}

#[test]
fn the_first_token_and_the_end_say_what_the_cache_held() {
    let cfg = cached_config(config(4, 64, 64));
    let p = prompt(40, 2);
    let mut c = core(cfg.clone(), 128, 16);
    let events = |c: &mut EngineCore<PagedFake>, id: u64| {
        let (tx, mut rx) = mpsc::unbounded_channel();
        c.submit(RequestId(id), p.clone(), greedy(Some(3)), tx)
            .unwrap();
        run_to_idle(c);
        let mut all = Vec::new();
        while let Ok(e) = rx.try_recv() {
            all.push(e);
        }
        all
    };
    let cached = |all: &[Event]| -> Vec<Option<usize>> {
        all.iter()
            .map(|e| match e {
                Event::Token { cached_tokens, .. } => *cached_tokens,
                Event::Finished { cached_tokens, .. } => Some(*cached_tokens),
                Event::Error(_) => None,
            })
            .collect()
    };
    // Cold: 0 on the first token and the end, nothing on the others.
    assert_eq!(cached(&events(&mut c, 1)), [Some(0), None, None, Some(0)]);
    // Warm: two full blocks of the 40 tokens.
    assert_eq!(cached(&events(&mut c, 2)), [Some(32), None, None, Some(32)]);
    // Cleared, it is cold again; a clear is refused while a request waits.
    c.clear_prefix_cache().unwrap();
    assert_eq!(c.cached_blocks(), 0);
    assert_eq!(cached(&events(&mut c, 3)), [Some(0), None, None, Some(0)]);
    let (tx, _rx) = mpsc::unbounded_channel();
    c.submit(RequestId(4), p.clone(), greedy(Some(3)), tx)
        .unwrap();
    assert!(matches!(
        c.clear_prefix_cache(),
        Err(torclm_engine::EngineError::CacheBusy(_))
    ));
    run_to_idle(&mut c);
    c.clear_prefix_cache().unwrap();
    assert_eq!(c.free_blocks(), c.total_blocks());
}

#[test]
fn a_salt_shares_only_with_the_same_salt() {
    let cfg = cached_config(config(4, 64, 64));
    let p = prompt(40, 5);
    let salted = |salt: Option<&str>| RequestOptions {
        cache_salt: salt.map(|s| CacheSalt::new(s.to_string()).unwrap()),
        ..greedy(Some(2))
    };
    let mut c = core(cfg.clone(), 128, 32);
    let hit = |c: &mut EngineCore<PagedFake>, salt: Option<&str>| -> usize {
        let (replies, reports) = run_ids(c, &[(p.clone(), salted(salt))]);
        assert_eq!(replies[0].ids.len(), 2);
        reports.iter().flat_map(|r| &r.cached).map(|h| h.1).sum()
    };
    assert_eq!(hit(&mut c, Some("a")), 0, "a cold cache");
    assert_eq!(hit(&mut c, Some("b")), 0, "another salt");
    assert_eq!(hit(&mut c, None), 0, "no salt against salted blocks");
    assert_eq!(hit(&mut c, Some("a")), 32, "the same salt");
    assert_eq!(hit(&mut c, None), 32, "unsalted against the unsalted run");
    assert_eq!(hit(&mut c, Some("b")), 32);
    assert_eq!(c.model_mut().misreads(), 0);
}
