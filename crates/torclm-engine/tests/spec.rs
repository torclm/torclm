//! Speculative decoding on the engine core over the paged fake (0.7.0 V6): a greedy request with
//! n-gram drafts gives the plain decoder's reply, id for id, and stops where it stops; its verify
//! rows never pass the context, the pool or a step; rejected drafts are never published.
//!
//! The fake favours `(1 + Σ tokens) mod 32`, so a greedy reply settles on 0 within five ids: the
//! drafter then matches and the model accepts, while the first steps reject. Both paths run.

mod common;

use common::{Reply, VOCAB, config, finished, prompt, run, sampled, solo};
use torclm_cache::{BlockHash, RootParts};
use torclm_engine::testing::PagedFake;
use torclm_engine::{
    EngineConfig, EngineCore, Event, FinishReason, RequestOptions, SpecConfig, SpecStats,
};

fn ngram(k: usize) -> Option<SpecConfig> {
    Some(SpecConfig::Ngram { k, min: 2, max: 4 })
}

fn with_spec(cfg: &EngineConfig, k: usize) -> EngineConfig {
    EngineConfig {
        spec: ngram(k),
        ..cfg.clone()
    }
}

fn engine(cfg: EngineConfig, capacity: usize, pool: usize) -> EngineCore<PagedFake> {
    let fake = PagedFake::new(VOCAB, capacity, pool, cfg.step_rows);
    EngineCore::new(fake, cfg).expect("a valid engine")
}

fn greedy(max_tokens: Option<usize>) -> RequestOptions {
    RequestOptions {
        max_tokens,
        ..RequestOptions::default()
    }
}

/// The reply's end without its speculation counts, and the counts.
fn split(reply: &Reply) -> (Reply, Option<SpecStats>) {
    let mut plain = reply.clone();
    let mut stats = None;
    if let Some(Event::Finished { spec, .. }) = &mut plain.end {
        stats = spec.take();
    }
    (plain, stats)
}

/// One request on a fresh engine with `cfg` (capacity, pool), the reply and the fake's misreads.
/// A prompt whose `0 0` is followed by `7`: once the reply settles on 0, the first drafts follow
/// it and are rejected, then the back-off waits for a 3-gram, which the zeros give.
fn trap(len: usize, salt: u32) -> Vec<u32> {
    let mut p = prompt(len, salt);
    p.extend([0, 0, 7, 3, 5]);
    p
}

fn one(
    cfg: EngineConfig,
    capacity: usize,
    pool: usize,
    p: Vec<u32>,
    o: RequestOptions,
) -> (Reply, u64) {
    one_with_highest(cfg, capacity, pool, p, o).0
}

/// [`one`], and the highest position a step wrote.
fn one_with_highest(
    cfg: EngineConfig,
    capacity: usize,
    pool: usize,
    p: Vec<u32>,
    o: RequestOptions,
) -> ((Reply, u64), Option<u32>) {
    let mut c = engine(cfg, capacity, pool);
    let reply = run(&mut c, &[(p, o)]).0.remove(0);
    assert_eq!(c.free_blocks(), c.total_blocks(), "every block back");
    let fake = c.model_mut();
    ((reply, fake.misreads()), fake.highest_position())
}

/// A run: capacity, pool blocks, prompt, options, and the end expected.
type Case = (usize, usize, Vec<u32>, RequestOptions, Option<Event>);

#[test]
fn spec_stops_where_plain_stops() {
    let cfg = config(8, 16, 16);
    let p = trap(9, 1);
    // The plain reply, long enough to reach the drafter's matches.
    let (plain, _) = one(cfg.clone(), 256, 64, p.clone(), greedy(Some(60)));
    assert_eq!(plain.ids.len(), 60);
    let mut drafted = 0;
    let mut accepted = 0;
    for k in [1, 3, 8, 15] {
        let spec = with_spec(&cfg, k);
        let mut cases: Vec<Case> = Vec::new();
        // `max_tokens` inside a draft, at every length up to 40.
        for max in [1, 2, 5, 13, 21, 40] {
            let end = finished(FinishReason::MaxTokens, p.len(), max);
            cases.push((256, 64, p.clone(), greedy(Some(max)), end));
        }
        // An end-of-sequence id the plain reply reaches at its 30th id (the first 0 after the
        // settling is earlier: take the id at 29 and the first index it appears).
        let stop = plain.ids[29];
        let at = plain.ids.iter().position(|&id| id == stop).unwrap() + 1;
        let eos = RequestOptions {
            stop_ids: vec![stop],
            ..greedy(Some(60))
        };
        cases.push((
            256,
            64,
            p.clone(),
            eos,
            finished(FinishReason::Eos, p.len(), at),
        ));
        // The context cap: 14 + 26 = 40 positions, the last id at 39 never computed.
        let full = finished(FinishReason::ContextFull, p.len(), 26);
        cases.push((40, 64, p.clone(), greedy(None), full.clone()));
        cases.push((40, 64, p.clone(), greedy(Some(1000)), full));
        // The pool: two blocks (32 positions) under a context of 256.
        let mut small = (256, 2, p.clone(), greedy(None), None);
        small.4 = finished(FinishReason::ContextFull, p.len(), 18);
        cases.push(small);
        for (capacity, pool, p, o, end) in cases {
            let (base, base_misreads) = one(cfg.clone(), capacity, pool, p.clone(), o.clone());
            let (got, misreads) = one(spec.clone(), capacity, pool, p.clone(), o.clone());
            let (got, stats) = split(&got);
            assert_eq!(got, base, "k {k}, {o:?}, capacity {capacity}, pool {pool}");
            assert_eq!(got.end, end, "k {k}, {o:?}");
            assert_eq!(got.ids[..], plain.ids[..got.ids.len()]);
            assert_eq!((base_misreads, misreads), (0, 0));
            let stats = stats.expect("a greedy request speculates");
            assert!(stats.accepted <= stats.drafted);
            assert!(stats.steps + stats.accepted < got.ids.len().max(1) + 1);
            drafted += stats.drafted;
            accepted += stats.accepted;
        }
    }
    assert!(
        accepted > 0 && accepted < drafted,
        "{accepted} of {drafted}"
    );
}

#[test]
fn spec_counts_add_up() {
    let cfg = with_spec(&config(8, 16, 16), 8);
    let (reply, _) = one(cfg, 256, 64, trap(9, 1), greedy(Some(60)));
    let (_, stats) = split(&reply);
    let s = stats.unwrap();
    // Every decode step gives its kept drafts and one id; the first id comes from the prompt.
    assert_eq!(s.steps + s.accepted, 59, "{s:?}");
    assert!(s.tokens_per_step() > 1.5, "{s:?}");
}

#[test]
fn verify_rows_clamped_to_capacity() {
    // The fake refuses a row at or past its capacity, or outside the pool, and a step over its
    // rows: every k, every context from 16 to 45 with a 14-token prompt, two pools, steps of 16
    // and of 4 rows.
    for k in [1, 3, 8, 15] {
        for capacity in 16..=45 {
            for (pool, rows) in [(64, 16), (2, 16), (64, 4)] {
                let base = config(4, rows, rows);
                let spec = with_spec(&base, k);
                let ((a, _), plain_highest) =
                    one_with_highest(base, capacity, pool, trap(9, 1), greedy(None));
                let ((b, misreads), highest) =
                    one_with_highest(spec, capacity, pool, trap(9, 1), greedy(None));
                assert_eq!(split(&b).0, a, "k {k}, capacity {capacity}, pool {pool}");
                // No row at a position plain decoding never computes (the bound's last).
                assert_eq!(
                    highest, plain_highest,
                    "k {k}, capacity {capacity}, pool {pool}"
                );
                assert_eq!(misreads, 0);
                assert!(matches!(
                    a.end,
                    Some(Event::Finished {
                        reason: FinishReason::ContextFull,
                        ..
                    })
                ));
            }
        }
    }
}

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

#[test]
fn rejected_drafts_never_published() {
    let cfg = EngineConfig {
        prefix_cache: Some(root()),
        ..with_spec(&config(8, 16, 16), 8)
    };
    // A 40-token prompt: two whole blocks, then a reply of 60 ids through blocks 2-6, with
    // rejected drafts written past the kept ids at every miss.
    let p = trap(35, 3);
    let mut c = engine(cfg.clone(), 256, 64);
    let first = run(&mut c, &[(p.clone(), greedy(Some(60)))]).0.remove(0);
    let (first, stats) = split(&first);
    let s = stats.unwrap();
    assert!(s.drafted > s.accepted, "some drafts rejected: {s:?}");
    // Only the prompt's whole blocks are named; nothing a decode row (kept or rejected) wrote.
    assert_eq!(c.cached_blocks(), 2);
    // The same prompt again hits those blocks and answers the same; a longer prompt that holds
    // the first reply reads nothing a rejected draft wrote.
    let again = run(&mut c, &[(p.clone(), greedy(Some(60)))]).0.remove(0);
    assert_eq!(split(&again).0.ids, first.ids);
    let mut longer = p.clone();
    longer.extend(&first.ids);
    let warm = run(&mut c, &[(longer.clone(), greedy(Some(20)))])
        .0
        .remove(0);
    let cold = solo(config(8, 16, 16), 256, 64, &[(longer, greedy(Some(20)))]).remove(0);
    assert_eq!(split(&warm).0.ids, cold.ids);
    assert_eq!(c.model_mut().misreads(), 0);
}

#[test]
fn only_a_greedy_request_alone_speculates() {
    let cfg = with_spec(&config(8, 16, 16), 8);
    // A sampled request takes no drafts.
    let (reply, _) = one(cfg.clone(), 256, 64, trap(9, 1), sampled(Some(30), 4));
    assert_eq!(split(&reply).1, None);
    // Two greedy requests together: each reply is its plain reply.
    let requests = vec![
        (trap(9, 1), greedy(Some(40))),
        (trap(13, 2), greedy(Some(25))),
    ];
    let mut c = engine(cfg, 256, 64);
    let (together, _) = run(&mut c, &requests);
    let alone = solo(config(8, 16, 16), 256, 64, &requests);
    for (t, a) in together.iter().zip(&alone) {
        assert_eq!(&split(t).0, a);
    }
    assert_eq!(c.model_mut().misreads(), 0);
}

#[test]
fn eagle3_is_refused_until_its_task() {
    let cfg = EngineConfig {
        spec: Some(SpecConfig::Eagle3 {
            model: "a/head".to_string(),
            k: 3,
        }),
        ..config(8, 16, 16)
    };
    let fake = PagedFake::new(VOCAB, 64, 64, 16);
    let err = EngineCore::new(fake, cfg).err().expect("refused");
    assert!(err.to_string().contains("eagle3"), "{err}");
}
