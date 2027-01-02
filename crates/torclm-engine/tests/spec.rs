//! Speculative decoding on the engine core over the paged fake (0.7.0 V6, batches V7): greedy
//! requests with n-gram drafts, alone or together, give the plain decoder's reply, id for id, and stops where it stops; its verify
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
use torclm_model::RequestId;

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
    let fake = PagedFake::new(VOCAB, capacity, pool, cfg.model_rows());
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
fn greedy_requests_speculate_together() {
    // 2, 4 and 8 greedy requests together, one sampled beside them (which speculates too since
    // 0.7.0 V8): each reply is its plain reply alone, and the batch keeps drafts.
    for n in [2, 4, 8] {
        for k in [1, 3, 8] {
            let mut requests: Vec<(Vec<u32>, RequestOptions)> = (0..n)
                .map(|i| (trap(9 + 2 * i, i as u32 + 1), greedy(Some(30 + 3 * i))))
                .collect();
            requests.push((trap(11, 9), sampled(Some(20), 4)));
            let cfg = config(16, 64, 16);
            let mut c = engine(with_spec(&cfg, k), 256, 128);
            let (together, _) = run(&mut c, &requests);
            let alone = solo(cfg, 256, 128, &requests);
            let mut accepted = 0;
            for (t, a) in together.iter().zip(&alone) {
                let (got, stats) = split(t);
                assert_eq!(&got, a, "{n} requests, k {k}");
                accepted += stats.expect("every request speculates").accepted;
            }
            assert!(accepted > 0, "{n} requests, k {k}: no draft kept");
            assert_eq!(c.model_mut().misreads(), 0);
            assert_eq!(c.free_blocks(), c.total_blocks());
        }
    }
}

#[test]
fn speculation_with_a_concurrent_prefill() {
    // Three greedy requests decode with drafts; a long prompt arrives mid-way and prefills in
    // chunks of 16: every reply is its plain reply alone.
    let cfg = config(8, 64, 16);
    let early: Vec<(Vec<u32>, RequestOptions)> = (0..3)
        .map(|i| (trap(9 + i, i as u32 + 1), greedy(Some(50))))
        .collect();
    let late = (prompt(120, 6), greedy(Some(20)));
    let mut c = engine(with_spec(&cfg, 8), 512, 128);
    let mut rxs = Vec::new();
    for (i, (p, o)) in early.iter().enumerate() {
        let (tx, rx) = tokio::sync::mpsc::unbounded_channel();
        c.submit(RequestId(i as u64), p.clone(), o.clone(), tx)
            .unwrap();
        rxs.push(rx);
    }
    for _ in 0..6 {
        c.step().unwrap();
    }
    let (tx, rx) = tokio::sync::mpsc::unbounded_channel();
    c.submit(RequestId(9), late.0.clone(), late.1.clone(), tx)
        .unwrap();
    rxs.push(rx);
    common::run_to_idle(&mut c);
    let mut all = early.clone();
    all.push(late);
    let alone = solo(cfg, 512, 128, &all);
    for (rx, a) in rxs.iter_mut().zip(&alone) {
        let mut reply = Reply::default();
        common::drain(rx, &mut reply);
        assert_eq!(&split(&reply).0, a);
    }
    assert_eq!(c.model_mut().misreads(), 0);
}

#[test]
fn preempted_speculating_requests_resume_identically() {
    // A pool of 9 blocks for 4 requests of up to 60 positions: they preempt each other.
    let cfg = config(8, 64, 64);
    let requests: Vec<(Vec<u32>, RequestOptions)> = (0..4)
        .map(|i| (trap(9 + i, i as u32 + 1), greedy(Some(45))))
        .collect();
    for k in [1, 3, 8] {
        let mut c = engine(with_spec(&cfg, k), 256, 9);
        let (together, reports) = run(&mut c, &requests);
        let preempted: usize = reports.iter().map(|r| r.preempted.len()).sum();
        assert!(preempted > 0, "k {k}: nothing preempted");
        let alone = solo(cfg.clone(), 256, 64, &requests);
        for (t, a) in together.iter().zip(&alone) {
            assert_eq!(&split(t).0, a, "k {k}");
        }
        assert_eq!(c.model_mut().misreads(), 0);
    }
}

#[test]
fn eagle3_is_refused_until_its_task() {
    let cfg = EngineConfig {
        spec: Some(SpecConfig::Eagle3 {
            model: "a/head".to_string(),
            k: 3,
            draft_weights: Default::default(),
        }),
        ..config(8, 16, 16)
    };
    let fake = PagedFake::new(VOCAB, 64, 64, 16);
    let err = EngineCore::new(fake, cfg).err().expect("refused");
    assert!(err.to_string().contains("eagle3"), "{err}");
}

#[test]
fn speculation_beside_a_prefill_in_a_tiny_pool_never_stops_the_engine() {
    // Both orders: speculating requests first then a long prompt, and the long prompt first.
    let cfg = config(8, 64, 16);
    let short = (trap(9, 1), greedy(Some(40)));
    let long = (prompt(70, 6), greedy(Some(10)));
    for requests in [
        vec![short.clone(), long.clone()],
        vec![long.clone(), short.clone()],
    ] {
        for k in [1, 3, 8] {
            let mut c = engine(with_spec(&cfg, k), 256, 6);
            let (replies, reports) = run(&mut c, &requests);
            let alone = solo(cfg.clone(), 256, 64, &requests);
            for (r, a) in replies.iter().zip(&alone) {
                assert_eq!(&split(r).0, a, "k {k}");
            }
            assert!(
                reports.iter().any(|r| !r.preempted.is_empty()),
                "k {k}: no preemption"
            );
            assert_eq!(c.free_blocks(), c.total_blocks());
        }
    }
}

/// Sampling settings for the rejection sampler's engine tests: temperature, top-k, top-p,
/// presence and frequency penalties, seed.
fn sampling(t: f32, k: usize, p: f32, presence: f32, frequency: f32, seed: u64) -> RequestOptions {
    RequestOptions {
        max_tokens: Some(40),
        sampling: torclm_engine::Sampling {
            temperature: t,
            top_k: k,
            top_p: p,
            presence_penalty: presence,
            frequency_penalty: frequency,
            seed,
        },
        ..RequestOptions::default()
    }
}

/// The settings the sampled tests run: near-greedy (drafts kept), the checkpoint's (temperature
/// 0.6, top-k 20, top-p 0.95), hot with a nucleus, penalties, and greedy with penalties (on the
/// host: the penalties move the argmax).
fn settings(seed: u64) -> Vec<RequestOptions> {
    vec![
        sampling(0.1, 0, 1.0, 0.0, 0.0, seed),
        sampling(0.6, 20, 0.95, 0.0, 0.0, seed),
        sampling(1.5, 0, 0.8, 0.0, 0.0, seed),
        sampling(0.3, 5, 0.9, 0.4, 0.2, seed),
        sampling(0.0, 0, 1.0, 0.0, 0.05, seed),
    ]
}

/// A sampled request with a seed, alone or beside others, with speculation (k 1, 3, 8): the same
/// reply every run, and the plain sampler's reply for that seed, id for id (n-gram drafts are
/// point masses: the test keeps a draft exactly when the plain draw equals it). Drafts are kept
/// over the set, so the rejection path runs both ways.
#[test]
fn seeded_request_reproduces() {
    let cfg = config(16, 64, 16);
    let mut accepted = 0;
    let mut rejected = 0;
    for seed in [1, 42, 9_999] {
        for options in settings(seed) {
            let requests = vec![(trap(9, seed as u32), options.clone())];
            let plain = solo(cfg.clone(), 256, 128, &requests);
            for k in [1, 3, 8] {
                let mut first = None;
                for _ in 0..2 {
                    let mut c = engine(with_spec(&cfg, k), 256, 128);
                    let (replies, _) = run(&mut c, &requests);
                    let (got, stats) = split(&replies[0]);
                    let stats = stats.expect("a covered request speculates");
                    assert_eq!(got, plain[0], "seed {seed} k {k} {:?}", options.sampling);
                    assert_eq!(
                        *first.get_or_insert(stats.clone()),
                        stats,
                        "counts differ between runs"
                    );
                    assert_eq!(c.model_mut().misreads(), 0);
                    assert_eq!(c.free_blocks(), c.total_blocks());
                }
                let stats = first.expect("a run");
                accepted += stats.accepted;
                rejected += stats.drafted - stats.accepted;
            }
        }
        // Beside three others (greedy and sampled): the same reply.
        let mut requests: Vec<(Vec<u32>, RequestOptions)> = settings(seed)
            .into_iter()
            .enumerate()
            .map(|(i, o)| (trap(9 + i, seed as u32 + i as u32), o))
            .collect();
        requests.push((trap(12, 3), greedy(Some(25))));
        let alone = solo(cfg.clone(), 256, 128, &requests);
        let mut c = engine(with_spec(&cfg, 3), 256, 128);
        let (together, _) = run(&mut c, &requests);
        for (t, a) in together.iter().zip(&alone) {
            assert_eq!(&split(t).0, a, "seed {seed} together");
        }
    }
    assert!(accepted > 0, "no draft kept");
    assert!(rejected > 0, "no draft rejected");
}

/// Request options that want a row's own view per id (forced ids, log-probabilities, captured
/// logits) run without drafts beside speculating requests: no counts, the plain reply.
#[test]
fn uncovered_settings_run_without_drafts() {
    let cfg = config(16, 64, 16);
    let forced = RequestOptions {
        max_tokens: Some(12),
        forced: vec![0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0],
        ..RequestOptions::default()
    };
    let logprobs = RequestOptions {
        top_logprobs: 3,
        ..sampling(0.6, 20, 0.95, 0.0, 0.0, 5)
    };
    let captured = RequestOptions {
        capture_logits: true,
        ..greedy(Some(30))
    };
    let requests = vec![
        (trap(9, 1), forced),
        (trap(10, 2), logprobs),
        (trap(11, 3), captured),
        (trap(12, 4), sampling(0.1, 0, 1.0, 0.0, 0.0, 8)),
    ];
    let alone = solo(cfg.clone(), 256, 128, &requests);
    for k in [1, 8] {
        let mut c = engine(with_spec(&cfg, k), 256, 128);
        let (together, _) = run(&mut c, &requests);
        for (i, (t, a)) in together.iter().zip(&alone).enumerate() {
            let (got, stats) = split(t);
            assert_eq!(&got, a, "request {i} k {k}");
            if i < 3 {
                assert_eq!(stats, None, "request {i} took drafts");
            } else {
                assert!(
                    stats.is_some_and(|s| s.drafted > 0),
                    "the covered one drafts"
                );
            }
        }
    }
}

/// The device sampler (0.9.0 W7) against the host's (0.8.0's path): every setting, alone and
/// mixed in one step with a penalty row, a log-probabilities row, a forced row and a greedy row,
/// plain and speculating, the same reply id for id. The fake's rows are BF16-exact, so the
/// device sampler's CPU model takes every row it may (`Step::step_sampled`'s default).
#[test]
fn sampler_mixed_host_device_rows_equal_0_8_0() {
    let cfg = config(16, 64, 16);
    for seed in [3, 77, 123_456] {
        let mut requests: Vec<(Vec<u32>, RequestOptions)> = settings(seed)
            .into_iter()
            .enumerate()
            .map(|(i, o)| (trap(9 + i, seed as u32 + i as u32), o))
            .collect();
        requests.push((trap(12, 3), greedy(Some(25))));
        requests.push((
            trap(11, 4),
            RequestOptions {
                top_logprobs: 2,
                ..sampling(0.6, 20, 0.95, 0.0, 0.0, seed)
            },
        ));
        requests.push((
            trap(10, 5),
            RequestOptions {
                forced: vec![4, 4, 4],
                ..sampling(0.7, 0, 0.9, 0.0, 0.0, seed)
            },
        ));
        for spec in [None, Some(3)] {
            let build = |device: bool| {
                let cfg = match spec {
                    Some(k) => with_spec(&cfg, k),
                    None => cfg.clone(),
                };
                let mut c = engine(cfg, 256, 128);
                c.set_device_sampler(device);
                let replies = run(&mut c, &requests).0;
                assert_eq!(c.free_blocks(), c.total_blocks());
                replies
            };
            let (host, device) = (build(false), build(true));
            assert_eq!(device, host, "seed {seed} spec {spec:?}");
            // Each request alone, on the host: the same reply as in the mixed step.
            for (i, request) in requests.iter().enumerate() {
                let mut c = engine(cfg.clone(), 256, 128);
                c.set_device_sampler(false);
                let alone = run(&mut c, std::slice::from_ref(request)).0.remove(0);
                assert_eq!(split(&device[i]).0, alone, "seed {seed} request {i} alone");
            }
        }
    }
}
