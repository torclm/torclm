//! The engine's event tap (0.9.0 W17) over the paged fake: every request's events in order,
//! the sequence numbers contiguous after the snapshot, the counts agreeing with the replies,
//! speculation (n-gram and EAGLE-3 on a fake draft head) reported step by step, a reader that
//! never reads never slowing or stopping the engine, and no tap at all unless asked for.

mod common;

use std::collections::HashMap;
use std::time::{Duration, Instant};

use common::{Reply, VOCAB, config, drain, greedy, prompt, sampled};
use tokio::sync::broadcast::error::TryRecvError;
use tokio::sync::mpsc;
use torclm_engine::spec::{DraftLimits, DraftPass};
use torclm_engine::tap::{EndReason, EngineEvent, Stamped, Subscription};
use torclm_engine::testing::PagedFake;
use torclm_engine::{
    EngineConfig, EngineCore, EngineError, Event, RequestOptions, SpecConfig, Step,
};
use torclm_model::{RequestId, StepBatch};

fn with_events(cfg: EngineConfig, ring: usize) -> EngineConfig {
    EngineConfig {
        events: Some(ring),
        ..cfg
    }
}

/// Every event the subscription's ring holds now.
fn take(sub: &mut Subscription) -> Vec<Stamped> {
    let mut out = Vec::new();
    loop {
        match sub.ring.try_recv() {
            Ok(e) => out.push(e),
            Err(TryRecvError::Empty | TryRecvError::Closed) => return out,
            Err(TryRecvError::Lagged(n)) => panic!("lost {n} events with a ring large enough"),
        }
    }
}

/// Submits `requests`, runs to idle, returns the replies.
fn run<S: Step>(core: &mut EngineCore<S>, requests: &[(Vec<u32>, RequestOptions)]) -> Vec<Reply> {
    let mut rxs = Vec::new();
    for (i, (p, o)) in requests.iter().enumerate() {
        let (tx, rx) = mpsc::unbounded_channel();
        core.submit(RequestId(i as u64), p.clone(), o.clone(), tx)
            .expect("accepted");
        rxs.push(rx);
    }
    let mut steps = 0;
    while !core.is_idle() {
        core.step().expect("a step");
        steps += 1;
        assert!(steps < 10_000, "the engine never went idle");
    }
    rxs.iter_mut()
        .map(|rx| {
            let mut reply = Reply::default();
            drain(rx, &mut reply);
            reply
        })
        .collect()
}

fn req_of(e: &EngineEvent) -> Option<RequestId> {
    match *e {
        EngineEvent::Admitted { req, .. }
        | EngineEvent::Started { req, .. }
        | EngineEvent::FirstToken { req, .. }
        | EngineEvent::Preempted { req }
        | EngineEvent::Finished { req, .. }
        | EngineEvent::DraftProposed { req, .. }
        | EngineEvent::DraftVerified { req, .. } => Some(req),
        _ => None,
    }
}

/// The checks every run's events pass: contiguous numbers from `first`, and per request
/// admitted → started → first token → finished (once each), decode tokens summing to the
/// reply's length, and the finished counts equal to the reply's.
fn check(events: &[Stamped], first: u64, replies: &[Reply]) {
    for (i, e) in events.iter().enumerate() {
        assert_eq!(e.seq, first + i as u64, "sequence numbers are contiguous");
    }
    let mut order: HashMap<RequestId, Vec<&'static str>> = HashMap::new();
    let mut decoded: HashMap<RequestId, u32> = HashMap::new();
    for s in events {
        match s.event {
            EngineEvent::DecodeStep { reqs, .. } => {
                for r in reqs.as_slice() {
                    *decoded.entry(r.req).or_default() += r.tokens;
                }
            }
            EngineEvent::PromptStep { reqs, .. } => {
                for r in reqs.as_slice() {
                    assert!(r.start + r.rows <= r.context_tokens);
                    // A prefill's last chunk gives the request one output token.
                    if r.start + r.rows == r.context_tokens {
                        *decoded.entry(r.req).or_default() += 1;
                    }
                }
            }
            EngineEvent::DraftVerified {
                proposed, accepted, ..
            } => assert!(accepted <= proposed),
            _ => {}
        }
        let Some(req) = req_of(&s.event) else {
            continue;
        };
        let name = match s.event {
            EngineEvent::Admitted { .. } => "admitted",
            EngineEvent::Started { .. } => "started",
            EngineEvent::FirstToken { .. } => "first_token",
            EngineEvent::Finished { .. } => "finished",
            _ => continue,
        };
        order.entry(req).or_default().push(name);
    }
    for (i, reply) in replies.iter().enumerate() {
        let req = RequestId(i as u64);
        assert_eq!(
            order[&req],
            ["admitted", "started", "first_token", "finished"],
            "request {i}"
        );
        let finished = events.iter().find_map(|s| match s.event {
            EngineEvent::Finished {
                req: r,
                reason,
                output_tokens,
                ttft_us,
                duration_us,
                ..
            } if r == req => Some((reason, output_tokens, ttft_us, duration_us)),
            _ => None,
        });
        let (reason, output_tokens, ttft_us, duration_us) = finished.expect("finished");
        assert_eq!(output_tokens as usize, reply.ids.len(), "request {i}");
        assert!(ttft_us.is_some_and(|t| t <= duration_us));
        assert_ne!(reason, EndReason::Error);
        // Each prefill's last chunk gives one token; the decode steps give the rest.
        assert_eq!(
            decoded.get(&req).copied().unwrap_or(0) as usize,
            reply.ids.len(),
            "request {i}'s tokens"
        );
    }
}

#[test]
fn events_off_unless_flag() {
    let mut core = common::core(config(4, 64, 16), 256, 64);
    assert!(core.subscribe_events().is_none(), "no tap without `events`");
}

#[test]
fn events_sequence_per_request_ordered() {
    // Four requests on a small pool and a short chunk cap: chunks, decode batches, preemptions.
    let mut core = common::core(with_events(config(4, 64, 16), 4096), 256, 12);
    let mut sub = core.subscribe_events().expect("a tap");
    assert_eq!(sub.snapshot.seq, 0);
    assert!(sub.snapshot.requests.is_empty());
    let requests: Vec<_> = (0..4)
        .map(|i| (prompt(40 + 9 * i, i as u32), greedy(Some(24))))
        .collect();
    let replies = run(&mut core, &requests);
    let events = take(&mut sub);
    check(&events, 1, &replies);
    let preempted = events
        .iter()
        .filter(|s| matches!(s.event, EngineEvent::Preempted { .. }))
        .count();
    assert!(preempted > 0, "the small pool preempts");
    assert!(
        events
            .iter()
            .any(|s| matches!(s.event, EngineEvent::KvBlocks { .. })),
        "a kv.blocks event"
    );
    // A later reader's snapshot carries the counts.
    let later = core.subscribe_events().expect("a tap");
    assert_eq!(later.snapshot.seq, events.last().unwrap().seq);
    assert_eq!(later.snapshot.counters.requests_finished, 4);
    assert_eq!(later.snapshot.counters.preemptions, preempted as u64);
    let generated: usize = replies.iter().map(|r| r.ids.len()).sum();
    assert_eq!(later.snapshot.counters.output_tokens, generated as u64);
}

#[test]
fn events_snapshot_lists_running_and_waiting() {
    let mut core = common::core(with_events(config(1, 64, 16), 64), 256, 64);
    for i in 0..3u64 {
        let (tx, rx) = mpsc::unbounded_channel();
        std::mem::forget(rx);
        core.submit(RequestId(i), prompt(30, i as u32), greedy(Some(8)), tx)
            .unwrap();
    }
    core.step().unwrap();
    let sub = core.subscribe_events().unwrap();
    let phases: Vec<_> = sub.snapshot.requests.iter().map(|r| r.phase).collect();
    use torclm_engine::tap::Phase::{Decode, Waiting};
    assert_eq!(phases, [Decode, Waiting, Waiting]);
    assert_eq!(sub.snapshot.counters.requests_admitted, 3);
}

#[test]
fn events_sampled_and_ngram_speculation() {
    let cfg = EngineConfig {
        spec: Some(SpecConfig::Ngram {
            k: 4,
            min: 2,
            max: 4,
        }),
        ..with_events(config(4, 64, 64), 4096)
    };
    let mut core = common::core(cfg, 256, 64);
    let mut sub = core.subscribe_events().unwrap();
    let requests = vec![
        (prompt(20, 1), greedy(Some(40))),
        (prompt(24, 2), sampled(Some(40), 7)),
    ];
    let replies = run(&mut core, &requests);
    let events = take(&mut sub);
    check(&events, 1, &replies);
    let verified: Vec<_> = events
        .iter()
        .filter_map(|s| match s.event {
            EngineEvent::DraftVerified {
                req,
                accepted,
                proposed,
                ..
            } => Some((req, proposed, accepted)),
            _ => None,
        })
        .collect();
    assert!(!verified.is_empty(), "n-gram drafts were verified");
    // The finished counts are the sums of the verify events.
    for s in &events {
        if let EngineEvent::Finished {
            req,
            spec: Some((proposed, accepted, _)),
            ..
        } = s.event
        {
            let (p, a) = verified
                .iter()
                .filter(|v| v.0 == req)
                .fold((0, 0), |(p, a), v| (p + v.1, a + v.2));
            assert_eq!((p, a), (proposed, accepted));
        }
    }
}

/// The paged fake with an EAGLE-3 draft head that always drafts id 0 (the fake's replies settle
/// on 0, so later drafts are accepted and earlier ones rejected).
struct FakeEagle(PagedFake);

impl Step for FakeEagle {
    fn step(&mut self, batch: &StepBatch) -> Result<Vec<Vec<f32>>, EngineError> {
        self.0.step(batch)
    }
    fn capacity(&self) -> usize {
        self.0.capacity()
    }
    fn max_rows(&self) -> usize {
        self.0.max_rows()
    }
    fn pool_blocks(&self) -> usize {
        self.0.pool_blocks()
    }
    fn vocab(&self) -> usize {
        self.0.vocab()
    }
    fn draft_head(&self) -> Option<DraftLimits> {
        Some(DraftLimits { rows: 64, slots: 8 })
    }
    fn draft(&mut self, pass: &DraftPass) -> Result<Vec<Option<u32>>, EngineError> {
        Ok(vec![Some(0); pass.outs.len()])
    }
}

#[test]
fn events_eagle3_speculation() {
    let cfg = EngineConfig {
        spec: Some(SpecConfig::Eagle3 {
            model: "fake".to_string(),
            k: 3,
            draft_weights: torclm_engine::DraftWeights::default(),
        }),
        ..with_events(config(4, 64, 64), 4096)
    };
    let fake = FakeEagle(PagedFake::new(VOCAB, 256, 64, cfg.step_rows));
    let mut core = EngineCore::new(fake, cfg).expect("an engine with a draft head");
    let mut sub = core.subscribe_events().unwrap();
    let requests = vec![
        (prompt(20, 3), greedy(Some(30))),
        (prompt(18, 4), greedy(Some(30))),
    ];
    let replies = run(&mut core, &requests);
    let events = take(&mut sub);
    check(&events, 1, &replies);
    let sources: Vec<_> = events
        .iter()
        .filter_map(|s| match s.event {
            EngineEvent::DraftProposed { source, .. } => Some(source.name()),
            _ => None,
        })
        .collect();
    assert!(!sources.is_empty() && sources.iter().all(|s| *s == "eagle3"));
}

/// Review Focus: a reader that never reads never blocks the engine (the planted fault would be a
/// ring whose send waits): a whole run through a ring of 8, then the reader is told how
/// many it lost.
#[test]
fn events_planted_engine_blocks_on_full_ring() {
    let mut core = common::core(with_events(config(4, 64, 16), 8), 256, 64);
    let mut sub = core.subscribe_events().unwrap();
    let requests: Vec<_> = (0..4)
        .map(|i| (prompt(30, i as u32), greedy(Some(60))))
        .collect();
    let started = Instant::now();
    let replies = run(&mut core, &requests);
    assert!(started.elapsed() < Duration::from_secs(30));
    assert!(replies.iter().all(|r| r.end.is_some()));
    match sub.ring.try_recv() {
        Err(TryRecvError::Lagged(n)) => assert!(n > 40, "lost {n}"),
        other => panic!("expected a lag, got {other:?}"),
    }
    // After the lag, the ring's last 8 events, in order, the last one the engine's last.
    let rest = take(&mut sub);
    assert_eq!(rest.len(), 8);
    assert!(rest.windows(2).all(|w| w[1].seq == w[0].seq + 1));
}

/// The ids of a reply never reach an event: a cancelled request and a request ended by
/// `max_tokens` 0 still get their events, with the right reasons.
#[test]
fn events_reasons() {
    let mut core = common::core(with_events(config(4, 64, 16), 64), 256, 64);
    let mut sub = core.subscribe_events().unwrap();
    let (tx0, _rx0) = mpsc::unbounded_channel::<Event>();
    core.submit(RequestId(0), prompt(10, 0), greedy(Some(0)), tx0)
        .unwrap();
    let (tx1, _rx1) = mpsc::unbounded_channel::<Event>();
    core.submit(RequestId(1), prompt(10, 1), greedy(Some(50)), tx1)
        .unwrap();
    core.step().unwrap();
    core.cancel(RequestId(1));
    let reasons: Vec<_> = take(&mut sub)
        .into_iter()
        .filter_map(|s| match s.event {
            EngineEvent::Finished { req, reason, .. } => Some((req.0, reason)),
            _ => None,
        })
        .collect();
    assert_eq!(reasons, [(0, EndReason::Length), (1, EndReason::Cancelled)]);
}

/// The tap's cost a step (run with `--release --ignored`), at 8 and at 64 running requests (the
/// most a step holds): the same run with no tap, a tap and no reader, and a tap with two readers.
/// Budget: 1 µs a step with no reader, 5 µs with readers.
#[test]
#[ignore = "a timing: run with --release -- --ignored events_tap_cost"]
fn events_tap_cost() {
    /// One run's time a step.
    fn per_step(running: usize, events: Option<usize>, readers: usize) -> f64 {
        let cfg = EngineConfig {
            events,
            ..config(running, 256, 64)
        };
        let mut core = common::core(cfg, 1024, 4096);
        let subs: Vec<_> = (0..readers)
            .map(|_| core.subscribe_events().unwrap())
            .collect();
        let mut rxs = Vec::new();
        for i in 0..running {
            let (tx, rx) = mpsc::unbounded_channel();
            core.submit(
                RequestId(i as u64),
                prompt(16, i as u32),
                greedy(Some(400)),
                tx,
            )
            .unwrap();
            rxs.push(rx);
        }
        let started = Instant::now();
        let mut steps = 0u32;
        while !core.is_idle() {
            core.step().unwrap();
            steps += 1;
        }
        drop(subs);
        started.elapsed().as_secs_f64() * 1e6 / f64::from(steps)
    }
    for running in [8, 64] {
        // Interleaved, the best of 15 each: the three configurations see the same machine.
        let (mut off, mut idle, mut read) = (f64::MAX, f64::MAX, f64::MAX);
        for _ in 0..15 {
            off = off.min(per_step(running, None, 0));
            idle = idle.min(per_step(running, Some(4096), 0));
            read = read.min(per_step(running, Some(4096), 2));
        }
        println!(
            "events_tap_cost at {running} running: {off:.2} µs/step without a tap, +{:.3} µs with \
             no reader, +{:.3} µs with 2 readers",
            idle - off,
            read - off
        );
        assert!(
            idle - off <= 1.0,
            "{running} running, no reader: {:.3} µs",
            idle - off
        );
        assert!(
            read - off <= 5.0,
            "{running} running, 2 readers: {:.3} µs",
            read - off
        );
    }
}

/// Review N1: requests run with no reader (no per-request event state is kept), a reader joins
/// mid-flight: its snapshot lists them with their tokens so far, and it then sees no second
/// `request.started` nor `request.first_token` for a request already past them, one
/// `request.finished` each, and counts that add up.
#[test]
fn events_subscribe_mid_flight_rebuilds_state() {
    let mut core = common::core(with_events(config(2, 64, 16), 4096), 256, 64);
    let mut rxs = Vec::new();
    for i in 0..3u64 {
        let (tx, rx) = mpsc::unbounded_channel();
        core.submit(RequestId(i), prompt(30, i as u32), greedy(Some(12)), tx)
            .unwrap();
        rxs.push(rx);
    }
    for _ in 0..4 {
        core.step().unwrap();
    }
    let mut sub = core.subscribe_events().unwrap();
    let snap = sub.snapshot.clone();
    assert_eq!(snap.seq, 0, "nothing was emitted without a reader");
    assert_eq!(snap.requests.len(), 3);
    let before: u64 = snap
        .requests
        .iter()
        .map(|r| u64::from(r.output_tokens))
        .sum();
    assert!(before > 0, "the running requests generated already");
    assert_eq!(snap.counters.output_tokens, before);
    while !core.is_idle() {
        core.step().unwrap();
    }
    let events = take(&mut sub);
    for r in &snap.requests {
        let count = |name: &str| {
            events
                .iter()
                .filter(|s| req_of(&s.event) == Some(r.req))
                .filter(|s| {
                    matches!(
                        (name, &s.event),
                        ("started", EngineEvent::Started { .. })
                            | ("first", EngineEvent::FirstToken { .. })
                            | ("finished", EngineEvent::Finished { .. })
                    )
                })
                .count()
        };
        let waiting = r.phase == torclm_engine::tap::Phase::Waiting;
        assert_eq!(count("started"), usize::from(waiting), "{:?}", r.req);
        assert_eq!(
            count("first"),
            usize::from(r.output_tokens == 0),
            "{:?}",
            r.req
        );
        assert_eq!(count("finished"), 1, "{:?}", r.req);
    }
    let later = core.subscribe_events().unwrap();
    let total: usize = rxs
        .iter_mut()
        .map(|rx| {
            let mut reply = Reply::default();
            drain(rx, &mut reply);
            reply.ids.len()
        })
        .sum();
    assert_eq!(later.snapshot.counters.output_tokens, total as u64);
    assert_eq!(later.snapshot.counters.requests_finished, 3);
}
