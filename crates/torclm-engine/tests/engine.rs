//! The engine core and the engine thread against the paged fake (`testing::PagedFake`): requests
//! together equal requests alone, preemption resumes identically, cancels and gone receivers free
//! their blocks within one step, refusals carry their numbers, a burst waits, a device error and
//! a shutdown end every stream.

use std::time::Duration;

use tokio::sync::mpsc::{self, UnboundedReceiver};
use torclm_engine::testing::PagedFake;
use torclm_engine::{
    ConfigError, EngineConfig, EngineCore, EngineError, Event, FinishReason, Health,
    RequestOptions, Sampling, StepReport, SubmitError, spawn,
};
use torclm_model::RequestId;

const VOCAB: usize = 32;

fn config(max_running: usize, step_rows: usize, prefill_cap: usize) -> EngineConfig {
    EngineConfig {
        max_running,
        step_rows,
        prefill_cap,
        control_capacity: 64,
        block_limit: None,
    }
}

fn core(cfg: EngineConfig, capacity: usize, pool_blocks: usize) -> EngineCore<PagedFake> {
    let fake = PagedFake::new(VOCAB, capacity, pool_blocks, cfg.step_rows);
    EngineCore::new(fake, cfg).expect("a valid engine")
}

fn greedy(max_tokens: Option<usize>) -> RequestOptions {
    RequestOptions {
        max_tokens,
        ..RequestOptions::default()
    }
}

fn sampled(max_tokens: Option<usize>, seed: u64) -> RequestOptions {
    RequestOptions {
        max_tokens,
        sampling: Sampling {
            temperature: 0.6,
            top_k: 0,
            top_p: 1.0,
            seed,
        },
        ..RequestOptions::default()
    }
}

/// A prompt of `len` ids, different for each `salt`.
fn prompt(len: usize, salt: u32) -> Vec<u32> {
    (0..len as u32)
        .map(|i| (i * 7 + salt * 5 + 3) % VOCAB as u32)
        .collect()
}

/// What a request received: its ids, and how it ended (`None`: not yet).
#[derive(Debug, Default, Clone, PartialEq)]
struct Reply {
    ids: Vec<u32>,
    end: Option<Event>,
}

/// Every event `rx` holds now, added to `reply`.
fn drain(rx: &mut UnboundedReceiver<Event>, reply: &mut Reply) {
    while let Ok(event) = rx.try_recv() {
        assert!(reply.end.is_none(), "an event after the last: {event:?}");
        match event {
            Event::Token { id, .. } => reply.ids.push(id),
            end => reply.end = Some(end),
        }
    }
}

/// Steps until idle; the reports.
fn run_to_idle(core: &mut EngineCore<PagedFake>) -> Vec<StepReport> {
    let mut reports = Vec::new();
    while !core.is_idle() {
        reports.push(core.step().expect("a step"));
        assert!(reports.len() < 10_000, "the engine does not finish");
    }
    reports
}

/// Submits each `(prompt, options)` as request `i`, runs to idle; the replies.
fn run(
    core: &mut EngineCore<PagedFake>,
    requests: &[(Vec<u32>, RequestOptions)],
) -> (Vec<Reply>, Vec<StepReport>) {
    let mut rxs = Vec::new();
    for (i, (p, o)) in requests.iter().enumerate() {
        let (tx, rx) = mpsc::unbounded_channel();
        core.submit(RequestId(i as u64), p.clone(), o.clone(), tx)
            .expect("accepted");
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

/// Each request alone, on a fresh engine of the same shape.
fn solo(
    cfg: EngineConfig,
    capacity: usize,
    pool: usize,
    requests: &[(Vec<u32>, RequestOptions)],
) -> Vec<Reply> {
    requests
        .iter()
        .map(|r| {
            let mut c = core(cfg, capacity, pool);
            run(&mut c, std::slice::from_ref(r)).0.remove(0)
        })
        .collect()
}

fn finished(reason: FinishReason, prompt_tokens: usize, completion_tokens: usize) -> Option<Event> {
    Some(Event::Finished {
        reason,
        prompt_tokens,
        completion_tokens,
    })
}

#[test]
fn concurrent_equals_solo_on_fake() {
    let cfg = config(8, 8, 4);
    let requests = vec![
        (prompt(5, 1), greedy(Some(12))),
        (prompt(9, 2), greedy(Some(12))),
        (prompt(13, 3), greedy(Some(12))),
    ];
    let mut c = core(cfg, 64, 64);
    let (together, _) = run(&mut c, &requests);
    assert_eq!(c.model_mut().misreads(), 0);
    assert_eq!(c.free_blocks(), c.total_blocks());
    let alone = solo(cfg, 64, 64, &requests);
    assert_eq!(together, alone);
    for ((p, _), reply) in requests.iter().zip(&together) {
        assert_eq!(reply.end, finished(FinishReason::MaxTokens, p.len(), 12));
        // The fake's greedy answer, computed on the side.
        let fake = PagedFake::new(VOCAB, 64, 64, 8);
        let mut tokens = p.clone();
        for &id in &reply.ids {
            assert_eq!(id, fake.favoured(&tokens));
            tokens.push(id);
        }
    }
}

#[test]
fn preemption_resumes_identically() {
    // 6 blocks of 16; three requests that grow to 40 tokens (3 blocks) each.
    let cfg = config(8, 16, 8);
    let requests = vec![
        (prompt(20, 1), greedy(Some(20))),
        (prompt(20, 2), sampled(Some(20), 7)),
        (prompt(20, 3), greedy(Some(20))),
    ];
    let mut c = core(cfg, 96, 6);
    let (together, reports) = run(&mut c, &requests);
    let preemptions: usize = reports.iter().map(|r| r.preempted.len()).sum();
    assert!(preemptions >= 1, "no preemption: {reports:?}");
    assert_eq!(c.model_mut().misreads(), 0);
    assert_eq!(c.free_blocks(), c.total_blocks());
    assert_eq!(together, solo(cfg, 96, 6, &requests));
}

#[test]
fn cancel_while_waiting() {
    let cfg = config(1, 8, 8);
    let mut c = core(cfg, 64, 64);
    let (tx_a, mut rx_a) = mpsc::unbounded_channel();
    let (tx_b, mut rx_b) = mpsc::unbounded_channel();
    let a = (prompt(5, 1), greedy(Some(10)));
    c.submit(RequestId(0), a.0.clone(), a.1.clone(), tx_a)
        .unwrap();
    c.submit(RequestId(1), prompt(5, 2), greedy(Some(10)), tx_b)
        .unwrap();
    c.step().unwrap();
    let held = c.total_blocks() - c.free_blocks();
    c.cancel(RequestId(1));
    assert_eq!(c.total_blocks() - c.free_blocks(), held, "B held nothing");
    run_to_idle(&mut c);
    let (mut ra, mut rb) = (Reply::default(), Reply::default());
    drain(&mut rx_a, &mut ra);
    drain(&mut rx_b, &mut rb);
    assert_eq!(rb.ids, Vec::<u32>::new());
    assert_eq!(rb.end, finished(FinishReason::Cancelled, 5, 0));
    assert_eq!(ra, solo(cfg, 64, 64, &[a])[0]);
    assert_eq!(c.free_blocks(), c.total_blocks());
}

#[test]
fn cancel_mid_prefill_frees_blocks() {
    let cfg = config(2, 8, 4);
    let mut c = core(cfg, 64, 64);
    let a = (prompt(3, 1), greedy(Some(10)));
    let (tx_a, mut rx_a) = mpsc::unbounded_channel();
    let (tx_b, mut rx_b) = mpsc::unbounded_channel();
    c.submit(RequestId(0), a.0.clone(), a.1.clone(), tx_a)
        .unwrap();
    c.submit(RequestId(1), prompt(40, 2), greedy(Some(10)), tx_b)
        .unwrap();
    // A alone prefills, then B's chunks of 4 rows: after 4 steps B has 12 of its 40 rows.
    for _ in 0..4 {
        c.step().unwrap();
    }
    let mut rb = Reply::default();
    drain(&mut rx_b, &mut rb);
    assert!(rb.ids.is_empty() && rb.end.is_none(), "B still prefills");
    let free = c.free_blocks();
    c.cancel(RequestId(1));
    assert!(
        c.free_blocks() > free,
        "B's blocks are free at once ({free} → {})",
        c.free_blocks()
    );
    drain(&mut rx_b, &mut rb);
    assert_eq!(rb.end, finished(FinishReason::Cancelled, 40, 0));
    run_to_idle(&mut c);
    let mut ra = Reply::default();
    drain(&mut rx_a, &mut ra);
    assert_eq!(ra, solo(cfg, 64, 64, &[a])[0]);
    assert_eq!(c.free_blocks(), c.total_blocks());
    assert_eq!(c.model_mut().misreads(), 0);
}

#[test]
fn cancel_mid_decode_frees_blocks() {
    let cfg = config(2, 8, 4);
    let mut c = core(cfg, 64, 64);
    let a = (prompt(6, 1), greedy(Some(20)));
    let (tx_a, mut rx_a) = mpsc::unbounded_channel();
    let (tx_b, mut rx_b) = mpsc::unbounded_channel();
    c.submit(RequestId(0), a.0.clone(), a.1.clone(), tx_a)
        .unwrap();
    c.submit(RequestId(1), prompt(20, 2), greedy(None), tx_b)
        .unwrap();
    let mut rb = Reply::default();
    while rb.ids.len() < 3 {
        c.step().unwrap();
        drain(&mut rx_b, &mut rb);
    }
    let free = c.free_blocks();
    c.cancel(RequestId(1));
    assert!(c.free_blocks() > free, "B's blocks are free at once");
    drain(&mut rx_b, &mut rb);
    assert_eq!(rb.end, finished(FinishReason::Cancelled, 20, rb.ids.len()));
    run_to_idle(&mut c);
    let mut ra = Reply::default();
    drain(&mut rx_a, &mut ra);
    assert_eq!(ra, solo(cfg, 64, 64, &[a])[0]);
    assert_eq!(c.free_blocks(), c.total_blocks());
}

#[test]
fn dropped_receiver_counts_as_cancel() {
    let cfg = config(2, 8, 4);
    let mut c = core(cfg, 64, 64);
    let a = (prompt(6, 1), greedy(Some(20)));
    let (tx_a, mut rx_a) = mpsc::unbounded_channel();
    let (tx_b, mut rx_b) = mpsc::unbounded_channel();
    c.submit(RequestId(0), a.0.clone(), a.1.clone(), tx_a)
        .unwrap();
    c.submit(RequestId(1), prompt(20, 2), greedy(None), tx_b)
        .unwrap();
    let mut rb = Reply::default();
    while rb.ids.is_empty() {
        c.step().unwrap();
        drain(&mut rx_b, &mut rb);
    }
    drop(rx_b);
    let report = c.step().unwrap();
    assert_eq!(
        report.finished,
        vec![RequestId(1)],
        "B ends at the next step"
    );
    run_to_idle(&mut c);
    let mut ra = Reply::default();
    drain(&mut rx_a, &mut ra);
    assert_eq!(ra, solo(cfg, 64, 64, &[a])[0]);
    assert_eq!(c.free_blocks(), c.total_blocks());
}

#[test]
fn submit_refuses_with_numbers() {
    let mut c = core(config(8, 8, 4), 32, 64);
    let submit = |c: &mut EngineCore<PagedFake>, p: Vec<u32>, o: RequestOptions| {
        let (tx, _rx) = mpsc::unbounded_channel();
        c.submit(RequestId(p.len() as u64), p, o, tx)
    };
    assert_eq!(
        submit(&mut c, Vec::new(), greedy(None)),
        Err(SubmitError::EmptyPrompt)
    );
    assert_eq!(
        submit(&mut c, prompt(32, 1), greedy(None)),
        Err(SubmitError::TooLong {
            tokens: 32,
            context: 32
        })
    );
    assert_eq!(submit(&mut c, prompt(31, 1), greedy(None)), Ok(()));
    let bad = submit(&mut c, vec![1, VOCAB as u32], greedy(None));
    assert!(
        matches!(bad, Err(SubmitError::Invalid(ref m)) if m.contains("32")),
        "{bad:?}"
    );

    // A pool of 2 blocks (32 tokens) under a context of 64.
    let mut cfg = config(8, 8, 4);
    cfg.block_limit = Some(2);
    let mut small = core(cfg, 64, 64);
    assert_eq!(small.limits().pool_tokens, 32);
    assert_eq!(
        submit(&mut small, prompt(40, 1), greedy(None)),
        Err(SubmitError::NeverFits {
            tokens: 40,
            pool_tokens: 32
        })
    );
    assert_eq!(
        submit(&mut small, prompt(32, 1), greedy(None)),
        Err(SubmitError::NeverFits {
            tokens: 32,
            pool_tokens: 32
        })
    );
}

#[test]
fn config_beyond_the_model_is_refused() {
    let cfg = config(8, 8, 4);
    let fake = PagedFake::new(VOCAB, 64, 64, 16);
    assert!(matches!(
        EngineCore::new(fake, cfg),
        Err(EngineError::Config(ConfigError::StepRowsDiffer {
            step_rows: 8,
            model_rows: 16
        }))
    ));
    let fake = PagedFake::new(VOCAB, 64, 64, 8);
    assert!(matches!(
        EngineCore::new(fake, config(8, 8, 9)),
        Err(EngineError::Config(ConfigError::PrefillCapAboveBudget {
            prefill_cap: 9,
            step_rows: 8
        }))
    ));
}

#[test]
fn forced_tokens_are_fed() {
    let mut c = core(config(8, 8, 4), 64, 64);
    let (tx, mut rx) = mpsc::unbounded_channel();
    let options = RequestOptions {
        max_tokens: Some(4),
        forced: vec![9, 9, 9],
        top_logprobs: 2,
        capture_logits: true,
        ..RequestOptions::default()
    };
    c.submit(RequestId(0), vec![1, 2, 3], options, tx).unwrap();
    run_to_idle(&mut c);
    let mut events = Vec::new();
    while let Ok(e) = rx.try_recv() {
        events.push(e);
    }
    let ids: Vec<u32> = events
        .iter()
        .filter_map(|e| match e {
            Event::Token {
                id,
                top_logprobs,
                logits,
            } => {
                assert_eq!(top_logprobs.len(), 2);
                assert_eq!(logits.as_ref().map(Vec::len), Some(VOCAB));
                Some(*id)
            }
            _ => None,
        })
        .collect();
    // The forced ids were fed: the fourth id follows from them.
    let fake = PagedFake::new(VOCAB, 64, 64, 8);
    assert_eq!(ids, vec![9, 9, 9, fake.favoured(&[1, 2, 3, 9, 9, 9])]);
    assert_eq!(
        events.last().cloned(),
        finished(FinishReason::MaxTokens, 3, 4)
    );
}

#[test]
fn stops_at_eos_max_tokens_and_context() {
    let fake = PagedFake::new(VOCAB, 64, 64, 8);
    let p = vec![1];
    let mut expected = Vec::new();
    let mut tokens = p.clone();
    for _ in 0..3 {
        let id = fake.favoured(&tokens);
        expected.push(id);
        tokens.push(id);
    }
    let one = |capacity: usize, cfg: EngineConfig, p: Vec<u32>, o: RequestOptions| {
        let mut c = core(cfg, capacity, 64);
        let reply = run(&mut c, &[(p, o)]).0.remove(0);
        assert_eq!(c.free_blocks(), c.total_blocks());
        reply
    };
    let cfg = config(8, 8, 4);

    let eos = RequestOptions {
        stop_ids: vec![expected[2]],
        ..greedy(None)
    };
    let reply = one(64, cfg, p.clone(), eos);
    assert_eq!(reply.ids, expected, "the stop id is sent");
    assert_eq!(reply.end, finished(FinishReason::Eos, 1, 3));

    let reply = one(64, cfg, p.clone(), greedy(Some(2)));
    assert_eq!(reply.ids, expected[..2]);
    assert_eq!(reply.end, finished(FinishReason::MaxTokens, 1, 2));

    // Context 8, prompt 5: ids at positions 5, 6, 7 and 8; the last is never fed.
    let reply = one(8, cfg, prompt(5, 1), greedy(Some(1000)));
    assert_eq!(reply.end, finished(FinishReason::ContextFull, 5, 4));

    // A pool of one block under a context of 64: the bound is 16.
    let mut small = cfg;
    small.block_limit = Some(1);
    let reply = one(64, small, prompt(5, 1), greedy(Some(1000)));
    assert_eq!(reply.end, finished(FinishReason::ContextFull, 5, 12));
}

#[test]
fn sampled_draws_ignore_companions() {
    let cfg = config(8, 8, 4);
    let target = (prompt(7, 1), sampled(Some(16), 1));
    let mut c = core(cfg, 64, 64);
    let (together, _) = run(
        &mut c,
        &[
            (prompt(11, 2), sampled(Some(16), 2)),
            target.clone(),
            (prompt(3, 3), greedy(Some(16))),
        ],
    );
    let alone = solo(cfg, 64, 64, std::slice::from_ref(&target)).remove(0);
    assert_eq!(together[1], alone);
    let greedy_reply = solo(cfg, 64, 64, &[(target.0.clone(), greedy(Some(16)))]).remove(0);
    assert_ne!(alone.ids, greedy_reply.ids, "the draws are sampled");
}

/// Reads `rx` to its end: every event, the stream closed.
async fn read_all(mut rx: UnboundedReceiver<Event>) -> Reply {
    let mut reply = Reply::default();
    while let Some(event) = rx.recv().await {
        assert!(reply.end.is_none(), "an event after the last: {event:?}");
        match event {
            Event::Token { id, .. } => reply.ids.push(id),
            end => reply.end = Some(end),
        }
    }
    reply
}

const PATIENCE: Duration = Duration::from_secs(60);

#[tokio::test]
async fn burst_waits_never_refused() {
    let cfg = config(8, 8, 4);
    let fake = PagedFake::new(VOCAB, 64, 256, 8).with_delay(Duration::from_millis(1));
    let handle = spawn(cfg, move |inbox| inbox.run(fake)).unwrap();
    assert_eq!(handle.limits().pool_tokens, 256 * 16);
    let tasks: Vec<_> = (0..100)
        .map(|i| {
            let handle = handle.clone();
            tokio::spawn(async move {
                let (_, rx) = handle
                    .submit(prompt(4, i), greedy(Some(3)))
                    .await
                    .expect("a burst waits, never refused");
                read_all(rx).await
            })
        })
        .collect();
    for task in tasks {
        let reply = tokio::time::timeout(PATIENCE, task).await.unwrap().unwrap();
        assert_eq!(reply.end, finished(FinishReason::MaxTokens, 4, 3));
    }
    handle.shutdown();
    handle.join().unwrap();
    let stats = handle.stats();
    assert_eq!(stats.free_blocks, stats.total_blocks);
    assert!(stats.steps > 0);
}

#[tokio::test]
async fn device_error_fails_everything() {
    let cfg = config(8, 8, 4);
    let fake = PagedFake::new(VOCAB, 64, 64, 8)
        .failing_at(3)
        .with_delay(Duration::from_millis(20));
    let handle = spawn(cfg, move |inbox| inbox.run(fake)).unwrap();
    let (a, b, c) = tokio::join!(
        handle.submit(prompt(5, 1), greedy(None)),
        handle.submit(prompt(5, 2), greedy(None)),
        handle.submit(prompt(5, 3), greedy(None)),
    );
    for submitted in [a, b, c] {
        let (_, rx) = submitted.expect("submitted before the failure");
        let reply = tokio::time::timeout(PATIENCE, read_all(rx)).await.unwrap();
        assert!(
            matches!(&reply.end, Some(Event::Error(m)) if m.contains("planted")),
            "{reply:?}"
        );
    }
    assert_eq!(handle.health(), Health::Failed);
    assert!(handle.join().is_err(), "run returns the error");
    assert_eq!(
        handle.submit(prompt(5, 4), greedy(None)).await.err(),
        Some(SubmitError::Failed)
    );
}

#[tokio::test]
async fn shutdown_closes_streams() {
    let cfg = config(8, 8, 4);
    let fake = PagedFake::new(VOCAB, 64, 64, 8).with_delay(Duration::from_millis(5));
    let handle = spawn(cfg, move |inbox| inbox.run(fake)).unwrap();
    let mut rxs = Vec::new();
    for i in 0..3 {
        let (_, mut rx) = handle.submit(prompt(5, i), greedy(None)).await.unwrap();
        // Wait for its first token: it runs.
        let first = tokio::time::timeout(PATIENCE, rx.recv()).await.unwrap();
        assert!(matches!(first, Some(Event::Token { .. })), "{first:?}");
        rxs.push(rx);
    }
    handle.shutdown();
    for rx in rxs {
        let reply = tokio::time::timeout(PATIENCE, read_all(rx)).await.unwrap();
        assert_eq!(reply.end, Some(Event::Error("shutting down".to_string())));
    }
    handle.join().unwrap();
    assert_eq!(handle.health(), Health::Ready);
    assert_eq!(
        handle.submit(prompt(5, 4), greedy(None)).await.err(),
        Some(SubmitError::ShuttingDown)
    );
}

#[tokio::test]
async fn handle_refuses_from_the_limits() {
    let fake = PagedFake::new(VOCAB, 32, 64, 8);
    let handle = spawn(config(8, 8, 4), move |inbox| inbox.run(fake)).unwrap();
    assert_eq!(
        handle.submit(Vec::new(), greedy(None)).await.err(),
        Some(SubmitError::EmptyPrompt)
    );
    assert_eq!(
        handle.submit(prompt(32, 1), greedy(None)).await.err(),
        Some(SubmitError::TooLong {
            tokens: 32,
            context: 32
        })
    );
    // Checked by the engine: an id outside the vocabulary.
    let bad = handle.submit(vec![VOCAB as u32], greedy(None)).await.err();
    assert!(matches!(bad, Some(SubmitError::Invalid(_))), "{bad:?}");
    handle.shutdown();
    handle.join().unwrap();
}

#[test]
fn a_body_that_fails_is_returned_by_spawn() {
    let refused = spawn(config(8, 8, 4), |_| {
        Err(EngineError::Options("no device".to_string()))
    });
    assert!(matches!(refused, Err(EngineError::Options(m)) if m == "no device"));
    // `run` refuses a model whose step differs from the budget: spawn returns that.
    let fake = PagedFake::new(VOCAB, 64, 64, 16);
    let refused = spawn(config(8, 8, 4), move |inbox| inbox.run(fake));
    assert!(matches!(
        refused,
        Err(EngineError::Config(ConfigError::StepRowsDiffer { .. }))
    ));
}
