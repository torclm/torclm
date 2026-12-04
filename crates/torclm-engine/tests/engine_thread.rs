//! The engine thread and its handle against the paged fake: a burst waits, cancels and
//! shutdowns fall back when the control channel is full, a device error and a shutdown end every
//! stream, a body that fails is returned by `spawn`.

mod common;

use std::time::Duration;

use common::*;
use torclm_engine::testing::PagedFake;
use torclm_engine::{
    ConfigError, EngineConfig, EngineError, Event, FinishReason, Health, SubmitError, spawn,
};

#[tokio::test]
async fn burst_waits_never_refused() {
    let cfg = config(8, 8, 4);
    let fake = PagedFake::new(VOCAB, 64, 256, 8).with_delay(Duration::from_millis(20));
    let handle = spawn(cfg, move |inbox| inbox.run(fake)).unwrap();
    assert_eq!(handle.limits().pool_tokens, 256 * 16);
    // A first request keeps the engine in its steps, so the burst lands while it computes.
    let (_, mut rx) = handle
        .submit(prompt(4, 999), greedy(Some(30)))
        .await
        .unwrap();
    let first = tokio::time::timeout(PATIENCE, rx.recv()).await.unwrap();
    assert!(matches!(first, Some(Event::Token { .. })), "{first:?}");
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
    assert!(
        stats.control_waits > 0,
        "the control channel never filled: the burst did not test waiting"
    );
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

/// Runs `f` on a plain thread and waits at most `PATIENCE` for it: a hang fails the test.
fn within_patience<T: Send + 'static>(f: impl FnOnce() -> T + Send + 'static) -> T {
    let (tx, rx) = std::sync::mpsc::channel();
    std::thread::spawn(move || {
        let _ = tx.send(f());
    });
    rx.recv_timeout(PATIENCE).expect("no hang")
}

#[tokio::test]
async fn cancel_and_shutdown_fall_back_when_the_control_channel_is_full() {
    // A control channel of 1 and slow steps: cancels sent during a step find it full.
    let cfg = EngineConfig {
        control_capacity: 1,
        ..config(8, 8, 4)
    };
    let fake = PagedFake::new(VOCAB, 64, 64, 8).with_delay(Duration::from_millis(100));
    let handle = spawn(cfg, move |inbox| inbox.run(fake)).unwrap();
    let (id, mut rx) = handle.submit(prompt(5, 1), greedy(None)).await.unwrap();
    let first = tokio::time::timeout(PATIENCE, rx.recv()).await.unwrap();
    assert!(matches!(first, Some(Event::Token { .. })), "{first:?}");
    // The engine is in a step: one unknown cancel fills the channel, the real one falls back.
    handle.cancel(torclm_model::RequestId(u64::MAX));
    handle.cancel(id);
    assert!(
        handle.stats().fallbacks >= 1,
        "the cancel took the fallback"
    );
    let reply = tokio::time::timeout(PATIENCE, read_all(rx)).await.unwrap();
    assert!(
        matches!(
            reply.end,
            Some(Event::Finished {
                reason: FinishReason::Cancelled,
                ..
            })
        ),
        "{reply:?}"
    );

    // Idle now; fill the channel again and shut down: the shutdown is not lost.
    let (_, mut rx) = handle.submit(prompt(5, 2), greedy(None)).await.unwrap();
    let first = tokio::time::timeout(PATIENCE, rx.recv()).await.unwrap();
    assert!(matches!(first, Some(Event::Token { .. })), "{first:?}");
    let fallbacks = handle.stats().fallbacks;
    handle.cancel(torclm_model::RequestId(u64::MAX - 1));
    handle.shutdown();
    assert!(
        handle.stats().fallbacks > fallbacks,
        "the shutdown took the fallback"
    );
    let reply = tokio::time::timeout(PATIENCE, read_all(rx)).await.unwrap();
    assert_eq!(reply.end, Some(Event::Error("shutting down".to_string())));
    let joiner = handle.clone();
    within_patience(move || joiner.join()).unwrap();
}

#[test]
fn a_shutdown_reaches_an_idle_engine() {
    // Nothing runs: the engine waits on the control channel (capacity 1), which a few cancels
    // fill as the shutdown is sent, so it goes to either channel. The exact lost-shutdown
    // interleaving (the shutdown on the fallback after the loop read it, while the engine drains
    // the control channel and goes idle) is too narrow to force without a hook in the loop; the
    // re-check before `blocking_recv` closes it by construction (see `EngineInbox::run`).
    for round in 0..50 {
        let cfg = EngineConfig {
            control_capacity: 1,
            ..config(8, 8, 4)
        };
        let fake = PagedFake::new(VOCAB, 64, 64, 8);
        let handle = spawn(cfg, move |inbox| inbox.run(fake)).unwrap();
        for i in 0..round % 5 {
            handle.cancel(torclm_model::RequestId(1_000 + i as u64));
        }
        handle.shutdown();
        let joiner = handle.clone();
        within_patience(move || joiner.join()).unwrap();
    }
}
