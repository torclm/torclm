//! The engine thread and its handle against the paged fake: a burst waits, cancels and
//! shutdowns fall back when the control channel is full, a device error and a shutdown end every
//! stream, a body that fails is returned by `spawn`.

mod common;

use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{Arc, Mutex, mpsc as std_mpsc};
use std::time::Duration;

use common::*;
use torclm_engine::testing::{Hooks, PagedFake, spawn_with_hooks};
use torclm_engine::{
    ConfigError, EngineConfig, EngineError, Event, FinishReason, Health, SubmitError, spawn,
};
use torclm_model::RequestId;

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

/// Runs `f` on a plain thread and waits at most `within` for it: a hang fails the test.
fn finishes_within<T: Send + 'static>(
    within: Duration,
    f: impl FnOnce() -> T + Send + 'static,
) -> T {
    let (tx, rx) = std_mpsc::channel();
    std::thread::spawn(move || {
        let _ = tx.send(f());
    });
    rx.recv_timeout(within).expect("it hangs")
}

/// A hook that, while `on`, tells the test it arrived and waits for a resume. When the engine
/// ends, the hook is dropped, and `arrived` reports it (`recv` fails).
struct Pause {
    on: Arc<AtomicBool>,
    arrived: std_mpsc::Receiver<()>,
    resume: std_mpsc::Sender<()>,
}

fn pause_hook() -> (Box<dyn FnMut() + Send>, Pause) {
    let on = Arc::new(AtomicBool::new(false));
    let (arrived_tx, arrived) = std_mpsc::channel();
    let (resume, resume_rx) = std_mpsc::channel::<()>();
    let flag = Arc::clone(&on);
    let hook = Box::new(move || {
        if flag.load(Ordering::SeqCst) {
            let _ = arrived_tx.send(());
            let _ = resume_rx.recv();
        }
    });
    (
        hook,
        Pause {
            on,
            arrived,
            resume,
        },
    )
}

impl Pause {
    /// Pauses the engine at its next hook call and waits until it is there.
    fn hold(&self) {
        self.on.store(true, Ordering::SeqCst);
        self.arrived
            .recv_timeout(PATIENCE)
            .expect("the engine reaches the hook");
        self.on.store(false, Ordering::SeqCst);
    }
}

#[tokio::test]
async fn cancel_and_shutdown_fall_back_when_the_control_channel_is_full() {
    let (after_drain, pause) = pause_hook();
    let hooks = Hooks {
        after_drain: Some(after_drain),
        ..Hooks::default()
    };
    let cfg = EngineConfig {
        control_capacity: 1,
        ..config(8, 8, 4)
    };
    // A delay per step: the request outlives the time the test takes to hold the engine.
    let fake = PagedFake::new(VOCAB, 64, 64, 8).with_delay(Duration::from_millis(10));
    let handle = spawn_with_hooks(cfg, hooks, move |inbox| inbox.run(fake)).unwrap();
    let (id, rx) = handle.submit(prompt(5, 1), greedy(None)).await.unwrap();

    // Held after a drain (the control channel empty): one unknown cancel fills it, so the real
    // cancel finds it full and takes the fallback.
    pause.hold();
    handle.cancel(RequestId(u64::MAX));
    handle.cancel(id);
    assert_eq!(handle.stats().fallbacks, 1, "the cancel took the fallback");
    pause.resume.send(()).unwrap();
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

    // The first half's leftover may still fill the channel, so the first cancel can itself take
    // the fallback: count once the engine is held, then send cancels until one is refused.
    pause.on.store(true, Ordering::SeqCst);
    handle.cancel(RequestId(u64::MAX - 1));
    pause
        .arrived
        .recv_timeout(PATIENCE)
        .expect("the engine reaches the hook");
    pause.on.store(false, Ordering::SeqCst);
    let held = handle.stats().fallbacks;
    let mut next = u64::MAX - 2;
    while handle.stats().fallbacks == held {
        assert!(next > u64::MAX - 8, "the control channel never filled");
        handle.cancel(RequestId(next));
        next -= 1;
    }
    handle.shutdown();
    assert_eq!(
        handle.stats().fallbacks,
        held + 2,
        "the shutdown took the fallback"
    );
    pause.resume.send(()).unwrap();
    let joiner = handle.clone();
    finishes_within(PATIENCE, move || joiner.join()).unwrap();
}

/// The interleaving that lost a shutdown before the loop re-checked before blocking: the
/// shutdown finds the control channel full and is held between that refusal and its fallback
/// send, while the engine drains the control channel, finds nothing to run, and goes to wait.
/// With the old loop the engine blocks for good and `join` hangs; now it sees the flag.
#[test]
fn a_shutdown_held_before_the_fallback_still_stops_an_idle_engine() {
    let (after_drain, pause) = pause_hook();
    let (full_tx, full_rx) = std_mpsc::channel();
    let (release_tx, release_rx) = std_mpsc::channel::<()>();
    let release_rx = Mutex::new(release_rx);
    let hooks = Hooks {
        after_full: Some(Box::new(move || {
            let _ = full_tx.send(());
            let _ = release_rx.lock().unwrap().recv();
        })),
        after_drain: Some(after_drain),
    };
    let cfg = EngineConfig {
        control_capacity: 1,
        ..config(8, 8, 4)
    };
    let fake = PagedFake::new(VOCAB, 64, 64, 8);
    let handle = spawn_with_hooks(cfg, hooks, move |inbox| inbox.run(fake)).unwrap();

    // Wake the idle engine and hold it after its drain: the control channel is empty.
    pause.on.store(true, Ordering::SeqCst);
    handle.cancel(RequestId(1));
    pause
        .arrived
        .recv_timeout(PATIENCE)
        .expect("the engine reaches the hook");
    // Fill the channel, then shut down from another thread: it finds the channel full and is
    // held before the fallback.
    handle.cancel(RequestId(2));
    let shutter = handle.clone();
    let shutting = std::thread::spawn(move || shutter.shutdown());
    full_rx.recv().unwrap();
    // Let the engine go: it takes the cancel, drains, and comes back to the hook (old loop) on
    // its way to waiting; or it sees the flag and ends (now), dropping the hook.
    pause.resume.send(()).unwrap();
    let back_at_the_hook = pause.arrived.recv().is_ok();
    // Only now does the shutdown reach the fallback, past the loop's last read of it.
    release_tx.send(()).unwrap();
    if back_at_the_hook {
        pause.on.store(false, Ordering::SeqCst);
        pause.resume.send(()).unwrap();
    }
    shutting.join().unwrap();
    let joiner = handle.clone();
    finishes_within(Duration::from_secs(10), move || joiner.join()).unwrap();
}
