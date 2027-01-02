//! The engine core against the paged fake (`testing::PagedFake`): requests together equal
//! requests alone, preemption resumes identically, cancels and gone receivers free their blocks
//! within one step, refusals carry their numbers, the stops are exact.

mod common;

use common::*;
use tokio::sync::mpsc;
use torclm_engine::testing::PagedFake;
use torclm_engine::{
    ConfigError, EngineConfig, EngineCore, EngineError, Event, FinishReason, RequestOptions,
    SubmitError,
};
use torclm_model::RequestId;

#[test]
fn concurrent_equals_solo_on_fake() {
    let cfg = config(8, 8, 4);
    let requests = vec![
        (prompt(5, 1), greedy(Some(12))),
        (prompt(9, 2), greedy(Some(12))),
        (prompt(13, 3), greedy(Some(12))),
    ];
    let mut c = core(cfg.clone(), 64, 64);
    let (together, _) = run(&mut c, &requests);
    assert_eq!(c.model_mut().misreads(), 0);
    assert_eq!(c.free_blocks(), c.total_blocks());
    let alone = solo(cfg.clone(), 64, 64, &requests);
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
    let mut c = core(cfg.clone(), 96, 6);
    let (together, reports) = run(&mut c, &requests);
    let preemptions: usize = reports.iter().map(|r| r.preempted.len()).sum();
    assert!(preemptions >= 1, "no preemption: {reports:?}");
    assert_eq!(c.model_mut().misreads(), 0);
    assert_eq!(c.free_blocks(), c.total_blocks());
    assert_eq!(together, solo(cfg.clone(), 96, 6, &requests));
}

#[test]
fn cancel_while_waiting() {
    let cfg = config(1, 8, 8);
    let mut c = core(cfg.clone(), 64, 64);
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
    assert_eq!(ra, solo(cfg.clone(), 64, 64, &[a])[0]);
    assert_eq!(c.free_blocks(), c.total_blocks());
}

#[test]
fn cancel_mid_prefill_frees_blocks() {
    let cfg = config(2, 8, 4);
    let mut c = core(cfg.clone(), 64, 64);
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
    assert_eq!(ra, solo(cfg.clone(), 64, 64, &[a])[0]);
    assert_eq!(c.free_blocks(), c.total_blocks());
    assert_eq!(c.model_mut().misreads(), 0);
}

#[test]
fn cancel_mid_decode_frees_blocks() {
    let cfg = config(2, 8, 4);
    let mut c = core(cfg.clone(), 64, 64);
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
    assert_eq!(ra, solo(cfg.clone(), 64, 64, &[a])[0]);
    assert_eq!(c.free_blocks(), c.total_blocks());
}

#[test]
fn dropped_receiver_counts_as_cancel() {
    let cfg = config(2, 8, 4);
    let mut c = core(cfg.clone(), 64, 64);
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
    assert_eq!(ra, solo(cfg.clone(), 64, 64, &[a])[0]);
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
    let mut small = core(cfg.clone(), 64, 64);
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

/// A model whose step holds tables for only `1` request.
struct OneTable(PagedFake);

impl torclm_engine::Step for OneTable {
    fn step(&mut self, batch: &torclm_model::StepBatch) -> Result<Vec<Vec<f32>>, EngineError> {
        self.0.step(batch)
    }
    fn capacity(&self) -> usize {
        self.0.capacity()
    }
    fn max_rows(&self) -> usize {
        self.0.max_rows()
    }
    fn max_sequences(&self) -> usize {
        1
    }
    fn pool_blocks(&self) -> usize {
        self.0.pool_blocks()
    }
    fn vocab(&self) -> usize {
        self.0.vocab()
    }
}

#[test]
fn more_running_than_the_model_holds_is_refused() {
    let fake = || OneTable(PagedFake::new(VOCAB, 64, 64, 8));
    assert!(matches!(
        EngineCore::new(fake(), config(2, 8, 4)),
        Err(EngineError::Config(ConfigError::RunningAboveModel {
            max_running: 2,
            model_sequences: 1
        }))
    ));
    assert!(EngineCore::new(fake(), config(1, 8, 4)).is_ok());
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
                ..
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
        let mut c = core(cfg.clone(), capacity, 64);
        let reply = run(&mut c, &[(p, o)]).0.remove(0);
        assert_eq!(c.free_blocks(), c.total_blocks());
        reply
    };
    let cfg = config(8, 8, 4);

    let eos = RequestOptions {
        stop_ids: vec![expected[2]],
        ..greedy(None)
    };
    let reply = one(64, cfg.clone(), p.clone(), eos);
    assert_eq!(reply.ids, expected, "the stop id is sent");
    assert_eq!(reply.end, finished(FinishReason::Eos, 1, 3));

    let reply = one(64, cfg.clone(), p.clone(), greedy(Some(2)));
    assert_eq!(reply.ids, expected[..2]);
    assert_eq!(reply.end, finished(FinishReason::MaxTokens, 1, 2));

    // Context 8, prompt 5: prompt + reply = 8, ids at positions 5, 6 and 7. Unlimited or more
    // than the context leaves: `ContextFull`; exactly what it leaves: `MaxTokens`.
    let reply = one(8, cfg.clone(), prompt(5, 1), greedy(None));
    assert_eq!(reply.end, finished(FinishReason::ContextFull, 5, 3));
    let reply = one(8, cfg.clone(), prompt(5, 1), greedy(Some(1000)));
    assert_eq!(reply.end, finished(FinishReason::ContextFull, 5, 3));
    let reply = one(8, cfg.clone(), prompt(5, 1), greedy(Some(3)));
    assert_eq!(reply.end, finished(FinishReason::MaxTokens, 5, 3));
    // A prompt of context − 1 tokens still gets one id.
    let reply = one(8, cfg.clone(), prompt(7, 1), greedy(None));
    assert_eq!(reply.end, finished(FinishReason::ContextFull, 7, 1));

    // A pool of one block under a context of 64: the bound is 16.
    let mut small = cfg;
    small.block_limit = Some(1);
    let reply = one(64, small, prompt(5, 1), greedy(Some(1000)));
    assert_eq!(reply.end, finished(FinishReason::ContextFull, 5, 11));
}

#[test]
fn sampled_draws_ignore_companions() {
    let cfg = config(8, 8, 4);
    let target = (prompt(7, 1), sampled(Some(16), 1));
    let mut c = core(cfg.clone(), 64, 64);
    let (together, _) = run(
        &mut c,
        &[
            (prompt(11, 2), sampled(Some(16), 2)),
            target.clone(),
            (prompt(3, 3), greedy(Some(16))),
        ],
    );
    let alone = solo(cfg.clone(), 64, 64, std::slice::from_ref(&target)).remove(0);
    assert_eq!(together[1], alone);
    let greedy_reply = solo(cfg.clone(), 64, 64, &[(target.0.clone(), greedy(Some(16)))]).remove(0);
    assert_ne!(alone.ids, greedy_reply.ids, "the draws are sampled");
}

/// One request of 10 steps (a 3-token prompt: one prefill step, then 9 decode steps) on a fake
/// that sleeps `delay` a step; the core, after the steps ran.
fn ten_steps(timing: bool) -> (EngineCore<PagedFake>, std::time::Duration) {
    let cfg = config(8, 8, 4);
    let fake = PagedFake::new(VOCAB, 64, 64, cfg.model_rows())
        .with_delay(std::time::Duration::from_millis(3));
    let mut c = EngineCore::new(fake, cfg).expect("a valid engine");
    c.set_phase_timing(timing);
    let (tx, _rx) = mpsc::unbounded_channel();
    c.submit(RequestId(0), prompt(3, 1), greedy(Some(10)), tx)
        .expect("accepted");
    let started = std::time::Instant::now();
    let mut steps = 0;
    while !c.is_idle() {
        c.step().expect("a step");
        steps += 1;
    }
    assert_eq!(steps, 10);
    (c, started.elapsed())
}

#[test]
fn phase_times_are_off_by_default() {
    let (c, _) = ten_steps(false);
    assert!(c.phase_times().is_none());
    // Switching on starts from zero; switching off drops them.
    let mut c = c;
    c.set_phase_timing(true);
    assert_eq!(c.phase_times().map(|p| p.steps), Some(0));
    c.set_phase_timing(false);
    assert!(c.phase_times().is_none());
}

#[test]
fn phase_times_count_every_step() {
    let (c, wall) = ten_steps(true);
    let p = c.phase_times().expect("timing is on");
    assert_eq!(p.steps, 10);
    assert_eq!(p.replays, 0);
    for (name, t) in [
        ("sampling", p.sampling),
        ("schedule", p.schedule),
        ("stage", p.stage),
        ("launch", p.launch),
        ("wait", p.wait),
    ] {
        assert!(!t.is_zero(), "{name} was not counted");
    }
    // The fake sleeps a third of its 3 ms in each of stage, launch and wait.
    assert!(p.wait >= std::time::Duration::from_millis(10));
    let sum = p.sampling + p.schedule + p.stage + p.launch + p.wait;
    assert!(
        sum <= wall,
        "the phases ({sum:?}) outlast the wall time ({wall:?})"
    );
    assert_eq!(p.per_step().steps, 10);
}

/// Greedy requests without log-probabilities, penalties or captured logits take the device's
/// greedy choice (`Step::step_argmax`, one id a row, 0.7.0); a step holding any other request
/// copies the logits; the replies are the same either way.
#[test]
fn greedy_steps_take_the_device_choice() {
    let greedy_only = vec![
        (prompt(5, 1), greedy(Some(6))),
        (prompt(9, 2), greedy(Some(6))),
    ];
    let mut c = core(config(8, 8, 4), 64, 64);
    let (replies, _) = run(&mut c, &greedy_only);
    let fake = c.model_mut();
    assert!(fake.steps() > 0);
    assert_eq!(fake.argmax_steps(), fake.steps());
    assert_eq!(replies, solo(config(8, 8, 4), 64, 64, &greedy_only));

    let with_logprobs = RequestOptions {
        top_logprobs: 2,
        ..greedy(Some(6))
    };
    let mixed = vec![
        (prompt(5, 1), greedy(Some(6))),
        (prompt(9, 2), with_logprobs),
    ];
    let mut c = core(config(8, 8, 4), 64, 64);
    let (replies, _) = run(&mut c, &mixed);
    // The steps holding the log-probabilities' rows copied the logits; once it ended, the
    // greedy request's steps take the device's choice.
    let fake = c.model_mut();
    assert!(fake.argmax_steps() < fake.steps());
    // The greedy request's ids are the device-path ones.
    assert_eq!(
        replies[0].ids,
        solo(config(8, 8, 4), 64, 64, &greedy_only)[0].ids
    );
    let mut c = core(config(8, 8, 4), 64, 64);
    run(&mut c, &[(prompt(5, 1), sampled(Some(6), 3))]);
    assert_eq!(c.model_mut().argmax_steps(), 0);
}

/// A non-finite row on the device path fails only the request that owns it (as the host path).
#[test]
fn a_non_finite_row_fails_only_its_request() {
    struct NanFor(PagedFake, u64);
    impl torclm_engine::Step for NanFor {
        fn step(&mut self, batch: &torclm_model::StepBatch) -> Result<Vec<Vec<f32>>, EngineError> {
            let mut rows = self.0.step(batch)?;
            for (i, &r) in batch.logit_rows().iter().enumerate() {
                if batch.rows()[r].request == RequestId(self.1) {
                    rows[i][3] = f32::NAN;
                }
            }
            Ok(rows)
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
    }
    let mut c =
        EngineCore::new(NanFor(PagedFake::new(VOCAB, 64, 64, 8), 1), config(8, 8, 4)).unwrap();
    let (tx0, mut rx0) = mpsc::unbounded_channel();
    let (tx1, mut rx1) = mpsc::unbounded_channel();
    c.submit(RequestId(0), prompt(5, 1), greedy(Some(4)), tx0)
        .unwrap();
    c.submit(RequestId(1), prompt(5, 2), greedy(Some(4)), tx1)
        .unwrap();
    for _ in 0..100 {
        if c.is_idle() {
            break;
        }
        c.step().expect("the engine keeps running");
    }
    let (mut ok, mut bad) = (Reply::default(), Reply::default());
    drain(&mut rx0, &mut ok);
    drain(&mut rx1, &mut bad);
    assert_eq!(ok.ids.len(), 4, "{ok:?}");
    assert!(bad.ids.is_empty(), "{bad:?}");
    assert!(
        format!("{:?}", bad.end).contains("index 3") || format!("{:?}", bad.end).contains("3"),
        "{bad:?}"
    );
}
