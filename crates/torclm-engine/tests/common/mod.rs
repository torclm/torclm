//! Helpers shared by the engine's tests: configurations, prompts, options, and the replies a
//! request received.

// Each test file uses its own subset.
#![allow(dead_code)]

use std::time::Duration;

use tokio::sync::mpsc::{self, UnboundedReceiver};
use torclm_engine::testing::PagedFake;
use torclm_engine::{
    EngineConfig, EngineCore, Event, FinishReason, RequestOptions, Sampling, StepReport,
};
use torclm_model::RequestId;

pub const VOCAB: usize = 32;

pub fn config(max_running: usize, step_rows: usize, prefill_cap: usize) -> EngineConfig {
    EngineConfig {
        max_running,
        step_rows,
        prefill_cap,
        prompt_rows_alone: step_rows,
        control_capacity: 64,
        block_limit: None,
        prefix_cache: None,
        spec: None,
        events: None,
    }
}

pub fn core(cfg: EngineConfig, capacity: usize, pool_blocks: usize) -> EngineCore<PagedFake> {
    let fake = PagedFake::new(VOCAB, capacity, pool_blocks, cfg.model_rows());
    EngineCore::new(fake, cfg).expect("a valid engine")
}

pub fn greedy(max_tokens: Option<usize>) -> RequestOptions {
    RequestOptions {
        max_tokens,
        ..RequestOptions::default()
    }
}

pub fn sampled(max_tokens: Option<usize>, seed: u64) -> RequestOptions {
    RequestOptions {
        max_tokens,
        sampling: Sampling {
            temperature: 0.6,
            top_k: 0,
            top_p: 1.0,
            presence_penalty: 0.0,
            frequency_penalty: 0.0,
            seed,
        },
        ..RequestOptions::default()
    }
}

/// A prompt of `len` ids, different for each `salt`.
pub fn prompt(len: usize, salt: u32) -> Vec<u32> {
    (0..len as u32)
        .map(|i| (i * 7 + salt * 5 + 3) % VOCAB as u32)
        .collect()
}

/// What a request received: its ids, and how it ended (`None`: not yet).
#[derive(Debug, Default, Clone, PartialEq)]
pub struct Reply {
    pub ids: Vec<u32>,
    pub end: Option<Event>,
}

/// Every event `rx` holds now, added to `reply`.
pub fn drain(rx: &mut UnboundedReceiver<Event>, reply: &mut Reply) {
    while let Ok(event) = rx.try_recv() {
        assert!(reply.end.is_none(), "an event after the last: {event:?}");
        match event {
            Event::Token { id, .. } => reply.ids.push(id),
            end => reply.end = Some(end),
        }
    }
}

/// Steps until idle; the reports.
pub fn run_to_idle(core: &mut EngineCore<PagedFake>) -> Vec<StepReport> {
    let mut reports = Vec::new();
    while !core.is_idle() {
        reports.push(core.step().expect("a step"));
        assert!(reports.len() < 10_000, "the engine does not finish");
    }
    reports
}

/// Submits each `(prompt, options)` as request `i`, runs to idle; the replies.
pub fn run(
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
pub fn solo(
    cfg: EngineConfig,
    capacity: usize,
    pool: usize,
    requests: &[(Vec<u32>, RequestOptions)],
) -> Vec<Reply> {
    requests
        .iter()
        .map(|r| {
            let mut c = core(cfg.clone(), capacity, pool);
            run(&mut c, std::slice::from_ref(r)).0.remove(0)
        })
        .collect()
}

/// The end of a request the prefix cache did not help (off, or a miss).
pub fn finished(
    reason: FinishReason,
    prompt_tokens: usize,
    completion_tokens: usize,
) -> Option<Event> {
    Some(Event::Finished {
        reason,
        prompt_tokens,
        completion_tokens,
        cached_tokens: 0,
        spec: None,
    })
}

/// Reads `rx` to its end: every event, the stream closed.
pub async fn read_all(mut rx: UnboundedReceiver<Event>) -> Reply {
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

pub const PATIENCE: Duration = Duration::from_secs(60);
