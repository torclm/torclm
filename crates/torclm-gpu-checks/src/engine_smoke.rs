//! `engine_smoke`: the engine thread on the real model. [`spawn`] opens the device and the
//! session on the engine thread (a KV pool of 32,768 tokens, steps of 2,048 rows), the oracle
//! prompts are submitted at once, greedy, 32 ids each, the prefix cache on as `torclm serve` runs
//! by default: every request must finish and no block may be held afterwards (free + cached =
//! the pool). Prints the steps, the rows per step and the preemptions; how many
//! leading ids equal the reference's greedy ids is printed for information (batching may change
//! a near tie; the equality checks are the oracle rule's, elsewhere).

use std::path::Path;
use std::time::Instant;

use torclm_engine::{
    EngineConfig, Event, FinishReason, ROPE_AS_CONFIGURED, RequestOptions, Session, SessionOptions,
    checkpoint_name, prefix_root, spawn,
};
use torclm_gpu::{DEFAULT_HOST_RESERVE_BYTES, Gpu};
use torclm_oracle::read_dir;

/// The KV pool, and each request's context cap: 32,768 tokens.
const KV_TOKENS: usize = 32_768;

/// Rows of one step: the engine's default budget.
const STEP_ROWS: usize = 2048;

/// Ids generated per prompt.
const MAX_TOKENS: usize = 32;

fn text(e: impl std::fmt::Display) -> String {
    e.to_string()
}

/// What one request received.
struct Reply {
    ids: Vec<u32>,
    end: Option<Event>,
}

/// Runs the smoke check; `Err` names what went wrong.
pub fn check(model_dir: &Path, oracle_dir: &Path) -> Result<(), String> {
    let (manifest, references) = read_dir(oracle_dir).map_err(text)?;
    let checkpoint = checkpoint_name(model_dir).map_err(text)?;
    let weights = torclm_families::open(model_dir)
        .map_err(text)?
        .weight_format();
    let config = EngineConfig {
        step_rows: STEP_ROWS,
        prompt_rows_alone: STEP_ROWS,
        prefix_cache: Some(prefix_root(
            &checkpoint,
            weights,
            ROPE_AS_CONFIGURED,
            crate::precision(),
            false,
        )),
        ..EngineConfig::default()
    };
    let options = SessionOptions {
        context: KV_TOKENS,
        kv_tokens: KV_TOKENS,
        step_rows: STEP_ROWS,
        max_running: config.max_running,
        reserve: DEFAULT_HOST_RESERVE_BYTES,
        reproducible: false,
        precision: crate::precision(),
        launch: crate::launch_options(),
    };
    let dir = model_dir.to_path_buf();
    let started = Instant::now();
    let handle = spawn(config, move |inbox| {
        // The device and the model live on the engine thread only.
        let gpu = Gpu::open(0)?;
        let family = torclm_families::open(&dir)?;
        let session = Session::open(&gpu, &dir, family, &options)?;
        inbox.run(session)
    })
    .map_err(|e| format!("starting the engine: {e}"))?;
    let limits = handle.limits();
    println!(
        "INFO engine_smoke: ready in {:.1} s; context {}, pool {} tokens, {} running, step {} rows",
        started.elapsed().as_secs_f64(),
        limits.context,
        limits.pool_tokens,
        limits.max_running,
        limits.step_rows
    );

    let options = RequestOptions {
        max_tokens: Some(MAX_TOKENS),
        stop_ids: manifest.eos_token_ids.clone(),
        ..RequestOptions::default()
    };
    let started = Instant::now();
    // Every prompt from its own thread, so they reach the engine together.
    let replies: Vec<Result<Reply, String>> = std::thread::scope(|scope| {
        let workers: Vec<_> = references
            .iter()
            .map(|reference| {
                let (handle, options) = (&handle, options.clone());
                scope.spawn(move || {
                    let (_, mut rx) = handle
                        .blocking_submit(reference.input_ids.clone(), options)
                        .map_err(|e| format!("{}: refused: {e}", reference.id))?;
                    let mut reply = Reply {
                        ids: Vec::new(),
                        end: None,
                    };
                    while let Some(event) = rx.blocking_recv() {
                        match event {
                            Event::Token { id, .. } => reply.ids.push(id),
                            end => reply.end = Some(end),
                        }
                    }
                    Ok(reply)
                })
            })
            .collect();
        workers
            .into_iter()
            .map(|w| {
                w.join()
                    .unwrap_or_else(|_| Err("a submitting thread panicked".to_string()))
            })
            .collect()
    });
    let seconds = started.elapsed().as_secs_f64();
    handle.shutdown();
    let joined = handle.join();
    // Read once the thread ended: the counts of its last step are in.
    let stats = handle.stats();

    let mut failures = Vec::new();
    let mut generated = 0;
    for (reference, reply) in references.iter().zip(replies) {
        let reply = match reply {
            Ok(reply) => reply,
            Err(e) => {
                failures.push(e);
                continue;
            }
        };
        let same = reply
            .ids
            .iter()
            .zip(&reference.greedy_ids)
            .take_while(|(a, b)| a == b)
            .count();
        generated += reply.ids.len();
        let finished = matches!(
            reply.end,
            Some(Event::Finished {
                reason: FinishReason::Eos | FinishReason::MaxTokens,
                completion_tokens,
                ..
            }) if completion_tokens == reply.ids.len()
        );
        println!(
            "INFO engine_smoke: {}: prompt {} tokens, {} ids, {:?}; first {same} equal to the \
             reference's greedy ids",
            reference.id,
            reference.input_ids.len(),
            reply.ids.len(),
            reply.end
        );
        if !finished {
            failures.push(format!("{}: did not finish: {:?}", reference.id, reply.end));
        }
    }
    println!(
        "INFO engine_smoke: {} requests, {generated} ids in {seconds:.2} s; {} steps, {:.1} rows \
         per step (peak {}), {} preemptions; {} prompt tokens from the prefix cache; once idle \
         {} blocks held, {} free + {} cached of {}",
        references.len(),
        stats.steps,
        stats.rows as f64 / stats.steps.max(1) as f64,
        stats.peak_rows,
        stats.preemptions,
        stats.cached_tokens,
        stats.referenced_blocks,
        stats.free_blocks,
        stats.cached_blocks,
        stats.total_blocks
    );
    if stats.referenced_blocks != 0 || stats.free_blocks + stats.cached_blocks != stats.total_blocks
    {
        failures.push(format!(
            "once idle: {} blocks held, {} free + {} cached of {}",
            stats.referenced_blocks, stats.free_blocks, stats.cached_blocks, stats.total_blocks
        ));
    }
    if let Err(e) = joined {
        failures.push(format!("the engine thread: {e}"));
    }
    if failures.is_empty() {
        Ok(())
    } else {
        Err(failures.join("; "))
    }
}
