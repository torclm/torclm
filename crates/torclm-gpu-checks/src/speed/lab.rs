//! The measurements on [`EngineCore`] driven step by step on the checks' thread: decode windows
//! at batch 1, 4 and 8, the reproducible mode's cost, the chunk cap, the upload's share of a
//! decode step.

use std::time::Instant;

use tokio::sync::mpsc::error::TryRecvError;
use tokio::sync::mpsc::{UnboundedReceiver, unbounded_channel};
use torclm_engine::{EngineConfig, EngineCore, EngineError, Event, RequestOptions, Session, Step};
use torclm_model::{RequestId, RowKind, StepBatch};

use super::*;
use crate::engine_equality::Borrowed;

/// A request in a run on the core: its receiver and the ids it received.
struct Live {
    id: RequestId,
    rx: UnboundedReceiver<Event>,
    tokens: usize,
    /// When its last id was read.
    last: Option<Instant>,
}

fn submit<S: Step>(
    core: &mut EngineCore<S>,
    id: u64,
    prompt: &[u32],
    options: RequestOptions,
) -> Result<Live, String> {
    let (tx, rx) = unbounded_channel();
    core.submit(RequestId(id), prompt.to_vec(), options, tx)
        .map_err(|e| format!("request {id} refused: {e}"))?;
    Ok(Live {
        id: RequestId(id),
        rx,
        tokens: 0,
        last: None,
    })
}

/// One step, then every event read; an end or an error is a failed measurement (nothing should
/// end inside a run).
fn step<S: Step>(core: &mut EngineCore<S>, live: &mut [Live]) -> Result<(), String> {
    core.step().map_err(|e| format!("a step failed: {e}"))?;
    let now = Instant::now();
    for l in live.iter_mut() {
        loop {
            match l.rx.try_recv() {
                Ok(Event::Token { .. }) => {
                    l.tokens += 1;
                    l.last = Some(now);
                }
                Ok(Event::Finished { reason, .. }) => {
                    return Err(format!("request {} ended early: {reason:?}", l.id.0));
                }
                Ok(Event::Error(e)) => return Err(format!("request {}: {e}", l.id.0)),
                Err(TryRecvError::Empty) => break,
                Err(TryRecvError::Disconnected) => {
                    return Err(format!("request {}: its events stopped", l.id.0));
                }
            }
        }
    }
    Ok(())
}

/// Steps until `done` holds, at most [`MAX_STEPS`] steps; returns the steps run.
fn step_until<S: Step>(
    core: &mut EngineCore<S>,
    live: &mut [Live],
    done: impl Fn(&[Live]) -> bool,
) -> Result<usize, String> {
    let mut steps = 0;
    while !done(live) {
        if steps == MAX_STEPS {
            return Err(format!("still busy after {MAX_STEPS} steps"));
        }
        step(core, live)?;
        steps += 1;
    }
    Ok(steps)
}

/// Cancels every request of the run; the core must then be idle with every block free.
fn end<S: Step>(core: &mut EngineCore<S>, live: &[Live]) -> Result<(), String> {
    for l in live {
        core.cancel(l.id);
    }
    // No block held once idle: every block free, or cached when the prefix cache is on.
    if !core.is_idle()
        || core.referenced_blocks() != 0
        || core.free_blocks() + core.cached_blocks() != core.total_blocks()
    {
        return Err(format!(
            "after the run: idle {}, {} blocks held, {} free + {} cached of {}",
            core.is_idle(),
            core.referenced_blocks(),
            core.free_blocks(),
            core.cached_blocks(),
            core.total_blocks()
        ));
    }
    Ok(())
}

/// One decode window.
#[derive(Debug, Clone, Copy)]
struct Window {
    /// Ids generated in the window, all requests together, per second.
    tokens_per_s: f64,
    /// Wall time per step of the window.
    ms_per_step: f64,
}

/// Submits `n` copies of `prompt` (seeds 0 to n-1), steps until each has its first id, then
/// times [`DECODE_TOKENS`] decode steps.
fn decode_window<S: Step>(
    core: &mut EngineCore<S>,
    inputs: &Inputs,
    n: usize,
    prompt: &[u32],
) -> Result<Window, String> {
    let mut live = (0..n as u64)
        .map(|i| submit(core, i, prompt, inputs.options(i)?))
        .collect::<Result<Vec<_>, _>>()?;
    step_until(core, &mut live, |live| live.iter().all(|l| l.tokens > 0))?;
    let start: Vec<usize> = live.iter().map(|l| l.tokens).collect();
    let started = Instant::now();
    let steps = step_until(core, &mut live, |live| {
        live.iter()
            .zip(&start)
            .all(|(l, s)| l.tokens - s >= DECODE_TOKENS)
    })?;
    let seconds = started.elapsed().as_secs_f64();
    let tokens: usize = live.iter().zip(&start).map(|(l, s)| l.tokens - s).sum();
    end(core, &live)?;
    Ok(Window {
        tokens_per_s: tokens as f64 / seconds,
        ms_per_step: seconds * 1000.0 / steps as f64,
    })
}

/// The session and what the measurements share.
pub(super) struct Lab<'s, 'g> {
    pub(super) session: &'s mut Session<'g>,
    pub(super) inputs: &'s Inputs,
    pub(super) pool: usize,
    /// Batch-1 decode in the default mode, short and 4K, once measured.
    pub(super) batch1: Option<(f64, f64)>,
}

impl Lab<'_, '_> {
    /// The median decode window of `n` requests of `prompt` (`reproducible`: every projection on
    /// the tensor-core GEMM), printed as `label`. `None` when `n` such requests cannot all hold
    /// their window in the pool (printed).
    fn decode(
        &mut self,
        label: &str,
        n: usize,
        prompt: &[u32],
        reproducible: bool,
    ) -> Result<Option<Window>, String> {
        let need = n * (prompt.len() + DECODE_TOKENS + 16);
        if need > self.pool {
            println!(
                "INFO speed {label}: skipped: {n} requests of {} tokens need {need} slots, the \
                 pool has {}",
                prompt.len(),
                self.pool
            );
            return Ok(None);
        }
        self.session.set_reproducible(reproducible);
        let runs = {
            let mut core =
                EngineCore::new(Borrowed::new(&mut *self.session), EngineConfig::default())
                    .map_err(text)?;
            repeat(|| decode_window(&mut core, self.inputs, n, prompt))
        };
        self.session.set_reproducible(false);
        let runs = runs?;
        let rates: Vec<f64> = runs.iter().map(|w| w.tokens_per_s).collect();
        let steps: Vec<f64> = runs.iter().map(|w| w.ms_per_step).collect();
        let window = Window {
            tokens_per_s: median(&rates)?,
            ms_per_step: median(&steps)?,
        };
        println!(
            "INFO speed {label}: {n} request(s), prompt {} tokens, {DECODE_TOKENS} decode steps: \
             {:.2} tokens/s in total, {:.1} ms per step (runs: {} tokens/s){}",
            prompt.len(),
            window.tokens_per_s,
            window.ms_per_step,
            list(&rates, 2),
            if reproducible { "; reproducible" } else { "" }
        );
        Ok(Some(window))
    }

    /// Like [`decode`](Lab::decode), for a measurement that must run.
    fn decode_needed(
        &mut self,
        label: &str,
        n: usize,
        prompt: &[u32],
        reproducible: bool,
    ) -> Result<Window, String> {
        self.decode(label, n, prompt, reproducible)?
            .ok_or_else(|| format!("{label}: the pool of {} tokens is too small", self.pool))
    }

    fn batch1_default(&mut self) -> Result<(f64, f64), String> {
        if let Some(rates) = self.batch1 {
            return Ok(rates);
        }
        let (short, long) = (self.inputs.short.clone(), self.inputs.long.clone());
        let a = self.decode_needed("batch1 short", 1, &short, false)?;
        let b = self.decode_needed("batch1 4K", 1, &long, false)?;
        self.batch1 = Some((a.tokens_per_s, b.tokens_per_s));
        Ok((a.tokens_per_s, b.tokens_per_s))
    }

    pub(super) fn decode_batch1(&mut self) -> Result<(), String> {
        let (short, long) = self.batch1_default()?;
        let a = verdict(
            short >= DECODE_1_SHORT_TARGET,
            format!(
                "batch-1 decode after {} tokens {short:.2} tokens/s (target ≥ {DECODE_1_SHORT_TARGET})",
                self.inputs.short.len()
            ),
        );
        let b = verdict(
            long >= DECODE_1_LONG_TARGET,
            format!(
                "batch-1 decode after {} tokens {long:.2} tokens/s (target ≥ {DECODE_1_LONG_TARGET})",
                self.inputs.long.len()
            ),
        );
        both(a, b)
    }

    pub(super) fn decode_batch4(&mut self) -> Result<(), String> {
        let (mid, long) = (self.inputs.mid.clone(), self.inputs.long.clone());
        let at_1k = self.decode_needed("batch4 1K", 4, &mid, false)?;
        self.decode("batch4 4K (information)", 4, &long, false)?;
        verdict(
            at_1k.tokens_per_s >= DECODE_4_TARGET,
            format!(
                "4 requests at {} tokens {:.2} tokens/s in total (target ≥ {DECODE_4_TARGET})",
                mid.len(),
                at_1k.tokens_per_s
            ),
        )
    }

    pub(super) fn decode_batch8(&mut self) -> Result<(), String> {
        let (mid, long) = (self.inputs.mid.clone(), self.inputs.long.clone());
        self.decode_needed("batch8 1K (information)", 8, &mid, false)?;
        self.decode("batch8 4K (information)", 8, &long, false)?;
        Ok(())
    }

    pub(super) fn reproducible_cost(&mut self) -> Result<(), String> {
        let (short_default, long_default) = self.batch1_default()?;
        let (short, long) = (self.inputs.short.clone(), self.inputs.long.clone());
        let a = self.decode_needed("batch1 short", 1, &short, true)?;
        let b = self.decode_needed("batch1 4K", 1, &long, true)?;
        for (what, default, on) in [
            ("short", short_default, a.tokens_per_s),
            ("4K", long_default, b.tokens_per_s),
        ] {
            println!(
                "INFO speed reproducible cost {what}: {on:.2} tokens/s against {default:.2} by \
                 default: {:.1}% slower (design estimate 10-25%)",
                (1.0 - on / default) * 100.0
            );
        }
        Ok(())
    }

    pub(super) fn chunk_cap(&mut self) -> Result<(), String> {
        let (short, long) = (self.inputs.short.clone(), self.inputs.long.clone());
        for cap in CHUNK_CAPS {
            let config = EngineConfig {
                prefill_cap: cap,
                ..EngineConfig::default()
            };
            let runs = {
                let mut core =
                    EngineCore::new(Borrowed::new(&mut *self.session), config).map_err(text)?;
                repeat(|| chunk_run(&mut core, self.inputs, &short, &long))?
            };
            let pick = |f: fn(&Chunked) -> f64| runs.iter().map(f).collect::<Vec<_>>();
            let (means, maxes, ttfts) = (
                pick(|r| r.mean_gap_ms),
                pick(|r| r.max_gap_ms),
                pick(|r| r.ttft_s),
            );
            println!(
                "INFO speed chunk cap {cap}: while a {}-token prompt prefills, the decoding \
                 request's gaps: mean {:.1} ms, max {:.1} ms ({} gaps); the prompt's first id \
                 after {:.2} s (runs: mean {} ms; max {} ms; first id {} s)",
                long.len(),
                median(&means)?,
                median(&maxes)?,
                runs[0].gaps,
                median(&ttfts)?,
                list(&means, 1),
                list(&maxes, 1),
                list(&ttfts, 2)
            );
        }
        Ok(())
    }

    pub(super) fn upload_share(&mut self) -> Result<(), String> {
        let (mid, long) = (self.inputs.mid.clone(), self.inputs.long.clone());
        let mut worst: f64 = 0.0;
        for (label, n, prompt) in [
            ("batch 1 at 1K", 1, &mid),
            ("batch 8 at 1K", 8, &mid),
            ("batch 1 at 4K", 1, &long),
            ("batch 8 at 4K", 8, &long),
        ] {
            let need = n * (prompt.len() + UPLOAD_STEPS + 16);
            if need > self.pool {
                println!("INFO speed upload {label}: skipped: needs {need} slots of the pool");
                continue;
            }
            let mut timed = Timed {
                session: &mut *self.session,
                on: false,
                uploads_us: Vec::new(),
                steps_ms: Vec::new(),
            };
            let mut core = EngineCore::new(&mut timed, EngineConfig::default()).map_err(text)?;
            let mut live = (0..n as u64)
                .map(|i| submit(&mut core, i, prompt, self.inputs.options(i)?))
                .collect::<Result<Vec<_>, _>>()?;
            step_until(&mut core, &mut live, |live| {
                live.iter().all(|l| l.tokens > 0)
            })?;
            core.model_mut().on = true;
            for _ in 0..UPLOAD_STEPS {
                step(&mut core, &mut live)?;
            }
            end(&mut core, &live)?;
            drop(core);
            let (upload, step_ms) = (median(&timed.uploads_us)?, median(&timed.steps_ms)?);
            let share = upload / 1000.0 / step_ms;
            worst = worst.max(share);
            println!(
                "INFO speed upload {label}: upload_batch {upload:.1} µs (with the embedding's \
                 launch), the step {step_ms:.2} ms: {:.3}% of a decode step (median of \
                 {UPLOAD_STEPS} steps)",
                share * 100.0
            );
        }
        if worst > UPLOAD_LIMIT {
            Err(format!(
                "the upload takes up to {:.2}% of a decode step, above 1%: the brief switches \
                 DeviceBatch to preallocated buffers",
                worst * 100.0
            ))
        } else {
            Ok(())
        }
    }
}

fn both(a: Result<(), String>, b: Result<(), String>) -> Result<(), String> {
    match (a, b) {
        (Ok(()), Ok(())) => Ok(()),
        (Err(e), Ok(())) | (Ok(()), Err(e)) => Err(e),
        (Err(a), Err(b)) => Err(format!("{a}; {b}")),
    }
}

/// One `speed_chunk_cap` run.
struct Chunked {
    mean_gap_ms: f64,
    max_gap_ms: f64,
    ttft_s: f64,
    gaps: usize,
}

/// A request decodes alone ([`DECODE_LEAD`] ids), then the long prompt arrives: the gaps between
/// the decoding request's ids until the long prompt's first id, and that first id's time.
fn chunk_run<S: Step>(
    core: &mut EngineCore<S>,
    inputs: &Inputs,
    short: &[u32],
    long: &[u32],
) -> Result<Chunked, String> {
    let mut live = vec![submit(core, 0, short, inputs.options(0)?)?];
    step_until(core, &mut live, |live| live[0].tokens >= DECODE_LEAD)?;
    let mut times: Vec<Instant> = live[0].last.into_iter().collect();
    live.push(submit(core, 1, long, inputs.options(1)?)?);
    let arrived = Instant::now();
    let mut steps = 0;
    while live[1].tokens == 0 {
        if steps == MAX_STEPS {
            return Err(format!("still busy after {MAX_STEPS} steps"));
        }
        let before = live[0].tokens;
        step(core, &mut live)?;
        steps += 1;
        if live[0].tokens > before {
            times.extend(live[0].last);
        }
    }
    let ttft_s = live[1]
        .last
        .map_or(0.0, |t| t.duration_since(arrived).as_secs_f64());
    end(core, &live)?;
    let gaps: Vec<f64> = times
        .windows(2)
        .map(|w| w[1].duration_since(w[0]).as_secs_f64() * 1000.0)
        .collect();
    if gaps.is_empty() {
        return Err("the decoding request got no id while the prompt prefilled".to_string());
    }
    Ok(Chunked {
        mean_gap_ms: gaps.iter().sum::<f64>() / gaps.len() as f64,
        max_gap_ms: gaps.iter().copied().fold(0.0, f64::max),
        ttft_s,
        gaps: gaps.len(),
    })
}

/// The session behind [`Step`], timing each decode step and, before it, the same batch's upload
/// (`Session::forward_layers` over no layer: `upload_batch`, then the embedding's launch). The
/// step then uploads the batch again itself; its time is the whole step.
struct Timed<'s, 'g> {
    session: &'s mut Session<'g>,
    on: bool,
    uploads_us: Vec<f64>,
    steps_ms: Vec<f64>,
}

impl Step for &mut Timed<'_, '_> {
    fn step(&mut self, batch: &StepBatch) -> Result<Vec<Vec<f32>>, EngineError> {
        if !self.on || batch.rows().iter().any(|r| r.kind != RowKind::Decode) {
            return self.session.step(batch);
        }
        let started = Instant::now();
        self.session.forward_layers(batch, 0..0)?;
        self.uploads_us.push(started.elapsed().as_secs_f64() * 1e6);
        let started = Instant::now();
        let logits = self.session.step(batch)?;
        self.steps_ms.push(started.elapsed().as_secs_f64() * 1e3);
        Ok(logits)
    }

    fn capacity(&self) -> usize {
        self.session.capacity()
    }

    fn max_rows(&self) -> usize {
        self.session.max_rows()
    }

    fn pool_blocks(&self) -> usize {
        self.session.pool_blocks()
    }

    fn vocab(&self) -> usize {
        self.session.vocab()
    }
}
