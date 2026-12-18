//! The measurements on [`EngineCore`] driven step by step on the checks' thread
//! (`torclm_engine::bench::lab`): decode windows at batch 1, 4 and 8, the reproducible mode's
//! cost, the chunk cap, the upload's share of a decode step, with the verdicts against the M3
//! targets.

use torclm_engine::bench::lab::{
    Borrowed, Chunked, Timed, Window, chunk_run, decode_window, end, step, step_until, submit,
};
use torclm_engine::{EngineConfig, EngineCore, Session};

use super::*;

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
            let options = |seed| self.inputs.options(seed);
            repeat(|| decode_window(&mut core, &options, n, prompt, DECODE_TOKENS))
        };
        self.session.set_reproducible(false);
        let runs = runs?;
        let rates: Vec<f64> = runs.iter().map(|w| w.tokens_per_s).collect();
        let steps: Vec<f64> = runs.iter().map(|w| w.ms_per_step).collect();
        let window = Window {
            tokens_per_s: median(&rates)?,
            ms_per_step: median(&steps)?,
            held_at_start: median(&runs.iter().map(|w| w.held_at_start).collect::<Vec<_>>())?,
            launches_per_step: median(
                &runs.iter().map(|w| w.launches_per_step).collect::<Vec<_>>(),
            )?,
            replays_per_step: median(&runs.iter().map(|w| w.replays_per_step).collect::<Vec<_>>())?,
            phases: runs.first().map(|w| w.phases).unwrap_or_default(),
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
                let options = |seed| self.inputs.options(seed);
                repeat(|| chunk_run(&mut core, &options, &short, &long, DECODE_LEAD))?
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
