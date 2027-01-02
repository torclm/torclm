//! Speculation in batches (0.7.0 V7): several greedy requests speculate in the same steps, each
//! reply still its plain reply alone, id for id (bound zero).
//!
//! - [`together`] runs prompts as concurrent requests on one core; `spec_greedy_identical` uses
//!   it at 4 and 8 requests ([`crate::spec_tokens`]).
//! - `spec_greedy_identical_with_concurrent_prefill`: three requests speculate (k 8) while a long
//!   prompt, arriving after a few steps, prefills in chunks; the three replies must be their plain
//!   replies alone (no prompt chunk ever shares a step with a speculating request, V1's ruling).
//! - `spec_preempted_request_resumes_identically`: four requests speculate (k 1, 3, 8) in a pool
//!   too small for all, so they preempt each other and recompute. In the reproducible mode, where
//!   a recomputed row has the bits of the row it replaces (every projection on the tensor-core
//!   GEMM), each reply must be its plain reply alone in that mode. A run without a preemption
//!   fails: the check cannot pass without testing what it names.
//!
//! Only prompts of more than 16 tokens are used: a prompt of 16 or fewer is computed on the decode
//! route alone and on the GEMM beside another, so its own prefill would differ before any
//! speculation (stated in docs/serving.md).

use std::path::Path;

use torclm_engine::bench::Borrowed;
use torclm_engine::bench::lab::{end, submit};
use torclm_engine::{
    EngineConfig, EngineCore, Event, RequestOptions, Session, SessionOptions, SpecConfig,
    SpecStats, Step,
};
use torclm_gpu::{DEFAULT_HOST_RESERVE_BYTES, Gpu};
use torclm_oracle::read_dir;

use crate::oracle_match::{Geometry, open_session, overrides_of};

/// The concurrent-prefill check's name.
pub const PREFILL: &str = "spec_greedy_identical_with_concurrent_prefill";

/// The preemption check's name.
pub const PREEMPTED: &str = "spec_preempted_request_resumes_identically";

/// `max_running`: `serve`'s default.
const MAX_RUNNING: usize = 8;

/// The most steps a run may take.
const MAX_STEPS: usize = 100_000;

/// One request of a run: its prompt and the step before which it is submitted.
pub struct Arrival<'a> {
    pub prompt: &'a [u32],
    pub at_step: usize,
}

/// A run's shape beyond the speculation: the prefill cap and the pool's blocks.
#[derive(Clone, Copy)]
pub struct Shape {
    pub prefill_cap: Option<usize>,
    pub block_limit: Option<u32>,
}

/// What a run gave: each request's ids and counts, and the preemptions.
pub struct Run {
    pub replies: Vec<(Vec<u32>, Option<SpecStats>)>,
    pub preemptions: usize,
}

/// `arrivals` as concurrent requests on a new core over `session`, greedy, with `spec`.
pub fn together(
    session: &mut Session<'_>,
    spec: Option<SpecConfig>,
    arrivals: &[Arrival<'_>],
    options: &RequestOptions,
    shape: Shape,
) -> Result<Run, String> {
    let each = vec![options.clone(); arrivals.len()];
    together_each(session, spec, arrivals, &each, shape)
}

/// [`together`] with each request's own options (`options[i]` for `arrivals[i]`; 0.8.0 W5's
/// greedy and sampled requests side by side).
pub fn together_each(
    session: &mut Session<'_>,
    spec: Option<SpecConfig>,
    arrivals: &[Arrival<'_>],
    options: &[RequestOptions],
    shape: Shape,
) -> Result<Run, String> {
    if options.len() != arrivals.len() {
        return Err(format!(
            "{} requests, {} options",
            arrivals.len(),
            options.len()
        ));
    }
    let rows = session.max_rows();
    let config = EngineConfig {
        max_running: MAX_RUNNING,
        step_rows: rows,
        prompt_rows_alone: rows,
        prefill_cap: shape.prefill_cap.unwrap_or(rows),
        block_limit: shape.block_limit,
        spec,
        ..EngineConfig::default()
    };
    let mut core = EngineCore::new(Borrowed::new(session), config).map_err(|e| e.to_string())?;
    let mut live = Vec::new();
    let mut replies: Vec<(Vec<u32>, Option<SpecStats>, bool)> =
        arrivals.iter().map(|_| (Vec::new(), None, false)).collect();
    let mut preemptions = 0;
    let mut step = 0;
    loop {
        for (i, a) in arrivals.iter().enumerate() {
            if a.at_step == step {
                live.push((
                    i,
                    submit(&mut core, i as u64, a.prompt, options[i].clone())?,
                ));
            }
        }
        let pending = arrivals.iter().any(|a| a.at_step > step);
        if core.is_idle() && !pending {
            break;
        }
        if step == MAX_STEPS {
            return Err(format!("still busy after {MAX_STEPS} steps"));
        }
        let report = core.step().map_err(|e| format!("a step failed: {e}"))?;
        preemptions += report.preempted.len();
        step += 1;
        for (i, l) in &mut live {
            let reply = &mut replies[*i];
            while let Some(event) = l.try_event() {
                match event {
                    Event::Token { id, .. } => reply.0.push(id),
                    Event::Finished { spec, .. } => {
                        reply.1 = spec;
                        reply.2 = true;
                    }
                    Event::Error(e) => return Err(format!("request {i} failed: {e}")),
                }
            }
        }
    }
    let live: Vec<_> = live.into_iter().map(|(_, l)| l).collect();
    end(&mut core, &live)?;
    if let Some(i) = replies.iter().position(|r| !r.2) {
        return Err(format!("request {i} never finished"));
    }
    Ok(Run {
        replies: replies.into_iter().map(|(ids, s, _)| (ids, s)).collect(),
        preemptions,
    })
}

/// The first index where `got` and `want` differ, in words, or `None` when equal.
pub fn differ(got: &[u32], want: &[u32]) -> Option<String> {
    (got != want).then(|| {
        let at = got
            .iter()
            .zip(want)
            .position(|(a, b)| a != b)
            .unwrap_or(got.len().min(want.len()));
        format!(
            "ids differ at {at} ({} ids, {} plain)",
            got.len(),
            want.len()
        )
    })
}

/// Both checks over the standard references in `oracle_dir`; `run(name, result)` per check
/// selected by `selected`.
pub fn check(
    gpu: &Gpu,
    model_dir: &Path,
    oracle_dir: &Path,
    selected: &dyn Fn(&str) -> bool,
    run: &mut dyn FnMut(&str, Result<(), String>),
) -> Result<(), String> {
    let (manifest, references) = read_dir(oracle_dir).map_err(|e| e.to_string())?;
    let overrides = overrides_of(&manifest)?;
    // Shortest first: the checks take the first three or four, so a chunk cap and a pool sized
    // from them still leave several chunks and real pressure.
    let mut prompts: Vec<&[u32]> = references
        .iter()
        .map(|r| r.input_ids.as_slice())
        .filter(|p| p.len() > torclm_model::MAX_REQUEST_LOGIT_ROWS)
        .collect();
    prompts.sort_by_key(|p| p.len());
    if prompts.len() < 4 {
        return Err(format!(
            "{} prompts of more than 16 tokens; the checks need 4",
            prompts.len()
        ));
    }
    let Geometry {
        context,
        kv_tokens,
        step_rows,
    } = Geometry::STANDARD;
    let options = SessionOptions {
        context,
        kv_tokens,
        step_rows,
        max_running: MAX_RUNNING,
        reserve: DEFAULT_HOST_RESERVE_BYTES,
        reproducible: false,
        precision: crate::precision(),
        launch: crate::launch_options(),
    };
    let family = || torclm_families::open_with(model_dir, &overrides).map_err(|e| e.to_string());
    let mut session = open_session(gpu, model_dir, &family, &options)?;
    let request = RequestOptions {
        max_tokens: Some(manifest.new_tokens),
        stop_ids: manifest.eos_token_ids.clone(),
        ..RequestOptions::default()
    };
    let alone = |session: &mut Session<'_>, p: &[u32]| {
        let one = [Arrival {
            prompt: p,
            at_step: 0,
        }];
        let plain = Shape {
            prefill_cap: None,
            block_limit: None,
        };
        together(session, None, &one, &request, plain).map(|r| r.replies[0].0.clone())
    };
    if selected(PREFILL) {
        let result = (|| {
            let longest = prompts.iter().map(|p| p.len()).max().unwrap_or(0);
            // Chunks of the longest early prompt, so the three early prompts are each one chunk;
            // the late prompt, every reference prompt one after another, takes several.
            let mut late: Vec<u32> = Vec::new();
            while late.len() < 4 * longest {
                for p in &prompts {
                    late.extend_from_slice(p);
                }
            }
            // Within the context, with room for its reply.
            late.truncate(context.saturating_sub(manifest.new_tokens + 16));
            if late.len() <= 2 * longest {
                return Err(format!(
                    "a late prompt of {} tokens is not several chunks of {longest}",
                    late.len()
                ));
            }
            let mut failures = Vec::new();
            let mut arrivals: Vec<Arrival<'_>> = prompts[..3]
                .iter()
                .map(|p| Arrival {
                    prompt: p,
                    at_step: 0,
                })
                .collect();
            arrivals.push(Arrival {
                prompt: &late,
                at_step: 8,
            });
            let spec = Some(SpecConfig::Ngram {
                k: 8,
                min: 2,
                max: 4,
            });
            let shape = Shape {
                prefill_cap: Some(longest),
                block_limit: None,
            };
            let got = together(&mut session, spec, &arrivals, &request, shape)?;
            let mut accepted = 0;
            for (i, p) in prompts[..3].iter().enumerate() {
                let want = alone(&mut session, p)?;
                let (ids, stats) = &got.replies[i];
                if let Some(d) = differ(ids, &want) {
                    failures.push(format!("request {i}: {d}"));
                }
                accepted += stats.as_ref().map_or(0, |s| s.accepted);
            }
            if accepted == 0 {
                failures.push("no draft kept".to_string());
            }
            println!(
                "INFO {PREFILL}: 3 requests (k 8) beside a {}-token prompt in chunks of {longest} \
                 arriving at step 8: {} drafts kept, {} of 3 replies identical",
                late.len(),
                accepted,
                3 - failures.iter().filter(|f| f.starts_with("request")).count()
            );
            if failures.is_empty() {
                Ok(())
            } else {
                Err(failures.join("; "))
            }
        })();
        run(PREFILL, result);
    }
    if selected(PREEMPTED) {
        session.set_reproducible(true);
        let result = (|| {
            let four = &prompts[..4];
            let wants: Vec<Vec<u32>> = four
                .iter()
                .map(|p| alone(&mut session, p))
                .collect::<Result<_, _>>()?;
            // Half the blocks the four need together, and at least the longest alone and one
            // block more: they do not all fit, so they preempt each other.
            let needs: Vec<usize> = four
                .iter()
                .zip(&wants)
                .map(|(p, w)| (p.len() + w.len()).div_ceil(16))
                .collect();
            let longest = needs.iter().copied().max().unwrap_or(0);
            let total: usize = needs.iter().sum();
            let blocks = u32::try_from((total / 2).max(longest + 1)).unwrap_or(u32::MAX);
            let mut failures = Vec::new();
            let mut lines = Vec::new();
            for k in [1, 3, 8] {
                let arrivals: Vec<Arrival<'_>> = four
                    .iter()
                    .map(|p| Arrival {
                        prompt: p,
                        at_step: 0,
                    })
                    .collect();
                let spec = Some(SpecConfig::Ngram { k, min: 2, max: 4 });
                let shape = Shape {
                    prefill_cap: None,
                    block_limit: Some(blocks),
                };
                let got = together(&mut session, spec, &arrivals, &request, shape)?;
                if got.preemptions == 0 {
                    failures.push(format!("k {k}: nothing preempted"));
                }
                let mut accepted = 0;
                for (i, ((ids, stats), want)) in got.replies.iter().zip(&wants).enumerate() {
                    if let Some(d) = differ(ids, want) {
                        failures.push(format!("k {k} request {i}: {d}"));
                    }
                    accepted += stats.as_ref().map_or(0, |s| s.accepted);
                }
                if accepted == 0 {
                    failures.push(format!("k {k}: no draft kept"));
                }
                lines.push(format!(
                    "k {k}: {} preemptions, {accepted} drafts kept",
                    got.preemptions
                ));
            }
            println!(
                "INFO {PREEMPTED}: reproducible mode, 4 requests, a pool of {blocks} blocks: {}",
                lines.join("; ")
            );
            if failures.is_empty() {
                Ok(())
            } else {
                Err(failures.join("; "))
            }
        })();
        session.set_reproducible(false);
        run(PREEMPTED, result);
    }
    Ok(())
}

/// Both checks when selected, their lines printed; whether one failed.
pub fn run(
    gpu: &Gpu,
    model_dir: Option<&str>,
    oracle_dir: Option<&str>,
    selected: &dyn Fn(&str) -> bool,
) -> bool {
    let names = [PREFILL, PREEMPTED];
    if !names.iter().any(|n| selected(n)) {
        return false;
    }
    let (Some(model), Some(oracles)) = (model_dir, oracle_dir) else {
        for name in names.into_iter().filter(|n| selected(n)) {
            println!("INFO {name} skipped: needs --model-dir and --oracle-dir");
        }
        return false;
    };
    let mut failed = false;
    let result = check(
        gpu,
        Path::new(model),
        Path::new(oracles),
        selected,
        &mut |name, result| match result {
            Ok(()) => println!("PASS {name}"),
            Err(e) => {
                failed = true;
                println!("FAIL {name}: {e}");
            }
        },
    );
    if let Err(e) = result {
        for name in names.into_iter().filter(|n| selected(n)) {
            failed = true;
            println!("FAIL {name}: {e}");
        }
    }
    failed
}
