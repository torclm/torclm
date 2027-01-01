//! `spec_sampled_frequencies` (0.7.0 V8): speculative decoding keeps the plain sampler's
//! distribution for sampled requests, end to end on the checkpoint.
//!
//! Four fixed prompts (the four shortest standard references of more than 16 tokens), each
//! sampled with the checkpoint family's usual defaults (temperature 0.6, top-k 20, top-p 0.95) for 16 ids or to an
//! end-of-sequence id, 2,000 seeds without speculation (seeds 0..2,000, eight requests together)
//! and 2,000 other seeds with n-gram speculation (`num_speculative_tokens` 8, four requests
//! together, so the 16-row budget gives each k 3; seeds 1,000,000..1,002,000, so the two samples
//! are independent). At each of the 16 positions, the ids (or "ended") of the two samples are
//! compared by a two-sample chi-square test (cells with fewer than 10 ids over both merged into
//! one, dropped if it still holds fewer than 10); the check fails when any statistic passes the
//! threshold fixed before the first run: the chi-square quantile of upper tail 1.5e-5 (z 4.17,
//! Wilson-Hilferty), so that the 64 tests together fail a correct sampler with probability
//! about 1e-3. It also fails when no draft was kept (it would compare plain sampling with itself).
//!
//! For information, 250 of the speculating runs reuse the plain runs' seeds: with point-mass
//! drafts the rejection sampler keeps the plain draw, so those replies are the plain ones id for
//! id wherever the verify rows' logits are the decode rows' (the row-invariant route); the count
//! is printed, not judged.

use std::collections::HashMap;
use std::path::Path;

use torclm_engine::bench::Borrowed;
use torclm_engine::bench::lab::{end, submit};
use torclm_engine::{
    EngineConfig, EngineCore, Event, RequestOptions, Sampling, Session, SessionOptions, SpecConfig,
    SpecStats, Step,
};
use torclm_gpu::{DEFAULT_HOST_RESERVE_BYTES, Gpu};
use torclm_oracle::read_dir;

use crate::oracle_match::{Geometry, open_session, overrides_of};

/// The check's name.
pub const NAME: &str = "spec_sampled_frequencies";

/// Seeds a prompt, each way.
const SEEDS: u64 = 2_000;
/// The first seed of the speculating sample.
const SPEC_SEEDS: u64 = 1_000_000;
/// Speculating runs that reuse the plain seeds (information).
const SHARED: u64 = 250;
/// Ids a reply.
const TOKENS: usize = 16;
/// Prompts.
const PROMPTS: usize = 4;
/// Requests together: plain, speculating.
const PLAIN_WAVE: usize = 8;
const SPEC_WAVE: usize = 4;
/// `num_speculative_tokens`.
const K: usize = 8;
/// The threshold's normal quantile (upper tail 1.5e-5), fixed before the first run.
const Z: f64 = 4.17;
/// Cells with fewer ids over both samples are merged.
const MIN_CELL: u64 = 10;
/// The category of a position past a reply's end.
const ENDED: u32 = u32::MAX;
/// `max_running`: `serve`'s default.
const MAX_RUNNING: usize = 8;

/// The usual chat sampling defaults (temperature 0.6, top-k 20, top-p 0.95) with `seed`, 16 ids, stopping at `eos`.
fn options(seed: u64, eos: &[u32]) -> RequestOptions {
    RequestOptions {
        max_tokens: Some(TOKENS),
        stop_ids: eos.to_vec(),
        sampling: Sampling {
            temperature: 0.6,
            top_k: 20,
            top_p: 0.95,
            presence_penalty: 0.0,
            frequency_penalty: 0.0,
            seed,
        },
        ..RequestOptions::default()
    }
}

/// `prompt` with each of `seeds`, `wave` requests together on one core: the replies in the
/// order of `seeds`, and the speculation counts summed.
fn sample(
    session: &mut Session<'_>,
    spec: Option<SpecConfig>,
    prompt: &[u32],
    seeds: &[u64],
    wave: usize,
    eos: &[u32],
) -> Result<(Vec<Vec<u32>>, SpecStats), String> {
    let config = EngineConfig {
        max_running: MAX_RUNNING,
        step_rows: session.max_rows(),
        prompt_rows_alone: session.max_rows(),
        prefill_cap: session.max_rows(),
        spec,
        ..EngineConfig::default()
    };
    let mut core = EngineCore::new(Borrowed::new(session), config).map_err(|e| e.to_string())?;
    let mut replies = Vec::with_capacity(seeds.len());
    let mut totals = SpecStats::default();
    let mut next_id = 0u64;
    for chunk in seeds.chunks(wave) {
        let mut live = Vec::new();
        for &seed in chunk {
            live.push(submit(&mut core, next_id, prompt, options(seed, eos))?);
            next_id += 1;
        }
        let mut ids: Vec<Vec<u32>> = vec![Vec::new(); live.len()];
        let mut done = vec![false; live.len()];
        let mut steps = 0;
        while !core.is_idle() {
            if steps == 10_000 {
                return Err("still busy after 10,000 steps".to_string());
            }
            core.step().map_err(|e| format!("a step failed: {e}"))?;
            steps += 1;
            for (i, l) in live.iter_mut().enumerate() {
                while let Some(event) = l.try_event() {
                    match event {
                        Event::Token { id, .. } => ids[i].push(id),
                        Event::Finished { spec, .. } => {
                            done[i] = true;
                            if let Some(s) = spec {
                                totals.drafted += s.drafted;
                                totals.accepted += s.accepted;
                                totals.steps += s.steps;
                            }
                        }
                        Event::Error(e) => return Err(format!("seed {}: {e}", chunk[i])),
                    }
                }
            }
        }
        end(&mut core, &live)?;
        if let Some(i) = done.iter().position(|d| !d) {
            return Err(format!("seed {} never finished", chunk[i]));
        }
        replies.extend(ids);
    }
    Ok((replies, totals))
}

/// The chi-square quantile of upper tail given by [`Z`] for `df` degrees of freedom
/// (Wilson-Hilferty).
pub fn threshold(df: usize) -> f64 {
    let d = df.max(1) as f64;
    let a = 2.0 / (9.0 * d);
    d * (1.0 - a + Z * a.sqrt()).powi(3)
}

/// The two-sample chi-square statistic of the categories `a` and `b` (a 2 x C contingency
/// table; cells under [`MIN_CELL`] over both merged into one, dropped if still under it), and
/// its degrees of freedom (C - 1). `None` when fewer than two cells remain (nothing to compare).
pub fn two_sample(a: &[u32], b: &[u32]) -> Option<(f64, usize)> {
    let mut cells: HashMap<u32, (u64, u64)> = HashMap::new();
    for &x in a {
        cells.entry(x).or_default().0 += 1;
    }
    for &x in b {
        cells.entry(x).or_default().1 += 1;
    }
    let mut kept: Vec<(u64, u64)> = Vec::new();
    let mut rare = (0, 0);
    for (_, (x, y)) in cells {
        if x + y >= MIN_CELL {
            kept.push((x, y));
        } else {
            rare.0 += x;
            rare.1 += y;
        }
    }
    if rare.0 + rare.1 >= MIN_CELL {
        kept.push(rare);
    }
    if kept.len() < 2 {
        return None;
    }
    let (na, nb): (u64, u64) = kept.iter().fold((0, 0), |(p, q), &(x, y)| (p + x, q + y));
    let n = (na + nb) as f64;
    let mut stat = 0.0;
    for &(x, y) in &kept {
        let col = (x + y) as f64;
        for (o, row) in [(x, na), (y, nb)] {
            let e = row as f64 * col / n;
            if e > 0.0 {
                stat += (o as f64 - e).powi(2) / e;
            }
        }
    }
    Some((stat, kept.len() - 1))
}

/// The category of each reply at `position`: its id, or [`ENDED`].
fn at(replies: &[Vec<u32>], position: usize) -> Vec<u32> {
    replies
        .iter()
        .map(|r| r.get(position).copied().unwrap_or(ENDED))
        .collect()
}

/// The tests over the positions: failures, and the largest statistic over its threshold.
pub fn compare(label: &str, plain: &[Vec<u32>], spec: &[Vec<u32>]) -> (Vec<String>, f64) {
    let mut failures = Vec::new();
    let mut worst: f64 = 0.0;
    for position in 0..TOKENS {
        let Some((stat, df)) = two_sample(&at(plain, position), &at(spec, position)) else {
            continue;
        };
        let max = threshold(df);
        worst = worst.max(stat / max);
        if stat > max {
            failures.push(format!(
                "{label} position {position}: chi-square {stat:.1} > {max:.1} (df {df})"
            ));
        }
    }
    (failures, worst)
}

/// The check: `Err` with the failures, or the reason it could not run.
pub fn check(gpu: &Gpu, model_dir: &Path, oracle_dir: &Path) -> Result<(), String> {
    let (manifest, references) = read_dir(oracle_dir).map_err(|e| e.to_string())?;
    let overrides = overrides_of(&manifest)?;
    let mut prompts: Vec<(&str, &[u32])> = references
        .iter()
        .map(|r| (r.id.as_str(), r.input_ids.as_slice()))
        .filter(|(_, p)| p.len() > torclm_model::MAX_REQUEST_LOGIT_ROWS)
        .collect();
    prompts.sort_by_key(|(_, p)| p.len());
    if prompts.len() < PROMPTS {
        return Err(format!(
            "{} prompts of more than 16 tokens; the check needs {PROMPTS}",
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
    println!("INFO {NAME}: {}", session.launch_line());
    let eos = manifest.eos_token_ids.clone();
    let spec = Some(SpecConfig::Ngram {
        k: K,
        min: 2,
        max: 4,
    });
    let plain_seeds: Vec<u64> = (0..SEEDS).collect();
    let spec_seeds: Vec<u64> = (SPEC_SEEDS..SPEC_SEEDS + SEEDS).chain(0..SHARED).collect();
    let mut failures = Vec::new();
    let mut kept = 0;
    for (id, prompt) in prompts.into_iter().take(PROMPTS) {
        let started = std::time::Instant::now();
        let (plain, _) = sample(&mut session, None, prompt, &plain_seeds, PLAIN_WAVE, &eos)?;
        let (mut on, stats) = sample(
            &mut session,
            spec.clone(),
            prompt,
            &spec_seeds,
            SPEC_WAVE,
            &eos,
        )?;
        let shared = on.split_off(SEEDS as usize);
        let same = shared.iter().zip(&plain).filter(|(a, b)| a == b).count();
        let (fails, worst) = compare(id, &plain, &on);
        println!(
            "INFO {NAME} {id}: {} prompt ids; spec {} of {} drafts kept ({:.1}%), {:.2} ids a \
             step; largest statistic {:.2} of its threshold; same seed same reply {same}/{SHARED}; \
             {:.0} s",
            prompt.len(),
            stats.accepted,
            stats.drafted,
            stats.acceptance() * 100.0,
            stats.tokens_per_step(),
            worst,
            started.elapsed().as_secs_f64()
        );
        kept += stats.accepted;
        failures.extend(fails);
    }
    if kept == 0 {
        failures.push("no draft kept over the prompts".to_string());
    }
    if failures.is_empty() {
        Ok(())
    } else {
        Err(failures.join("; "))
    }
}

/// Runs the check when selected.
pub fn run(
    gpu: &Gpu,
    model_dir: Option<&str>,
    oracle_dir: Option<&str>,
    selected: &dyn Fn(&str) -> bool,
) -> bool {
    if !selected(NAME) {
        return false;
    }
    let (Some(model), Some(oracles)) = (model_dir, oracle_dir) else {
        println!("INFO {NAME} skipped: needs --model-dir and --oracle-dir");
        return false;
    };
    match check(gpu, Path::new(model), Path::new(oracles)) {
        Ok(()) => {
            println!("PASS {NAME}");
            false
        }
        Err(e) => {
            println!("FAIL {NAME}: {e}");
            true
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// A sample of `n` categories drawn by a simple generator from weights `w`.
    fn draws(n: usize, w: &[f64], mut state: u64) -> Vec<u32> {
        let total: f64 = w.iter().sum();
        (0..n)
            .map(|_| {
                state = state
                    .wrapping_mul(6_364_136_223_846_793_005)
                    .wrapping_add(1_442_695_040_888_963_407);
                let u = (state >> 11) as f64 / (1u64 << 53) as f64 * total;
                let mut c = 0.0;
                for (i, x) in w.iter().enumerate() {
                    c += x;
                    if u < c {
                        return i as u32;
                    }
                }
                (w.len() - 1) as u32
            })
            .collect()
    }

    #[test]
    fn the_same_distribution_passes_and_a_shifted_one_fails() {
        let w = [0.4, 0.2, 0.15, 0.1, 0.08, 0.04, 0.02, 0.01];
        let a = draws(2_000, &w, 1);
        let b = draws(2_000, &w, 2);
        let (stat, df) = two_sample(&a, &b).expect("cells");
        assert!(stat <= threshold(df), "{stat} {df}");
        // Moving 10 % of the mass from the first id to the second: caught at 2,000 a side (5 %
        // is under the test's power at this threshold: its sensitivity, stated in the docs).
        let shifted = [0.30, 0.30, 0.15, 0.1, 0.08, 0.04, 0.02, 0.01];
        let c = draws(2_000, &shifted, 3);
        let (stat, df) = two_sample(&a, &c).expect("cells");
        assert!(stat > threshold(df), "{stat} {df}");
        // Equal samples: 0.
        assert_eq!(two_sample(&a, &a).map(|s| s.0), Some(0.0));
        // One cell: nothing to compare.
        assert_eq!(two_sample(&[1; 50], &[1; 50]), None);
    }

    #[test]
    fn rare_cells_merge_and_ended_counts() {
        let mut a = vec![0u32; 100];
        let mut b = vec![0u32; 100];
        a.extend([5, 6, 7]);
        b.extend([8, 9]);
        // The rare ids (5 in all) are merged, then dropped (under 10): one cell left.
        assert_eq!(two_sample(&a, &b), None);
        let replies = vec![vec![1, 2], vec![1]];
        assert_eq!(at(&replies, 1), [2, ENDED]);
    }

    #[test]
    fn the_threshold_is_fixed() {
        // z 4.17: df 1 ~ 17.4 (Wilson-Hilferty is loose at df 1), df 10 ~ 41.
        assert!((threshold(10) - 41.0).abs() < 1.5, "{}", threshold(10));
        assert!(threshold(20) > threshold(10));
    }
}
