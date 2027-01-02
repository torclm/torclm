//! The device sampler on the checkpoint (0.9.0 W7): `sampler_mixed_host_device_rows_equal_0_8_0`
//! (a penalty row, a log-probabilities row, a forced row, greedy and sampled rows in the same
//! steps, plain and with n-gram speculation, under the session's graphs: each reply equals the
//! host path's, which is 0.8.0's code) and `sampler_seeded_replies_equal_host` (1,000 seeds at
//! the checkpoint family's sampling, eight requests together: the device's replies against the
//! host's, 1000/1000 required).

use std::path::Path;
use std::time::Instant;

use torclm_engine::bench::Borrowed;
use torclm_engine::bench::lab::{end, submit};
use torclm_engine::{
    EngineConfig, EngineCore, Event, RequestOptions, Sampling, SessionOptions, SpecConfig, Step,
};
use torclm_gpu::{DEFAULT_HOST_RESERVE_BYTES, Gpu};
use torclm_oracle::read_dir;

use crate::oracle_match::{Geometry, open_session, overrides_of};

fn settings(temperature: f32, top_k: usize, top_p: f32, seed: u64) -> Sampling {
    Sampling {
        temperature,
        top_k,
        top_p,
        presence_penalty: 0.0,
        frequency_penalty: 0.0,
        seed,
    }
}

/// The checkpoint checks' names.
pub const MIXED: &str = "sampler_mixed_host_device_rows_equal_0_8_0";
/// The 1,000-seed replies.
pub const SEEDED: &str = "sampler_seeded_replies_equal_host";
/// Both.
pub const NAMES: [&str; 2] = [MIXED, SEEDED];

/// Ids a reply.
const TOKENS: usize = 24;

fn sampled(t: f32, k: usize, p: f32, seed: u64, eos: &[u32]) -> RequestOptions {
    RequestOptions {
        max_tokens: Some(TOKENS),
        stop_ids: eos.to_vec(),
        sampling: settings(t, k, p, seed),
        ..RequestOptions::default()
    }
}

/// Runs `requests` (prompt, options) together on one core over `session`, the device sampler
/// on or off: each request's ids.
fn replies(
    session: &mut torclm_engine::Session<'_>,
    spec: Option<SpecConfig>,
    device: bool,
    requests: &[(Vec<u32>, RequestOptions)],
) -> Result<Vec<Vec<u32>>, String> {
    let config = EngineConfig {
        max_running: 8,
        step_rows: session.max_rows(),
        prompt_rows_alone: session.max_rows(),
        prefill_cap: session.max_rows(),
        spec,
        ..EngineConfig::default()
    };
    let mut core = EngineCore::new(Borrowed::new(session), config).map_err(|e| e.to_string())?;
    core.set_device_sampler(device);
    let mut live = Vec::new();
    for (i, (prompt, o)) in requests.iter().enumerate() {
        live.push(submit(&mut core, i as u64, prompt, o.clone())?);
    }
    let mut ids: Vec<Vec<u32>> = vec![Vec::new(); live.len()];
    let mut steps = 0;
    while !core.is_idle() {
        if steps == 20_000 {
            return Err("still busy after 20,000 steps".to_string());
        }
        core.step().map_err(|e| format!("a step failed: {e}"))?;
        steps += 1;
        for (i, l) in live.iter_mut().enumerate() {
            while let Some(event) = l.try_event() {
                match event {
                    Event::Token { id, .. } => ids[i].push(id),
                    Event::Error(e) => return Err(format!("request {i}: {e}")),
                    Event::Finished { .. } => {}
                }
            }
        }
    }
    end(&mut core, &live)?;
    Ok(ids)
}

/// Runs one checkpoint check: `Err` with the failure.
fn check(gpu: &Gpu, name: &str, model_dir: &Path, oracle_dir: &Path) -> Result<(), String> {
    let (manifest, references) = read_dir(oracle_dir).map_err(|e| e.to_string())?;
    let overrides = overrides_of(&manifest)?;
    let mut prompts: Vec<&[u32]> = references.iter().map(|r| r.input_ids.as_slice()).collect();
    prompts.sort_by_key(|p| p.len());
    prompts.truncate(4);
    let Geometry {
        context,
        kv_tokens,
        step_rows,
    } = Geometry::STANDARD;
    let options = SessionOptions {
        context,
        kv_tokens,
        step_rows,
        max_running: 8,
        reserve: DEFAULT_HOST_RESERVE_BYTES,
        reproducible: false,
        precision: crate::precision(),
        launch: crate::launch_options(),
    };
    let family = || torclm_families::open_with(model_dir, &overrides).map_err(|e| e.to_string());
    let mut session = open_session(gpu, model_dir, &family, &options)?;
    println!("INFO {name}: {}", session.launch_line());
    let eos = manifest.eos_token_ids.clone();
    let started = Instant::now();
    if name == MIXED {
        let ngram = Some(SpecConfig::Ngram {
            k: 3,
            min: 2,
            max: 4,
        });
        for seed in [1u64, 42, 9_999] {
            let p = |i: usize| prompts[i % prompts.len()].to_vec();
            let requests = vec![
                (p(0), sampled(0.6, 20, 0.95, seed, &eos)),
                (p(1), sampled(0.7, 0, 0.9, seed + 1, &eos)),
                (p(2), sampled(0.0, 0, 1.0, seed, &eos)),
                (
                    p(3),
                    RequestOptions {
                        top_logprobs: 3,
                        ..sampled(0.6, 20, 0.95, seed + 2, &eos)
                    },
                ),
                (
                    p(0),
                    RequestOptions {
                        sampling: Sampling {
                            presence_penalty: 0.5,
                            frequency_penalty: 0.2,
                            ..settings(0.6, 20, 0.95, seed + 3)
                        },
                        ..sampled(0.6, 20, 0.95, seed + 3, &eos)
                    },
                ),
                (
                    p(1),
                    RequestOptions {
                        forced: vec![prompts[1][0]; 4],
                        ..sampled(1.0, 50, 1.0, seed + 4, &eos)
                    },
                ),
            ];
            for spec in [None, ngram.clone()] {
                let host = replies(&mut session, spec.clone(), false, &requests)?;
                let device = replies(&mut session, spec.clone(), true, &requests)?;
                if let Some(i) = (0..requests.len()).find(|&i| host[i] != device[i]) {
                    return Err(format!(
                        "seed {seed} spec {}: request {i}: device {:?}, host {:?}",
                        spec.is_some(),
                        device[i],
                        host[i]
                    ));
                }
            }
        }
        println!(
            "INFO {name}: 3 seeds x 6 requests, plain and n-gram k 3: equal; {:.0} s",
            started.elapsed().as_secs_f64()
        );
    } else {
        let mut same = 0;
        for wave in 0..125u64 {
            let requests: Vec<_> = (0..8u64)
                .map(|i| {
                    let seed = wave * 8 + i;
                    (
                        prompts[(seed % 4) as usize].to_vec(),
                        sampled(0.6, 20, 0.95, seed, &eos),
                    )
                })
                .collect();
            let host = replies(&mut session, None, false, &requests)?;
            let device = replies(&mut session, None, true, &requests)?;
            same += host.iter().zip(&device).filter(|(a, b)| a == b).count();
        }
        println!(
            "INFO {name}: same seed same reply {same}/1000; {:.0} s",
            started.elapsed().as_secs_f64()
        );
        if same != 1000 {
            return Err(format!("{same}/1000 replies equal"));
        }
    }
    Ok(())
}

/// Runs the checkpoint checks selected: whether one failed.
pub fn run(
    gpu: &Gpu,
    model_dir: Option<&str>,
    oracle_dir: Option<&str>,
    selected: &dyn Fn(&str) -> bool,
) -> bool {
    let mut failed = false;
    for name in NAMES.into_iter().filter(|n| selected(n)) {
        let (Some(model), Some(oracles)) = (model_dir, oracle_dir) else {
            println!("INFO {name} skipped: needs --model-dir and --oracle-dir");
            continue;
        };
        match check(gpu, name, Path::new(model), Path::new(oracles)) {
            Ok(()) => println!("PASS {name}"),
            Err(e) => {
                println!("FAIL {name}: {e}");
                failed = true;
            }
        }
    }
    failed
}
