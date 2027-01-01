//! The graphed EAGLE-3 chain's checks (0.8.0 W5), on the session of [`crate::eagle3`]:
//!
//! - `eagle3_chain_graphed_equals_eager`: the same requests run with the chain's graphs and
//!   with the chain eager (`Session::set_chain_graphs_off`), k 1, 3 and 8, 1, 4, 5 and 8 requests
//!   together: every step's token ids (each verify step's drafts among them) and every reply
//!   identical, bound zero. The graphed runs at k 3 and 8 must replay the chain; the eager ones
//!   never.
//! - `spec_mixed_greedy_sampled_greedy_identical`: four requests together with EAGLE-3 at k 3,
//!   greedy and sampled in turn (temperature 0.6, top-k 20, top-p 0.95): each greedy reply is
//!   its reply alone without speculation.
//! - `speculation_off_steps_launch_no_chain_graph`: requests without speculation on a session
//!   with the drafter open replay decode graphs and never the chain's.
//! - `eagle3_chain_timing` (information): one chain pass and the k 3 chain, eager and graphed,
//!   wall time with the one wait each takes, against the day's streaming ceiling for the bytes
//!   a chain pass reads.

use std::time::Instant;

use torclm_engine::spec::{DraftPass, DraftSource};
use torclm_engine::{RequestOptions, Sampling, Session, SpecConfig, Step};
use torclm_gpu::Gpu;
use torclm_model::draft::ChainRow;
use torclm_model::{RequestId, Row, RowKind, SeqBlocks, StepBatch};
use torclm_oracle::OracleFile;

use crate::eagle3::{argmax, batch, text};
use crate::spec_batch::{Arrival, Shape, differ, together_each};

/// The identity check's name.
pub const CHAIN_EQ: &str = "eagle3_chain_graphed_equals_eager";
/// The mixed check's name.
pub const MIXED: &str = "spec_mixed_greedy_sampled_greedy_identical";
/// The speculation-off check's name.
pub const OFF: &str = "speculation_off_steps_launch_no_chain_graph";
/// The timing's name (information).
pub const TIMING: &str = "eagle3_chain_timing";

/// The drafts a step checks.
const KS: [usize; 3] = [1, 3, 8];
/// Requests together. Five at k 3 share the 16-row budget unevenly (drafts 3, 2, 2, 2, 2: one
/// chain ends a pass before the others), the uneven chain's padding rows.
const ROWS: [usize; 4] = [1, 4, 5, 8];
/// Timed runs of each figure (the median is printed).
const RUNS: usize = 20;

fn eagle(model: &str, k: usize) -> SpecConfig {
    SpecConfig::Eagle3 {
        model: model.to_string(),
        k,
        draft_weights: crate::args::draft_weights(),
    }
}

/// The prompts of more than 16 tokens (the batched runs').
fn long(references: &[OracleFile]) -> Vec<&[u32]> {
    references
        .iter()
        .map(|r| r.input_ids.as_slice())
        .filter(|p| p.len() > torclm_model::MAX_REQUEST_LOGIT_ROWS)
        .collect()
}

/// A run's step token log, its replies and the chains it replayed.
type Logged = (Vec<Vec<u32>>, Vec<Vec<u32>>, u64);

/// One run of `prompts` together: its step token log, its replies and the chains it replayed.
fn logged(
    session: &mut Session<'_>,
    spec: Option<SpecConfig>,
    prompts: &[&[u32]],
    options: &[RequestOptions],
) -> Result<Logged, String> {
    let arrivals: Vec<Arrival<'_>> = prompts
        .iter()
        .map(|p| Arrival {
            prompt: p,
            at_step: 0,
        })
        .collect();
    let shape = Shape {
        prefill_cap: None,
        block_limit: None,
    };
    let before = session.chain_replays().0;
    session.set_token_log(true);
    let run = together_each(session, spec, &arrivals, options, shape);
    let log = session.take_token_log();
    session.set_token_log(false);
    let run = run?;
    let replays = session.chain_replays().0 - before;
    Ok((
        log,
        run.replies.into_iter().map(|(ids, _)| ids).collect(),
        replays,
    ))
}

/// `eagle3_chain_graphed_equals_eager` on `session`.
pub fn identity(
    session: &mut Session<'_>,
    model: &str,
    references: &[OracleFile],
    request: &RequestOptions,
) -> Result<(), String> {
    if session.chain_replays().1 == 0 {
        return Err("no chain graph was captured (graphs off?)".to_string());
    }
    let long = long(references);
    let mut failures = Vec::new();
    for k in KS {
        for n in ROWS {
            if long.len() < n {
                failures.push(format!("{} long prompts, {n} needed", long.len()));
                continue;
            }
            let options = vec![request.clone(); n];
            session.set_chain_graphs_off(false);
            let graphed = logged(session, Some(eagle(model, k)), &long[..n], &options);
            session.set_chain_graphs_off(true);
            let eager = logged(session, Some(eagle(model, k)), &long[..n], &options);
            session.set_chain_graphs_off(false);
            let ((g_log, g_ids, g_replays), (e_log, e_ids, e_replays)) = (graphed?, eager?);
            let steps = g_log.len().min(e_log.len());
            if let Some(at) = (0..steps).find(|&i| g_log[i] != e_log[i]) {
                failures.push(format!(
                    "k {k}, {n} requests: step {at}'s token ids differ ({:?} graphed, {:?} eager)",
                    g_log[at], e_log[at]
                ));
            } else if g_log.len() != e_log.len() {
                failures.push(format!(
                    "k {k}, {n} requests: {} steps graphed, {} eager",
                    g_log.len(),
                    e_log.len()
                ));
            }
            for (i, (g, e)) in g_ids.iter().zip(&e_ids).enumerate() {
                if let Some(d) = differ(g, e) {
                    failures.push(format!("k {k}, {n} requests, request {i}: {d}"));
                }
            }
            if e_replays != 0 {
                failures.push(format!(
                    "k {k}, {n} requests: the eager run replayed {e_replays} chains"
                ));
            }
            if k > 1 && g_replays == 0 {
                failures.push(format!(
                    "k {k}, {n} requests: the graphed run replayed no chain"
                ));
            }
            println!(
                "INFO {CHAIN_EQ}: k {k}, {n} requests: {} steps, {g_replays} chains replayed",
                g_log.len()
            );
        }
    }
    // Uneven drafts forced: request 0 stops 6 ids in, so its last steps draft fewer than k 3
    // beside three requests still at 3 (its chain ends before theirs: padding rows inside a
    // pass). The graphed run must replay such chains, and equal the eager run.
    if long.len() >= 4 {
        let mut options = vec![request.clone(); 4];
        options[0].max_tokens = Some(6);
        let uneven = session.chain_uneven();
        session.set_chain_graphs_off(false);
        let graphed = logged(session, Some(eagle(model, 3)), &long[..4], &options)?;
        let replayed_uneven = session.chain_uneven() - uneven;
        session.set_chain_graphs_off(true);
        let eager = logged(session, Some(eagle(model, 3)), &long[..4], &options)?;
        session.set_chain_graphs_off(false);
        if graphed.0 != eager.0 || graphed.1 != eager.1 {
            failures.push("uneven drafts: the graphed run differs from the eager run".to_string());
        }
        if replayed_uneven == 0 {
            failures.push("uneven drafts: no uneven chain was replayed".to_string());
        }
        println!(
            "INFO {CHAIN_EQ}: uneven drafts (request 0 capped at 6 ids), k 3, 4 requests: {} \
             steps, {} chains replayed, {replayed_uneven} of them uneven",
            graphed.0.len(),
            graphed.2
        );
    }
    if failures.is_empty() {
        Ok(())
    } else {
        Err(failures.join("; "))
    }
}

/// `spec_mixed_greedy_sampled_greedy_identical` on `session`.
pub fn mixed(
    session: &mut Session<'_>,
    model: &str,
    references: &[OracleFile],
    request: &RequestOptions,
) -> Result<(), String> {
    let long = long(references);
    let n = 4;
    if long.len() < n {
        return Err(format!("{} long prompts, {n} needed", long.len()));
    }
    let sampled = |seed: u64| RequestOptions {
        sampling: Sampling {
            temperature: 0.6,
            top_k: 20,
            top_p: 0.95,
            presence_penalty: 0.0,
            frequency_penalty: 0.0,
            seed,
        },
        ..request.clone()
    };
    let options: Vec<RequestOptions> = (0..n)
        .map(|i| {
            if i % 2 == 0 {
                request.clone()
            } else {
                sampled(i as u64 + 1)
            }
        })
        .collect();
    session.set_chain_graphs_off(false);
    let (_, replies, replays) = logged(session, Some(eagle(model, 3)), &long[..n], &options)?;
    let mut failures = Vec::new();
    for i in (0..n).step_by(2) {
        let (_, plain, _) = logged(session, None, &long[i..=i], std::slice::from_ref(request))?;
        if let Some(d) = differ(&replies[i], &plain[0]) {
            failures.push(format!("greedy request {i}: {d}"));
        }
    }
    if replays == 0 {
        failures.push("the run replayed no chain".to_string());
    }
    println!("INFO {MIXED}: 2 greedy and 2 sampled requests, {replays} chains replayed");
    if failures.is_empty() {
        Ok(())
    } else {
        Err(failures.join("; "))
    }
}

/// `speculation_off_steps_launch_no_chain_graph` on `session`.
pub fn off(
    session: &mut Session<'_>,
    references: &[OracleFile],
    request: &RequestOptions,
) -> Result<(), String> {
    let long = long(references);
    let n = 4.min(long.len());
    let steps = session.replays();
    let (_, _, replays) = logged(session, None, &long[..n], &vec![request.clone(); n])?;
    let decode = session.replays() - steps;
    println!(
        "INFO {OFF}: {n} requests without speculation: {decode} decode graph replays, {replays} chain replays"
    );
    if replays != 0 {
        return Err(format!("{replays} chains replayed with speculation off"));
    }
    if decode == 0 && session.chain_replays().1 > 0 {
        return Err("no decode step replayed a graph (graphs on)".to_string());
    }
    Ok(())
}

/// The median of `runs` timings in milliseconds.
fn median(mut runs: Vec<f64>) -> f64 {
    runs.sort_by(f64::total_cmp);
    runs[runs.len() / 2]
}

/// `eagle3_chain_timing` on `session`: one request's frontier from a catch-up over `prompt`,
/// then its chain of one and of two passes (k 2 and 3), eager and graphed, timed with their
/// waits; the bytes a chain pass reads (every weight but `fc`) against the day's ceiling.
pub fn timing(gpu: &Gpu, session: &mut Session<'_>, prompt: &[u32]) -> Result<(), String> {
    let prompt = &prompt[..prompt.len().min(64)];
    let n = prompt.len();
    let next = argmax(
        &session
            .step(&batch(prompt, 0, RowKind::Prompt)?)
            .map_err(text)?[0],
    );
    let mut tokens: Vec<u32> = prompt[1..].to_vec();
    tokens.push(next);
    let table: Vec<u32> = (0..(n + 16).div_ceil(16) as u32).collect();
    let request = RequestId(1);
    let rows: Vec<Row> = (0..n)
        .map(|p| Row {
            request,
            position: p as u32,
            token: tokens[p],
            kind: RowKind::Prompt,
        })
        .collect();
    let tables = vec![SeqBlocks {
        request,
        blocks: table.clone(),
    }];
    let catch_up = DraftPass {
        batch: StepBatch::with_tables(rows, Vec::new(), tables.clone()).map_err(text)?,
        source: DraftSource::Aux((0..n as u32).collect()),
        outs: vec![(n - 1, 0)],
    };
    let first =
        session.draft(&catch_up).map_err(text)?[0].ok_or("the catch-up draft is not finite")?;
    let chained = |position: usize| -> Result<DraftPass, String> {
        Ok(DraftPass {
            batch: StepBatch::with_tables(
                vec![Row {
                    request,
                    position: position as u32,
                    token: first,
                    kind: RowKind::Decode,
                }],
                Vec::new(),
                tables.clone(),
            )
            .map_err(text)?,
            source: DraftSource::Slots(vec![0]),
            outs: vec![(0, 0)],
        })
    };
    let row = |drafts: usize| ChainRow {
        request,
        slot: 0,
        start: n,
        drafts,
        first,
        table: table.clone(),
    };
    let graphed = session.chain_replays().1 > 0;
    let mut time =
        |f: &mut dyn FnMut(&mut Session<'_>) -> Result<(), String>| -> Result<f64, String> {
            let mut runs = Vec::with_capacity(RUNS);
            for _ in 0..RUNS + 2 {
                gpu.stream().synchronize().map_err(text)?;
                let started = Instant::now();
                f(session)?;
                runs.push(started.elapsed().as_secs_f64() * 1e3);
            }
            Ok(median(runs.split_off(2)))
        };
    let eager1 = time(&mut |s| s.draft(&chained(n)?).map(|_| ()).map_err(text))?;
    let eager2 = time(&mut |s| {
        s.draft(&chained(n)?).map_err(text)?;
        s.draft(&chained(n + 1)?).map(|_| ()).map_err(text)
    })?;
    let (g1, g2) = if graphed {
        let one = time(&mut |s| match s.draft_chain(&[row(2)]).map_err(text)? {
            Some(_) => Ok(()),
            None => Err("the chain did not replay".to_string()),
        })?;
        let two = time(&mut |s| match s.draft_chain(&[row(3)]).map_err(text)? {
            Some(_) => Ok(()),
            None => Err("the chain did not replay".to_string()),
        })?;
        (Some(one), Some(two))
    } else {
        (None, None)
    };
    let head = session.draft_head_ref().ok_or("no drafter")?;
    let l = head.layout();
    let h = l.fc[0];
    let (q, kv) = (l.qkv[0][0], l.qkv[1][0]);
    let (inter, vocab) = (l.mlp[0][0], l.head[0]);
    // The timed passes are chained ones (`DraftSource::Slots`): their rows come from the slots,
    // so `fc` is not read and not counted (a catch-up pass reads it).
    // q, k, v over [en | hn], o, gate, up, down, the head: two bytes a weight in BF16; in FP8
    // (0.8.0 W6) one byte a weight and four a 128 x 128 block of its grid.
    let weights = (q + 2 * kv) * 2 * h + h * q + 3 * inter * h + vocab * h;
    let bytes = match head.weights() {
        torclm_model::eagle3::DraftWeights::Bf16 => 2 * weights,
        torclm_model::eagle3::DraftWeights::Fp8 => weights + 4 * (weights / (128 * 128)),
    };
    let ceiling = crate::kit::ceiling_gb_s(gpu)?;
    let share = |ms: f64| bytes as f64 / (ms * 1e-3) / 1e9 / ceiling * 100.0;
    let floor = bytes as f64 / (ceiling * 1e9) * 1e3;
    println!(
        "INFO {TIMING}: a chain pass reads {:.1} MB; at the day's ceiling ({ceiling:.1} GB/s) \
         {floor:.3} ms",
        bytes as f64 / 1e6
    );
    println!(
        "INFO {TIMING}: eager: one pass {eager1:.3} ms ({:.1} % of the ceiling), k 3 chain (two \
         passes) {eager2:.3} ms",
        share(eager1)
    );
    match (g1, g2) {
        (Some(g1), Some(g2)) => println!(
            "INFO {TIMING}: graphed: one pass {g1:.3} ms ({:.1} % of the ceiling), k 3 chain \
             (two passes) {g2:.3} ms ({:.3} ms a pass, {:.1} %)",
            share(g1),
            g2 / 2.0,
            share(g2 / 2.0)
        ),
        _ => println!("INFO {TIMING}: graphed: no chain graph (graphs off)"),
    }
    if graphed {
        session.draft_chain(&[row(3)]).map_err(text)?;
        let head = session.draft_head_ref().ok_or("no drafter")?;
        let (stage, host) = head.last_chain_host();
        println!(
            "INFO {TIMING}: graphed k 3 chain, host before its wait: {:.3} ms, of which staging \
             {:.3} ms (two passes)",
            host * 1e3,
            stage * 1e3
        );
    }
    Ok(())
}
