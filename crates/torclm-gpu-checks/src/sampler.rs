//! The device sampler (`torclm_kernels::sample`, 0.9.0 W7) on the GPU.
//!
//! The kit (bound zero): every id the kernel writes is the host sampler's
//! (`torclm_engine::sample::probabilities(..).draw(seed, position)`, 0.8.0's code) for the
//! row's settings, seed and position, over rows of the served vocabulary and the block's edges,
//! every combination of the settings and many seeds; a fallback word is counted by its reason
//! (the host then decides the row, so it costs no id). Review Focus 2's degenerate rows; a
//! non-finite row falls back; planted faults (the rows read one position late, the rows read
//! one row off) the same comparison must catch; refusals with nothing launched; `INFO bench`
//! lines, with the host's time for the same rows, from which the candidate limit is set.
//!
//! On the checkpoint: [`crate::sampler_engine`].

use std::collections::HashMap;
use std::path::Path;
use std::time::Instant;

use cuda_core::DeviceBuffer;
use torclm_engine::sample::{Probs, Sampling, probabilities};
use torclm_gpu::{Gpu, GpuError};
use torclm_kernels::Bf16;
use torclm_kernels::sample::select::{CAPACITY, PARAM_WORDS, Params};
use torclm_kernels::sample::{Fallback, SampleKernels, decode};

use crate::checks::Check;
use crate::kernels_rows::{ceiling_gb_s, text, upload_ids};
use crate::kit::{bench, splitmix};

/// The served vocabulary.
const VOCAB: usize = 151_936;

/// The candidate limit the engine passes (the kernel's capacity until measured).
const LIMIT: usize = CAPACITY;

/// Every kernel check of the device sampler, in the order they run.
pub fn all() -> Vec<Check> {
    vec![
        ("sampler_small", small),
        ("sampler_equals_host", equals_host),
        ("sampler_degenerate_rows", degenerate_rows),
        ("sampler_flags_non_finite", flags_non_finite),
        ("sampler_planted_position_off_by_one", planted_position),
        ("sampler_planted_row_off_by_one", planted_row),
        ("sampler_refusals", refusals),
        ("sampler_bench", sampler_bench),
    ]
}

/// A row of the served shape: BF16 values in `[-span/2, span/2)`, a few leaders above them (a
/// trained model's logits have a clear head and a long tail), ties planted among the leaders.
fn logit_row(seed: u64, vocab: usize, span: f32, leaders: usize) -> Vec<f32> {
    let mut state = seed;
    let mut row: Vec<f32> = (0..vocab)
        .map(|_| {
            let r = (splitmix(&mut state) >> 40) as f32 / 16_777_216.0;
            Bf16::from_f32((r - 0.5) * span).to_f32()
        })
        .collect();
    for i in 0..leaders.min(vocab) {
        let at = (splitmix(&mut state) % vocab as u64) as usize;
        row[at] = Bf16::from_f32(span / 2.0 + 4.0 - (i / 2) as f32 * 0.25).to_f32();
    }
    row
}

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

fn params(s: &Sampling, position: u32) -> Params {
    Params {
        seed: s.seed,
        position,
        temperature: s.temperature,
        top_k: u32::try_from(s.top_k).unwrap_or(u32::MAX),
        top_p: s.top_p,
        host: false,
    }
}

/// The kernel's words for `rows` (equal widths) under `p`, one a row.
fn words(
    gpu: &Gpu,
    k: &SampleKernels,
    x: &DeviceBuffer<Bf16>,
    (rows, vocab): (usize, usize),
    p: &[Params],
) -> Result<Vec<u32>, String> {
    let s = gpu.stream();
    let flat: Vec<u32> = p.iter().flat_map(Params::words).collect();
    let dp = DeviceBuffer::from_host(s, &flat).map_err(text)?;
    let mut out = upload_ids(gpu, &vec![0xdead_beef; rows.max(1)])?;
    k.sample_rows(s, x, rows, vocab, &dp, LIMIT, &mut out)
        .map_err(text)?;
    let host = out.to_host_vec(s).map_err(text)?;
    s.synchronize().map_err(text)?;
    Ok(host[..rows].to_vec())
}

fn upload_rows(gpu: &Gpu, rows: &[Vec<f32>]) -> Result<DeviceBuffer<Bf16>, String> {
    let flat: Vec<Bf16> = rows.iter().flatten().map(|&v| Bf16::from_f32(v)).collect();
    DeviceBuffer::from_host(gpu.stream(), &flat).map_err(text)
}

/// Fallbacks by reason, and ids compared.
#[derive(Default)]
struct Tally {
    ids: usize,
    fallbacks: HashMap<&'static str, usize>,
}

impl Tally {
    fn line(&self) -> String {
        let mut f: Vec<_> = self.fallbacks.iter().collect();
        f.sort();
        format!("{} ids equal, fallbacks {f:?}", self.ids)
    }
}

fn reason(why: Fallback) -> &'static str {
    match why {
        Fallback::Host => "host",
        Fallback::NotFinite => "not finite",
        Fallback::Full => "full",
        Fallback::Limit => "limit",
        Fallback::Exhausted => "exhausted",
        Fallback::Cut => "cut",
        Fallback::Tie => "tie",
    }
}

/// Runs `rows` under each of `settings` with `seeds` seeds (one launch a seed, every row at
/// `position + row`), each word against the host's draw; the first differing id fails.
fn compare(
    gpu: &Gpu,
    k: &SampleKernels,
    rows: &[Vec<f32>],
    grid: &[Sampling],
    seeds: u64,
    label: &str,
    tally: &mut Tally,
) -> Result<(), String> {
    let vocab = rows[0].len();
    let x = upload_rows(gpu, rows)?;
    for s in grid {
        let host: Vec<Probs> = rows
            .iter()
            .map(|r| probabilities(r, s, &HashMap::new()).map_err(text))
            .collect::<Result<_, _>>()?;
        for n in 0..seeds {
            let seed = s.seed ^ n.wrapping_mul(0x9E37_79B9_7F4A_7C15);
            let p: Vec<Params> = (0..rows.len())
                .map(|r| params(&Sampling { seed, ..*s }, 100 + r as u32))
                .collect();
            let got = words(gpu, k, &x, (rows.len(), vocab), &p)?;
            for (r, &w) in got.iter().enumerate() {
                match decode(w) {
                    Ok(id) => {
                        let want = host[r].draw(seed, 100 + r as u32);
                        if id != want {
                            return Err(format!(
                                "{label}: row {r} {s:?} seed {seed}: the device drew {id}, the \
                                 host {want}"
                            ));
                        }
                        tally.ids += 1;
                    }
                    Err(why) => *tally.fallbacks.entry(reason(why)).or_default() += 1,
                }
            }
        }
    }
    Ok(())
}

/// The settings grid: temperatures, top-k (0, small, the checkpoints', large, past the
/// limit), top-p (off, the checkpoints', tight).
fn grid() -> Vec<Sampling> {
    let mut g = Vec::new();
    for t in [0.0, 0.3, 0.6, 1.0, 1.7] {
        for k in [0, 1, 20, 50, 500, 2048, 5000] {
            for p in [1.0, 0.95, 0.8, 0.3] {
                g.push(settings(t, k, p, 0x5eed + g.len() as u64));
            }
        }
    }
    g
}

fn equals_host(gpu: &Gpu, _scratch: &Path) -> Result<(), String> {
    let k = SampleKernels::load(gpu.context()).map_err(text)?;
    let mut tally = Tally::default();
    let wide: Vec<Vec<f32>> = (0..8)
        .map(|r| logit_row(r, VOCAB, 24.0 + r as f32 * 2.0, 8 + 4 * r as usize))
        .collect();
    compare(gpu, &k, &wide, &grid(), 25, "151,936 wide", &mut tally)?;
    for vocab in [1, 2, 1023, 1024, 1025, 4096, 32_000] {
        let rows: Vec<Vec<f32>> = (0..4)
            .map(|r| logit_row(vocab as u64 * 3 + r, vocab, 16.0, 3))
            .collect();
        compare(
            gpu,
            &k,
            &rows,
            &grid(),
            10,
            &format!("{vocab} wide"),
            &mut tally,
        )?;
    }
    println!("INFO sampler_equals_host: {}", tally.line());
    Ok(())
}

/// A few launches over every path (greedy, top-k, top-k with top-p, the nucleus alone, a
/// fallback) on rows of 1,025 and 4,096 values: the sanitizer's case.
fn small(gpu: &Gpu, _scratch: &Path) -> Result<(), String> {
    let k = SampleKernels::load(gpu.context()).map_err(text)?;
    let mut tally = Tally::default();
    let g = [
        settings(0.0, 0, 1.0, 1),
        settings(0.6, 20, 0.95, 2),
        settings(1.0, 50, 1.0, 3),
        settings(0.7, 0, 0.9, 4),
        settings(0.9, 0, 1.0, 5),
    ];
    for vocab in [1025, 4096] {
        let rows: Vec<Vec<f32>> = (0..3)
            .map(|r| logit_row(r + vocab as u64, vocab, 12.0, 6))
            .collect();
        compare(gpu, &k, &rows, &g, 2, &format!("{vocab} wide"), &mut tally)?;
    }
    println!("INFO sampler_small: {}", tally.line());
    Ok(())
}

/// Review Focus 2: equal values at the nucleus's threshold, a single candidate, top-p 1, top-k
/// 0, temperatures near 0, more candidates than the limit.
fn degenerate_rows(gpu: &Gpu, _scratch: &Path) -> Result<(), String> {
    let k = SampleKernels::load(gpu.context()).map_err(text)?;
    let mut tally = Tally::default();
    let mut ties = vec![-10.0f32; VOCAB];
    for id in [3usize, 40, 41, 77, 2000, 2001, 150_000, VOCAB - 1] {
        ties[id] = 2.0;
    }
    ties[10] = 3.0;
    let mut single = logit_row(5, VOCAB, 8.0, 0);
    single[123_456] = 60.0;
    let flat = vec![0.5f32; VOCAB];
    let mut zeros = logit_row(6, VOCAB, 2.0, 0);
    for (i, v) in zeros.iter_mut().enumerate().take(5000) {
        *v = if i % 2 == 0 { 0.0 } else { -0.0 };
    }
    let rows = [ties, single, flat, zeros];
    let mut g = Vec::new();
    for t in [1e-6, 0.01, 0.7, 1.0] {
        for (kk, p) in [
            (0, 0.3),
            (0, 0.55),
            (0, 0.9),
            (3, 0.5),
            (5, 1.0),
            (1, 1.0),
            (20, 0.95),
        ] {
            g.push(settings(t, kk, p, 17 + g.len() as u64));
        }
    }
    for row in &rows {
        compare(
            gpu,
            &k,
            std::slice::from_ref(row),
            &g,
            50,
            "degenerate",
            &mut tally,
        )?;
    }
    // The flat row under the nucleus alone needs every id: above the limit, the host's.
    let x = upload_rows(gpu, &rows[2..3])?;
    let w = words(
        gpu,
        &k,
        &x,
        (1, VOCAB),
        &[params(&settings(1.0, 0, 0.9, 1), 0)],
    )?;
    if decode(w[0]) != Err(Fallback::Limit) {
        return Err(format!(
            "a flat row's nucleus gave {:#x}, not the limit",
            w[0]
        ));
    }
    println!("INFO sampler_degenerate_rows: {}", tally.line());
    Ok(())
}

fn flags_non_finite(gpu: &Gpu, _scratch: &Path) -> Result<(), String> {
    let k = SampleKernels::load(gpu.context()).map_err(text)?;
    let mut rows: Vec<Vec<f32>> = (0..3).map(|r| logit_row(r + 40, VOCAB, 20.0, 4)).collect();
    rows[0][77] = f32::NAN;
    rows[1][VOCAB - 1] = f32::INFINITY;
    let x = upload_rows(gpu, &rows)?;
    let s = settings(0.6, 20, 0.95, 9);
    for t in [0.0, 0.6] {
        let p: Vec<Params> = (0..3)
            .map(|r| {
                params(
                    &Sampling {
                        temperature: t,
                        ..s
                    },
                    r,
                )
            })
            .collect();
        let w = words(gpu, &k, &x, (3, VOCAB), &p)?;
        if decode(w[0]) != Err(Fallback::NotFinite)
            || decode(w[1]) != Err(Fallback::NotFinite)
            || decode(w[2]).is_err()
        {
            return Err(format!("temperature {t}: words {w:x?}"));
        }
    }
    println!("INFO sampler_flags_non_finite: NaN and infinity rows left to the host");
    Ok(())
}

/// The planted fault: every row drawn one position late. Compared with the host at the right
/// position, it must fail.
fn planted_position(gpu: &Gpu, _scratch: &Path) -> Result<(), String> {
    let k = SampleKernels::load(gpu.context()).map_err(text)?;
    let rows: Vec<Vec<f32>> = (0..8).map(|r| logit_row(r + 60, VOCAB, 12.0, 30)).collect();
    let x = upload_rows(gpu, &rows)?;
    let s = settings(1.0, 50, 0.95, 3);
    let host: Vec<Probs> = rows
        .iter()
        .map(|r| probabilities(r, &s, &HashMap::new()).map_err(text))
        .collect::<Result<_, _>>()?;
    for seed in 0..50u64 {
        let p: Vec<Params> = (0..8)
            .map(|r| params(&Sampling { seed, ..s }, 11 + r as u32))
            .collect();
        let w = words(gpu, &k, &x, (8, VOCAB), &p)?;
        for (r, &word) in w.iter().enumerate() {
            if decode(word).is_ok_and(|id| id != host[r].draw(seed, 10 + r as u32)) {
                println!("INFO sampler_planted_position_off_by_one: caught at seed {seed} row {r}");
                return Ok(());
            }
        }
    }
    Err("draws one position late gave the host's ids: no power".to_string())
}

/// The planted fault: the kernel reads each row one row off; the comparison fails at row 0.
fn planted_row(gpu: &Gpu, _scratch: &Path) -> Result<(), String> {
    let k = SampleKernels::load(gpu.context()).map_err(text)?;
    let rows: Vec<Vec<f32>> = (0..5).map(|r| logit_row(r + 80, VOCAB, 12.0, 30)).collect();
    let x = upload_rows(gpu, &rows[1..])?;
    let s = settings(1.0, 50, 0.95, 4);
    for seed in 0..50u64 {
        let p: Vec<Params> = (0..4).map(|r| params(&Sampling { seed, ..s }, r)).collect();
        let w = words(gpu, &k, &x, (4, VOCAB), &p)?;
        for (r, &word) in w.iter().enumerate() {
            let want = probabilities(&rows[r], &s, &HashMap::new())
                .map_err(text)?
                .draw(seed, r as u32);
            if decode(word).is_ok_and(|id| id != want) {
                println!("INFO sampler_planted_row_off_by_one: caught at seed {seed} row {r}");
                return Ok(());
            }
        }
    }
    Err("rows read one row off gave the host's ids: no power".to_string())
}

fn refusals(gpu: &Gpu, _scratch: &Path) -> Result<(), String> {
    fn refused(what: &str, result: Result<(), GpuError>) -> Result<(), String> {
        match result {
            Err(GpuError::KernelLaunch { .. }) => Ok(()),
            Err(other) => Err(format!("{what}: wrong error: {other}")),
            Ok(()) => Err(format!("{what}: was accepted")),
        }
    }
    let k = SampleKernels::load(gpu.context()).map_err(text)?;
    let s = gpu.stream();
    let x = DeviceBuffer::from_host(s, &[Bf16::from_f32(1.0); 20]).map_err(text)?;
    let p = upload_ids(gpu, &[0; 2 * PARAM_WORDS])?;
    let short_p = upload_ids(gpu, &[0; 2 * PARAM_WORDS - 1])?;
    let mut out = upload_ids(gpu, &[0, 0])?;
    let mut short = upload_ids(gpu, &[0])?;
    let before = torclm_kernels::launches::count();
    refused(
        "x too short",
        k.sample_rows(s, &x, 3, 7, &p, LIMIT, &mut out),
    )?;
    refused(
        "params too short",
        k.sample_rows(s, &x, 2, 10, &short_p, LIMIT, &mut out),
    )?;
    refused(
        "out too short",
        k.sample_rows(s, &x, 2, 10, &p, LIMIT, &mut short),
    )?;
    refused(
        "a row of 0 values",
        k.sample_rows(s, &x, 1, 0, &p, LIMIT, &mut out),
    )?;
    refused(
        "a limit past the capacity",
        k.sample_rows(s, &x, 2, 10, &p, CAPACITY + 1, &mut out),
    )?;
    if torclm_kernels::launches::count() != before {
        return Err("a refused launch launched".to_string());
    }
    k.sample_rows(s, &x, 0, 10, &p, LIMIT, &mut out)
        .map_err(|e| format!("no rows was refused: {e}"))?;
    if torclm_kernels::launches::count() != before {
        return Err("no rows launched a kernel".to_string());
    }
    k.sample_rows(s, &x, 2, 10, &p, LIMIT, &mut out)
        .map_err(|e| format!("exact sizes were refused: {e}"))?;
    s.synchronize().map_err(text)?;
    Ok(())
}

/// Device time of the sampler at the decode batches, and the host's time for the same rows
/// (`probabilities` then `draw`, one thread, as the engine does between steps). The
/// candidate-limit rows: top-k `m` over a row with `m` leaders, `m` from 64 to the capacity.
fn sampler_bench(gpu: &Gpu, _scratch: &Path) -> Result<(), String> {
    let k = SampleKernels::load(gpu.context()).map_err(text)?;
    let ceiling = ceiling_gb_s(gpu)?;
    let rows: Vec<Vec<f32>> = (0..64).map(|r| logit_row(r + 7, VOCAB, 24.0, 12)).collect();
    let x = upload_rows(gpu, &rows)?;
    let mut out = upload_ids(gpu, &[0; 64])?;
    let host_us = |s: &Sampling, n: usize| -> f64 {
        let started = Instant::now();
        for (r, row) in rows.iter().enumerate().take(n) {
            let _ = torclm_engine::sample(row, s, r as u32);
        }
        started.elapsed().as_secs_f64() * 1e6
    };
    for (label, s) in [
        ("t 0.6 k 20 p 0.95", settings(0.6, 20, 0.95, 1)),
        ("t 0.7 k 0 p 0.9", settings(0.7, 0, 0.9, 1)),
        ("t 0", settings(0.0, 0, 1.0, 1)),
    ] {
        for n in [1, 4, 8, 16, 32, 64] {
            let flat: Vec<u32> = (0..n).flat_map(|r| params(&s, r as u32).words()).collect();
            let dp = DeviceBuffer::from_host(gpu.stream(), &flat).map_err(text)?;
            bench(
                gpu,
                &format!("sample_rows {n} x {VOCAB} ({label})"),
                (n * VOCAB * 2 * 3) as u64,
                0,
                ceiling,
                &mut || k.sample_rows(gpu.stream(), &x, n, VOCAB, &dp, LIMIT, &mut out),
            )?;
            println!(
                "INFO sampler_bench host {n} x {VOCAB} ({label}): {:.1} µs",
                host_us(&s, n)
            );
        }
    }
    for m in [64usize, 256, 512, 1024, 2048] {
        let mut row = logit_row(m as u64, VOCAB, 8.0, 0);
        for v in row.iter_mut().take(m) {
            *v = 12.0;
        }
        let one = upload_rows(gpu, std::slice::from_ref(&row))?;
        let s = settings(1.0, m, 1.0, 2);
        let dp = DeviceBuffer::from_host(gpu.stream(), &params(&s, 0).words()).map_err(text)?;
        bench(
            gpu,
            &format!("sample_rows candidates {m}"),
            (VOCAB * 2 * 3) as u64,
            0,
            ceiling,
            &mut || k.sample_rows(gpu.stream(), &one, 1, VOCAB, &dp, LIMIT, &mut out),
        )?;
        let started = Instant::now();
        let _ = torclm_engine::sample(&row, &s, 0);
        println!(
            "INFO sampler_bench host candidates {m}: {:.1} µs",
            started.elapsed().as_secs_f64() * 1e6
        );
    }
    Ok(())
}
