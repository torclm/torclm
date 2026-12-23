//! The route probe (0.7.0 V1): what happens to a decode row in a step of more than
//! `gemv::MAX_ROWS` (16) rows, where every row runs on the tensor-core GEMM. Its numbers decide
//! how a step holding decode rows and a prompt chunk is routed. Information, not a verdict: the
//! checks run only when `--only` names them (`--only route_probe`), and only the first holds a
//! claim (it fails when a row's bits depend on `m`).
//!
//! - `route_probe_gemm_mma_row_bits_independent_of_m`: rows 0-16 of an `m`-row product, for `m`
//!   in 17, 18, 32, 33, 64 and 2,048, have the bits of the same rows in a 17-row product, on the
//!   served projections, for `gemm_mma` (BF16) and `gemm_mma_nvfp4` (NVFP4 weights): the
//!   reproducible mode's claim past 16 rows.
//! - `route_probe_gemm_mma_vs_gemv_one_row`: how many outputs of rows 0-15 of a 17-row
//!   `gemm_mma` product differ from what the decode route gives those rows (`gemv_rows`, which
//!   has `gemv_reference`'s bits row by row), BF16 and NVFP4. Expected non-zero: two summation
//!   orders.
//! - `route_probe_split_cost`: one mixed step's projections (8 decode rows and a 2,040-row
//!   chunk) as one `gemm_mma` launch of 2,048 rows against the split (`gemv_rows` on the 8 rows,
//!   then `gemm_mma` on the 2,040), BF16 served shapes, device time.
//! - `route_probe_mixed_step_decode_row_bits` (needs `--model-dir`): end to end in the default
//!   mode, one request's greedy run alone against the same request while three others prefill
//!   1,024-token prompts in some of its steps; the first position whose logits differ in bits,
//!   and the first whose id differs (or none).

use std::path::Path;
use std::time::{Duration, Instant};

use cuda_core::DeviceBuffer;
use tokio::sync::mpsc::error::TryRecvError;
use tokio::sync::mpsc::{UnboundedReceiver, unbounded_channel};
use torclm_engine::bench::Borrowed;
use torclm_engine::{
    EngineConfig, EngineCore, EngineError, Event, RequestOptions, Session, SessionOptions,
};
use torclm_gpu::{DEFAULT_HOST_RESERVE_BYTES, Gpu, GpuError, mem_available_bytes};
use torclm_kernels::Bf16;
use torclm_kernels::gemm_mma::GemmMmaKernels;
use torclm_kernels::gemm_mma_nvfp4::GemmMmaNvfp4Kernels;
use torclm_kernels::gemv::GemvKernels;
use torclm_kernels::gemv_nvfp4::GemvNvfp4Kernels;
use torclm_model::RequestId;

use crate::gemm_inputs::PROJECTIONS;
use crate::kernels_gemv_nvfp4::{GLOBALS, Nvfp4Matrix};
use crate::kernels_rows::{text, zeroed};
use crate::kit::{random_bf16, splitmix, time_median, upload};

/// The kernel-level probes (no model).
pub const KERNEL_NAMES: [&str; 3] = [
    "route_probe_gemm_mma_row_bits_independent_of_m",
    "route_probe_gemm_mma_vs_gemv_one_row",
    "route_probe_split_cost",
];

/// The end-to-end probe (needs `--model-dir`).
pub const MIXED_STEP: &str = "route_probe_mixed_step_decode_row_bits";

/// Every probe's name (for `--only`).
pub fn names() -> impl Iterator<Item = &'static str> {
    KERNEL_NAMES.into_iter().chain([MIXED_STEP])
}

/// A kernel-level probe.
type Probe = fn(&Gpu) -> Result<(), String>;

/// Runs the probes `selected` keeps, handing each result to `report`.
pub fn run(
    gpu: &Gpu,
    model_dir: Option<&Path>,
    selected: &dyn Fn(&str) -> bool,
    report: &mut dyn FnMut(&str, Result<(), String>),
) {
    let probes: [(&str, Probe); 3] = [
        (KERNEL_NAMES[0], row_bits_independent_of_m),
        (KERNEL_NAMES[1], gemm_mma_vs_gemv),
        (KERNEL_NAMES[2], split_cost),
    ];
    for (name, probe) in probes.into_iter().filter(|(n, _)| selected(n)) {
        report(name, probe(gpu));
    }
    if selected(MIXED_STEP) {
        match model_dir {
            Some(dir) => report(MIXED_STEP, mixed_step(gpu, dir)),
            None => println!("INFO {MIXED_STEP} skipped: needs --model-dir"),
        }
    }
}

/// The row counts of probe 1; the first is the baseline.
const M_VALUES: [usize; 7] = [17, 18, 32, 33, 64, 2048, 17];
/// The rows probe 1 compares: those a 17-row product holds.
const BASE_ROWS: usize = 17;
/// The decode rows probe 2 compares (`gemv_rows` takes at most 16).
const GEMV_ROWS: usize = 16;

/// A product's outputs as bits: the first `rows` rows of `y` (`n` wide).
fn bits(gpu: &Gpu, y: &DeviceBuffer<Bf16>, rows: usize, n: usize) -> Result<Vec<u16>, String> {
    let host = y.to_host_vec(gpu.stream()).map_err(text)?;
    gpu.stream().synchronize().map_err(text)?;
    Ok(host[..rows * n].iter().map(|v| v.to_bits()).collect())
}

/// The BF16 or NVFP4 weight of one probe shape, and the GEMM and GEMV that run it.
enum Weight {
    Bf16(DeviceBuffer<Bf16>),
    Nvfp4(Nvfp4Matrix),
}

struct Kernels {
    mma: GemmMmaKernels,
    mma_nvfp4: GemmMmaNvfp4Kernels,
    gemv: GemvKernels,
    gemv_nvfp4: GemvNvfp4Kernels,
}

impl Kernels {
    fn load(gpu: &Gpu) -> Result<Self, String> {
        let ctx = gpu.context();
        Ok(Self {
            mma: GemmMmaKernels::load(ctx).map_err(text)?,
            mma_nvfp4: GemmMmaNvfp4Kernels::load(ctx).map_err(text)?,
            gemv: GemvKernels::load(ctx).map_err(text)?,
            gemv_nvfp4: GemvNvfp4Kernels::load(ctx).map_err(text)?,
        })
    }

    /// The prompt route on the first `m` rows of `x`.
    #[allow(clippy::too_many_arguments)]
    fn mma(
        &self,
        gpu: &Gpu,
        x: &DeviceBuffer<Bf16>,
        w: &Weight,
        (m, n, k): (usize, usize, usize),
        y: &mut DeviceBuffer<Bf16>,
    ) -> Result<(), GpuError> {
        match w {
            Weight::Bf16(w) => self.mma.matmul_t(gpu.stream(), x, w, m, n, k, y),
            Weight::Nvfp4(w) => self
                .mma_nvfp4
                .matmul_t(gpu.stream(), x, w.weight(), m, n, k, y),
        }
    }

    /// The decode route (`gemv_rows`) on the first `m <= 16` rows of `x`.
    fn gemv(
        &self,
        gpu: &Gpu,
        x: &DeviceBuffer<Bf16>,
        w: &Weight,
        (m, n, k): (usize, usize, usize),
        y: &mut DeviceBuffer<Bf16>,
    ) -> Result<(), GpuError> {
        match w {
            Weight::Bf16(w) => self.gemv.rows(gpu.stream(), x, w, m, n, k, y),
            Weight::Nvfp4(w) => self
                .gemv_nvfp4
                .rows(gpu.stream(), x, w.weight(), m, n, k, y),
        }
    }
}

/// The served projections, each as a BF16 and an NVFP4 weight: `(label, n, k, weight)`.
fn weights(gpu: &Gpu, seed: u64) -> Result<Vec<(String, usize, usize, Weight)>, String> {
    let mut out = Vec::new();
    for (case, (n, k)) in PROJECTIONS.into_iter().enumerate() {
        let bf16 = upload(gpu, &random_bf16(seed + case as u64, n * k, 1.0))?;
        out.push((format!("bf16 n {n} k {k}"), n, k, Weight::Bf16(bf16)));
        let nvfp4 = Nvfp4Matrix::random(gpu, seed + 10 + case as u64, (n, k), GLOBALS[case % 3])?;
        out.push((format!("nvfp4 n {n} k {k}"), n, k, Weight::Nvfp4(nvfp4)));
    }
    Ok(out)
}

/// Probe 1: rows 0-16 have the same bits whatever `m` (> 16) the product has.
fn row_bits_independent_of_m(gpu: &Gpu) -> Result<(), String> {
    let kernels = Kernels::load(gpu)?;
    let max_m = M_VALUES.into_iter().max().unwrap_or(BASE_ROWS);
    let mut failures = Vec::new();
    for (label, n, k, w) in weights(gpu, 7100)? {
        let x = upload(gpu, &random_bf16(7200 + k as u64, max_m * k, 1.0))?;
        let mut base: Option<Vec<u16>> = None;
        let mut differing = Vec::new();
        for m in M_VALUES {
            let mut y = zeroed(gpu, m * n)?;
            kernels.mma(gpu, &x, &w, (m, n, k), &mut y).map_err(text)?;
            let got = bits(gpu, &y, BASE_ROWS, n)?;
            let base = base.get_or_insert_with(|| got.clone());
            let differ = got.iter().zip(base.iter()).filter(|(a, b)| a != b).count();
            differing.push(format!("m {m}: {differ}"));
            if differ > 0 {
                failures.push(format!(
                    "{label} m {m}: {differ} outputs of rows 0-16 differ"
                ));
            }
        }
        println!(
            "INFO route_probe row bits vs m 17, {label}: outputs of rows 0-16 that differ: {}",
            differing.join(", ")
        );
    }
    if failures.is_empty() {
        Ok(())
    } else {
        Err(failures.join("; "))
    }
}

/// Probe 2: the prompt route against the decode route on the same rows, outputs that differ.
fn gemm_mma_vs_gemv(gpu: &Gpu) -> Result<(), String> {
    let kernels = Kernels::load(gpu)?;
    for (label, n, k, w) in weights(gpu, 7300)? {
        let x = upload(gpu, &random_bf16(7400 + k as u64, BASE_ROWS * k, 1.0))?;
        let mut mma = zeroed(gpu, BASE_ROWS * n)?;
        kernels
            .mma(gpu, &x, &w, (BASE_ROWS, n, k), &mut mma)
            .map_err(text)?;
        let mut gemv = zeroed(gpu, GEMV_ROWS * n)?;
        kernels
            .gemv(gpu, &x, &w, (GEMV_ROWS, n, k), &mut gemv)
            .map_err(text)?;
        let (a, b) = (
            mma.to_host_vec(gpu.stream()).map_err(text)?,
            gemv.to_host_vec(gpu.stream()).map_err(text)?,
        );
        gpu.stream().synchronize().map_err(text)?;
        let total = GEMV_ROWS * n;
        let (mut differ, mut row0, mut max_ulp) = (0usize, 0usize, 0i32);
        for i in 0..total {
            let (p, q) = (a[i].to_bits(), b[i].to_bits());
            if p != q {
                differ += 1;
                if i < n {
                    row0 += 1;
                }
                // Ordered distance between two finite BF16 values of the same sign.
                let key = |v: u16| {
                    let v = i32::from(v);
                    if v & 0x8000 != 0 { -(v & 0x7fff) } else { v }
                };
                max_ulp = max_ulp.max((key(p) - key(q)).abs());
            }
        }
        println!(
            "INFO route_probe gemm_mma (m 17) vs gemv_rows (rows 0-15), {label}: {differ} of \
             {total} outputs differ ({:.2} %), row 0 {row0} of {n}, at most {max_ulp} BF16 ulps",
            100.0 * differ as f64 / total as f64
        );
    }
    Ok(())
}

/// Step 3's shape: decode rows and the chunk beside them.
const DECODE: usize = 8;
const CHUNK: usize = 2040;

/// Probe 3 (step 3): one launch of 2,048 rows against the split, BF16 served shapes.
fn split_cost(gpu: &Gpu) -> Result<(), String> {
    let kernels = Kernels::load(gpu)?;
    let total = DECODE + CHUNK;
    let (mut one_sum, mut split_sum) = (0.0, 0.0);
    for (case, (n, k)) in PROJECTIONS.into_iter().enumerate() {
        let w = Weight::Bf16(upload(gpu, &random_bf16(7500 + case as u64, n * k, 1.0))?);
        let x = upload(gpu, &random_bf16(7600 + case as u64, total * k, 1.0))?;
        let xd = upload(gpu, &random_bf16(7700 + case as u64, DECODE * k, 1.0))?;
        let xc = upload(gpu, &random_bf16(7800 + case as u64, CHUNK * k, 1.0))?;
        let mut y = zeroed(gpu, total * n)?;
        let mut yd = zeroed(gpu, DECODE * n)?;
        let mut yc = zeroed(gpu, CHUNK * n)?;
        let one = time_median(gpu, "one launch", &mut || {
            kernels.mma(gpu, &x, &w, (total, n, k), &mut y)
        })?;
        let split = time_median(gpu, "split", &mut || {
            kernels.gemv(gpu, &xd, &w, (DECODE, n, k), &mut yd)?;
            kernels.mma(gpu, &xc, &w, (CHUNK, n, k), &mut yc)
        })?;
        let decode = time_median(gpu, "decode part", &mut || {
            kernels.gemv(gpu, &xd, &w, (DECODE, n, k), &mut yd)
        })?;
        let chunk = time_median(gpu, "chunk part", &mut || {
            kernels.mma(gpu, &xc, &w, (CHUNK, n, k), &mut yc)
        })?;
        println!(
            "INFO route_probe split cost n {n} k {k}: one gemm_mma m {total} {one:.1} us; split \
             {split:.1} us (gemv_rows m {DECODE} {decode:.1} us + gemm_mma m {CHUNK} {chunk:.1} \
             us); split - one {:+.1} us ({:+.2} %)",
            split - one,
            100.0 * (split - one) / one
        );
        one_sum += one;
        split_sum += split;
    }
    println!(
        "INFO route_probe split cost, the four projections of a layer: one launch each {one_sum:.1} \
         us, split {split_sum:.1} us, {:+.1} us a layer ({:+.2} % of the projections' time; x 36 \
         layers {:+.2} ms a mixed step)",
        split_sum - one_sum,
        100.0 * (split_sum - one_sum) / one_sum,
        36.0 * (split_sum - one_sum) / 1000.0
    );
    Ok(())
}

/// The end-to-end probe's run: the watched request's ids, and its logits as bits.
const WATCHED_IDS: usize = 64;
const PROMPT_IDS: usize = 64;
const COMPANION_IDS: usize = 1024;
/// The steps the companions arrive before; each prefills in chunks of `prefill_cap` (512).
const COMPANION_STEPS: [usize; 3] = [3, 20, 40];

/// `len` token ids from `seed`, inside the vocabulary's ordinary range.
fn prompt(seed: u64, len: usize) -> Vec<u32> {
    let mut state = seed;
    (0..len)
        .map(|_| 1000 + (splitmix(&mut state) % 100_000) as u32)
        .collect()
}

#[derive(Default)]
struct Reply {
    ids: Vec<u32>,
    logits: Vec<Vec<u32>>,
    end: Option<String>,
}

/// The replies, and per step its rows and the ids the first submission had before it.
type Driven = (Vec<Reply>, Vec<(usize, usize)>);

/// Runs `submissions` (`(prompt, options, at_step)`) to the end; returns the replies and, per
/// step, its rows and the ids the first submission had before it.
fn drive(
    session: &mut Session<'_>,
    submissions: &[(Vec<u32>, RequestOptions, usize)],
) -> Result<Driven, String> {
    let mut core =
        EngineCore::new(Borrowed::new(session), EngineConfig::default()).map_err(text)?;
    let n = submissions.len();
    let mut replies: Vec<Reply> = (0..n).map(|_| Reply::default()).collect();
    let mut receivers: Vec<Option<UnboundedReceiver<Event>>> = (0..n).map(|_| None).collect();
    let mut steps = Vec::new();
    for clock in 0..10_000 {
        for (i, (p, o, at)) in submissions.iter().enumerate() {
            if *at == clock {
                let (tx, rx) = unbounded_channel();
                core.submit(RequestId(i as u64), p.clone(), o.clone(), tx)
                    .map_err(|e| format!("submission {i}: {e}"))?;
                receivers[i] = Some(rx);
            }
        }
        let all_in = submissions.iter().all(|s| s.2 <= clock);
        if all_in && core.is_idle() {
            for (i, r) in replies.iter().enumerate() {
                if !matches!(r.end.as_deref(), Some("finished")) {
                    return Err(format!("submission {i} ended with {:?}", r.end));
                }
            }
            return Ok((replies, steps));
        }
        let before = replies[0].ids.len();
        let report = core.step().map_err(|e| format!("step {clock}: {e}"))?;
        steps.push((report.rows, before));
        for (rx, reply) in receivers.iter_mut().zip(&mut replies) {
            let Some(rx) = rx else { continue };
            loop {
                match rx.try_recv() {
                    Ok(Event::Token { id, logits, .. }) => {
                        reply.ids.push(id);
                        if let Some(row) = logits {
                            reply.logits.push(row.iter().map(|v| v.to_bits()).collect());
                        }
                    }
                    Ok(Event::Finished { .. }) => reply.end = Some("finished".into()),
                    Ok(other) => reply.end = Some(format!("{other:?}")),
                    Err(TryRecvError::Empty | TryRecvError::Disconnected) => break,
                }
            }
        }
    }
    Err("still busy after 10,000 steps".into())
}

/// Opens a session as the engine equality checks do (context 4,096, pool 32,768, steps of
/// 2,048 rows, the default mode), waiting up to two minutes for memory an earlier check freed.
fn open_session<'g>(gpu: &'g Gpu, model_dir: &Path) -> Result<Session<'g>, String> {
    gpu.context().synchronize().map_err(text)?;
    let options = SessionOptions {
        context: 4096,
        kv_tokens: 32_768,
        step_rows: 2048,
        max_running: torclm_model::MAX_LOGIT_ROWS,
        reserve: DEFAULT_HOST_RESERVE_BYTES,
        reproducible: false,
        precision: crate::precision(),
        launch: crate::launch_options(),
    };
    let started = Instant::now();
    loop {
        let family = torclm_families::open(model_dir).map_err(text)?;
        match Session::open(gpu, model_dir, family, &options) {
            Ok(session) => return Ok(session),
            Err(EngineError::Plan(e)) if started.elapsed() < Duration::from_secs(120) => {
                let available = mem_available_bytes().map_or(0, |b| b >> 20);
                println!(
                    "INFO {MIXED_STEP}: waiting for memory ({e}; MemAvailable {available} MiB)"
                );
                std::thread::sleep(Duration::from_secs(5));
            }
            Err(e) => return Err(e.to_string()),
        }
    }
}

/// Probe 4: the watched request alone, then beside three 1,024-token prefills.
fn mixed_step(gpu: &Gpu, model_dir: &Path) -> Result<(), String> {
    let mut session = open_session(gpu, model_dir)?;
    let watched = (
        prompt(7900, PROMPT_IDS),
        RequestOptions {
            max_tokens: Some(WATCHED_IDS),
            capture_logits: true,
            ..RequestOptions::default()
        },
        0,
    );
    let companion = |i: usize, at: usize| {
        (
            prompt(7910 + i as u64, COMPANION_IDS),
            RequestOptions {
                max_tokens: Some(1),
                ..RequestOptions::default()
            },
            at,
        )
    };
    let (alone, _) = drive(&mut session, std::slice::from_ref(&watched))?;
    let mut mixed_subs = vec![watched.clone()];
    mixed_subs.extend(
        COMPANION_STEPS
            .iter()
            .enumerate()
            .map(|(i, &at)| companion(i, at)),
    );
    let (mixed, steps) = drive(&mut session, &mixed_subs)?;
    let (again, _) = drive(&mut session, std::slice::from_ref(&watched))?;
    let (a, b, c) = (&alone[0], &mixed[0], &again[0]);
    // The positions (ids the watched request had) whose step held more than 16 rows.
    let mixed_at: Vec<String> = steps
        .iter()
        .filter(|(rows, _)| *rows > 16)
        .map(|(rows, before)| format!("id {before} ({rows} rows)"))
        .collect();
    let first = |x: &Reply, y: &Reply| {
        let logits = (0..x.logits.len().min(y.logits.len())).find(|&i| x.logits[i] != y.logits[i]);
        let ids = (0..x.ids.len().min(y.ids.len())).find(|&i| x.ids[i] != y.ids[i]);
        let differing = x
            .logits
            .iter()
            .zip(&y.logits)
            .filter(|(p, q)| p != q)
            .count();
        (logits, ids, differing)
    };
    let show = |v: Option<usize>| v.map_or("none".to_string(), |i| i.to_string());
    let (l0, i0, _) = first(a, c);
    if l0.is_some() || i0.is_some() {
        return Err(format!(
            "two runs alone differ (logits at {}, ids at {}): the probe cannot judge",
            show(l0),
            show(i0)
        ));
    }
    let (logits, ids, differing) = first(a, b);
    println!(
        "INFO {MIXED_STEP}: {} ids alone, {} beside the prefills; mixed steps at {}; alone twice \
         bit-identical",
        a.ids.len(),
        b.ids.len(),
        mixed_at.join(", ")
    );
    println!(
        "INFO {MIXED_STEP}: first position whose logits differ: {}; positions with different \
         logits: {differing} of {}; first differing id: {}",
        show(logits),
        a.logits.len().min(b.logits.len()),
        show(ids)
    );
    Ok(())
}
