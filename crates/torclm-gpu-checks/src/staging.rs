//! The step inputs of 0.5.0 T3a on the GPU (`torclm_gpu::staging`, `torclm_gpu::alloc`):
//!
//! - `staging_copies_are_fresh`: basalt's stale-read test (`CREDITS.md`) through the one step
//!   copy function, shaped like the engine's steps: a thousand staged batches of varied rows
//!   (three fixed inputs, one of them a strided matrix), two pinned areas in turn, each batch
//!   read back by a kernel into its own output, no synchronize until the end; every output must
//!   hold its batch's values.
//! - `staging_area_waits_for_its_event`: an area's copy is held behind a slow kernel (its spin
//!   sized from the measured SM clock); handing the area out again (the third `next`) must block
//!   until that copy ran, which is shown by an event recorded before the copy: still running
//!   before the call, complete when it returns. An attempt the host reached too late is redone
//!   with a longer spin (0.5, 2, 8 s).
//! - `engine_steps_allocate_nothing`: a tiny model through the engine's session, a thousand
//!   steps after the first (decode steps of 1 to 8 rows, prompt chunks, mixed steps): the
//!   process's device allocation count does not move, and with graphs on every decode step
//!   replayed a graph (none with `--enforce-eager`).

use std::path::Path;
use std::time::Instant;

use cuda_core::DeviceBuffer;
use torclm_engine::{Session, SessionOptions, Step};
use torclm_gpu::alloc::device_allocations;
use torclm_gpu::{DEFAULT_HOST_RESERVE_BYTES, FixedInput, Gpu, Staging};
use torclm_kernels::pdl_probe::PdlProbeKernels;
use torclm_model::{PrecisionConfig, RequestId, Row, RowKind, SeqBlocks, StepBatch};

use crate::checks::{Check, PrivateDir};
use crate::kernels_rows::text;

/// Every check of this module, in the order they run.
pub fn all() -> Vec<Check> {
    vec![
        ("staging_copies_are_fresh", copies_are_fresh),
        ("staging_area_waits_for_its_event", area_waits_for_its_event),
        (
            "engine_steps_allocate_nothing",
            engine_steps_allocate_nothing,
        ),
    ]
}

/// Staged batches.
const ROUNDS: usize = 1000;
/// The capacities of the three inputs: a long one (a prompt chunk's positions), a short one (a
/// decode step's ids) and a matrix of up to 8 rows of a pitch of 64 (block tables).
const LONG: usize = 2048;
const SHORT: usize = 64;
const PITCH: usize = 64;
const MATRIX_ROWS: usize = 8;

/// Value `i` of input `k` in round `r`: distinct per round, input and position.
fn value(r: usize, k: usize, i: usize) -> u32 {
    ((r as u32) << 12) ^ ((k as u32) << 30) ^ (i as u32).wrapping_mul(2_654_435_761)
}

/// The lengths of round `r`: the long input, the short one, and the matrix's rows and width.
fn shape(r: usize) -> (usize, usize, usize, usize) {
    (
        1 + (r * 389) % LONG,
        1 + (r * 7) % SHORT,
        1 + r % MATRIX_ROWS,
        1 + (r * 13) % PITCH,
    )
}

fn copies_are_fresh(gpu: &Gpu, _scratch: &Path) -> Result<(), String> {
    let stream = gpu.stream();
    let kernels = PdlProbeKernels::load(gpu.context()).map_err(text)?;
    let mut staging =
        Staging::new(gpu.context(), LONG + SHORT + MATRIX_ROWS * PITCH).map_err(text)?;
    let mut long = FixedInput::<u32>::new(stream, LONG).map_err(text)?;
    let mut short = FixedInput::<u32>::new(stream, SHORT).map_err(text)?;
    let mut matrix = FixedInput::<u32>::new(stream, MATRIX_ROWS * PITCH).map_err(text)?;
    let addresses = (
        long.device_address(),
        short.device_address(),
        matrix.device_address(),
    );
    let zeroed = |n: usize| DeviceBuffer::<u32>::zeroed(stream, n).map_err(text);
    let mut outputs = (0..ROUNDS)
        .map(|_| Ok((zeroed(LONG)?, zeroed(SHORT)?, zeroed(MATRIX_ROWS * PITCH)?)))
        .collect::<Result<Vec<_>, String>>()?;
    stream.synchronize().map_err(text)?;
    for (r, (out_long, out_short, out_matrix)) in outputs.iter_mut().enumerate() {
        let (n_long, n_short, rows, width) = shape(r);
        let host = |k: usize, n: usize| (0..n).map(|i| value(r, k, i)).collect::<Vec<_>>();
        let mut area = staging.next().map_err(text)?;
        let a = long
            .stage(stream, &mut area, &host(0, n_long))
            .map_err(text)?;
        let b = short
            .stage(stream, &mut area, &host(1, n_short))
            .map_err(text)?;
        let m = matrix
            .stage_2d(stream, &mut area, &host(2, rows * width), width, PITCH)
            .map_err(text)?;
        area.close(stream).map_err(text)?;
        kernels
            .reader(stream, &a, out_long, n_long, false)
            .map_err(text)?;
        kernels
            .reader(stream, &b, out_short, n_short, false)
            .map_err(text)?;
        kernels
            .reader(stream, &m, out_matrix, rows * PITCH, false)
            .map_err(text)?;
        // The views go before the next stage (a stage refuses while one is alive).
        drop((a, b, m));
    }
    stream.synchronize().map_err(text)?;
    let moved = addresses
        != (
            long.device_address(),
            short.device_address(),
            matrix.device_address(),
        );
    let mut stale = Vec::new();
    for (r, (out_long, out_short, out_matrix)) in outputs.iter().enumerate() {
        let (n_long, n_short, rows, width) = shape(r);
        let got_long = out_long.to_host_vec(stream).map_err(text)?;
        let got_short = out_short.to_host_vec(stream).map_err(text)?;
        let got_matrix = out_matrix.to_host_vec(stream).map_err(text)?;
        let wrong = (0..n_long)
            .filter(|&i| got_long[i] != value(r, 0, i))
            .count()
            + (0..n_short)
                .filter(|&i| got_short[i] != value(r, 1, i))
                .count()
            + (0..rows * width)
                .filter(|&i| got_matrix[(i / width) * PITCH + i % width] != value(r, 2, i))
                .count();
        if wrong > 0 {
            stale.push((r, wrong));
        }
    }
    println!(
        "INFO staging_copies_are_fresh: {ROUNDS} staged batches (1-{LONG}, 1-{SHORT} values and \
         1-{MATRIX_ROWS} strided rows), two pinned areas in turn, one synchronize in all: {} \
         read stale values; fixed addresses {}",
        stale.len(),
        if moved { "MOVED" } else { "unchanged" }
    );
    if moved {
        return Err("a fixed input's address changed".to_string());
    }
    if stale.is_empty() {
        Ok(())
    } else {
        Err(format!(
            "{} of {ROUNDS} batches read stale values (round, values): {:?}",
            stale.len(),
            &stale[..stale.len().min(10)]
        ))
    }
}

/// SM clock cycles of the calibration spin (a few milliseconds at the GB10's clock).
const CALIBRATION_CYCLES: u64 = 20_000_000;
/// How long the slow kernel holds the first area's copy, tried in turn: an attempt is
/// inconclusive when the host is delayed past the kernel before it asks for the area again (the
/// first run on the machine was: a driver call of this thread blocked behind the frees of the
/// check before, which cuda-core's retirement thread makes synchronously), and the next attempt
/// spins four times longer. Bounded: 8 s at most.
const SLOW_SECONDS: [f64; 3] = [0.5, 2.0, 8.0];

fn area_waits_for_its_event(gpu: &Gpu, _scratch: &Path) -> Result<(), String> {
    let stream = gpu.stream();
    let kernels = PdlProbeKernels::load(gpu.context()).map_err(text)?;
    let mut staging = Staging::new(gpu.context(), SHORT).map_err(text)?;
    let mut input = FixedInput::<u32>::new(stream, SHORT).map_err(text)?;
    let mut src = DeviceBuffer::<u32>::zeroed(stream, SHORT).map_err(text)?;
    let mut dst = DeviceBuffer::<u32>::zeroed(stream, SHORT).map_err(text)?;
    // Whatever the checks before left to free is freed now, not during an attempt.
    gpu.context().synchronize().map_err(text)?;
    std::thread::sleep(std::time::Duration::from_millis(500));

    // The SM clock, measured: cycles of a spin over its wall time (the launch included, so the
    // rate is an underestimate and the spins below last at least their target).
    kernels
        .slow_writer(stream, &mut src, &mut dst, SHORT, 0)
        .map_err(text)?;
    stream.synchronize().map_err(text)?;
    let started = Instant::now();
    kernels
        .slow_writer(stream, &mut src, &mut dst, SHORT, CALIBRATION_CYCLES)
        .map_err(text)?;
    stream.synchronize().map_err(text)?;
    let hz = CALIBRATION_CYCLES as f64 / started.elapsed().as_secs_f64();

    for (attempt, seconds) in SLOW_SECONDS.into_iter().enumerate() {
        let cycles = (hz * seconds) as u64;
        // The slow kernel, then an event behind it, then the first area's copy behind both.
        kernels
            .slow_writer(stream, &mut src, &mut dst, SHORT, cycles)
            .map_err(text)?;
        let slow_done = stream.record_event(None).map_err(text)?;
        let mut first = staging.next().map_err(text)?;
        let view = input
            .stage(stream, &mut first, &[7u32; SHORT])
            .map_err(text)?;
        first.close(stream).map_err(text)?;
        drop(view);
        // The second area is free: handed out at once.
        let second = staging.next().map_err(text)?;
        second.close(stream).map_err(text)?;
        let early = slow_done.query().map_err(text)?;
        // The third `next` is the first area again: it must wait for its copy, so for the kernel.
        let started = Instant::now();
        let third = staging.next().map_err(text)?;
        let waited = started.elapsed();
        let ran = slow_done.query().map_err(text)?;
        third.close(stream).map_err(text)?;
        stream.synchronize().map_err(text)?;
        if early {
            println!(
                "INFO staging_area_waits_for_its_event: attempt {} inconclusive (a {seconds} s spin \
                 had ended before the area was asked for again)",
                attempt + 1
            );
            continue;
        }
        println!(
            "INFO staging_area_waits_for_its_event: SM clock {:.0} MHz; attempt {}, a {seconds} s \
             spin: the third next() waited {:.1} ms; the copy's kernel {} when it returned",
            hz / 1e6,
            attempt + 1,
            waited.as_secs_f64() * 1e3,
            if ran { "had run" } else { "had NOT run" }
        );
        return if ran {
            Ok(())
        } else {
            Err("the area was handed out again before its copy ran".to_string())
        };
    }
    Err(format!(
        "inconclusive in {} attempts (spins of up to {} s ended before the area was asked for \
         again)",
        SLOW_SECONDS.len(),
        SLOW_SECONDS[SLOW_SECONDS.len() - 1]
    ))
}

/// The tiny model's positions (its RoPE table), and the requests of the allocation check, each
/// with its own four blocks of the pool.
const POSITIONS: u32 = 64;
const REQUESTS: u64 = 8;
const STEP_ROWS: usize = 64;

/// Step `s` of the allocation check: a decode step of 1 to 8 rows, a prompt chunk of 1 to 48
/// rows, or a prompt chunk with decode rows behind it, in turn.
fn step_batch(s: usize) -> Result<StepBatch, String> {
    let token = |i: usize| ((s * 7 + i * 13) % 1024) as u32;
    let row = |request: u64, position: u32, i: usize, kind: RowKind| Row {
        request: RequestId(request),
        position,
        token: token(i),
        kind,
    };
    let at = (s / 3) as u32 % POSITIONS;
    let mut rows = Vec::new();
    let mut requests = Vec::new();
    let decode = |rows: &mut Vec<Row>, requests: &mut Vec<u64>, first: u64, n: u64| {
        for q in first..first + n {
            rows.push(row(q, at, rows.len(), RowKind::Decode));
            requests.push(q);
        }
    };
    let chunk = |rows: &mut Vec<Row>, requests: &mut Vec<u64>, q: u64, len: usize| {
        for p in 0..len {
            rows.push(row(q, p as u32, rows.len(), RowKind::Prompt));
        }
        requests.push(q);
    };
    match s % 3 {
        0 => decode(&mut rows, &mut requests, 0, 1 + (s as u64 / 3) % REQUESTS),
        1 => chunk(&mut rows, &mut requests, s as u64 % REQUESTS, 1 + s % 48),
        _ => {
            chunk(&mut rows, &mut requests, 0, 1 + s % 16);
            decode(
                &mut rows,
                &mut requests,
                1,
                1 + (s as u64 / 3) % (REQUESTS - 1),
            );
        }
    }
    let tables = requests
        .iter()
        .map(|&q| SeqBlocks {
            request: RequestId(q),
            blocks: (0..4).map(|b| (q * 4 + b) as u32).collect(),
        })
        .collect();
    // The logits of each request's last row.
    let logit_rows = (0..rows.len())
        .filter(|&i| i + 1 == rows.len() || rows[i + 1].request != rows[i].request)
        .collect();
    StepBatch::with_tables(rows, logit_rows, tables).map_err(text)
}

fn engine_steps_allocate_nothing(gpu: &Gpu, scratch: &Path) -> Result<(), String> {
    let dir = PrivateDir::new(scratch)?;
    torclm_families::write_tiny_checkpoint(dir.path())?;
    let family = torclm_families::open(dir.path()).map_err(text)?;
    let options = SessionOptions {
        context: POSITIONS as usize,
        kv_tokens: REQUESTS as usize * POSITIONS as usize,
        step_rows: STEP_ROWS,
        max_running: REQUESTS as usize,
        reserve: DEFAULT_HOST_RESERVE_BYTES,
        reproducible: false,
        precision: PrecisionConfig::default(),
        launch: crate::launch_options(),
    };
    let mut session = Session::open(gpu, dir.path(), family, &options).map_err(text)?;
    session.step(&step_batch(0)?).map_err(text)?;
    let before = device_allocations();
    let replays_before = session.replays();
    let (mut rows, mut kinds) = (0usize, [0usize; 3]);
    for s in 1..=ROUNDS {
        let batch = step_batch(s)?;
        rows += batch.rows().len();
        kinds[s % 3] += 1;
        let logits = session.step(&batch).map_err(text)?;
        if logits.len() != batch.logit_rows().len() {
            return Err(format!(
                "step {s}: {} logit rows for {} asked",
                logits.len(),
                batch.logit_rows().len()
            ));
        }
    }
    let made = device_allocations() - before;
    let replays = session.replays() - replays_before;
    println!(
        "INFO engine_steps_allocate_nothing: {ROUNDS} steps after the first ({} decode, {} \
         prompt, {} mixed; {rows} rows; {replays} replayed a graph; {}): {made} device \
         allocations",
        kinds[0],
        kinds[1],
        kinds[2],
        session.launch_line()
    );
    // Every decode step (1 to 8 rows, at most `max_running`) replays when graphs are on, none
    // with --enforce-eager: the count says which path the steps took, so the check cannot pass
    // by running eager when graphs were asked for.
    let want = if crate::launch_options().graphs {
        kinds[0] as u64
    } else {
        0
    };
    if replays != want {
        return Err(format!(
            "{replays} of {} decode steps replayed a graph, {want} expected ({})",
            kinds[0],
            session.launch_line()
        ));
    }
    if made == 0 {
        Ok(())
    } else {
        Err(format!(
            "{made} device allocations in {ROUNDS} steps after the first"
        ))
    }
}
