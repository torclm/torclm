//! PDL proofs on the probe kernels (`torclm_kernels::pdl_probe`).
//!
//! Each try resets the buffers (a fresh pattern in the writer's source, the poison in its
//! destination), then queues the slow writer and the kernel under test, and reads the result once
//! the stream is done. The writer lets its dependent start at once and copies only after a spin,
//! so a dependent that reads or writes before its wait meets the writer mid-flight: the planted
//! breaches must be caught at least once in [`TRIES`], the contract form never.

use std::path::Path;

use cuda_core::{CudaStream, DeviceBuffer};
use torclm_gpu::{EdgeType, Gpu, GpuError, Graph, Kept, capture};
use torclm_kernels::launches;
use torclm_kernels::pdl_probe::PdlProbeKernels;

use crate::kernels_rows::text;

/// Values copied: 64 blocks of 256 threads, all resident at once.
const N: usize = 1 << 14;
/// The writer's spin before it copies: about a millisecond of SM clock.
const DELAY_CYCLES: u64 = 2_000_000;
/// Tries per proof.
const TRIES: u32 = 50;
/// What the writer's destination holds before the writer copies.
const POISON: u32 = 0xdead_beef;

/// The probe kernels and the buffers of one proof.
struct Probe {
    kernels: PdlProbeKernels,
    src: DeviceBuffer<u32>,
    dst: DeviceBuffer<u32>,
    out: DeviceBuffer<u32>,
    /// A second buffer for the middle kernel of a chain.
    middle: DeviceBuffer<u32>,
}

/// The source pattern of try `t`: distinct per try and value, never the poison.
fn pattern(t: u32) -> Vec<u32> {
    (0..N as u32)
        .map(|i| (i.wrapping_mul(2_654_435_761) ^ (t << 24)) | 1)
        .map(|v| if v == POISON { 1 } else { v })
        .collect()
}

impl Probe {
    fn new(gpu: &Gpu) -> Result<Self, String> {
        let stream = gpu.stream();
        let zeroed = || DeviceBuffer::<u32>::zeroed(stream, N).map_err(text);
        let probe = Self {
            kernels: PdlProbeKernels::load(gpu.context()).map_err(text)?,
            src: zeroed()?,
            dst: zeroed()?,
            out: zeroed()?,
            middle: zeroed()?,
        };
        stream.synchronize().map_err(text)?;
        Ok(probe)
    }

    /// The pattern of try `t` into the source, the poison into the destination, zeros into the
    /// output; waits for the copies.
    fn reset(&mut self, gpu: &Gpu, t: u32) -> Result<Vec<u32>, String> {
        let stream = gpu.stream();
        let want = pattern(t);
        self.src.copy_from_host(stream, &want).map_err(text)?;
        self.dst
            .copy_from_host(stream, &vec![POISON; N])
            .map_err(text)?;
        self.out.copy_from_host(stream, &vec![0; N]).map_err(text)?;
        self.middle
            .copy_from_host(stream, &vec![0; N])
            .map_err(text)?;
        Ok(want)
    }

    fn writer(&mut self, stream: &CudaStream) -> Result<(), GpuError> {
        self.kernels
            .slow_writer(stream, &mut self.src, &mut self.dst, N, DELAY_CYCLES)
    }

    fn reader(&mut self, stream: &CudaStream, pdl: bool) -> Result<(), GpuError> {
        self.kernels
            .reader(stream, &self.dst, &mut self.out, N, pdl)
    }

    fn early_read(&mut self, stream: &CudaStream) -> Result<(), GpuError> {
        self.kernels.early_read(stream, &self.dst, &mut self.out, N)
    }

    /// Reads `buffer` once the stream is done.
    fn read(gpu: &Gpu, buffer: &DeviceBuffer<u32>) -> Result<Vec<u32>, String> {
        let host = buffer.to_host_vec(gpu.stream()).map_err(text)?;
        gpu.stream().synchronize().map_err(text)?;
        Ok(host)
    }
}

/// How `got` differs from `want`: values equal to the poison, and other differences.
fn damage(got: &[u32], want: &[u32]) -> (usize, usize) {
    got.iter()
        .zip(want)
        .filter(|(g, w)| g != w)
        .fold(
            (0, 0),
            |(p, o), (g, _)| {
                if *g == POISON { (p + 1, o) } else { (p, o + 1) }
            },
        )
}

/// Runs `queue` after a reset in each of [`TRIES`] tries and returns, per try, the damage to
/// what `judged` picks (the output, or the writer's destination).
fn tries(
    gpu: &Gpu,
    probe: &mut Probe,
    queue: &mut dyn FnMut(&mut Probe, &CudaStream) -> Result<(), GpuError>,
    judged: fn(&Probe) -> &DeviceBuffer<u32>,
) -> Result<Vec<(usize, usize)>, String> {
    (0..TRIES)
        .map(|t| {
            let want = probe.reset(gpu, t)?;
            queue(probe, gpu.stream()).map_err(text)?;
            Ok(damage(&Probe::read(gpu, judged(probe))?, &want))
        })
        .collect()
}

fn out(probe: &Probe) -> &DeviceBuffer<u32> {
    &probe.out
}

fn dst(probe: &Probe) -> &DeviceBuffer<u32> {
    &probe.dst
}

/// Tries where anything went wrong, and the totals: `(tries, poisoned values, other values)`.
fn summary(results: &[(usize, usize)]) -> (usize, usize, usize) {
    results.iter().fold((0, 0, 0), |(n, p, o), (dp, d_o)| {
        (n + usize::from(dp + d_o > 0), p + dp, o + d_o)
    })
}

/// None of the tries went wrong.
fn clean(name: &str, results: &[(usize, usize)]) -> Result<(), String> {
    let (bad, poisoned, other) = summary(results);
    println!(
        "INFO {name}: {bad} of {TRIES} tries wrong ({poisoned} poisoned values, {other} other)"
    );
    if bad == 0 {
        Ok(())
    } else {
        Err(format!(
            "{bad} of {TRIES} tries wrong: {poisoned} poisoned values, {other} other differences"
        ))
    }
}

/// A planted breach was caught: the poison seen in at least one try.
fn caught(name: &str, results: &[(usize, usize)]) -> Result<(), String> {
    let (bad, poisoned, other) = summary(results);
    println!(
        "INFO {name}: the poison seen in {bad} of {TRIES} tries ({poisoned} values; {other} other)"
    );
    if poisoned > 0 {
        Ok(())
    } else {
        Err(format!(
            "the planted breach was never caught in {TRIES} tries: the writer and its dependent \
             did not overlap, so the proof shows nothing"
        ))
    }
}

pub(super) fn pair_equals_plain(gpu: &Gpu, _scratch: &Path) -> Result<(), String> {
    let mut probe = Probe::new(gpu)?;
    for t in 0..TRIES {
        let mut results = [Vec::new(), Vec::new()];
        for (i, pdl) in [false, true].into_iter().enumerate() {
            probe.reset(gpu, t)?;
            probe.writer(gpu.stream()).map_err(text)?;
            probe.reader(gpu.stream(), pdl).map_err(text)?;
            results[i] = Probe::read(gpu, &probe.out)?;
        }
        if results[0] != results[1] {
            let i = results[0]
                .iter()
                .zip(&results[1])
                .position(|(a, b)| a != b)
                .unwrap_or(0);
            return Err(format!(
                "try {t}: value {i} is {:#010x} with PDL, {:#010x} with plain launches",
                results[1][i], results[0][i]
            ));
        }
        if results[0] != pattern(t) {
            return Err(format!("try {t}: the plain pair did not copy the pattern"));
        }
    }
    Ok(())
}

pub(super) fn order_slow_writer(gpu: &Gpu, _scratch: &Path) -> Result<(), String> {
    let mut probe = Probe::new(gpu)?;
    let results = tries(
        gpu,
        &mut probe,
        &mut |p, s| {
            p.writer(s)?;
            p.reader(s, true)
        },
        out,
    )?;
    clean("proof_pdl_order_slow_writer", &results)
}

pub(super) fn planted_early_read(gpu: &Gpu, _scratch: &Path) -> Result<(), String> {
    let mut probe = Probe::new(gpu)?;
    let results = tries(
        gpu,
        &mut probe,
        &mut |p, s| {
            p.writer(s)?;
            p.early_read(s)
        },
        out,
    )?;
    caught("proof_pdl_planted_early_read", &results)
}

pub(super) fn planted_early_store(gpu: &Gpu, _scratch: &Path) -> Result<(), String> {
    let mut probe = Probe::new(gpu)?;
    // The planted kernel stores the poison into the writer's source before its wait; the writer
    // then copies it into its destination, which is judged.
    let results = tries(
        gpu,
        &mut probe,
        &mut |p, s| {
            p.writer(s)?;
            p.kernels.early_store(s, &mut p.src, N, POISON)
        },
        dst,
    )?;
    caught("proof_pdl_planted_early_store", &results)
}

/// A = the slow writer, B = one block of the planted kernel that exits before its wait, C after
/// it.
///
/// What an early exit breaks, as measured on this machine (`research/2026-12-18-0.5.0-t2-proofs`):
/// B completes at once, so C is launched while A still runs; a C that reads before its own wait
/// then reads A's poison, where behind a contract-form B (whose trigger comes after its wait) it
/// never does. That is the breach this proof demands. A contract-form C was never seen to read
/// A's poison behind the planted B: its wait also covered A, still in flight. The contract does
/// not rely on that (a wait is documented against the kernel just ahead), so the SASS gate keeps
/// refusing any `EXIT` before the wait; the count is printed for the record.
pub(super) fn planted_exit_chain(gpu: &Gpu, _scratch: &Path) -> Result<(), String> {
    let mut probe = Probe::new(gpu)?;
    let chain = |probe: &mut Probe, b_exits: bool, c_waits_first: bool| {
        tries(
            gpu,
            probe,
            &mut |p, s| {
                p.writer(s)?;
                if b_exits {
                    p.kernels.exit_before_wait(s, &p.src, &mut p.middle, N, 1)?;
                } else {
                    p.kernels.reader(s, &p.src, &mut p.middle, N, true)?;
                }
                if c_waits_first {
                    p.reader(s, true)
                } else {
                    p.early_read(s)
                }
            },
            out,
        )
    };
    let breached = chain(&mut probe, true, false)?;
    let kept = chain(&mut probe, false, false)?;
    let covered = chain(&mut probe, true, true)?;
    let (bad, poisoned, other) = summary(&covered);
    println!(
        "INFO proof_pdl_planted_exit_chain record: behind the planted B, a contract-form C read \
         A's poison in {bad} of {TRIES} tries ({poisoned} values; {other} other)"
    );
    clean(
        "proof_pdl_planted_exit_chain control (B in contract form: C, reading before its wait, \
         does not start while A runs)",
        &kept,
    )?;
    caught(
        "proof_pdl_planted_exit_chain (B exits before its wait: C, reading before its wait, \
         starts while A runs)",
        &breached,
    )
}

/// What a probe graph owns: the kernels and the buffers `src`, `dst`, `out`, `middle`.
type ProbeKeep = Kept<PdlProbeKernels, [DeviceBuffer<u32>; 4]>;
const SRC: usize = 0;
const DST: usize = 1;
const OUT: usize = 2;
const MIDDLE: usize = 3;

/// The second launch of a captured pair, over the kernels and the buffers.
type Second =
    fn(&PdlProbeKernels, &mut [DeviceBuffer<u32>; 4], &CudaStream) -> Result<(), GpuError>;

fn reader_pdl(
    k: &PdlProbeKernels,
    b: &mut [DeviceBuffer<u32>; 4],
    s: &CudaStream,
) -> Result<(), GpuError> {
    let [_, dst, out, _] = b;
    k.reader(s, dst, out, N, true)
}

fn early_read(
    k: &PdlProbeKernels,
    b: &mut [DeviceBuffer<u32>; 4],
    s: &CudaStream,
) -> Result<(), GpuError> {
    let [_, dst, out, _] = b;
    k.early_read(s, dst, out, N)
}

/// Records the slow writer then `second` (a plain `fn`, as `capture` asks of its recorder).
fn record_pair(s: &CudaStream, kept: &mut ProbeKeep, second: Second) -> Result<(), GpuError> {
    let (k, b) = kept.parts();
    {
        let [src, dst, _, _] = &mut *b;
        k.slow_writer(s, src, dst, N, DELAY_CYCLES)?;
    }
    second(k, b, s)
}

/// The slow writer, then the contract-form PDL reader.
fn writer_then_reader(s: &CudaStream, kept: &mut ProbeKeep) -> Result<(), GpuError> {
    record_pair(s, kept, reader_pdl)
}

/// The slow writer, then the planted early read.
fn writer_then_early_read(s: &CudaStream, kept: &mut ProbeKeep) -> Result<(), GpuError> {
    record_pair(s, kept, early_read)
}

/// Captures `record` over kernels and buffers of its own.
fn capture_pair(
    gpu: &Gpu,
    record: fn(&CudaStream, &mut ProbeKeep) -> Result<(), GpuError>,
) -> Result<Graph<ProbeKeep>, String> {
    let stream = gpu.stream();
    let zeroed = || DeviceBuffer::<u32>::zeroed(stream, N).map_err(text);
    let keep = Kept::new(
        PdlProbeKernels::load(gpu.context()).map_err(text)?,
        [zeroed()?, zeroed()?, zeroed()?, zeroed()?],
    );
    stream.synchronize().map_err(text)?;
    capture(stream, keep, record).map_err(text)
}

/// [`tries`] for a graph: each try resets the graph's buffers in place, replays it, and judges
/// its `out`.
fn replay_tries(gpu: &Gpu, graph: &mut Graph<ProbeKeep>) -> Result<Vec<(usize, usize)>, String> {
    let stream = gpu.stream();
    (0..TRIES)
        .map(|t| {
            let want = pattern(t);
            let b = graph.keep_mut().buffers_mut();
            b[SRC].copy_from_host(stream, &want).map_err(text)?;
            b[DST]
                .copy_from_host(stream, &vec![POISON; N])
                .map_err(text)?;
            b[OUT].copy_from_host(stream, &vec![0; N]).map_err(text)?;
            b[MIDDLE]
                .copy_from_host(stream, &vec![0; N])
                .map_err(text)?;
            graph.launch(stream).map_err(text)?;
            Ok(damage(
                &Probe::read(gpu, &graph.keep().buffers()[OUT])?,
                &want,
            ))
        })
        .collect()
}

pub(super) fn edge_survives_capture(gpu: &Gpu, _scratch: &Path) -> Result<(), String> {
    let graph = capture_pair(gpu, writer_then_reader)?;
    let edges = graph.edge_types().map_err(text)?;
    let nodes = graph.kernel_nodes().map_err(text)?;
    println!("INFO proof_pdl_edge_survives_capture: {nodes} kernel nodes, edges {edges:?}");
    if edges.contains(&EdgeType::Programmatic) {
        Ok(())
    } else {
        Err(format!(
            "the captured writer -> PDL reader pair has edges {edges:?}: the programmatic edge was \
             lost in capture"
        ))
    }
}

pub(super) fn order_in_replayed_graph(gpu: &Gpu, _scratch: &Path) -> Result<(), String> {
    let mut ordered = capture_pair(gpu, writer_then_reader)?;
    let mut breached = capture_pair(gpu, writer_then_early_read)?;
    let kept = replay_tries(gpu, &mut ordered)?;
    let control = replay_tries(gpu, &mut breached)?;
    clean("proof_pdl_order_in_replayed_graph (contract form)", &kept)?;
    caught(
        "proof_pdl_order_in_replayed_graph control (early read)",
        &control,
    )
}

pub(super) fn probe_refusals_launch_nothing(gpu: &Gpu, _scratch: &Path) -> Result<(), String> {
    let mut p = Probe::new(gpu)?;
    let s = gpu.stream();
    let mut short = DeviceBuffer::<u32>::zeroed(s, N - 1).map_err(text)?;
    s.synchronize().map_err(text)?;
    let before = launches::count();
    let k = &p.kernels;
    let cases: Vec<(&str, Result<(), GpuError>)> = vec![
        (
            "slow writer into a short buffer",
            k.slow_writer(s, &mut p.src, &mut short, N, DELAY_CYCLES),
        ),
        (
            "reader of zero values",
            k.reader(s, &p.dst, &mut p.out, 0, true),
        ),
        (
            "plain reader from a short buffer",
            k.reader(s, &short, &mut p.out, N, false),
        ),
        (
            "early read into a short buffer",
            k.early_read(s, &p.dst, &mut short, N),
        ),
        (
            "early store into a short buffer",
            k.early_store(s, &mut short, N, POISON),
        ),
        (
            "exit before wait with zero blocks",
            k.exit_before_wait(s, &p.src, &mut p.middle, N, 0),
        ),
    ];
    for (what, result) in cases {
        match result {
            Err(GpuError::KernelLaunch { .. }) => {}
            other => return Err(format!("{what}: expected a refusal, got {other:?}")),
        }
    }
    match launches::count() - before {
        0 => Ok(()),
        n => Err(format!("the refusals launched {n} kernels")),
    }
}
