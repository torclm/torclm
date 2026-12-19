//! The order check of every PDL kernel (`torclm_kernels::pdl::PDL_KERNELS`), `pdl_order_<kernel>`.
//!
//! The kernel's step data (its inputs written by earlier kernels or copies, and its outputs) lives
//! in one [`Carving`], which T2's slow writer (`pdl_probe_slow_writer`) fills as 32-bit words: each
//! try writes the poison over all of it, queues the writer (it lets its dependent start at once,
//! spins about a millisecond, then copies the real values in), and queues the kernel. Launched
//! plainly, the kernel waits for the writer; launched with PDL, it starts beside the writer, and
//! only its `griddepcontrol.wait` keeps it from reading the poison or storing before the copy.
//! The check demands, in every one of [`TRIES`] tries, the PDL entry's bits equal to the plain
//! entry's over the whole carving, eagerly and, for the kernels whose launch reads only buffers,
//! inside a replayed graph (the writer then the kernel captured, the programmatic edge between
//! them; for every kernel, a graph over index structures it does not own too, [`graph`], with
//! its programmatic edges counted). In the same configuration the three planted breaches of `pdl_probe` must each be
//! caught at least once (an early read, an early store, an exit before the wait), so the check
//! had power when it ran (under `--under-sanitizer`, which serializes kernels, they are reported
//! only). The weights a kernel reads are plain buffers outside the carving: they
//! are no step data, and the contract allows reading them before the wait.

mod attention;
mod gemv;
mod graph;
mod rows;

use std::path::Path;

use cuda_core::{CudaStream, DeviceBuffer};
use torclm_gpu::{Carving, Gpu, GpuError, Graph, Kept, capture};
use torclm_kernels::Bf16;
use torclm_kernels::paged::{PagedRows, RowSet};
use torclm_kernels::pdl::twin;
use torclm_kernels::registry::Kernels;
use torclm_kernels::rope::RopeRows;

use crate::checks::Check;
use crate::kernels_rows::text;

/// Tries a mode (eager, graph) and a control.
pub(crate) const TRIES: u32 = 20;
/// The writer's spin before it copies: about a millisecond of SM clock (T2's).
const DELAY_CYCLES: u64 = 2_000_000;
/// What the carving holds before the writer copies.
const POISON: u32 = 0xdead_beef;

/// Every order check, one a kernel of `PDL_KERNELS`.
pub fn all() -> Vec<Check> {
    let mut checks = rows::all();
    checks.extend(gemv::all());
    checks.extend(attention::all());
    checks
}

/// A part of the carving: its element type and its real values as bytes.
pub(crate) enum Part {
    Bf16(Vec<Bf16>),
    U8(Vec<u8>),
    F32(Vec<f32>),
    U32(Vec<u32>),
}

impl Part {
    fn bytes(&self) -> Vec<u8> {
        match self {
            Part::Bf16(v) => v.iter().flat_map(|x| x.to_bits().to_le_bytes()).collect(),
            Part::U8(v) => v.clone(),
            Part::F32(v) => v.iter().flat_map(|x| x.to_le_bytes()).collect(),
            Part::U32(v) => v.iter().flat_map(|x| x.to_le_bytes()).collect(),
        }
    }
}

/// The carving's parts by element type, each in the order the case lists them.
pub(crate) type Parts = (
    (Vec<DeviceBuffer<Bf16>>, Vec<DeviceBuffer<u8>>),
    (Vec<DeviceBuffer<f32>>, Vec<DeviceBuffer<u32>>),
);

/// The weights a case's kernel reads, outside the carving.
pub(crate) type Fixed = (
    Vec<DeviceBuffer<Bf16>>,
    (Vec<DeviceBuffer<u8>>, Vec<DeviceBuffer<f32>>),
);

/// What a launch reads that is neither step data nor weights: the rows' indices, uploaded by
/// copies before the step (a kernel never writes them).
#[derive(Default)]
pub(crate) struct Extra {
    pub(crate) paged: Option<PagedRows>,
    pub(crate) rows: Option<RowSet>,
    pub(crate) rope: Option<RopeRows>,
}

/// A case's inputs, as `build` makes them.
pub(crate) struct Setup {
    pub(crate) parts: Vec<Part>,
    pub(crate) fixed: Fixed,
    pub(crate) extra: Extra,
}

/// One kernel's order check.
pub(crate) trait Order {
    /// The kernel (of `PDL_KERNELS`).
    const KERNEL: &'static str;
    /// Whether the launch reads only buffers, so the replayed-graph form runs (a graph keeps only
    /// device data; the index structures of [`Extra`] are not).
    const GRAPH: bool;
    /// The real values, the weights and the indices.
    fn build(gpu: &Gpu) -> Result<Setup, String>;
    /// Queues the kernel (through its module's launcher, which picks the entry).
    fn launch(
        k: &Kernels,
        s: &CudaStream,
        parts: &mut Parts,
        fixed: &Fixed,
        extra: &Extra,
    ) -> Result<(), GpuError>;
}

/// The carving's parts, typed in the order of `parts`' kinds.
fn typed(carving: &Carving, parts: &[Part]) -> Result<Parts, String> {
    let mut typed: Parts = ((Vec::new(), Vec::new()), (Vec::new(), Vec::new()));
    for (i, part) in parts.iter().enumerate() {
        match part {
            Part::Bf16(_) => typed.0.0.push(carving.part(i).map_err(text)?),
            Part::U8(_) => typed.0.1.push(carving.part(i).map_err(text)?),
            Part::F32(_) => typed.1.0.push(carving.part(i).map_err(text)?),
            Part::U32(_) => typed.1.1.push(carving.part(i).map_err(text)?),
        }
    }
    Ok(typed)
}

/// The step data of one run: the carving's parts, the whole as words, the writer's source of
/// real values, and the real values as words.
struct Data {
    parts: Parts,
    whole: DeviceBuffer<u32>,
    src: DeviceBuffer<u32>,
    real: Vec<u32>,
}

impl Data {
    fn new(gpu: &Gpu, parts: &[Part]) -> Result<Data, String> {
        let bytes: Vec<Vec<u8>> = parts.iter().map(Part::bytes).collect();
        let sizes: Vec<usize> = bytes.iter().map(Vec::len).collect();
        let carving = Carving::new(gpu, &sizes).map_err(text)?;
        let whole = carving.whole().map_err(text)?;
        let mut image = vec![0u8; whole.len() * 4];
        for (offset, b) in carving.offsets().into_iter().zip(&bytes) {
            image[offset..offset + b.len()].copy_from_slice(b);
        }
        let real: Vec<u32> = image
            .as_chunks::<4>()
            .0
            .iter()
            .map(|w| u32::from_le_bytes(*w))
            .collect();
        let src = DeviceBuffer::from_host(gpu.stream(), &real).map_err(text)?;
        Ok(Data {
            parts: typed(&carving, parts)?,
            whole,
            src,
            real,
        })
    }
}

/// The poison over the carving and the real values into the source.
fn reset(
    s: &CudaStream,
    whole: &mut DeviceBuffer<u32>,
    src: &mut DeviceBuffer<u32>,
    real: &[u32],
) -> Result<(), String> {
    whole
        .copy_from_host(s, &vec![POISON; real.len()])
        .map_err(text)?;
    src.copy_from_host(s, real).map_err(text)
}

/// The carving's words once the stream is done.
fn read(gpu: &Gpu, whole: &DeviceBuffer<u32>) -> Result<Vec<u32>, String> {
    let host = whole.to_host_vec(gpu.stream()).map_err(text)?;
    gpu.stream().synchronize().map_err(text)?;
    Ok(host)
}

/// The first word where `got` differs from `want`, as a detail.
fn first_difference(got: &[u32], want: &[u32]) -> Option<String> {
    let i = got.iter().zip(want).position(|(g, w)| g != w)?;
    let poisoned = got
        .iter()
        .zip(want)
        .filter(|(g, w)| g != w && **g == POISON)
        .count();
    let differ = got.iter().zip(want).filter(|(g, w)| g != w).count();
    Some(format!(
        "{differ} words differ ({poisoned} hold the poison), the first at word {i}: {:#010x}, \
         plainly {:#010x}",
        got[i], want[i]
    ))
}

/// One eager try: reset, the writer, the kernel; the carving's words.
fn eager_try<O: Order>(
    gpu: &Gpu,
    k: &Kernels,
    data: &mut Data,
    fixed: &Fixed,
    extra: &Extra,
) -> Result<Vec<u32>, String> {
    let s = gpu.stream();
    reset(s, &mut data.whole, &mut data.src, &data.real)?;
    let n = data.real.len();
    k.pdl_probe
        .slow_writer(s, &mut data.src, &mut data.whole, n, DELAY_CYCLES)
        .map_err(text)?;
    O::launch(k, s, &mut data.parts, fixed, extra).map_err(text)?;
    read(gpu, &data.whole)
}

/// What a graph of a case keeps: the kernels (PDL on), the writer's source and the carving's
/// words, the parts and the weights.
type Keep = Kept<Kernels, ((DeviceBuffer<u32>, DeviceBuffer<u32>), (Parts, Fixed))>;

/// The recorder of a case's graph: the slow writer, then the kernel.
fn record<O: Order>(s: &CudaStream, keep: &mut Keep) -> Result<(), GpuError> {
    let (k, ((src, whole), (parts, fixed))) = keep.parts();
    let n = whole.len();
    k.pdl_probe.slow_writer(s, src, whole, n, DELAY_CYCLES)?;
    O::launch(k, s, parts, fixed, &Extra::default())
}

/// Each planted breach of `pdl_probe` must show the poison in at least one of [`TRIES`] tries
/// over this carving and writer: an early read of the carving, an early store into the writer's
/// source, and a one-block kernel exiting before its wait ahead of an early read.
fn controls(gpu: &Gpu, k: &Kernels, data: &mut Data) -> Result<(), String> {
    let s = gpu.stream();
    let n = data.real.len();
    let mut out = DeviceBuffer::<u32>::zeroed(s, n).map_err(text)?;
    let mut middle = DeviceBuffer::<u32>::zeroed(s, n).map_err(text)?;
    let probe = &k.pdl_probe;
    let mut seen = [0u32; 3];
    for _ in 0..TRIES {
        for (c, count) in seen.iter_mut().enumerate() {
            reset(s, &mut data.whole, &mut data.src, &data.real)?;
            out.copy_from_host(s, &vec![0; n]).map_err(text)?;
            probe
                .slow_writer(s, &mut data.src, &mut data.whole, n, DELAY_CYCLES)
                .map_err(text)?;
            let judged = match c {
                0 => {
                    probe
                        .early_read(s, &data.whole, &mut out, n)
                        .map_err(text)?;
                    &out
                }
                1 => {
                    probe
                        .early_store(s, &mut data.src, n, POISON)
                        .map_err(text)?;
                    &data.whole
                }
                _ => {
                    probe
                        .exit_before_wait(s, &data.src, &mut middle, n, 1)
                        .map_err(text)?;
                    probe
                        .early_read(s, &data.whole, &mut out, n)
                        .map_err(text)?;
                    &out
                }
            };
            if read(gpu, judged)?.contains(&POISON) {
                *count += 1;
            }
        }
    }
    println!(
        "INFO pdl_order controls over {n} words: early read caught in {} of {TRIES}, early store \
         in {}, exit before the wait in {}",
        seen[0], seen[1], seen[2]
    );
    match seen.iter().position(|c| *c == 0) {
        Some(c) if crate::under_sanitizer() => {
            println!(
                "INFO pdl_order controls (--under-sanitizer): the planted {} not caught; the \
                 sanitizer serializes kernels (no overlap to catch), so the bits are judged alone",
                ["early read", "early store", "exit before the wait"][c]
            );
            Ok(())
        }
        Some(c) => Err(format!(
            "the planted {} was never caught in {TRIES} tries: the writer and its dependent did \
             not overlap, so the check showed nothing",
            ["early read", "early store", "exit before the wait"][c]
        )),
        None => Ok(()),
    }
}

/// `pdl_order_<kernel>` for the case `O`.
pub(crate) fn check<O: Order>(gpu: &Gpu, _scratch: &Path) -> Result<(), String> {
    let mut plain = Kernels::load(gpu.context()).map_err(text)?;
    let name = twin(O::KERNEL);
    if !plain
        .resources()
        .map_err(text)?
        .iter()
        .any(|(kernel, _)| *kernel == name)
    {
        return Err(format!("{} has no PDL entry {name}", O::KERNEL));
    }
    let setup = O::build(gpu)?;
    let mut data = Data::new(gpu, &setup.parts)?;
    let n = data.real.len();
    plain.set_pdl(false);
    let want = eager_try::<O>(gpu, &plain, &mut data, &setup.fixed, &setup.extra)?;
    if want.iter().zip(&data.real).all(|(w, r)| w == r) {
        return Err("the plain launch changed no word of the carving: no output to compare".into());
    }
    let mut pdl = Kernels::load(gpu.context()).map_err(text)?;
    pdl.set_pdl(true);
    for t in 0..TRIES {
        let got = eager_try::<O>(gpu, &pdl, &mut data, &setup.fixed, &setup.extra)?;
        if let Some(d) = first_difference(&got, &want) {
            return Err(format!("eager, try {t}: {d}"));
        }
    }
    controls(gpu, &plain, &mut data)?;
    let (edges, pdl) = graph::baked_tries::<O>(gpu, &O::build(gpu)?, &want)?;
    println!(
        "INFO pdl_order_{}: {n} words, {TRIES} replays of a graph over borrowed indices equal to \
         the plain launch; {edges} edges, {pdl} programmatic for {pdl} PDL launches",
        O::KERNEL
    );
    if !O::GRAPH {
        println!(
            "INFO pdl_order_{}: {n} words, {TRIES} eager tries equal to the plain launch (the \
             launch reads index structures, so no owned-graph form)",
            O::KERNEL
        );
        return Ok(());
    }
    let fresh = O::build(gpu)?;
    let graph_data = Data::new(gpu, &fresh.parts)?;
    let mut graphs = Kernels::load(gpu.context()).map_err(text)?;
    graphs.set_pdl(true);
    let keep = Kept::new(
        graphs,
        (
            (graph_data.src, graph_data.whole),
            (graph_data.parts, fresh.fixed),
        ),
    );
    let before = torclm_kernels::launches::pdl_count();
    let mut graph: Graph<Keep> = capture(gpu.stream(), keep, record::<O>).map_err(text)?;
    let pdl = torclm_kernels::launches::pdl_count() - before;
    graph::edges_ok(&graph.edge_types().map_err(text)?, pdl)?;
    for t in 0..TRIES {
        {
            let ((src, whole), _) = graph.keep_mut().buffers_mut();
            reset(gpu.stream(), whole, src, &graph_data.real)?;
        }
        graph.launch(gpu.stream()).map_err(text)?;
        let got = read(gpu, &graph.keep().buffers().0.1)?;
        if let Some(d) = first_difference(&got, &want) {
            return Err(format!("replayed graph, try {t}: {d}"));
        }
    }
    println!(
        "INFO pdl_order_{}: {n} words, {TRIES} eager tries and {TRIES} graph replays equal to the \
         plain launch",
        O::KERNEL
    );
    Ok(())
}

/// `n` BF16 values in [-1, 1] from `seed`, never zero (a stable, nonzero pattern).
pub(crate) fn values(seed: u64, n: usize) -> Vec<Bf16> {
    let mut state = seed;
    (0..n)
        .map(|_| {
            let r = crate::kit::splitmix(&mut state);
            let v = ((r % 2001) as f32 - 1000.0) / 1000.0;
            Bf16::from_f32(if v == 0.0 { 0.5 } else { v })
        })
        .collect()
}

/// `values` uploaded, for a weight.
pub(crate) fn weight(gpu: &Gpu, seed: u64, n: usize) -> Result<DeviceBuffer<Bf16>, String> {
    DeviceBuffer::from_host(gpu.stream(), &values(seed, n)).map_err(text)
}
