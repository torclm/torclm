//! Graph proofs: a captured chain of three typed launches (`add_apply`, `rmsnorm_rows`,
//! `gemv_rows`) over fixed buffers replays the eager chain's bits as its inputs change in place;
//! a thread-local capture succeeds beside another thread that allocates, copies and drops
//! buffers; and the memory one such graph takes.

use std::cell::RefCell;
use std::panic::AssertUnwindSafe;
use std::path::Path;
use std::rc::Rc;
use std::sync::atomic::{AtomicBool, AtomicU64, Ordering};
use std::time::Duration;

use cuda_core::{CudaStream, DeviceBuffer};
use torclm_gpu::{EdgeType, Gpu, GpuError, GraphKeep, capture, mem_available_bytes};
use torclm_kernels::Bf16;
use torclm_kernels::add::AddKernels;
use torclm_kernels::gemv::GemvKernels;
use torclm_kernels::rmsnorm::RmsnormKernels;

use crate::kernels_rows::{EPS, text};
use crate::kit::random_bf16;

/// Rows of the chain: a decode batch on the `gemv_rows` route.
const ROWS: usize = 4;
/// The width of a row: the hidden size of the served model.
const K: usize = 4096;
/// The outputs of the projection.
const N: usize = 1024;
/// Rounds of changed inputs.
const ROUNDS: u64 = 20;
/// BF16 bits written into the outputs before a replay: a NaN no kernel produces here.
const POISON_BITS: u16 = 0x7fc1;

/// The three kernels and every buffer they read or write, allocated once.
struct Chain {
    add: AddKernels,
    rmsnorm: RmsnormKernels,
    gemv: GemvKernels,
    a: DeviceBuffer<Bf16>,
    b: DeviceBuffer<Bf16>,
    weight: DeviceBuffer<Bf16>,
    w: DeviceBuffer<Bf16>,
    sum: DeviceBuffer<Bf16>,
    normed: DeviceBuffer<Bf16>,
    y: DeviceBuffer<Bf16>,
}

fn bf16s(values: &[f64]) -> Vec<Bf16> {
    values.iter().map(|&v| Bf16::from_f32(v as f32)).collect()
}

fn buffer(gpu: &Gpu, values: &[f64]) -> Result<DeviceBuffer<Bf16>, String> {
    let buffer = DeviceBuffer::from_host(gpu.stream(), &bf16s(values)).map_err(text)?;
    gpu.stream().synchronize().map_err(text)?;
    Ok(buffer)
}

impl Chain {
    fn new(gpu: &Gpu) -> Result<Self, String> {
        let ctx = gpu.context();
        Ok(Self {
            add: AddKernels::load(ctx).map_err(text)?,
            rmsnorm: RmsnormKernels::load(ctx).map_err(text)?,
            gemv: GemvKernels::load(ctx).map_err(text)?,
            a: buffer(gpu, &random_bf16(1, ROWS * K, 2.0))?,
            b: buffer(gpu, &random_bf16(2, ROWS * K, 2.0))?,
            weight: buffer(gpu, &random_bf16(3, K, 1.0))?,
            w: buffer(gpu, &random_bf16(4, N * K, 0.05))?,
            sum: buffer(gpu, &vec![0.0; ROWS * K])?,
            normed: buffer(gpu, &vec![0.0; ROWS * K])?,
            y: buffer(gpu, &vec![0.0; ROWS * N])?,
        })
    }

    /// Queues the three launches on `stream`: `sum = a + b`, `normed = rmsnorm(sum)`,
    /// `y = normed . w^T`.
    fn record(&mut self, stream: &CudaStream) -> Result<(), GpuError> {
        self.add
            .add(stream, &self.a, &self.b, &mut self.sum, ROWS * K)?;
        self.rmsnorm.rmsnorm(
            stream,
            &self.sum,
            &self.weight,
            &mut self.normed,
            ROWS,
            K,
            EPS,
        )?;
        self.gemv
            .rows(stream, &self.normed, &self.w, ROWS, N, K, &mut self.y)
    }

    /// New inputs `a` and `b` in place (same addresses), from `seed`; waits for the copy.
    fn set_inputs(&mut self, gpu: &Gpu, seed: u64) -> Result<(), String> {
        let stream = gpu.stream();
        self.a
            .copy_from_host(stream, &bf16s(&random_bf16(seed * 2 + 10, ROWS * K, 2.0)))
            .map_err(text)?;
        self.b
            .copy_from_host(stream, &bf16s(&random_bf16(seed * 2 + 11, ROWS * K, 2.0)))
            .map_err(text)
    }

    /// Writes [`POISON_BITS`] into every output, so a replay that wrote nothing is seen.
    fn poison_outputs(&mut self, gpu: &Gpu) -> Result<(), String> {
        let stream = gpu.stream();
        let poison = |n| vec![Bf16::from_bits(POISON_BITS); n];
        self.sum
            .copy_from_host(stream, &poison(ROWS * K))
            .map_err(text)?;
        self.normed
            .copy_from_host(stream, &poison(ROWS * K))
            .map_err(text)?;
        self.y
            .copy_from_host(stream, &poison(ROWS * N))
            .map_err(text)
    }

    /// The bits of every output, once the queued work is done.
    fn outputs(&self, gpu: &Gpu) -> Result<Vec<u16>, String> {
        let stream = gpu.stream();
        let mut bits = Vec::with_capacity(2 * ROWS * K + ROWS * N);
        for out in [&self.sum, &self.normed, &self.y] {
            let host = out.to_host_vec(stream).map_err(text)?;
            bits.extend(host.iter().map(|v| v.to_bits()));
        }
        stream.synchronize().map_err(text)?;
        Ok(bits)
    }

    /// The eager chain's bits for the current inputs.
    fn eager(&mut self, gpu: &Gpu) -> Result<Vec<u16>, String> {
        self.poison_outputs(gpu)?;
        self.record(gpu.stream()).map_err(text)?;
        self.outputs(gpu)
    }
}

/// Every buffer the chain's launches use (the kernels' modules hold no step data).
impl GraphKeep for Chain {
    fn addresses(&self) -> Vec<u64> {
        [
            &self.a,
            &self.b,
            &self.weight,
            &self.w,
            &self.sum,
            &self.normed,
            &self.y,
        ]
        .into_iter()
        .flat_map(GraphKeep::addresses)
        .collect()
    }
}

/// Compares a replay's bits with the eager chain's.
fn same_bits(round: u64, replay: &[u16], eager: &[u16]) -> Result<(), String> {
    match replay.iter().zip(eager).position(|(r, e)| r != e) {
        None => Ok(()),
        Some(i) => Err(format!(
            "round {round}: output value {i} replays as {:#06x}, eager gives {:#06x}",
            replay[i], eager[i]
        )),
    }
}

pub(super) fn replay_changed_inputs(gpu: &Gpu, _scratch: &Path) -> Result<(), String> {
    // The graph owns the chain: its buffers live as long as it can launch over them.
    let mut graph = capture(gpu.stream(), Chain::new(gpu)?, |s, c| c.record(s)).map_err(text)?;
    let nodes = graph.kernel_nodes().map_err(text)?;
    let edges = graph.edge_types().map_err(text)?;
    println!("INFO proof_graph_replay_changed_inputs: {nodes} kernel nodes, edges {edges:?}");
    if nodes != 3 || edges != [EdgeType::Full, EdgeType::Full] {
        return Err(format!(
            "the graph has {nodes} kernel nodes and edges {edges:?}; three launches in a row make \
             3 and two full edges"
        ));
    }
    let mut previous: Option<Vec<u16>> = None;
    for round in 0..ROUNDS {
        let chain = graph.keep_mut();
        chain.set_inputs(gpu, round)?;
        let eager = chain.eager(gpu)?;
        if previous.as_ref() == Some(&eager) {
            return Err(format!("round {round}: new inputs gave the same outputs"));
        }
        chain.poison_outputs(gpu)?;
        graph.launch(gpu.stream()).map_err(text)?;
        let replay = graph.keep().outputs(gpu)?;
        same_bits(round, &replay, &eager)?;
        previous = Some(eager);
    }
    Ok(())
}

/// Graphs measured together: enough for a per-graph figure above the noise of `MemAvailable`.
const MEASURED_GRAPHS: usize = 32;

pub(super) fn memory(gpu: &Gpu, _scratch: &Path) -> Result<(), String> {
    // Every graph shares one chain (each keeps it alive), so only graphs are measured.
    let chain = Rc::new(RefCell::new(Chain::new(gpu)?));
    let record = |s: &CudaStream, c: &mut Rc<RefCell<Chain>>| c.borrow_mut().record(s);
    // One graph first, so module loads and first-capture costs are outside the measure.
    let warm = capture(gpu.stream(), Rc::clone(&chain), record).map_err(text)?;
    warm.launch(gpu.stream()).map_err(text)?;
    gpu.stream().synchronize().map_err(text)?;
    let read = || -> Result<(u64, u64), String> {
        let available = mem_available_bytes().map_err(text)?;
        let (free, _) = gpu.memory_info().map_err(text)?;
        Ok((available, free))
    };
    let before = read()?;
    let mut graphs = Vec::with_capacity(MEASURED_GRAPHS);
    for _ in 0..MEASURED_GRAPHS {
        let graph = capture(gpu.stream(), Rc::clone(&chain), record).map_err(text)?;
        // The first launch uploads the graph to the device: counted with it.
        graph.launch(gpu.stream()).map_err(text)?;
        graphs.push(graph);
    }
    gpu.stream().synchronize().map_err(text)?;
    let after = read()?;
    drop(graphs);
    gpu.stream().synchronize().map_err(text)?;
    let released = read()?;
    let per = |b: u64, a: u64| b.saturating_sub(a) as f64 / MEASURED_GRAPHS as f64 / 1024.0;
    println!(
        "INFO proof_graph_memory: {MEASURED_GRAPHS} graphs of 3 kernel nodes: MemAvailable {:.1} \
         KiB a graph, driver free {:.1} KiB a graph; after dropping them MemAvailable is {:+.1} \
         MiB and driver free {:+.1} MiB from before",
        per(before.0, after.0),
        per(before.1, after.1),
        (released.0 as f64 - before.0 as f64) / 1048576.0,
        (released.1 as f64 - before.1 as f64) / 1048576.0,
    );
    Ok(())
}

/// Captures made while the other thread works.
const CAPTURES: u64 = 20;

pub(super) fn capture_beside_retirement(gpu: &Gpu, _scratch: &Path) -> Result<(), String> {
    let chain = Rc::new(RefCell::new(Chain::new(gpu)?));
    chain.borrow_mut().set_inputs(gpu, 99)?;
    let eager = chain.borrow_mut().eager(gpu)?;
    let stop = AtomicBool::new(false);
    let worked = AtomicU64::new(0);
    let context = gpu.context().clone();
    std::thread::scope(|scope| {
        // The other thread: its own stream; allocates, copies to and from the device, and drops
        // the buffers (freed later on cuda-core's retirement thread), over and over.
        let worker = scope.spawn(|| -> Result<(), String> {
            let stream = context.new_stream().map_err(text)?;
            let host: Vec<u32> = (0..1u32 << 16).collect();
            while !stop.load(Ordering::Relaxed) {
                let mut a = DeviceBuffer::<u32>::zeroed(&stream, host.len()).map_err(text)?;
                a.copy_from_host(&stream, &host).map_err(text)?;
                let b = DeviceBuffer::from_host(&stream, &host).map_err(text)?;
                let back = b.to_host_vec(&stream).map_err(text)?;
                if back != host {
                    return Err("the worker's copy came back changed".into());
                }
                drop((a, b));
                worked.fetch_add(1, Ordering::Relaxed);
            }
            Ok(())
        });
        let result = (|| -> Result<(), String> {
            while worked.load(Ordering::Relaxed) < 10 {
                std::thread::sleep(Duration::from_millis(1));
            }
            let mut during = 0;
            for round in 0..CAPTURES {
                let graph = capture(gpu.stream(), Rc::clone(&chain), |s, c| {
                    let start = worked.load(Ordering::Relaxed);
                    // Host sleeps between the launches widen the capture window; sleeping is
                    // not a driver call, so it is allowed while capturing.
                    c.borrow_mut().record(s)?;
                    std::thread::sleep(Duration::from_millis(2));
                    during += worked.load(Ordering::Relaxed) - start;
                    Ok(())
                })
                .map_err(|e| format!("capture {round}: {e}"))?;
                chain.borrow_mut().poison_outputs(gpu)?;
                graph.launch(gpu.stream()).map_err(text)?;
                same_bits(round, &chain.borrow().outputs(gpu)?, &eager)?;
            }
            println!(
                "INFO proof_capture_beside_retirement: the other thread made {during} rounds of \
                 allocate, copy and free during {CAPTURES} captures"
            );
            if during == 0 {
                return Err("the other thread did no work during any capture".into());
            }
            Ok(())
        })();
        stop.store(true, Ordering::Relaxed);
        let worker = worker
            .join()
            .unwrap_or_else(|_| Err("the worker thread panicked".into()));
        result.and(worker.map_err(|e| format!("worker: {e}")))
    })
}

pub(super) fn panic_ends_capture(gpu: &Gpu, _scratch: &Path) -> Result<(), String> {
    let stream = gpu.stream();
    let chain = Chain::new(gpu)?;
    // A planted panic after the first launches were recorded; its message is kept off the log.
    let hook = std::panic::take_hook();
    std::panic::set_hook(Box::new(|_| {}));
    let unwound = std::panic::catch_unwind(AssertUnwindSafe(|| {
        capture(stream, chain, |s, c| {
            c.record(s)?;
            panic!("a planted panic inside a capture");
        })
    }));
    std::panic::set_hook(hook);
    if unwound.is_ok() {
        return Err("the planted panic did not unwind out of capture".into());
    }
    // The stream is no longer capturing: an ordinary copy and synchronize work on it, and a new
    // capture there replays the eager bits.
    let probe = DeviceBuffer::from_host(stream, &[1u32, 2, 3]).map_err(text)?;
    stream
        .synchronize()
        .map_err(|e| format!("the stream after the panic: {e}"))?;
    if probe.to_host_vec(stream).map_err(text)? != [1, 2, 3] {
        return Err("a copy on the stream after the panic came back changed".into());
    }
    let mut graph = capture(stream, Chain::new(gpu)?, |s, c| c.record(s))
        .map_err(|e| format!("a capture after the panic: {e}"))?;
    graph.keep_mut().set_inputs(gpu, 7)?;
    let eager = graph.keep_mut().eager(gpu)?;
    graph.keep_mut().poison_outputs(gpu)?;
    graph.launch(stream).map_err(text)?;
    same_bits(0, &graph.keep().outputs(gpu)?, &eager)
}

pub(super) fn refuses_moved_buffer(gpu: &Gpu, _scratch: &Path) -> Result<(), String> {
    let stream = gpu.stream();
    let mut graph = capture(stream, Chain::new(gpu)?, |s, c| c.record(s))
        .map_err(text)?
        .named("three-launch chain");
    graph.launch(stream).map_err(text)?;
    stream.synchronize().map_err(text)?;
    graph.keep_mut().poison_outputs(gpu)?;
    // Replace input `a` with a new buffer of the same size: the captured one is freed.
    let fresh = buffer(gpu, &random_bf16(77, ROWS * K, 2.0))?;
    drop(std::mem::replace(&mut graph.keep_mut().a, fresh));
    match graph.launch(stream) {
        Err(GpuError::GraphKeepMoved { name, detail }) => {
            println!("INFO proof_graph_refuses_moved_buffer: refused: graph `{name}`: {detail}");
        }
        Err(e) => return Err(format!("refused for another reason: {e}")),
        Ok(()) => return Err("the graph replayed over a replaced (freed) buffer".into()),
    }
    let untouched = graph.keep().outputs(gpu)?;
    match untouched.iter().position(|&b| b != POISON_BITS) {
        None => Ok(()),
        Some(i) => Err(format!(
            "output value {i} changed after the refused launch: {:#06x}",
            untouched[i]
        )),
    }
}
