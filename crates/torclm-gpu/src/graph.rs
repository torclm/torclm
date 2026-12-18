//! CUDA graphs: a stream's launches recorded once and replayed with one call.
//!
//! [`capture`] records what a closure queues on a stream into a graph and instantiates it;
//! [`Graph::launch`] replays it. A replay launches the same kernels with the same arguments, so
//! every device address a captured launch read or wrote is baked into the graph.
//!
//! **The graph owns what it launches over.** [`capture`] takes a value `K` (the buffers the
//! recorded launches touch, or the owner of them) and the closure records over it; the
//! [`Graph<K>`] keeps it and drops it only after the driver objects are destroyed. So no buffer a
//! replay reads or writes can be freed while the graph can still launch, and [`Graph::launch`] is
//! safe. [`Graph::keep_mut`] changes the contents between replays (new inputs in place), never
//! the addresses. `K` implements [`GraphKeep`] (an `unsafe` trait, implemented here only for
//! device data and [`Kept`]), which lists the device addresses it owns:
//! [`capture`] stores them, and [`Graph::launch`] compares them with the current ones and refuses
//! to replay when one changed (a buffer replaced through `keep_mut`, whose old allocation may be
//! freed), so safe code cannot make a replay touch freed memory.
//!
//! **Nothing from outside `keep`.** The recording function is a plain `fn` pointer, not a
//! closure, so it can reach no buffer or module but what `keep` holds; a capturing closure is
//! refused at compile time (a non-capturing one coerces):
//!
//! ```compile_fail
//! # fn f(stream: &cuda_core::CudaStream) {
//! let outside = vec![0u8; 4];
//! let _ = torclm_gpu::capture(stream, (), |_, _| {
//!     let _ = outside.len();
//!     Ok(())
//! });
//! # }
//! ```
//!
//! ```no_run
//! # fn f(stream: &cuda_core::CudaStream) {
//! let _ = torclm_gpu::capture(stream, (), |_, _| Ok(()));
//! # }
//! ```
//!
//! Modules in a [`Kept`] must be [`KernelModules`], which a module behind a `RefCell` (or any
//! interior mutability) is not:
//!
//! ```compile_fail
//! fn keep<T: torclm_gpu::GraphKeep>() {}
//! keep::<torclm_gpu::Kept<std::cell::RefCell<()>, ()>>();
//! ```
//!
//! ```
//! fn keep<T: torclm_gpu::GraphKeep>() {}
//! keep::<torclm_gpu::Kept<(), ()>>();
//! keep::<torclm_gpu::Kept<std::rc::Rc<((), ())>, ()>>();
//! ```
//!
//! **One thread at a time.** The driver does not synchronize calls on one graph, queries
//! included, so a [`Graph`] is `Send` (when `K` is) but not `Sync`:
//!
//! ```compile_fail
//! fn shared<T: Sync>() {}
//! shared::<torclm_gpu::Graph<()>>();
//! ```
//!
//! ```
//! fn moved<T: Send>() {}
//! moved::<torclm_gpu::Graph<()>>();
//! ```
//!
//! Only five driver operations are used (design §7): capture (begin and end), instantiate,
//! launch, destroy, and the edge query. No node is patched, disabled or updated in place.
//!
//! **Thread-local capture.** The capture is begun in `CU_STREAM_CAPTURE_MODE_THREAD_LOCAL`: the
//! capturing thread may not make calls that capture forbids (an allocation, a free, a
//! synchronize), but other threads may, so cuda-core's retirement thread, which frees dropped
//! buffers on its own thread, cannot invalidate a capture. The capturing thread must allocate
//! and drop nothing while it records. The capture is ended on every path: an error, and a panic
//! in the recording function too (a guard ends it while the panic unwinds), so a stream is never left
//! capturing.

use std::cell::RefCell;
use std::ptr;
use std::rc::Rc;
use std::sync::Arc;

use cuda_core::{CudaContext, CudaStream, DeviceBuffer, DeviceCopy, DriverError, IntoResult, sys};

use crate::GpuError;

/// The kind of a dependency between two nodes of a captured graph.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum EdgeType {
    /// The usual dependency: the second node starts once the first has completed.
    Full,
    /// A programmatic dependency (programmatic dependent launch): the second kernel may start
    /// once every block of the first has triggered or exited, and waits for its completion with
    /// `griddepcontrol.wait`.
    Programmatic,
    /// Any other type the driver reports, by its number.
    Other(u8),
}

impl EdgeType {
    /// The type of an edge from the driver's edge data (`CUgraphEdgeData::type_`).
    pub fn from_driver(kind: u8) -> EdgeType {
        match u32::from(kind) {
            sys::CUgraphDependencyType_enum_CU_GRAPH_DEPENDENCY_TYPE_DEFAULT => EdgeType::Full,
            sys::CUgraphDependencyType_enum_CU_GRAPH_DEPENDENCY_TYPE_PROGRAMMATIC => {
                EdgeType::Programmatic
            }
            _ => EdgeType::Other(kind),
        }
    }
}

/// What a graph keeps, as the device addresses its captured launches use, in a fixed order. A
/// replay is refused when the list differs from the one taken at capture.
///
/// # Safety
///
/// [`addresses`](Self::addresses) must return the address (and size) of every device
/// allocation the captured work reads or writes, so that replacing any of them changes the list.
/// The kernel modules the graph's launches use must not be replaceable or droppable through
/// `&mut Self` (or through `&Self`): a graph keeps their function handles. The implementations
/// here keep both rules: device data ([`DeviceData`]: buffers and plain collections of them,
/// which hold no module) and [`Kept`], which holds its modules where no `&mut` reaches them.
pub unsafe trait GraphKeep {
    /// The device addresses and sizes of what `self` owns, in a fixed order.
    fn addresses(&self) -> Vec<u64>;
}

mod sealed {
    pub trait Sealed {}
}

/// Device buffers and plain collections of them: no kernel module inside, so any of it may be
/// reachable mutably (a replaced buffer changes the address list). Sealed: implemented here only.
pub trait DeviceData: GraphKeep + sealed::Sealed {}

impl sealed::Sealed for () {}
impl DeviceData for () {}
// SAFETY: no device allocation and no module.
unsafe impl GraphKeep for () {
    fn addresses(&self) -> Vec<u64> {
        Vec::new()
    }
}

impl<T: DeviceCopy> sealed::Sealed for DeviceBuffer<T> {}
impl<T: DeviceCopy> DeviceData for DeviceBuffer<T> {}
// SAFETY: one allocation, listed by address and size; no module.
unsafe impl<T: DeviceCopy> GraphKeep for DeviceBuffer<T> {
    fn addresses(&self) -> Vec<u64> {
        vec![self.cu_deviceptr(), self.num_bytes() as u64]
    }
}

impl<T: DeviceData> sealed::Sealed for Vec<T> {}
impl<T: DeviceData> DeviceData for Vec<T> {}
// SAFETY: every element's allocations, in order (a changed length changes the list's length).
unsafe impl<T: DeviceData> GraphKeep for Vec<T> {
    fn addresses(&self) -> Vec<u64> {
        self.iter().flat_map(GraphKeep::addresses).collect()
    }
}

impl<T: DeviceData, const N: usize> sealed::Sealed for [T; N] {}
impl<T: DeviceData, const N: usize> DeviceData for [T; N] {}
// SAFETY: every element's allocations, in order; no module.
unsafe impl<T: DeviceData, const N: usize> GraphKeep for [T; N] {
    fn addresses(&self) -> Vec<u64> {
        self.iter().flat_map(GraphKeep::addresses).collect()
    }
}

impl<A: DeviceData, B: DeviceData> sealed::Sealed for (A, B) {}
impl<A: DeviceData, B: DeviceData> DeviceData for (A, B) {}
// SAFETY: both parts' allocations, in order; no module.
unsafe impl<A: DeviceData, B: DeviceData> GraphKeep for (A, B) {
    fn addresses(&self) -> Vec<u64> {
        let mut all = self.0.addresses();
        all.extend(self.1.addresses());
        all
    }
}

impl<T: DeviceData> sealed::Sealed for Rc<RefCell<T>> {}
impl<T: DeviceData> DeviceData for Rc<RefCell<T>> {}
/// Device data shared by several graphs (and the code that changes their inputs). While another
/// borrow holds it mutably, its addresses cannot be read, and the list holds one value no address
/// is ([`UNREADABLE`]), so a launch then refuses.
// SAFETY: `T: DeviceData` holds no module, so replacing the whole value through the `RefCell`
// only changes addresses, which `launch` sees; its allocations are listed as `T` lists them.
unsafe impl<T: DeviceData> GraphKeep for Rc<RefCell<T>> {
    fn addresses(&self) -> Vec<u64> {
        self.try_borrow()
            .map_or_else(|_| vec![UNREADABLE], |t| t.addresses())
    }
}

/// Loaded kernel modules a graph may keep: their function handles are baked into the graph.
///
/// # Safety
///
/// No module reachable from a value of the type can be replaced, unloaded or dropped through a
/// shared reference to it: no interior mutability (`Cell`, `RefCell`, `Mutex`, ...) around a
/// module, and no `&self` method that swaps one. (Through a mutable reference anything can be
/// replaced; that is why a graph reaches its modules only through `&M`.) The loaded-kernel structs of
/// `torclm-kernels` (a private loaded module each) implement it there; `()`, `&T`, `Rc<T>`,
/// `Arc<T>` and tuples of such types here.
pub unsafe trait KernelModules {}

// SAFETY: no module.
unsafe impl KernelModules for () {}
// SAFETY: a shared reference gives only `&T`, and `T` keeps its modules through `&T`; the
// borrow keeps them alive.
unsafe impl<T: KernelModules + ?Sized> KernelModules for &T {}
// SAFETY: `Rc` gives only `&T` (`get_mut` only to the sole owner, and a graph keeping a clone
// makes it not the sole one); `T` keeps its modules through `&T`.
unsafe impl<T: KernelModules + ?Sized> KernelModules for Rc<T> {}
// SAFETY: as for `Rc`.
unsafe impl<T: KernelModules + ?Sized> KernelModules for Arc<T> {}
// SAFETY: each part keeps its modules.
unsafe impl<A: KernelModules, B: KernelModules> KernelModules for (A, B) {}
// SAFETY: each part keeps its modules.
unsafe impl<A: KernelModules, B: KernelModules, C: KernelModules> KernelModules for (A, B, C) {}

/// What a graph keeps when its launches need kernel modules: the modules `M` (moved in, then
/// reachable only through `&M`, and [`KernelModules`], so never replaced or dropped while the
/// graph lives) and the device data `B` (reachable mutably, its addresses checked on every
/// launch).
pub struct Kept<M, B> {
    modules: M,
    buffers: B,
}

impl<M: KernelModules, B: DeviceData> Kept<M, B> {
    /// The modules and the device data a graph will keep.
    pub fn new(modules: M, buffers: B) -> Self {
        Self { modules, buffers }
    }

    /// The kernel modules, to launch.
    pub fn modules(&self) -> &M {
        &self.modules
    }

    /// The device data.
    pub fn buffers(&self) -> &B {
        &self.buffers
    }

    /// The device data, to change contents in place (a replaced buffer makes launches refuse).
    pub fn buffers_mut(&mut self) -> &mut B {
        &mut self.buffers
    }

    /// The modules and the device data mutably at once, to record or run launches.
    pub fn parts(&mut self) -> (&M, &mut B) {
        (&self.modules, &mut self.buffers)
    }
}

// SAFETY: the device data's allocations are listed as `B: DeviceData` lists them; the modules are
// private and reachable only through `&M`, and `M: KernelModules` cannot replace or drop a
// module through `&M`, so neither `&Kept` nor `&mut Kept` can.
unsafe impl<M: KernelModules, B: DeviceData> GraphKeep for Kept<M, B> {
    fn addresses(&self) -> Vec<u64> {
        self.buffers.addresses()
    }
}

/// The address list of a [`GraphKeep`] that cannot be read at the moment.
pub const UNREADABLE: u64 = u64::MAX;

/// Why `now` is not the address list taken at capture, or `None` when it is.
pub fn moved(captured: &[u64], now: &[u64]) -> Option<String> {
    if now.contains(&UNREADABLE) {
        return Some("what it keeps is borrowed mutably elsewhere".into());
    }
    if captured.len() != now.len() {
        return Some(format!(
            "it kept {} address values at capture and keeps {} now",
            captured.len(),
            now.len()
        ));
    }
    captured.iter().zip(now).position(|(c, n)| c != n).map(|i| {
        format!(
            "value {i} was {:#x} at capture and is {:#x} now",
            captured[i], now[i]
        )
    })
}

/// A captured and instantiated graph, and `keep`, what its launches read and write. Dropping it
/// destroys the executable graph and the graph, then drops `keep`.
///
/// The graph launches on the stream given to [`launch`](Self::launch) in that stream's order: it
/// starts after the work queued before it and the work queued after it waits for it.
pub struct Graph<K> {
    /// The context both handles belong to; kept alive as long as they are.
    context: Arc<CudaContext>,
    graph: sys::CUgraph,
    exec: sys::CUgraphExec,
    /// Dropped after the handles (fields drop after `Drop::drop` runs).
    keep: K,
    /// `keep.addresses()` once recorded: what every replay must still find.
    addresses: Vec<u64>,
    /// Named in a refusal.
    name: String,
}

// SAFETY: the two handles are opaque driver objects of `context`, which is shared across threads
// already (`Arc<CudaContext>` is `Send + Sync`), and the driver allows a graph to be used from
// any thread of the process with its context bound (every method binds it first). Moving a
// `Graph` moves its only owner, so calls on its handles stay serialized; `Graph` is not `Sync`,
// since the driver does not synchronize concurrent calls on one graph. `keep` moves with it,
// hence `K: Send`.
unsafe impl<K: Send> Send for Graph<K> {}

/// Ends a capture when dropped, unless [`end`](Self::end) ended it: the path a panic in the
/// recording closure takes. The partial graph, if any, is destroyed.
struct Capturing<'a> {
    stream: &'a CudaStream,
    open: bool,
}

impl Capturing<'_> {
    /// Ends the capture and returns the captured graph (null when the driver returned none).
    fn end(&mut self) -> (sys::CUgraph, Result<(), DriverError>) {
        self.open = false;
        let mut graph: sys::CUgraph = ptr::null_mut();
        // SAFETY: the stream was put in capture by `capture`, on this thread, and this is the
        // only place that ends it; `graph` is a valid place for the driver to write the
        // captured graph's handle.
        let ended =
            unsafe { sys::cuStreamEndCapture(self.stream.cu_stream(), &mut graph).result() };
        (graph, ended)
    }
}

impl Drop for Capturing<'_> {
    fn drop(&mut self) {
        if self.open {
            let (graph, _) = self.end();
            destroy_graph(graph);
        }
    }
}

/// Records what `record` queues on `stream` over `keep` and instantiates it; the graph owns
/// `keep` from then on.
///
/// `record` is a plain function, not a closure: it captures nothing, so the buffers it launches
/// over come from `keep` (see the module notes). A plain `fn` can still reach statics, or load a
/// module and drop it inside `record`; neither is caught here, and the callers do neither. The capture is thread-local: `record` must queue launches and
/// asynchronous copies on `stream` only, and allocate, free and synchronize nothing. `record`
/// gets `keep` mutably because the typed launchers take their outputs as `&mut DeviceBuffer`;
/// it must not replace or reallocate what `keep` owns. The capture is ended on every path, an
/// error from `record` and a panic in it included, so the stream is never left capturing. An
/// error from `record` is returned as it is (and `keep` dropped); a capture the driver
/// invalidated (a forbidden call in `record`) or an instantiation that fails is
/// [`GpuError::Driver`].
pub fn capture<K: GraphKeep>(
    stream: &CudaStream,
    mut keep: K,
    record: fn(&CudaStream, &mut K) -> Result<(), GpuError>,
) -> Result<Graph<K>, GpuError> {
    let context = stream.context().clone();
    context
        .bind_to_thread()
        .map_err(GpuError::driver("binding the context for a capture"))?;
    // SAFETY: `stream` is a live stream of `context` (bound above); it is not capturing (a stream
    // is only ever put in capture by this function, which ends it before returning, a panic
    // included, through `Capturing`).
    unsafe {
        sys::cuStreamBeginCapture_v2(
            stream.cu_stream(),
            sys::CUstreamCaptureMode_enum_CU_STREAM_CAPTURE_MODE_THREAD_LOCAL,
        )
        .result()
    }
    .map_err(GpuError::driver("beginning a stream capture"))?;
    let mut capturing = Capturing { stream, open: true };
    let recorded = record(stream, &mut keep);
    let (graph, ended) = capturing.end();
    if let Err(e) = recorded {
        destroy_graph(graph);
        return Err(e);
    }
    if let Err(e) = ended {
        destroy_graph(graph);
        return Err(GpuError::driver("ending a stream capture")(e));
    }
    let mut exec: sys::CUgraphExec = ptr::null_mut();
    // SAFETY: `graph` is the valid graph the capture just returned; `exec` is a valid place for
    // the executable graph's handle; flags 0 asks for nothing special.
    let instantiated = unsafe { sys::cuGraphInstantiateWithFlags(&mut exec, graph, 0).result() };
    if let Err(e) = instantiated {
        destroy_graph(graph);
        return Err(GpuError::driver("instantiating a captured graph")(e));
    }
    let addresses = keep.addresses();
    Ok(Graph {
        context,
        graph,
        exec,
        keep,
        addresses,
        name: "graph".into(),
    })
}

/// Destroys a graph handle the capture returned, if any (best effort, on an error path).
fn destroy_graph(graph: sys::CUgraph) {
    if !graph.is_null() {
        // SAFETY: `graph` is a graph handle the driver returned and nothing else holds.
        let _ = unsafe { sys::cuGraphDestroy(graph) };
    }
}

impl<K: GraphKeep> Graph<K> {
    /// Names the graph in a refused launch's error (`graph` until named).
    pub fn named(mut self, name: impl Into<String>) -> Self {
        self.name = name.into();
        self
    }

    /// What the graph's launches read and write.
    pub fn keep(&self) -> &K {
        &self.keep
    }

    /// What the graph's launches read and write, to change contents between replays (new inputs
    /// in place). Replacing or reallocating a buffer the capture used makes every later
    /// [`launch`](Self::launch) refuse ([`GpuError::GraphKeepMoved`]): the graph would still use
    /// the old address. Queued replays read and write
    /// these buffers too: changes are ordered with them by the stream, as for any launch.
    pub fn keep_mut(&mut self) -> &mut K {
        &mut self.keep
    }

    /// Replays the graph on `stream`. Asynchronous: ordered on `stream` like a kernel launch.
    /// `stream` must belong to the graph's context. Refused, with nothing launched
    /// ([`GpuError::GraphKeepMoved`]), when what the graph keeps no longer has the addresses it
    /// had at capture.
    pub fn launch(&self, stream: &CudaStream) -> Result<(), GpuError> {
        if let Some(detail) = moved(&self.addresses, &self.keep.addresses()) {
            return Err(GpuError::GraphKeepMoved {
                name: self.name.clone(),
                detail,
            });
        }
        if stream.context().as_ref() != self.context.as_ref() {
            return Err(GpuError::Driver {
                context: "launching a graph on a stream of another context",
                source: DriverError(sys::cudaError_enum_CUDA_ERROR_INVALID_CONTEXT),
            });
        }
        self.bind()?;
        // SAFETY: `exec` is this graph's live executable graph (destroyed only on drop), and the
        // stream is a live stream of the same context, bound above.
        unsafe { sys::cuGraphLaunch(self.exec, stream.cu_stream()).result() }
            .map_err(GpuError::driver("launching a graph"))
    }

    /// The type of every edge of the captured graph, in the driver's order.
    pub fn edge_types(&self) -> Result<Vec<EdgeType>, GpuError> {
        self.bind()?;
        let driver = GpuError::driver("reading a graph's edges");
        let mut count = 0usize;
        // SAFETY: null arrays ask for the count only, written to `count`.
        unsafe {
            sys::cuGraphGetEdges_v2(
                self.graph,
                ptr::null_mut(),
                ptr::null_mut(),
                ptr::null_mut(),
                &mut count,
            )
            .result()
        }
        .map_err(driver)?;
        let mut from = vec![ptr::null_mut(); count];
        let mut to = vec![ptr::null_mut(); count];
        // SAFETY: `CUgraphEdgeData` is a plain C struct of bytes, for which all zeros is valid.
        let mut data = vec![unsafe { std::mem::zeroed::<sys::CUgraphEdgeData>() }; count];
        let mut written = count;
        // SAFETY: the three arrays hold `count` entries each, and `written` says so; the driver
        // writes at most that many and sets `written` to the number written.
        unsafe {
            sys::cuGraphGetEdges_v2(
                self.graph,
                from.as_mut_ptr(),
                to.as_mut_ptr(),
                data.as_mut_ptr(),
                &mut written,
            )
            .result()
        }
        .map_err(GpuError::driver("reading a graph's edges"))?;
        Ok(data
            .iter()
            .take(written.min(count))
            .map(|d| EdgeType::from_driver(d.type_))
            .collect())
    }

    /// The number of kernel nodes in the captured graph.
    pub fn kernel_nodes(&self) -> Result<usize, GpuError> {
        self.bind()?;
        let mut count = 0usize;
        // SAFETY: a null array asks for the count only, written to `count`.
        unsafe { sys::cuGraphGetNodes(self.graph, ptr::null_mut(), &mut count).result() }
            .map_err(GpuError::driver("counting a graph's nodes"))?;
        let mut nodes = vec![ptr::null_mut(); count];
        let mut written = count;
        // SAFETY: `nodes` holds `count` entries and `written` says so.
        unsafe { sys::cuGraphGetNodes(self.graph, nodes.as_mut_ptr(), &mut written).result() }
            .map_err(GpuError::driver("listing a graph's nodes"))?;
        let mut kernels = 0;
        for node in nodes.into_iter().take(written.min(count)) {
            let mut kind: sys::CUgraphNodeType = 0;
            // SAFETY: `node` is a node of this live graph; `kind` is a valid place for its type.
            unsafe { sys::cuGraphNodeGetType(node, &mut kind).result() }
                .map_err(GpuError::driver("reading a graph node's type"))?;
            if kind == sys::CUgraphNodeType_enum_CU_GRAPH_NODE_TYPE_KERNEL {
                kernels += 1;
            }
        }
        Ok(kernels)
    }

    fn bind(&self) -> Result<(), GpuError> {
        self.context
            .bind_to_thread()
            .map_err(GpuError::driver("binding the context"))
    }
}

impl<K> Drop for Graph<K> {
    fn drop(&mut self) {
        // Destroying an executable graph while a launch of it is queued is allowed: the driver
        // destroys it once the launch is done. Errors cannot be reported from a drop.
        let _ = self.context.bind_to_thread();
        // SAFETY: both handles are this graph's own, live until here, and used by nothing after.
        unsafe {
            let _ = sys::cuGraphExecDestroy(self.exec);
            let _ = sys::cuGraphDestroy(self.graph);
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_moved_address_is_named_and_the_same_list_passes() {
        assert_eq!(moved(&[1, 2, 3], &[1, 2, 3]), None);
        assert_eq!(moved(&[], &().addresses()), None);
        let changed = moved(&[0x100, 64, 0x200, 64], &[0x100, 64, 0x300, 64]).unwrap();
        assert!(
            changed.contains("value 2 was 0x200") && changed.contains("is 0x300"),
            "{changed}"
        );
        assert!(
            moved(&[1, 2], &[1, 2, 3, 4])
                .unwrap()
                .contains("2 address values")
        );
        assert!(moved(&[1, 2], &[UNREADABLE]).unwrap().contains("borrowed"));
    }

    #[test]
    fn a_shared_keep_borrowed_mutably_is_unreadable() {
        let shared = Rc::new(RefCell::new(((), ())));
        assert_eq!(shared.addresses(), Vec::<u64>::new());
        let held = shared.borrow_mut();
        assert_eq!(shared.addresses(), [UNREADABLE]);
        drop(held);
    }

    #[test]
    fn edge_types_follow_the_driver_numbers() {
        assert_eq!(EdgeType::from_driver(0), EdgeType::Full);
        assert_eq!(EdgeType::from_driver(1), EdgeType::Programmatic);
        assert_eq!(EdgeType::from_driver(7), EdgeType::Other(7));
    }
}
