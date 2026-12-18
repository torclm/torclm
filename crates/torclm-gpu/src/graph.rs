//! CUDA graphs: a stream's launches recorded once and replayed with one call.
//!
//! [`capture`] records what a closure queues on a stream into a graph and instantiates it;
//! [`Graph::launch`] replays it. A replay launches the same kernels with the same arguments, so
//! every device address a captured launch read or wrote is baked into the graph: whoever keeps a
//! [`Graph`] keeps those buffers alive and changes their contents, never their addresses.
//!
//! Only five driver operations are used (design §7): capture (begin and end), instantiate,
//! launch, destroy, and the edge query. No node is patched, disabled or updated in place.
//!
//! **Thread-local capture.** The capture is begun in `CU_STREAM_CAPTURE_MODE_THREAD_LOCAL`: the
//! capturing thread may not make calls that capture forbids (an allocation, a free, a
//! synchronize), but other threads may, so cuda-core's retirement thread, which frees dropped
//! buffers on its own thread, cannot invalidate a capture. The capturing thread must allocate
//! and drop nothing while it records; the closure is given only the stream.

use std::ptr;
use std::sync::Arc;

use cuda_core::{CudaContext, CudaStream, DriverError, IntoResult, sys};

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

/// A captured and instantiated graph. Dropping it destroys the executable graph and the graph.
///
/// The graph launches on the stream given to [`launch`](Self::launch) in that stream's order: it
/// starts after the work queued before it and the work queued after it waits for it.
pub struct Graph {
    /// The context both handles belong to; kept alive as long as they are.
    context: Arc<CudaContext>,
    graph: sys::CUgraph,
    exec: sys::CUgraphExec,
}

// SAFETY: the two handles are opaque driver objects of `context`, which is shared across threads
// already (`Arc<CudaContext>` is `Send + Sync`). The driver allows a graph and an executable
// graph to be used from any thread of the process with the context bound; every method binds it
// first. `Graph` gives no `&mut` access to either handle, and launching an executable graph from
// two threads at once is allowed by the driver (the launches are ordered on their streams).
unsafe impl Send for Graph {}
// SAFETY: as for `Send`: every method takes `&self` and calls thread-safe driver entry points.
unsafe impl Sync for Graph {}

/// Records what `record` queues on `stream` and instantiates it.
///
/// The capture is thread-local (see the module notes): `record` must queue launches and
/// asynchronous copies on `stream` only, and allocate, free and synchronize nothing. The capture
/// is ended on every path, an error from `record` included, so the stream is never left
/// capturing. An error from `record` is returned as it is; a capture the driver invalidated (a
/// forbidden call in `record`) or an instantiation that fails is [`GpuError::Driver`].
pub fn capture(
    stream: &CudaStream,
    record: impl FnOnce(&CudaStream) -> Result<(), GpuError>,
) -> Result<Graph, GpuError> {
    let context = stream.context().clone();
    context
        .bind_to_thread()
        .map_err(GpuError::driver("binding the context for a capture"))?;
    // SAFETY: `stream` is a live stream of `context` (bound above); it is not capturing (a stream
    // is only ever put in capture by this function, which ends it before returning).
    unsafe {
        sys::cuStreamBeginCapture_v2(
            stream.cu_stream(),
            sys::CUstreamCaptureMode_enum_CU_STREAM_CAPTURE_MODE_THREAD_LOCAL,
        )
        .result()
    }
    .map_err(GpuError::driver("beginning a stream capture"))?;
    let recorded = record(stream);
    let mut graph: sys::CUgraph = ptr::null_mut();
    // SAFETY: the stream was put in capture just above by this thread; `graph` is a valid place
    // for the driver to write the captured graph's handle (null when the capture failed).
    let ended = unsafe { sys::cuStreamEndCapture(stream.cu_stream(), &mut graph).result() };
    if let Err(e) = recorded {
        destroy_graph(graph);
        return Err(e);
    }
    ended.map_err(GpuError::driver("ending a stream capture"))?;
    let mut exec: sys::CUgraphExec = ptr::null_mut();
    // SAFETY: `graph` is the valid graph the capture just returned; `exec` is a valid place for
    // the executable graph's handle; flags 0 asks for nothing special.
    let instantiated = unsafe { sys::cuGraphInstantiateWithFlags(&mut exec, graph, 0).result() };
    if let Err(e) = instantiated {
        destroy_graph(graph);
        return Err(GpuError::driver("instantiating a captured graph")(e));
    }
    Ok(Graph {
        context,
        graph,
        exec,
    })
}

/// Destroys a graph handle the capture returned, if any (best effort, on an error path).
fn destroy_graph(graph: sys::CUgraph) {
    if !graph.is_null() {
        // SAFETY: `graph` is a graph handle the driver returned and nothing else holds.
        let _ = unsafe { sys::cuGraphDestroy(graph) };
    }
}

impl Graph {
    /// Replays the graph on `stream`. Asynchronous: ordered on `stream` like a kernel launch.
    /// `stream` must belong to the graph's context.
    pub fn launch(&self, stream: &CudaStream) -> Result<(), GpuError> {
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

impl Drop for Graph {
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
    fn edge_types_follow_the_driver_numbers() {
        assert_eq!(EdgeType::from_driver(0), EdgeType::Full);
        assert_eq!(EdgeType::from_driver(1), EdgeType::Programmatic);
        assert_eq!(EdgeType::from_driver(7), EdgeType::Other(7));
    }
}
