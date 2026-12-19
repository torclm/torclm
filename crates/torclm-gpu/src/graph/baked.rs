//! Graphs over memory another owner holds: a session's decode step, captured once a shape and
//! replayed over the session's own weights, KV pool and workspace.
//!
//! A [`Graph`] owns what it launches over. A decode step's launches read the weights, write the
//! KV pool and the workspace, and dozens of graphs (one a shape) share all of it with the eager
//! steps, which take it mutably; no single graph can own it. A [`BakedGraph`] owns nothing:
//!
//! - **What it bakes is named.** [`capture_baked`] takes a [`Fingerprint`] of the allocations
//!   the recorded work reads and writes (the address and size of each, in a fixed order) and
//!   keeps it as plain values.
//! - **A launch shows the memory is still there.** [`BakedGraph::launch`] takes a fingerprint
//!   built at the call from **live borrows** of the owner's allocations (a [`Fingerprint`]
//!   borrows everything it lists, for its whole life, and is not `Clone`), and refuses
//!   ([`GpuError::GraphKeepMoved`], nothing launched) unless it equals the captured one. Equal
//!   means every listed allocation is alive, at the address and with the size the graph baked
//!   in; the queued replay is then as safe as an eager launch over the same borrows (a buffer
//!   dropped after the call is freed in stream order, after the work queued before its drop).
//! - **The owner's promise.** That the fingerprint lists *every* allocation the recorded work
//!   touches is not checked here; the owner states it where it builds the fingerprint (the
//!   engine's session, from the step's `Run` and its model), keeps the kernel modules the graph
//!   launches alive and unchanged for the graph's life, and drops its graphs before its buffers.
//!
//! The capture itself is [`capture`](super::capture)'s: thread-local, ended on every path,
//! nothing allocated, freed or synchronized while it records.

use std::cell::RefCell;
use std::marker::PhantomData;

use bytemuck::Pod;
use cuda_core::{CudaStream, DeviceBuffer, DeviceCopy};

use super::{EdgeType, Graph, UNREADABLE, moved, record_graph};
use crate::{Arena, FixedInput, GpuError};

/// The allocations a graph's work reads and writes, as address and size pairs in the order they
/// were listed, borrowed for the fingerprint's life (`'a`): a fingerprint cannot outlive what it
/// lists.
#[derive(Debug, Default)]
pub struct Fingerprint<'a> {
    values: Vec<u64>,
    borrowed: PhantomData<&'a ()>,
}

impl<'a> Fingerprint<'a> {
    /// An empty list.
    pub fn new() -> Self {
        Self::default()
    }

    /// Lists `buffer`.
    pub fn buffer<T: DeviceCopy>(&mut self, buffer: &'a DeviceBuffer<T>) -> &mut Self {
        self.values
            .extend([buffer.cu_deviceptr(), buffer.num_bytes() as u64]);
        self
    }

    /// Lists a buffer behind a `RefCell` (a scratch borrowed mutably for one launch at a time);
    /// while it is borrowed mutably its address cannot be read, and the list holds a value no
    /// address is, so a launch then refuses.
    pub fn cell<T: DeviceCopy>(&mut self, cell: &'a RefCell<DeviceBuffer<T>>) -> &mut Self {
        match cell.try_borrow() {
            Ok(buffer) => self
                .values
                .extend([buffer.cu_deviceptr(), buffer.num_bytes() as u64]),
            Err(_) => self.values.push(UNREADABLE),
        }
        self
    }

    /// Lists a step input's whole allocation.
    pub fn fixed<T: DeviceCopy + Pod>(&mut self, input: &'a FixedInput<T>) -> &mut Self {
        self.values.extend([
            input.device_address(),
            (input.capacity() * std::mem::size_of::<T>()) as u64,
        ]);
        self
    }

    /// Lists the arena's whole allocation (every weight region is inside it).
    pub fn arena(&mut self, arena: &'a Arena) -> &mut Self {
        let (address, bytes) = arena.allocation();
        self.values.extend([address, bytes]);
        self
    }

    /// Values listed (two an allocation).
    pub fn len(&self) -> usize {
        self.values.len()
    }

    /// Whether nothing is listed.
    pub fn is_empty(&self) -> bool {
        self.values.is_empty()
    }

    /// The list as values, the borrows ended: what [`capture_baked`] keeps. Taken just before
    /// the capture, so the recording may borrow the same memory mutably.
    pub fn into_baked(self) -> Baked {
        Baked(self.values)
    }
}

/// A [`Fingerprint`]'s values without its borrows: what a capture bakes in. Good for nothing
/// else: a launch takes a live [`Fingerprint`].
#[derive(Debug)]
pub struct Baked(Vec<u64>);

/// A captured and instantiated graph over memory it does not own (see the module notes): it
/// keeps the fingerprint of that memory taken at capture, and launches only when shown it again.
pub struct BakedGraph {
    graph: Graph<()>,
    baked: Vec<u64>,
}

/// Records what `record` queues on `stream` and instantiates it, as [`capture`](super::capture)
/// does; `baked` lists the allocations the recorded work reads and writes (the caller's promise:
/// every one of them, taken from the same memory just before). The graph keeps the list, not
/// the memory. An error from `record` is
/// returned as it is; a capture the driver invalidated or an instantiation that fails is
/// [`GpuError::Driver`], converted.
pub fn capture_baked<E: From<GpuError>>(
    stream: &CudaStream,
    baked: Baked,
    record: impl FnOnce(&CudaStream) -> Result<(), E>,
) -> Result<BakedGraph, E> {
    let (context, graph, exec) = record_graph(stream, record)?;
    Ok(BakedGraph {
        graph: Graph {
            context,
            graph,
            exec,
            keep: (),
            addresses: Vec::new(),
            name: "graph".into(),
        },
        baked: baked.0,
    })
}

impl BakedGraph {
    /// Names the graph in a refused launch's error (`graph` until named).
    pub fn named(mut self, name: impl Into<String>) -> Self {
        self.graph.name = name.into();
        self
    }

    /// Replays the graph on `stream` when `now`, a fingerprint of the owner's allocations taken
    /// for this call, equals the one taken at capture; refused otherwise
    /// ([`GpuError::GraphKeepMoved`], naming the first value that differs), with nothing
    /// launched. Asynchronous: ordered on `stream` like a kernel launch.
    pub fn launch(&self, stream: &CudaStream, now: &Fingerprint<'_>) -> Result<(), GpuError> {
        if let Some(detail) = moved(&self.baked, &now.values) {
            return Err(GpuError::GraphKeepMoved {
                name: self.graph.name.clone(),
                detail,
            });
        }
        self.graph.launch(stream)
    }

    /// The values of the fingerprint taken at capture.
    pub fn baked_len(&self) -> usize {
        self.baked.len()
    }

    /// The type of every edge of the captured graph ([`Graph::edge_types`]).
    pub fn edge_types(&self) -> Result<Vec<EdgeType>, GpuError> {
        self.graph.edge_types()
    }

    /// The number of kernel nodes in the captured graph ([`Graph::kernel_nodes`]).
    pub fn kernel_nodes(&self) -> Result<usize, GpuError> {
        self.graph.kernel_nodes()
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn an_empty_fingerprint_matches_an_empty_capture_list() {
        let fp = Fingerprint::new();
        assert!(fp.is_empty());
        assert_eq!(moved(&[], &fp.values), None);
        let mut held = Fingerprint::new();
        held.values.extend([0x100, 64]);
        assert!(moved(&[0x100, 64], &held.values).is_none());
        assert!(
            moved(&[0x200, 64], &held.values)
                .unwrap()
                .contains("value 0")
        );
    }
}
