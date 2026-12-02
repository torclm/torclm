//! Per-layer state: what a family declares it needs for each request, and the KV cache that
//! holds it.
//!
//! The family says *what* ("full attention, 8 key/value heads of 128, BF16, in each of 36
//! layers"); the cache decides *how* it is stored. In M2 that is one contiguous K and one V
//! buffer per layer, sized for the context cap. M3 stores the same declaration in paged blocks
//! and the attention kernel gains a block table; no family changes. Later kinds of state (a
//! recurrent state, a sliding window) are new [`LayerState`] variants.

use cuda_core::DeviceBuffer;
use torclm_gpu::{Gpu, GpuError};
use torclm_kernels::Bf16;

use crate::{Dtype, ModelError};

/// The state one layer keeps for a request.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum LayerState {
    /// Keys and values of every earlier token, for full (causal) attention.
    FullAttentionKv {
        /// Key/value heads.
        kv_heads: usize,
        /// Values per head.
        head_dim: usize,
        /// Element type of the cache.
        dtype: Dtype,
    },
}

impl LayerState {
    /// Bytes this layer keeps per token of context.
    pub fn bytes_per_token(&self) -> u64 {
        match *self {
            LayerState::FullAttentionKv {
                kv_heads,
                head_dim,
                dtype,
            } => 2 * kv_heads as u64 * head_dim as u64 * dtype.size_bytes(),
        }
    }
}

/// The state of every layer, in layer order.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct StateSpec {
    /// One entry per layer.
    pub layers: Vec<LayerState>,
}

impl StateSpec {
    /// Bytes of state per token of context, over all layers.
    pub fn bytes_per_token(&self) -> u64 {
        self.layers.iter().map(LayerState::bytes_per_token).sum()
    }
}

/// The KV cache of one request: per layer one K and one V buffer of `capacity` positions, each
/// `[position][kv_head][head_dim]` in BF16.
///
/// These are owned buffers, not regions of the weight arena: cuda-oxide only writes through
/// owned buffers at the pinned revision. The memory plan counts them all the same
/// ([`plan::run_request`](crate::plan::run_request)).
pub struct KvCache {
    layers: Vec<(DeviceBuffer<Bf16>, DeviceBuffer<Bf16>)>,
    capacity: usize,
}

impl KvCache {
    /// Allocates the cache for `capacity` positions of the state `spec` declares. Refused when
    /// `capacity` is zero or a layer's state is not BF16 (the only type the kernels read).
    pub fn new(gpu: &Gpu, spec: &StateSpec, capacity: usize) -> Result<KvCache, ModelError> {
        let refused = |detail: String| ModelError::Shape {
            block: "kv_cache",
            detail,
        };
        if capacity == 0 {
            return Err(refused("the capacity is zero".to_string()));
        }
        let mut layers = Vec::with_capacity(spec.layers.len());
        for (index, layer) in spec.layers.iter().enumerate() {
            let LayerState::FullAttentionKv {
                kv_heads,
                head_dim,
                dtype,
            } = *layer;
            if dtype != Dtype::BF16 {
                return Err(refused(format!(
                    "layer {index} asks for {dtype:?}; only BF16"
                )));
            }
            let len = capacity
                .checked_mul(kv_heads * head_dim)
                .ok_or_else(|| refused(format!("layer {index}: the size overflows")))?;
            let alloc = || {
                DeviceBuffer::<Bf16>::zeroed(gpu.stream(), len)
                    .map_err(GpuError::driver("allocating the KV cache"))
            };
            layers.push((alloc()?, alloc()?));
        }
        Ok(KvCache { layers, capacity })
    }

    /// Positions the cache holds.
    pub fn capacity(&self) -> usize {
        self.capacity
    }

    /// Bytes the cache allocated, all layers (for the memory plan's checks).
    pub fn allocated_bytes(&self) -> u64 {
        self.layers
            .iter()
            .map(|(k, v)| ((k.len() + v.len()) * size_of::<Bf16>()) as u64)
            .sum()
    }

    /// Layers.
    pub fn layer_count(&self) -> usize {
        self.layers.len()
    }

    /// Layer `i`'s state, to read (panics if there is no such layer). The handle is opaque: a
    /// family passes it to the blocks and never looks inside, so how the state is stored can
    /// change without changing the family.
    pub fn layer(&self, i: usize) -> LayerKv<'_> {
        let (k, v) = &self.layers[i];
        LayerKv {
            k,
            v,
            capacity: self.capacity,
        }
    }

    /// Layer `i`'s state, to write (panics if there is no such layer).
    pub fn layer_mut(&mut self, i: usize) -> LayerKvMut<'_> {
        let (k, v) = &mut self.layers[i];
        LayerKvMut {
            k,
            v,
            capacity: self.capacity,
        }
    }
}

/// One layer's keys and values for reading, with the number of positions they hold. Opaque:
/// only the blocks ([`blocks::attention`](crate::blocks::attention)) open it.
pub struct LayerKv<'a> {
    pub(crate) k: &'a DeviceBuffer<Bf16>,
    pub(crate) v: &'a DeviceBuffer<Bf16>,
    pub(crate) capacity: usize,
}

impl LayerKv<'_> {
    /// Positions held.
    pub fn capacity(&self) -> usize {
        self.capacity
    }
}

/// One layer's keys and values for writing, with the number of positions they hold. Opaque:
/// only the blocks ([`blocks::rope_and_store`](crate::blocks::rope_and_store)) open it.
pub struct LayerKvMut<'a> {
    pub(crate) k: &'a mut DeviceBuffer<Bf16>,
    pub(crate) v: &'a mut DeviceBuffer<Bf16>,
    pub(crate) capacity: usize,
}
