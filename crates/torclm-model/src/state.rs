//! Per-layer state: what a family declares it needs for each request, and the KV cache that
//! holds it.
//!
//! The family says *what* ("full attention, 8 key/value heads of 128, BF16, in each of 36
//! layers"); the cache decides *how* it is stored: a pool of blocks of [`BLOCK_SIZE`] token
//! slots, per layer one K and one V buffer `[slot][kv_head][head_dim]`, shared by every request
//! through its block table (`torclm-cache` hands the blocks out, the batch carries the tables).
//! No family sees a block: it passes the opaque [`LayerKv`] and [`LayerKvMut`] to the blocks.
//! Later kinds of state (a recurrent state, a sliding window) are new [`LayerState`] variants.

use cuda_core::DeviceBuffer;
use torclm_cache::{BLOCK_SIZE, blocks_for};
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

/// The KV pool: per layer one K and one V buffer of `blocks * 16` slots, each
/// `[slot][kv_head][head_dim]` in BF16. A request's position `p` is in slot `table[p / 16] * 16 +
/// p % 16` of its block table; a batch of one request with the identity table
/// ([`StepBatch::new`](crate::StepBatch::new)) uses slot `p`, as M2's contiguous cache did.
///
/// These are owned buffers, not regions of the weight arena: cuda-oxide only writes through
/// owned buffers at the pinned revision. The memory plan counts them all the same
/// ([`plan::serve_request`](crate::plan::serve_request)), in the same whole blocks.
pub struct KvCache {
    layers: Vec<(DeviceBuffer<Bf16>, DeviceBuffer<Bf16>)>,
    blocks: usize,
}

impl KvCache {
    /// Allocates the pool for `capacity` token slots, rounded up to whole blocks
    /// (`blocks_for(capacity)` blocks of 16), of the state `spec` declares. Refused when
    /// `capacity` is zero or a layer's state is not BF16 (the only type the kernels read).
    pub fn new(gpu: &Gpu, spec: &StateSpec, capacity: usize) -> Result<KvCache, ModelError> {
        let refused = |detail: String| ModelError::Shape {
            block: "kv_cache",
            detail,
        };
        if capacity == 0 {
            return Err(refused("the capacity is zero".to_string()));
        }
        let blocks = blocks_for(capacity);
        let slots = blocks
            .checked_mul(BLOCK_SIZE)
            .ok_or_else(|| refused(format!("{capacity} slots overflow")))?;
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
            let len = slots
                .checked_mul(kv_heads * head_dim)
                .ok_or_else(|| refused(format!("layer {index}: the size overflows")))?;
            let alloc = || {
                DeviceBuffer::<Bf16>::zeroed(gpu.stream(), len)
                    .map_err(GpuError::driver("allocating the KV cache"))
            };
            layers.push((alloc()?, alloc()?));
        }
        Ok(KvCache { layers, blocks })
    }

    /// Token slots the pool holds: `blocks() * 16`.
    pub fn capacity(&self) -> usize {
        self.blocks * BLOCK_SIZE
    }

    /// Blocks of 16 slots in the pool.
    pub fn blocks(&self) -> usize {
        self.blocks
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
            capacity: self.blocks * BLOCK_SIZE,
        }
    }

    /// Layer `i`'s state, to write (panics if there is no such layer).
    pub fn layer_mut(&mut self, i: usize) -> LayerKvMut<'_> {
        let (k, v) = &mut self.layers[i];
        LayerKvMut {
            k,
            v,
            capacity: self.blocks * BLOCK_SIZE,
        }
    }
}

/// One layer's keys and values for reading, with the number of slots they hold. Opaque:
/// only the blocks ([`blocks::attention`](crate::blocks::attention)) open it.
pub struct LayerKv<'a> {
    pub(crate) k: &'a DeviceBuffer<Bf16>,
    pub(crate) v: &'a DeviceBuffer<Bf16>,
    pub(crate) capacity: usize,
}

impl LayerKv<'_> {
    /// Slots held.
    pub fn capacity(&self) -> usize {
        self.capacity
    }
}

/// One layer's keys and values for writing, with the number of slots they hold. Opaque:
/// only the blocks ([`blocks::rope_and_store`](crate::blocks::rope_and_store)) open it.
pub struct LayerKvMut<'a> {
    pub(crate) k: &'a mut DeviceBuffer<Bf16>,
    pub(crate) v: &'a mut DeviceBuffer<Bf16>,
    pub(crate) capacity: usize,
}
