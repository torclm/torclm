//! Per-layer state: what a family declares it needs for each request, and the KV cache that
//! holds it.
//!
//! The family says *what* ("full attention, 8 key/value heads of 128, in each of 36 layers");
//! the cache decides *how* it is stored: a pool of blocks of [`BLOCK_SIZE`] token slots, per
//! layer one K and one V buffer `[slot][kv_head][head_dim]`, shared by every request through its
//! block table (`torclm-cache` hands the blocks out, the batch carries the tables), in BF16 or in
//! FP8 e4m3 with an FP32 scale per slot and KV head ([`KvDtype`], chosen by the precision
//! configuration, [`StateSpec::with_kv`]). No family sees a block: it passes the opaque
//! [`LayerKv`] and [`LayerKvMut`] to the blocks. Later kinds of state (a recurrent state, a
//! sliding window) are new [`LayerState`] variants.

use cuda_core::DeviceBuffer;
use torclm_cache::{BLOCK_SIZE, blocks_for};
use torclm_gpu::{Fingerprint, Gpu, GpuError, alloc};
use torclm_kernels::Bf16;

use crate::{ModelError, PADDING_BLOCKS, PaddingBlocks};

/// The element type of the KV cache.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum KvDtype {
    /// BF16 keys and values, as the forward pass computes them (the default).
    #[default]
    Bf16,
    /// FP8 e4m3 keys and values, each row of `head_dim` values (one position, one KV head) with
    /// its own FP32 scale, `amax / 448` (`torclm_reference::fp8_rows`).
    Fp8E4m3,
}

impl KvDtype {
    /// How the start-up line, the receipts and the prefix root spell it: `bf16` or `fp8`.
    pub fn as_str(self) -> &'static str {
        match self {
            KvDtype::Bf16 => "bf16",
            KvDtype::Fp8E4m3 => "fp8",
        }
    }

    /// Bytes of one row of `head_dim` values (one position, one KV head, keys or values):
    /// `2 · head_dim` in BF16, `head_dim + 4` in FP8 (the codes and the scale).
    pub fn row_bytes(self, head_dim: usize) -> u64 {
        let head_dim = head_dim as u64;
        match self {
            KvDtype::Bf16 => 2 * head_dim,
            KvDtype::Fp8E4m3 => head_dim + 4,
        }
    }

    /// The start-up line naming the type and the bytes a token takes in the pool:
    /// `kv cache bf16: 147,456 bytes a token`, or `kv cache fp8 e4m3, an FP32 scale per position
    /// and KV head: 76,032 bytes a token`.
    pub fn line(self, bytes_per_token: u64) -> String {
        let kind = match self {
            KvDtype::Bf16 => "bf16",
            KvDtype::Fp8E4m3 => "fp8 e4m3, an FP32 scale per position and KV head",
        };
        format!(
            "kv cache {kind}: {} bytes a token",
            grouped(bytes_per_token)
        )
    }
}

/// `n` with a comma between groups of three digits (`76,032`).
fn grouped(n: u64) -> String {
    let digits = n.to_string();
    let mut out = String::new();
    for (i, c) in digits.chars().enumerate() {
        if i > 0 && (digits.len() - i).is_multiple_of(3) {
            out.push(',');
        }
        out.push(c);
    }
    out
}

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
        dtype: KvDtype,
    },
}

impl LayerState {
    /// Bytes this layer keeps per token of context: keys and values of every KV head.
    pub fn bytes_per_token(&self) -> u64 {
        match *self {
            LayerState::FullAttentionKv {
                kv_heads,
                head_dim,
                dtype,
            } => 2 * kv_heads as u64 * dtype.row_bytes(head_dim),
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

    /// The same state with every layer's KV cache in `kv`: a family declares its state in BF16,
    /// and the precision configuration chooses the pool's type.
    pub fn with_kv(mut self, kv: KvDtype) -> StateSpec {
        for layer in &mut self.layers {
            let LayerState::FullAttentionKv { dtype, .. } = layer;
            *dtype = kv;
        }
        self
    }
}

/// The token slots of a KV pool a batch is uploaded for: the `planned` pool (what the batch's
/// blocks are checked against, a padding request's past it) and the `kernel` slots its buffers
/// hold, the padding blocks included (what the kernels are bound by). [`KvCache::slots`] gives a
/// cache's own.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct PoolSlots {
    /// Slots of the planned pool.
    pub planned: usize,
    /// Slots the buffers hold.
    pub kernel: usize,
}

impl PoolSlots {
    /// A planned pool of `planned` slots with the [`PADDING_BLOCKS`] past it, as every
    /// [`KvCache`] of `planned` slots (a multiple of 16) allocates: for checks that upload
    /// batches for such a cache without holding it.
    pub fn with_padding(planned: usize) -> PoolSlots {
        PoolSlots {
            planned,
            kernel: planned.saturating_add(PADDING_BLOCKS * BLOCK_SIZE),
        }
    }
}

/// One layer's pool buffers.
enum LayerPool {
    Bf16 {
        k: DeviceBuffer<Bf16>,
        v: DeviceBuffer<Bf16>,
    },
    Fp8 {
        k: DeviceBuffer<u8>,
        k_scales: DeviceBuffer<f32>,
        v: DeviceBuffer<u8>,
        v_scales: DeviceBuffer<f32>,
    },
}

impl LayerPool {
    fn bytes(&self) -> u64 {
        match self {
            LayerPool::Bf16 { k, v } => ((k.len() + v.len()) * size_of::<Bf16>()) as u64,
            LayerPool::Fp8 {
                k,
                k_scales,
                v,
                v_scales,
            } => (k.len() + v.len() + (k_scales.len() + v_scales.len()) * size_of::<f32>()) as u64,
        }
    }
}

/// The KV pool: per layer one K and one V buffer of `blocks * 16` slots, each
/// `[slot][kv_head][head_dim]`, in BF16, or in FP8 e4m3 codes with an FP32 scale per slot and KV
/// head (`[slot][kv_head]`, one for the keys and one for the values). A request's position `p` is
/// in slot `table[p / 16] * 16 + p % 16` of its block table; a batch of one request with the
/// identity table ([`StepBatch::new`](crate::StepBatch::new)) uses slot `p`, as M2's contiguous
/// cache did.
///
/// **Padding blocks.** Each buffer holds [`PADDING_BLOCKS`] more blocks past the planned ones:
/// where the padding rows of a step filled to its row bucket write and read
/// ([`pad_decode_batch`](crate::pad_decode_batch), [`padding`](KvCache::padding)). The planned
/// count ([`blocks`](KvCache::blocks), [`capacity`](KvCache::capacity)) is what the allocator,
/// the prefix cache, the start-up line and the bench see; the kernels are bound by
/// [`kernel_blocks`](KvCache::kernel_blocks).
///
/// These are owned buffers, not regions of the weight arena: cuda-oxide only writes through
/// owned buffers at the pinned revision. The memory plan counts them all the same
/// ([`plan::serve_request`](crate::plan::serve_request)), in the same whole blocks, padding
/// blocks included.
pub struct KvCache {
    layers: Vec<LayerPool>,
    blocks: usize,
    dtype: KvDtype,
}

impl KvCache {
    /// Allocates the pool for `capacity` token slots, rounded up to whole blocks
    /// (`blocks_for(capacity)` blocks of 16), and the [`PADDING_BLOCKS`] past them, of the state
    /// `spec` declares, in its type. Refused when `capacity` is zero or the layers ask for
    /// different types.
    pub fn new(gpu: &Gpu, spec: &StateSpec, capacity: usize) -> Result<KvCache, ModelError> {
        let refused = |detail: String| ModelError::Shape {
            block: "kv_cache",
            detail,
        };
        if capacity == 0 {
            return Err(refused("the capacity is zero".to_string()));
        }
        let dtype = match spec.layers.first() {
            Some(LayerState::FullAttentionKv { dtype, .. }) => *dtype,
            None => KvDtype::Bf16,
        };
        let blocks = blocks_for(capacity);
        let slots = (blocks + PADDING_BLOCKS)
            .checked_mul(BLOCK_SIZE)
            .ok_or_else(|| refused(format!("{capacity} slots overflow")))?;
        let mut layers = Vec::with_capacity(spec.layers.len());
        for (index, layer) in spec.layers.iter().enumerate() {
            let LayerState::FullAttentionKv {
                kv_heads,
                head_dim,
                dtype: own,
            } = *layer;
            if own != dtype {
                return Err(refused(format!(
                    "layer {index} asks for a {} cache, layer 0 for {}; one type for every layer",
                    own.as_str(),
                    dtype.as_str()
                )));
            }
            let overflow = || refused(format!("layer {index}: the size overflows"));
            let rows = slots.checked_mul(kv_heads).ok_or_else(overflow)?;
            let len = rows.checked_mul(head_dim).ok_or_else(overflow)?;
            layers.push(match dtype {
                KvDtype::Bf16 => {
                    let values = || alloc::zeroed::<Bf16>(gpu.stream(), len);
                    LayerPool::Bf16 {
                        k: values()?,
                        v: values()?,
                    }
                }
                KvDtype::Fp8E4m3 => {
                    let codes = || alloc::zeroed::<u8>(gpu.stream(), len);
                    let scales = || alloc::zeroed::<f32>(gpu.stream(), rows);
                    LayerPool::Fp8 {
                        k: codes()?,
                        k_scales: scales()?,
                        v: codes()?,
                        v_scales: scales()?,
                    }
                }
            });
        }
        Ok(KvCache {
            layers,
            blocks,
            dtype,
        })
    }

    /// Token slots the planned pool holds: `blocks() * 16`.
    pub fn capacity(&self) -> usize {
        self.blocks * BLOCK_SIZE
    }

    /// Blocks of 16 slots in the planned pool: what the allocator hands out.
    pub fn blocks(&self) -> usize {
        self.blocks
    }

    /// Blocks the buffers hold: the planned pool and the [`PADDING_BLOCKS`] past it. The kernels'
    /// bound.
    pub fn kernel_blocks(&self) -> usize {
        self.blocks + PADDING_BLOCKS
    }

    /// Token slots the buffers hold: `kernel_blocks() * 16`.
    pub fn kernel_capacity(&self) -> usize {
        self.kernel_blocks() * BLOCK_SIZE
    }

    /// The slots a batch for this cache is uploaded for: the planned pool and the kernels' bound.
    pub fn slots(&self) -> PoolSlots {
        PoolSlots {
            planned: self.capacity(),
            kernel: self.kernel_capacity(),
        }
    }

    /// The padding blocks: the first is block `blocks()`, just past the planned pool.
    pub fn padding(&self) -> PaddingBlocks {
        // A pool's block count fits 32 bits: a batch's tables name blocks as `u32`, and the
        // allocator counts them so.
        PaddingBlocks {
            first_block: u32::try_from(self.blocks).unwrap_or(u32::MAX),
        }
    }

    /// The pool's element type.
    pub fn dtype(&self) -> KvDtype {
        self.dtype
    }

    /// Bytes the cache allocated, all layers, codes and scales (for the memory plan's checks).
    pub fn allocated_bytes(&self) -> u64 {
        self.layers.iter().map(LayerPool::bytes).sum()
    }

    /// Layers.
    pub fn layer_count(&self) -> usize {
        self.layers.len()
    }

    /// Layer `i`'s state, to read (panics if there is no such layer). The handle is opaque: a
    /// family passes it to the blocks and never looks inside, so how the state is stored can
    /// change without changing the family.
    pub fn layer(&self, i: usize) -> LayerKv<'_> {
        let view = match &self.layers[i] {
            LayerPool::Bf16 { k, v } => KvView::Bf16 { k, v },
            LayerPool::Fp8 {
                k,
                k_scales,
                v,
                v_scales,
            } => KvView::Fp8 {
                k,
                k_scales,
                v,
                v_scales,
            },
        };
        LayerKv {
            view,
            capacity: self.kernel_capacity(),
        }
    }

    /// For checks: every layer's pool (keys, values and FP8 scales) set to the byte `byte`
    /// repeated, so a slot no step writes shows afterwards. Waits for the copies.
    pub fn fill_for_checks(&mut self, gpu: &Gpu, byte: u8) -> Result<(), ModelError> {
        let s = gpu.stream();
        let write = GpuError::driver;
        let b16 = Bf16::from_bits(u16::from_le_bytes([byte; 2]));
        let f32v = f32::from_bits(u32::from_le_bytes([byte; 4]));
        for layer in &mut self.layers {
            match layer {
                LayerPool::Bf16 { k, v } => {
                    for buf in [k, v] {
                        let host = vec![b16; buf.len()];
                        buf.copy_from_host(s, &host)
                            .map_err(write("filling the KV cache"))?;
                    }
                }
                LayerPool::Fp8 {
                    k,
                    k_scales,
                    v,
                    v_scales,
                } => {
                    for buf in [k, v] {
                        let host = vec![byte; buf.len()];
                        buf.copy_from_host(s, &host)
                            .map_err(write("filling the KV cache"))?;
                    }
                    for buf in [k_scales, v_scales] {
                        let host = vec![f32v; buf.len()];
                        buf.copy_from_host(s, &host)
                            .map_err(write("filling the KV cache"))?;
                    }
                }
            }
        }
        s.synchronize().map_err(write("filling the KV cache"))?;
        Ok(())
    }

    /// Layer `i`'s pool on the host, for checks (a model check compares what the forward pass
    /// stored with what it should have; panics if there is no such layer). Waits for the work
    /// queued before it.
    pub fn layer_to_host(&self, gpu: &Gpu, i: usize) -> Result<KvHost, ModelError> {
        let s = gpu.stream();
        let read = GpuError::driver;
        Ok(match &self.layers[i] {
            LayerPool::Bf16 { k, v } => {
                let bits = |b: &DeviceBuffer<Bf16>| -> Result<Vec<u16>, ModelError> {
                    let host = b.to_host_vec(s).map_err(read("reading the KV cache"))?;
                    Ok(host.iter().map(|x| x.to_bits()).collect())
                };
                KvHost::Bf16 {
                    k: bits(k)?,
                    v: bits(v)?,
                }
            }
            LayerPool::Fp8 {
                k,
                k_scales,
                v,
                v_scales,
            } => KvHost::Fp8 {
                k: k.to_host_vec(s).map_err(read("reading the KV cache"))?,
                k_scales: k_scales
                    .to_host_vec(s)
                    .map_err(read("reading the KV cache"))?,
                v: v.to_host_vec(s).map_err(read("reading the KV cache"))?,
                v_scales: v_scales
                    .to_host_vec(s)
                    .map_err(read("reading the KV cache"))?,
            },
        })
    }

    /// Lists every buffer of the pool, padding blocks included, layer by layer (what a captured
    /// decode graph bakes in).
    pub(crate) fn fingerprint<'a>(&'a self, fp: &mut Fingerprint<'a>) {
        for layer in &self.layers {
            match layer {
                LayerPool::Bf16 { k, v } => fp.buffer(k).buffer(v),
                LayerPool::Fp8 {
                    k,
                    k_scales,
                    v,
                    v_scales,
                } => fp.buffer(k).buffer(k_scales).buffer(v).buffer(v_scales),
            };
        }
    }

    /// Layer `i`'s state, to write (panics if there is no such layer).
    pub fn layer_mut(&mut self, i: usize) -> LayerKvMut<'_> {
        let capacity = self.kernel_capacity();
        let view = match &mut self.layers[i] {
            LayerPool::Bf16 { k, v } => KvViewMut::Bf16 { k, v },
            LayerPool::Fp8 {
                k,
                k_scales,
                v,
                v_scales,
            } => KvViewMut::Fp8 {
                k,
                k_scales,
                v,
                v_scales,
            },
        };
        LayerKvMut { view, capacity }
    }
}

/// One layer's pool copied to the host ([`KvCache::layer_to_host`]), in the pool's layout:
/// `[slot][kv_head][head_dim]` values, and for FP8 `[slot][kv_head]` scales.
#[derive(Debug, Clone, PartialEq)]
pub enum KvHost {
    /// BF16 keys and values, as bits.
    Bf16 {
        /// The keys.
        k: Vec<u16>,
        /// The values.
        v: Vec<u16>,
    },
    /// FP8 e4m3 codes with an FP32 scale a row.
    Fp8 {
        /// The keys' codes.
        k: Vec<u8>,
        /// The keys' scales.
        k_scales: Vec<f32>,
        /// The values' codes.
        v: Vec<u8>,
        /// The values' scales.
        v_scales: Vec<f32>,
    },
}

/// One layer's pool buffers, to read: BF16 keys and values, or FP8 codes with their scales.
pub(crate) enum KvView<'a> {
    Bf16 {
        k: &'a DeviceBuffer<Bf16>,
        v: &'a DeviceBuffer<Bf16>,
    },
    Fp8 {
        k: &'a DeviceBuffer<u8>,
        k_scales: &'a DeviceBuffer<f32>,
        v: &'a DeviceBuffer<u8>,
        v_scales: &'a DeviceBuffer<f32>,
    },
}

/// One layer's pool buffers, to write.
pub(crate) enum KvViewMut<'a> {
    Bf16 {
        k: &'a mut DeviceBuffer<Bf16>,
        v: &'a mut DeviceBuffer<Bf16>,
    },
    Fp8 {
        k: &'a mut DeviceBuffer<u8>,
        k_scales: &'a mut DeviceBuffer<f32>,
        v: &'a mut DeviceBuffer<u8>,
        v_scales: &'a mut DeviceBuffer<f32>,
    },
}

/// One layer's keys and values for reading, with the number of slots they hold. Opaque:
/// only the blocks ([`blocks::attention`](crate::blocks::attention)) open it.
pub struct LayerKv<'a> {
    pub(crate) view: KvView<'a>,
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
    pub(crate) view: KvViewMut<'a>,
    pub(crate) capacity: usize,
}
