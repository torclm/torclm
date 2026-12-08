//! The per-head RMSNorm of the queries and keys, their rotary position embedding and the write of
//! keys and values into the KV cache, in one launch: the chain `rmsnorm_rows` (queries),
//! `rmsnorm_rows` (keys), `rope_apply_and_store`, fused, with the same arithmetic in the same order.
//!
//! One block of 256 threads per head of a row: the row's query heads, then its key heads. The
//! block reads its head straight out of the fused q/k/v projection's output (a [`QkvAt`] layout,
//! no copy), makes the head's sum of squares exactly as `rmsnorm_rows` makes it for a row of
//! `head_dim` values (thread `t` adds the squares of values `t`, `t + 256`, ... in that order, a
//! butterfly adds the 32 lanes of each warp, the eight warp sums are added in order) and the same
//! `1 / sqrt(sum / head_dim + eps)`. Each thread then writes the outputs of its values: the
//! normalized pair `(i, i + head_dim / 2)` its value belongs to, each member
//! `round(round(x * inv) * weight)` as `rmsnorm_rows` writes it, rotated by
//! [`rope::rotate_first`](crate::rope) or `rotate_second`, the functions `rope_apply_and_store`
//! calls, with the same BF16 `cos` and `sin` from the same table. A query goes to `q_out`
//! (`[row][head][head_dim]`); a key goes to the KV cache at the row's slot, and the thread copies
//! the value at the same place of `v` beside it. So every value written has the bits the chain
//! gives it (checked bit for bit by `qk_norm_rope_equals_chain`), and the float64 bound of the
//! chain carries over: `torclm_reference::compare::bounds::rope_of_norm`.
//!
//! The rows' positions and slots are the checked [`RopeRows`] of the chain: no slot twice, each
//! position inside the table and each slot inside the cache; the kernel checks the ranges again
//! and writes nothing for a row outside them, as `rope_apply_and_store` does.

use std::sync::Arc;

use cuda_core::{CudaContext, CudaStream, DeviceBuffer, LaunchConfig1D};
use cuda_device::{DisjointSlice, SharedArray, cuda_module, kernel, launch_contract, thread, warp};
use torclm_gpu::{GpuError, KernelResources, kernel_resources};

use crate::registry::ModuleInfo;
use crate::rope::{RopeRows, rotate_first, rotate_second};
use crate::{Bf16, Strided};

/// Threads in a block: the kernel's `block = (256, 1, 1)`, kept equal by hand. Eight warps, as
/// `rmsnorm_rows`: the sum of squares must be made by the same lanes in the same order.
pub const BLOCK_THREADS: u32 = 256;

/// Warps in a block: one partial sum each in shared memory.
const WARPS: usize = BLOCK_THREADS as usize / 32;

/// This module in the [registry](crate::registry).
pub const INFO: ModuleInfo = ModuleInfo {
    name: "qk_norm_rope",
    kernels: &["qk_norm_rope_store"],
};

/// Where a token's queries, keys and values are in the rows of one buffer: row `r` of each starts
/// at `offset + r * stride` (the fused q/k/v projection's output: `stride` is its width, the
/// offsets `0`, `q width` and `q width + kv width`).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct QkvAt {
    /// Values from one token's row to the next's.
    pub stride: usize,
    /// The first query value of the first row.
    pub q: usize,
    /// The first key value of the first row.
    pub k: usize,
    /// The first value of the first row's values.
    pub v: usize,
}

impl QkvAt {
    /// The fused projection's layout: queries of `q_width`, then keys and values of `kv_width`
    /// each, side by side in every row.
    pub fn fused(q_width: usize, kv_width: usize) -> QkvAt {
        QkvAt {
            stride: q_width + 2 * kv_width,
            q: 0,
            k: q_width,
            v: q_width + kv_width,
        }
    }

    /// The queries', keys' and values' rows as [`Strided`] views.
    pub fn views(&self) -> [Strided; 3] {
        [self.q, self.k, self.v].map(|offset| Strided {
            offset,
            stride: self.stride,
        })
    }
}

#[cuda_module]
mod kernels {
    use super::*;

    /// One block per head: block `b` is head `b % (heads + kv_heads)` of row
    /// `b / (heads + kv_heads)`, a query head below `heads`, a key head from there. The head's
    /// `head_dim` values start at `q_offset` (or `k_offset`) `+ row * stride + head * head_dim` of
    /// `qkv`. The block makes the head's inverse RMS as `rmsnorm_rows` does, then thread `t` writes
    /// the outputs `t`, `t + 256`, ... of the head: the normalized and rotated value to `q_out`
    /// (a query) or to `k_cache[slot][kv_head]` with the matching value of `v` to `v_cache` (a
    /// key). A position at or past `table_positions` or a slot at or past `slot_capacity` writes
    /// nothing for the row: the CPU refuses them first, and a launch contract cannot see device
    /// memory, so the kernel checks them too.
    #[kernel]
    #[allow(clippy::too_many_arguments)]
    #[launch_contract(
        domain = 1,
        block = (256, 1, 1),
        requires = (
            qkv.len() + stride >= q_offset + rows * stride + heads * head_dim,
            qkv.len() + stride >= k_offset + rows * stride + kv_heads * head_dim,
            qkv.len() + stride >= v_offset + rows * stride + kv_heads * head_dim,
            q_weight.len() >= head_dim,
            k_weight.len() >= head_dim,
            table.len() >= table_positions * head_dim,
            q_out.len() >= rows * heads * head_dim,
            k_cache.len() >= slot_capacity * kv_heads * head_dim,
            v_cache.len() >= slot_capacity * kv_heads * head_dim
        )
    )]
    pub fn qk_norm_rope_store(
        qkv: &[Bf16],
        q_weight: &[Bf16],
        k_weight: &[Bf16],
        positions: &[u32],
        slots: &[u32],
        table: &[Bf16],
        rows: u64,
        heads: u64,
        kv_heads: u64,
        head_dim: u64,
        table_positions: u64,
        slot_capacity: u64,
        stride: u64,
        q_offset: u64,
        k_offset: u64,
        v_offset: u64,
        eps: f32,
        mut q_out: DisjointSlice<Bf16>,
        mut k_cache: DisjointSlice<Bf16>,
        mut v_cache: DisjointSlice<Bf16>,
    ) {
        /// One partial sum per warp.
        static mut WARP_SUMS: SharedArray<f32, WARPS> = SharedArray::UNINIT;

        let per_row = heads + kv_heads;
        let block = thread::blockIdx_x() as u64;
        // Every early return below depends on the block only, so the barrier is reached by all
        // threads of a block that gets there.
        if per_row == 0 || block >= rows * per_row {
            return;
        }
        let row = (block / per_row) as usize;
        if row >= positions.len() || row >= slots.len() {
            return;
        }
        // SAFETY: row < positions.len() and row < slots.len(), checked just above.
        let (position, slot) = unsafe {
            (
                u64::from(*positions.get_unchecked(row)),
                u64::from(*slots.get_unchecked(row)),
            )
        };
        if position >= table_positions || slot >= slot_capacity {
            return;
        }
        let (position, slot) = (position as usize, slot as usize);
        let head_in_row = block % per_row;
        let is_query = head_in_row < heads;
        let (head, offset) = if is_query {
            (head_in_row as usize, q_offset)
        } else {
            ((head_in_row - heads) as usize, k_offset)
        };
        let weight = if is_query { q_weight } else { k_weight };
        let tid = thread::threadIdx_x() as usize;
        let width = head_dim as usize;
        let half = width / 2;
        let base = (offset + row as u64 * stride) as usize + head * width;

        // The sum of squares: `rmsnorm_rows`' loop, lanes and order.
        let mut acc = 0.0f32;
        let mut j = tid;
        while j < width {
            // SAFETY: row < rows and head < heads (or kv_heads), so base + j < offset +
            // (rows - 1) stride + heads (or kv_heads) * head_dim <= qkv.len() (launch contract).
            let v = unsafe { qkv.get_unchecked(base + j) }.to_f32();
            acc += v * v;
            j += BLOCK_THREADS as usize;
        }
        let warp_sum = warp::reduce_sum_f32(acc);
        if warp::lane_id() == 0 {
            // SAFETY: tid < 256 (the exact block of the launch contract), so tid / 32 < WARPS; one
            // lane per warp writes its own slot, and the barrier below orders it before any read.
            unsafe { WARP_SUMS[tid / 32] = warp_sum };
        }
        thread::sync_threads();
        let mut total = 0.0f32;
        let mut w = 0usize;
        while w < WARPS {
            // SAFETY: w < WARPS; every slot was written before the barrier, and none is written after.
            total += unsafe { WARP_SUMS[w] };
            w += 1;
        }
        let inv = 1.0 / (total / width as f32 + eps).sqrt();

        let mut j = tid;
        while j < width {
            // Output `j` is the first member of pair `i` below `half`, the second from there.
            let i = if j < half { j } else { j - half };
            // SAFETY: i + half < width, so both reads are inside the head (as for the sum above)
            // and inside the weight (width <= weight.len(), launch contract).
            let (a, b) = unsafe {
                (
                    normalized(qkv.get_unchecked(base + i), weight.get_unchecked(i), inv),
                    normalized(
                        qkv.get_unchecked(base + i + half),
                        weight.get_unchecked(i + half),
                        inv,
                    ),
                )
            };
            // SAFETY: position < table_positions and i < half, so the cos entry and the sin entry
            // `half` further are inside the position's row of the table (launch contract).
            let (cos, sin) = unsafe {
                (
                    table.get_unchecked(position * width + i).to_f32(),
                    table.get_unchecked(position * width + half + i).to_f32(),
                )
            };
            let rotated = if j < half {
                rotate_first(a, b, cos, sin)
            } else {
                rotate_second(a, b, cos, sin)
            };
            if is_query {
                // SAFETY: row < rows and head < heads, so the index is below rows * heads *
                // head_dim <= q_out.len() (launch contract); one block per (row, head) and one
                // thread per j: this thread alone writes it.
                unsafe {
                    *q_out.get_unchecked_mut((row * heads as usize + head) * width + j) = rotated
                };
            } else {
                let to = (slot * kv_heads as usize + head) * width + j;
                let v_from = (v_offset + row as u64 * stride) as usize + head * width + j;
                // SAFETY: slot < slot_capacity and head < kv_heads, so `to` is below
                // slot_capacity * kv_heads * head_dim <= both caches' lengths; v_from is inside
                // the row's values (launch contract, as for the sum above). The rows of a launch
                // have distinct slots (`RopeRows`), so only this thread writes these two values.
                unsafe {
                    *k_cache.get_unchecked_mut(to) = rotated;
                    *v_cache.get_unchecked_mut(to) = *qkv.get_unchecked(v_from);
                }
            }
            j += BLOCK_THREADS as usize;
        }
    }

    /// `round(round(x * inv) * weight)` as `rmsnorm_rows` writes it, returned as FP32 (the BF16
    /// value `rope_apply_and_store` reads back).
    #[inline(always)]
    fn normalized(x: &Bf16, weight: &Bf16, inv: f32) -> f32 {
        let n = Bf16::from_f32(x.to_f32() * inv).to_f32();
        Bf16::from_f32(n * weight.to_f32()).to_f32()
    }
}

/// The fused per-head norm, RoPE and KV store, loaded on a device.
pub struct QkNormRopeKernels {
    module: kernels::LoadedModule,
}

impl QkNormRopeKernels {
    /// Loads the kernels compiled into this program (`cargo oxide build`, never JIT).
    pub fn load(ctx: &Arc<CudaContext>) -> Result<Self, GpuError> {
        // SAFETY: the module is this crate's own `#[cuda_module]`, and the artifact that
        // `cargo oxide build` embeds is compiled from exactly this source.
        let module = unsafe { kernels::load(ctx) }.map_err(|e| GpuError::KernelModule {
            detail: e.to_string(),
        })?;
        Ok(Self { module })
    }

    /// Normalizes each of the `heads` query heads (by `q_weight`) and `kv_heads` key heads (by
    /// `k_weight`, both `head_dim` values) of `rows` tokens read from `qkv` at `at`, rotates them
    /// by the rows' positions, writes the queries to `q_out` (`[row][head][head_dim]`) and the
    /// keys, with the values unchanged, to the caches at the rows' slots
    /// (`[slot][kv_head][head_dim]`). `rope_rows` and `table` are those of
    /// [`RopeKernels::apply_and_store`](crate::rope::RopeKernels::apply_and_store), and each
    /// written value has the bits that `rmsnorm_strided` twice and then `apply_and_store` give it.
    /// Asynchronous: ordered on `stream`.
    ///
    /// Refused ([`GpuError::KernelLaunch`]) when `head_dim` is zero or odd, `heads` or `kv_heads`
    /// is zero, `eps` is negative or not finite, `rope_rows` does not hold `rows` rows, a view of
    /// `at` would run into the next row, a size overflows, the grid would be too large, or a
    /// buffer is shorter than the sizes above need.
    #[allow(clippy::too_many_arguments)]
    pub fn norm_rope_and_store(
        &self,
        stream: &CudaStream,
        (qkv, at): (&DeviceBuffer<Bf16>, QkvAt),
        (q_weight, k_weight): (&DeviceBuffer<Bf16>, &DeviceBuffer<Bf16>),
        rope_rows: &RopeRows,
        table: &DeviceBuffer<Bf16>,
        rows: usize,
        (heads, kv_heads, head_dim): (usize, usize, usize),
        eps: f32,
        q_out: &mut DeviceBuffer<Bf16>,
        k_cache: &mut DeviceBuffer<Bf16>,
        v_cache: &mut DeviceBuffer<Bf16>,
    ) -> Result<(), GpuError> {
        let launch_error = |detail: String| GpuError::KernelLaunch {
            kernel: "qk_norm_rope_store",
            detail,
        };
        if head_dim == 0 || !head_dim.is_multiple_of(2) || heads == 0 || kv_heads == 0 {
            return Err(launch_error(format!(
                "heads {heads}, kv_heads {kv_heads}, head_dim {head_dim}: all must be positive and head_dim even"
            )));
        }
        if !(eps.is_finite() && eps >= 0.0) {
            return Err(launch_error(format!(
                "eps {eps} is not a finite value >= 0"
            )));
        }
        if rope_rows.len() != rows {
            return Err(launch_error(format!(
                "{} RoPE rows for {rows} rows",
                rope_rows.len()
            )));
        }
        let (table_positions, slot_capacity) =
            (rope_rows.table_positions(), rope_rows.slot_capacity());
        let size = |a: usize, b: usize, c: usize| {
            a.checked_mul(b)
                .and_then(|x| x.checked_mul(c))
                .ok_or_else(|| launch_error(format!("{a} x {b} x {c} overflows")))
        };
        let (q_width, kv_width) = (size(heads, head_dim, 1)?, size(kv_heads, head_dim, 1)?);
        let mut need_qkv = 0;
        for (view, width) in at.views().into_iter().zip([q_width, kv_width, kv_width]) {
            view.check(width).map_err(launch_error)?;
            let need = view
                .needed(rows, width)
                .ok_or_else(|| launch_error(format!("{rows} rows at {at:?} overflow")))?;
            need_qkv = need_qkv.max(need);
        }
        let need_cache = size(slot_capacity, kv_heads, head_dim)?;
        for (what, have, need) in [
            ("qkv", qkv.len(), need_qkv),
            ("q_weight", q_weight.len(), head_dim),
            ("k_weight", k_weight.len(), head_dim),
            ("q_out", q_out.len(), size(rows, heads, head_dim)?),
            ("k_cache", k_cache.len(), need_cache),
            ("v_cache", v_cache.len(), need_cache),
            ("table", table.len(), size(table_positions, head_dim, 1)?),
        ] {
            if have < need {
                return Err(launch_error(format!(
                    "{what} holds {have} values, {need} are needed"
                )));
            }
        }
        let heads_total = size(rows, heads + kv_heads, 1)?;
        let blocks = u32::try_from(heads_total)
            .map_err(|_| launch_error(format!("{heads_total} heads do not fit one grid")))?;
        if blocks == 0 {
            return Ok(());
        }
        let config = LaunchConfig1D::new(blocks, BLOCK_THREADS, 0);
        let prepared = self
            .module
            .prepare_qk_norm_rope_store(config)
            .map_err(|e| launch_error(e.to_string()))?;
        crate::launches::record();
        self.module
            .qk_norm_rope_store(
                stream,
                &prepared,
                qkv,
                q_weight,
                k_weight,
                rope_rows.positions(),
                rope_rows.slots(),
                table,
                rows as u64,
                heads as u64,
                kv_heads as u64,
                head_dim as u64,
                table_positions as u64,
                slot_capacity as u64,
                at.stride as u64,
                at.q as u64,
                at.k as u64,
                at.v as u64,
                eps,
                q_out,
                k_cache,
                v_cache,
            )
            .map_err(|e| launch_error(e.to_string()))
    }

    /// The registers, local memory and shared memory of each kernel, as [`INFO`].
    pub fn resources(&self) -> Result<Vec<(&'static str, KernelResources)>, GpuError> {
        INFO.kernels
            .iter()
            .copied()
            .map(|name| Ok((name, kernel_resources(self.module.as_cuda_module(), name)?)))
            .collect()
    }
}
