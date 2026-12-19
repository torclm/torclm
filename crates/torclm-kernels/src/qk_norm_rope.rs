//! The per-head RMSNorm of the queries and keys, their rotary position embedding and the write of
//! keys and values into the KV cache, in one launch: the chain `rmsnorm_rows` (queries),
//! `rmsnorm_rows` (keys), `rope_apply_and_store`, fused, with the same arithmetic in the same order.
//!
//! One warp per head of a row (the row's query heads, then its key heads), eight heads a block of
//! 256 threads. The warp reads its head's 128 values straight out of the fused q/k/v projection's
//! output (a [`QkvAt`] layout, no copy): lane `l` holds values `l`, `l + 32`, `l + 64` and
//! `l + 96`, so its four squares are what lane `l` of warps 0 to 3 of `rmsnorm_rows` holds for a
//! row of 128. The warp adds each of the four by the butterfly `rmsnorm_rows` uses
//! (`warp::reduce_sum_f32`, the same lanes, the same order), then the four sums in order from
//! zero, as `rmsnorm_rows` adds its warp sums (its warps 4 to 7 hold only zeros, and adding a
//! zero to a sum of squares changes no bit). The inverse is the same `1 / sqrt(sum / 128 + eps)`.
//! Each member of the lane's two RoPE pairs, `(l, l + 64)` and `(l + 32, l + 96)`, is then
//! normalized as `rmsnorm_rows` writes it, `round(round(x * inv) * weight)`, and the pair is
//! rotated by [`rope::rotate_first`](crate::rope) and `rotate_second`, the functions
//! `rope_apply_and_store` calls, with the same BF16 `cos` and `sin` from the same table. A query
//! goes to `q_out` (`[row][head][128]`); a key goes to the KV cache at the row's slot, and the lane
//! copies the values at the same places of `v` beside it. So every value written has the bits the
//! chain gives it (checked bit for bit by `qk_norm_rope_equals_chain`), and the float64 bound of
//! the chain carries over: `torclm_reference::compare::bounds::rope_of_norm`. No shared memory and
//! no barrier: the head is the warp's alone, and both members of each pair are in one lane.
//!
//! The head size is 128, as for the attention kernels ([`HEAD_DIM`]); another is refused.
//!
//! The rows' positions and slots are the checked [`RopeRows`] of the chain: no slot twice, each
//! position inside the table and each slot inside the cache; the kernel checks the ranges again
//! and writes nothing for a row outside them, as `rope_apply_and_store` does.

use std::sync::Arc;

use cuda_core::{CudaContext, CudaStream, DeviceBuffer, LaunchConfig1D};
use cuda_device::{
    DisjointSlice, cuda_module, kernel, launch_contract, programmatic_dependent_launch, thread,
    warp,
};
use torclm_gpu::{GpuError, KernelResources, kernel_resources};

use crate::attention::HEAD_DIM;
use crate::registry::ModuleInfo;
use crate::rope::{RopeRows, rotate_first, rotate_second};
use crate::{Bf16, Strided};

mod fp8;

/// Threads in a block: the kernel's `block = (256, 1, 1)`, kept equal by hand. Eight warps, one
/// head each.
pub const BLOCK_THREADS: u32 = 256;

/// Heads a block: one a warp.
const HEADS_PER_BLOCK: usize = BLOCK_THREADS as usize / 32;

/// Pairs a lane rotates: `(l, l + 64)` and `(l + 32, l + 96)`.
const LANE_PAIRS: usize = HEAD_DIM / 64;

/// This module in the [registry](crate::registry).
pub const INFO: ModuleInfo = ModuleInfo {
    name: "qk_norm_rope",
    kernels: &[
        "qk_norm_rope_store",
        "qk_norm_rope_store_fp8",
        "qk_norm_rope_store_pdl",
        "qk_norm_rope_store_fp8_pdl",
    ],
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

    /// One warp per head: warp `w` of block `b` is head `h = (8 b + w) % (heads + kv_heads)` of
    /// row `(8 b + w) / (heads + kv_heads)`, a query head below `heads`, a key head from there.
    /// The head's 128 values start at `q_offset` (or `k_offset`) `+ row * stride + head * 128` of
    /// `qkv`; lane `l` reads values `l + 32 e`, `e < 4`, makes the head's inverse RMS as the module
    /// doc says, and writes the outputs of the same four places: the normalized and rotated value
    /// to `q_out` (a query) or to `k_cache[slot][kv_head]` with the matching value of `v` to
    /// `v_cache` (a key). A position at or past `table_positions` or a slot at or past
    /// `slot_capacity` writes nothing for the row: the CPU refuses them first, and a launch
    /// contract cannot see device memory, so the kernel checks them too.
    #[kernel]
    #[allow(clippy::too_many_arguments)]
    #[launch_contract(
        domain = 1,
        block = (256, 1, 1),
        requires = (
            qkv.len() + stride >= q_offset + rows * stride + heads * 128,
            qkv.len() + stride >= k_offset + rows * stride + kv_heads * 128,
            qkv.len() + stride >= v_offset + rows * stride + kv_heads * 128,
            q_weight.len() >= 128,
            k_weight.len() >= 128,
            table.len() >= table_positions * 128,
            q_out.len() >= rows * heads * 128,
            k_cache.len() >= slot_capacity * kv_heads * 128,
            v_cache.len() >= slot_capacity * kv_heads * 128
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
        store_body(
            qkv,
            q_weight,
            k_weight,
            positions,
            slots,
            table,
            rows,
            heads,
            kv_heads,
            table_positions,
            slot_capacity,
            stride,
            q_offset,
            k_offset,
            v_offset,
            eps,
            &mut q_out,
            &mut k_cache,
            &mut v_cache,
        );
    }

    /// `qk_norm_rope_store` launched with programmatic dependent launch: the same body.
    #[kernel]
    #[allow(clippy::too_many_arguments)]
    #[launch_contract(
        domain = 1,
        block = (256, 1, 1),
        requires = (
            qkv.len() + stride >= q_offset + rows * stride + heads * 128,
            qkv.len() + stride >= k_offset + rows * stride + kv_heads * 128,
            qkv.len() + stride >= v_offset + rows * stride + kv_heads * 128,
            q_weight.len() >= 128,
            k_weight.len() >= 128,
            table.len() >= table_positions * 128,
            q_out.len() >= rows * heads * 128,
            k_cache.len() >= slot_capacity * kv_heads * 128,
            v_cache.len() >= slot_capacity * kv_heads * 128
        )
    )]
    #[programmatic_dependent_launch]
    pub fn qk_norm_rope_store_pdl(
        qkv: &[Bf16],
        q_weight: &[Bf16],
        k_weight: &[Bf16],
        positions: &[u32],
        slots: &[u32],
        table: &[Bf16],
        rows: u64,
        heads: u64,
        kv_heads: u64,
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
        store_body(
            qkv,
            q_weight,
            k_weight,
            positions,
            slots,
            table,
            rows,
            heads,
            kv_heads,
            table_positions,
            slot_capacity,
            stride,
            q_offset,
            k_offset,
            v_offset,
            eps,
            &mut q_out,
            &mut k_cache,
            &mut v_cache,
        );
    }

    /// The body of `qk_norm_rope_store` and its twin: waits first ([PDL contract](crate::pdl)), lets the kernel after it start once the head's norm is made.
    #[inline(always)]
    #[allow(clippy::too_many_arguments)]
    fn store_body(
        qkv: &[Bf16],
        q_weight: &[Bf16],
        k_weight: &[Bf16],
        positions: &[u32],
        slots: &[u32],
        table: &[Bf16],
        rows: u64,
        heads: u64,
        kv_heads: u64,
        table_positions: u64,
        slot_capacity: u64,
        stride: u64,
        q_offset: u64,
        k_offset: u64,
        v_offset: u64,
        eps: f32,
        q_out: &mut DisjointSlice<Bf16>,
        k_cache: &mut DisjointSlice<Bf16>,
        v_cache: &mut DisjointSlice<Bf16>,
    ) {
        crate::pdl::wait();
        let per_row = heads + kv_heads;
        let tid = thread::threadIdx_x() as usize;
        let warp_head = thread::blockIdx_x() as u64 * HEADS_PER_BLOCK as u64 + (tid / 32) as u64;
        // Every return below depends on the warp only (its row and head), so a warp that reaches
        // the butterflies has all 32 lanes.
        if per_row == 0 || warp_head >= rows * per_row {
            return;
        }
        let row = (warp_head / per_row) as usize;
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
        let head_in_row = warp_head % per_row;
        let is_query = head_in_row < heads;
        let (head, offset) = if is_query {
            (head_in_row as usize, q_offset)
        } else {
            ((head_in_row - heads) as usize, k_offset)
        };
        let weight = if is_query { q_weight } else { k_weight };
        let lane = tid % 32;
        let base = (offset + row as u64 * stride) as usize + head * HEAD_DIM;

        // The four values of the lane, and their squares added as `rmsnorm_rows` adds them:
        // each of `rmsnorm_rows`' warps 0 to 3 by its butterfly, then the warp sums in order.
        // SAFETY: row < rows and head < heads (or kv_heads), so base + 127 < offset +
        // (rows - 1) stride + heads (or kv_heads) * 128 <= qkv.len() (launch contract).
        let x = unsafe {
            [
                qkv.get_unchecked(base + lane).to_f32(),
                qkv.get_unchecked(base + lane + 32).to_f32(),
                qkv.get_unchecked(base + lane + 64).to_f32(),
                qkv.get_unchecked(base + lane + 96).to_f32(),
            ]
        };
        let s0 = warp::reduce_sum_f32(x[0] * x[0]);
        let s1 = warp::reduce_sum_f32(x[1] * x[1]);
        let s2 = warp::reduce_sum_f32(x[2] * x[2]);
        let s3 = warp::reduce_sum_f32(x[3] * x[3]);
        let total = 0.0f32 + s0 + s1 + s2 + s3;
        let inv = 1.0 / (total / HEAD_DIM as f32 + eps).sqrt();
        crate::pdl::trigger(crate::pdl::TRIGGER_ATTENTION);

        let mut e = 0usize;
        // Unrolled, so `x` stays in registers (indexed by a constant in each copy).
        while e < LANE_PAIRS {
            crate::pdl::unroll!();
            // Pair `i = lane + 32 e`: values `i` (x[e]) and `i + 64` (x[e + 2]).
            let i = lane + 32 * e;
            // SAFETY: i + 64 < 128 <= weight.len() (launch contract); position < table_positions
            // and i < 64, so the cos entry and the sin entry 64 further are inside the position's
            // row of the table (launch contract).
            let (a, b, cos, sin) = unsafe {
                (
                    normalized(x[e], weight.get_unchecked(i), inv),
                    normalized(x[e + 2], weight.get_unchecked(i + 64), inv),
                    table.get_unchecked(position * HEAD_DIM + i).to_f32(),
                    table.get_unchecked(position * HEAD_DIM + 64 + i).to_f32(),
                )
            };
            let (first, second) = (rotate_first(a, b, cos, sin), rotate_second(a, b, cos, sin));
            if is_query {
                let to = (row * heads as usize + head) * HEAD_DIM + i;
                // SAFETY: row < rows and head < heads, so to + 64 < rows * heads * 128 <=
                // q_out.len() (launch contract); one warp per (row, head) and one lane per i:
                // this lane alone writes these two values.
                unsafe {
                    *q_out.get_unchecked_mut(to) = first;
                    *q_out.get_unchecked_mut(to + 64) = second;
                }
            } else {
                let to = (slot * kv_heads as usize + head) * HEAD_DIM + i;
                let v_from = (v_offset + row as u64 * stride) as usize + head * HEAD_DIM + i;
                // SAFETY: slot < slot_capacity and head < kv_heads, so to + 64 is below
                // slot_capacity * kv_heads * 128 <= both caches' lengths; v_from + 64 is inside
                // the row's values (launch contract, as for the reads above). The rows of a launch
                // have distinct slots (`RopeRows`), so only this lane writes these values.
                unsafe {
                    *k_cache.get_unchecked_mut(to) = first;
                    *k_cache.get_unchecked_mut(to + 64) = second;
                    *v_cache.get_unchecked_mut(to) = *qkv.get_unchecked(v_from);
                    *v_cache.get_unchecked_mut(to + 64) = *qkv.get_unchecked(v_from + 64);
                }
            }
            e += 1;
        }
    }
}

/// `round(round(x * inv) * weight)` as `rmsnorm_rows` writes it, returned as FP32 (the BF16 value
/// `rope_apply_and_store` reads back). Shared with the FP8 store ([`fp8`]).
#[inline(always)]
fn normalized(x: f32, weight: &Bf16, inv: f32) -> f32 {
    let n = Bf16::from_f32(x * inv).to_f32();
    Bf16::from_f32(n * weight.to_f32()).to_f32()
}

/// The lengths, in values, of the buffers a store reads and the queries' output: what
/// [`check_store`] checks besides the cache, whose type differs between the two stores.
#[derive(Debug, Clone, Copy)]
struct StoreLens {
    qkv: usize,
    norm_weights: (usize, usize),
    table: usize,
    q_out: usize,
}

/// Checks a store's launch, everything but the cache, for `kernel`, and returns its blocks (zero
/// for no row). Refused ([`GpuError::KernelLaunch`]) when `head_dim` is not 128, `heads` or
/// `kv_heads` is zero, `eps` is negative or not finite, `rope_rows` does not hold `rows` rows, a
/// view of `at` would run into the next row, a size overflows, the grid would be too large, or a
/// buffer is shorter than the sizes need.
fn check_store(
    kernel: &'static str,
    lens: StoreLens,
    at: QkvAt,
    rope_rows: &RopeRows,
    rows: usize,
    (heads, kv_heads, head_dim): (usize, usize, usize),
    eps: f32,
) -> Result<u32, GpuError> {
    let launch_error = |detail: String| GpuError::KernelLaunch { kernel, detail };
    if head_dim != HEAD_DIM || heads == 0 || kv_heads == 0 {
        return Err(launch_error(format!(
            "heads {heads}, kv_heads {kv_heads}, head_dim {head_dim}: the heads must be \
             positive and head_dim {HEAD_DIM}"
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
    let table_positions = rope_rows.table_positions();
    for (what, have, need) in [
        ("qkv", lens.qkv, need_qkv),
        ("q_weight", lens.norm_weights.0, head_dim),
        ("k_weight", lens.norm_weights.1, head_dim),
        ("q_out", lens.q_out, size(rows, heads, head_dim)?),
        ("table", lens.table, size(table_positions, head_dim, 1)?),
    ] {
        if have < need {
            return Err(launch_error(format!(
                "{what} holds {have} values, {need} are needed"
            )));
        }
    }
    let heads_total = size(rows, heads + kv_heads, 1)?;
    u32::try_from(heads_total.div_ceil(HEADS_PER_BLOCK))
        .map_err(|_| launch_error(format!("{heads_total} heads do not fit one grid")))
}

/// The fused per-head norm, RoPE and KV store, loaded on a device: into a BF16 pool, and into an
/// FP8 one ([`QkNormRopeKernels::norm_rope_and_store_fp8`]).
pub struct QkNormRopeKernels {
    module: kernels::LoadedModule,
    fp8: fp8::Fp8Module,
    pdl: bool,
}

impl QkNormRopeKernels {
    /// Loads the kernels compiled into this program (`cargo oxide build`, never JIT).
    pub fn load(ctx: &Arc<CudaContext>) -> Result<Self, GpuError> {
        // SAFETY: the module is this crate's own `#[cuda_module]`, and the artifact that
        // `cargo oxide build` embeds is compiled from exactly this source.
        let module = unsafe { kernels::load(ctx) }.map_err(|e| GpuError::KernelModule {
            detail: e.to_string(),
        })?;
        Ok(Self {
            module,
            fp8: fp8::Fp8Module::load(ctx)?,
            pdl: false,
        })
    }

    /// Launches the PDL entries (`qk_norm_rope_store_pdl`, `qk_norm_rope_store_fp8_pdl`) from now on when `on`, the plain ones when off (the
    /// default).
    pub fn set_pdl(&mut self, on: bool) {
        self.pdl = on;
    }

    /// Normalizes each of the `heads` query heads (by `q_weight`) and `kv_heads` key heads (by
    /// `k_weight`, both `head_dim` values, which must be [`HEAD_DIM`]) of `rows` tokens read from `qkv` at `at`, rotates them
    /// by the rows' positions, writes the queries to `q_out` (`[row][head][head_dim]`) and the
    /// keys, with the values unchanged, to the caches at the rows' slots
    /// (`[slot][kv_head][head_dim]`). `rope_rows` and `table` are those of
    /// [`RopeKernels::apply_and_store`](crate::rope::RopeKernels::apply_and_store), and each
    /// written value has the bits that `rmsnorm_strided` twice and then `apply_and_store` give it.
    /// Asynchronous: ordered on `stream`.
    ///
    /// Refused ([`GpuError::KernelLaunch`]) when `head_dim` is not 128, `heads` or `kv_heads` is
    /// zero, `eps` is negative or not finite, `rope_rows` does not hold `rows` rows, a view of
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
        const KERNEL: &str = "qk_norm_rope_store";
        let launch_error = |detail: String| GpuError::KernelLaunch {
            kernel: KERNEL,
            detail,
        };
        let lens = StoreLens {
            qkv: qkv.len(),
            norm_weights: (q_weight.len(), k_weight.len()),
            table: table.len(),
            q_out: q_out.len(),
        };
        let blocks = check_store(
            KERNEL,
            lens,
            at,
            rope_rows,
            rows,
            (heads, kv_heads, head_dim),
            eps,
        )?;
        let need_cache = rope_rows
            .slot_capacity()
            .checked_mul(kv_heads)
            .and_then(|x| x.checked_mul(head_dim))
            .ok_or_else(|| launch_error("the cache size overflows".to_string()))?;
        for (what, have) in [("k_cache", k_cache.len()), ("v_cache", v_cache.len())] {
            if have < need_cache {
                return Err(launch_error(format!(
                    "{what} holds {have} values, {need_cache} are needed"
                )));
            }
        }
        if blocks == 0 {
            return Ok(());
        }
        let (table_positions, slot_capacity) =
            (rope_rows.table_positions(), rope_rows.slot_capacity());
        let config = LaunchConfig1D::new(blocks, BLOCK_THREADS, 0);
        crate::pdl::launch_entry!(
            self.module,
            self.pdl,
            config,
            launch_error,
            [prepare_qk_norm_rope_store, qk_norm_rope_store],
            [prepare_qk_norm_rope_store_pdl, qk_norm_rope_store_pdl],
            stream,
            (
                qkv,
                q_weight,
                k_weight,
                rope_rows.positions(),
                rope_rows.slots(),
                table,
                rows as u64,
                heads as u64,
                kv_heads as u64,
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
        )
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
