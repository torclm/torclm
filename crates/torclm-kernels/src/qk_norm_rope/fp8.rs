//! The store into an FP8 pool (0.4.0): `qk_norm_rope_store_fp8` computes what
//! `qk_norm_rope_store` computes, the queries written the same way, and stores each key head and
//! value head as the FP8 row [`kv_fp8`](crate::kv_fp8) makes of it: the BF16 row the BF16 store
//! would write, quantized with its own scale (`amax / 448`, codes `cvt.rn.satfinite.e4m3` of
//! `x / s`). Each stored row's codes and scale are therefore `kv_fp8_quantize`'s of the BF16
//! store's row, bit for bit (`qk_norm_rope_store_fp8_equals_quantized_bf16`).
//!
//! The warp of a key head holds its 128 rotated values four a lane, values `l`, `l + 32`, `l + 64`
//! and `l + 96`, and the matching four values of `v`; the row's largest magnitude is the warp's
//! (a butterfly of maxima), lane 0 writes the two scales, and each lane its eight codes.

use std::sync::Arc;

use cuda_core::{CudaContext, CudaStream, DeviceBuffer, LaunchConfig1D};
use cuda_device::{
    DisjointSlice, cuda_module, kernel, launch_contract, programmatic_dependent_launch, thread,
    warp,
};
use torclm_gpu::GpuError;

use super::{
    BLOCK_THREADS, HEADS_PER_BLOCK, LANE_PAIRS, QkNormRopeKernels, QkvAt, StoreLens, check_store,
    normalized,
};
use crate::Bf16;
use crate::attention::HEAD_DIM;
use crate::kv_fp8::{KvFp8Mut, encode_pair, magnitude, row_scale, warp_max};
use crate::rope::{RopeRows, rotate_first, rotate_second};

/// The largest magnitude of a lane's four values, from 0 (the CPU rounding's fold).
#[inline(always)]
fn lane_max(v: [f32; 4]) -> f32 {
    let (a, b, c, d) = (
        magnitude(v[0]),
        magnitude(v[1]),
        magnitude(v[2]),
        magnitude(v[3]),
    );
    let mut m = 0.0f32;
    if a > m {
        m = a;
    }
    if b > m {
        m = b;
    }
    if c > m {
        m = c;
    }
    if d > m {
        m = d;
    }
    m
}

#[cuda_module]
mod kernels {
    use super::*;

    /// `qk_norm_rope_store`'s warp per head, with the keys and values stored as FP8 rows: warp
    /// `w` of block `b` is head `h = (8 b + w) % (heads + kv_heads)` of row
    /// `(8 b + w) / (heads + kv_heads)`. A query head is normalized, rotated and written to
    /// `q_out` as there. A key head's lane `l` keeps its four rotated values (`l`, `l + 64`,
    /// `l + 32`, `l + 96`, in that order) and the four values of `v` at the same places; the
    /// warp takes each row's largest magnitude, and the lane writes the eight codes to
    /// `k_codes` and `v_codes` at `[slot][kv_head][place]`, lane 0 the two scales to
    /// `k_scales` and `v_scales` at `[slot][kv_head]`. A position at or past `table_positions`
    /// or a slot at or past `slot_capacity` writes nothing for the row.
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
            k_codes.len() >= slot_capacity * kv_heads * 128,
            v_codes.len() >= slot_capacity * kv_heads * 128,
            k_scales.len() >= slot_capacity * kv_heads,
            v_scales.len() >= slot_capacity * kv_heads
        )
    )]
    pub fn qk_norm_rope_store_fp8(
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
        mut k_codes: DisjointSlice<u8>,
        mut k_scales: DisjointSlice<f32>,
        mut v_codes: DisjointSlice<u8>,
        mut v_scales: DisjointSlice<f32>,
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
            &mut k_codes,
            &mut k_scales,
            &mut v_codes,
            &mut v_scales,
        );
    }

    /// `qk_norm_rope_store_fp8` launched with programmatic dependent launch: the same body.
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
            k_codes.len() >= slot_capacity * kv_heads * 128,
            v_codes.len() >= slot_capacity * kv_heads * 128,
            k_scales.len() >= slot_capacity * kv_heads,
            v_scales.len() >= slot_capacity * kv_heads
        )
    )]
    #[programmatic_dependent_launch]
    pub fn qk_norm_rope_store_fp8_pdl(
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
        mut k_codes: DisjointSlice<u8>,
        mut k_scales: DisjointSlice<f32>,
        mut v_codes: DisjointSlice<u8>,
        mut v_scales: DisjointSlice<f32>,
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
            &mut k_codes,
            &mut k_scales,
            &mut v_codes,
            &mut v_scales,
        );
    }

    /// The body of `qk_norm_rope_store_fp8` and its twin: waits first ([PDL contract](crate::pdl)), lets the kernel after it start once the head's norm is made.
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
        k_codes: &mut DisjointSlice<u8>,
        k_scales: &mut DisjointSlice<f32>,
        v_codes: &mut DisjointSlice<u8>,
        v_scales: &mut DisjointSlice<f32>,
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

        // SAFETY: as in `qk_norm_rope_store`: base + 127 is inside the row's head (launch
        // contract).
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

        // A key head's rotated values and the values beside them: [l, l + 64, l + 32, l + 96].
        let mut k = [0.0f32; 4];
        let mut v = [0.0f32; 4];
        let mut e = 0usize;
        while e < LANE_PAIRS {
            crate::pdl::unroll!();
            let i = lane + 32 * e;
            // SAFETY: as in `qk_norm_rope_store`: i + 64 < 128 <= weight.len(), and the cos
            // and sin entries are inside the position's row of the table (launch contract).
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
                // SAFETY: as in `qk_norm_rope_store`: to + 64 < rows * heads * 128 <=
                // q_out.len(), and this lane alone writes these two values.
                unsafe {
                    *q_out.get_unchecked_mut(to) = first;
                    *q_out.get_unchecked_mut(to + 64) = second;
                }
            } else {
                let v_from = (v_offset + row as u64 * stride) as usize + head * HEAD_DIM + i;
                k[2 * e] = first.to_f32();
                k[2 * e + 1] = second.to_f32();
                // SAFETY: v_from + 64 is inside the row's values (launch contract).
                unsafe {
                    v[2 * e] = qkv.get_unchecked(v_from).to_f32();
                    v[2 * e + 1] = qkv.get_unchecked(v_from + 64).to_f32();
                }
            }
            e += 1;
        }
        // `is_query` is the warp's: the whole warp stores the row, or none of it does.
        if !is_query {
            let at = slot * kv_heads as usize + head;
            let (k_scale, v_scale) = (
                row_scale(warp_max(lane_max(k))),
                row_scale(warp_max(lane_max(v))),
            );
            let pairs = [
                (
                    encode_pair(k[0], k[1], k_scale),
                    encode_pair(k[2], k[3], k_scale),
                ),
                (
                    encode_pair(v[0], v[1], v_scale),
                    encode_pair(v[2], v[3], v_scale),
                ),
            ];
            let to = at * HEAD_DIM + lane;
            // SAFETY: slot < slot_capacity and head < kv_heads, so at < slot_capacity *
            // kv_heads <= both scales' lengths and to + 96 < (at + 1) * 128 <= both codes'
            // lengths (launch contract). The rows of a launch have distinct slots (`RopeRows`):
            // only this lane writes these codes, only lane 0 of this warp these scales.
            unsafe {
                *k_codes.get_unchecked_mut(to) = pairs[0].0 as u8;
                *k_codes.get_unchecked_mut(to + 64) = (pairs[0].0 >> 8) as u8;
                *k_codes.get_unchecked_mut(to + 32) = pairs[0].1 as u8;
                *k_codes.get_unchecked_mut(to + 96) = (pairs[0].1 >> 8) as u8;
                *v_codes.get_unchecked_mut(to) = pairs[1].0 as u8;
                *v_codes.get_unchecked_mut(to + 64) = (pairs[1].0 >> 8) as u8;
                *v_codes.get_unchecked_mut(to + 32) = pairs[1].1 as u8;
                *v_codes.get_unchecked_mut(to + 96) = (pairs[1].1 >> 8) as u8;
                if lane == 0 {
                    *k_scales.get_unchecked_mut(at) = k_scale;
                    *v_scales.get_unchecked_mut(at) = v_scale;
                }
            }
        }
    }
}

/// The FP8 store's module, loaded on a device.
pub(super) struct Fp8Module {
    module: kernels::LoadedModule,
}

impl Fp8Module {
    /// Loads the kernel compiled into this program (`cargo oxide build`, never JIT).
    pub(super) fn load(ctx: &Arc<CudaContext>) -> Result<Self, GpuError> {
        // SAFETY: the module is this crate's own `#[cuda_module]`, and the artifact that
        // `cargo oxide build` embeds is compiled from exactly this source.
        let module = unsafe { kernels::load(ctx) }.map_err(|e| GpuError::KernelModule {
            detail: e.to_string(),
        })?;
        Ok(Self { module })
    }
}

impl QkNormRopeKernels {
    /// [`norm_rope_and_store`](QkNormRopeKernels::norm_rope_and_store) into an FP8 pool: the
    /// queries are written as there, and each key head and value head is stored at its row's
    /// slot as the codes and scale of the BF16 row that call would store. Asynchronous: ordered on
    /// `stream`.
    ///
    /// Refused ([`GpuError::KernelLaunch`]), with nothing launched, as `norm_rope_and_store`
    /// refuses, and when the pool is not one of `rope_rows`' slot capacity
    /// ([`KvFp8Mut::check`]: codes of exactly `slots · kv_heads · 128` bytes on a 16-byte
    /// boundary, scales of exactly `slots · kv_heads` values).
    #[allow(clippy::too_many_arguments)]
    pub fn norm_rope_and_store_fp8(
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
        cache: KvFp8Mut<'_>,
    ) -> Result<(), GpuError> {
        const KERNEL: &str = "qk_norm_rope_store_fp8";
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
        cache
            .check(rope_rows.slot_capacity(), kv_heads)
            .map_err(launch_error)?;
        if blocks == 0 {
            return Ok(());
        }
        let (table_positions, slot_capacity) =
            (rope_rows.table_positions(), rope_rows.slot_capacity());
        let module = &self.fp8.module;
        let config = LaunchConfig1D::new(blocks, BLOCK_THREADS, 0);
        crate::pdl::launch_entry!(
            module,
            self.pdl,
            config,
            launch_error,
            [prepare_qk_norm_rope_store_fp8, qk_norm_rope_store_fp8],
            [
                prepare_qk_norm_rope_store_fp8_pdl,
                qk_norm_rope_store_fp8_pdl
            ],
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
                cache.k,
                cache.k_scales,
                cache.v,
                cache.v_scales,
            )
        )
    }
}
