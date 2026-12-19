//! Rotary position embedding of the queries and keys, and the write of keys and values into the
//! KV cache, in one launch.
//!
//! Each new token has a position. Its query and key vectors are rotated by an angle that depends
//! on that position, pair by pair: element `i` of a head with element `i + head_dim / 2` ("rotate
//! half", not neighbours). The rotated query goes to `q_out` in the order of the batch; the
//! rotated key and the unchanged value go to the KV cache, in the token's slot of the paged pool
//! (`table[p / 16] * 16 + p % 16` of its request's block table, resolved on the CPU: see
//! [`crate::paged`]).
//!
//! The angles come from a table of `cos` and `sin` per position, built once on the CPU by
//! `torclm_reference::ops::rope_table` (through `torclm_model::rope::rope_table`, which only
//! converts it to BF16) and uploaded: the device never computes a `cos` or a
//! `sin`, so the kernel and the reference read the same BF16 values by construction.
//!
//! Rounding mirrors the model, which applies `(x * cos) + (rotate_half(x) * sin)` on BF16
//! tensors: each product is rounded to BF16, then their sum is rounded to BF16, three roundings.
//! The kernel equals the float64 reference bit for bit, for this reason:
//!
//! - A product of two BF16 values (8 significant bits each) has at most 16 significant bits, so
//!   it is exact in FP32 (24); its rounding to BF16 is then the same in FP32 and in float64.
//! - The sum of two BF16 values whose exponents differ by at most 16 fits in FP32 exactly, so
//!   FP32 and float64 hold the same number and round it to BF16 identically.
//! - With a larger gap the FP32 sum is rounded first, then to BF16: a double rounding. It is
//!   innocuous here because the FP32 precision (24 bits) is at least twice the BF16 precision
//!   plus one (`24 >= 2 * 8 + 1`): the first rounding cannot move a value across a BF16
//!   rounding boundary or onto a tie (Figueroa, "When is double rounding innocuous?", 1995).
//!
//! Caveat: this assumes normal FP32 products. An FP32 subnormal product, or a lowering of the
//! multiply that flushes subnormals to zero (`.ftz`), would break the first point; products of
//! real activations and table values do not reach that range (below about 1e-38).
//!
//! Positions and slots are validated on the CPU by [`RopeRows`]: no slot twice in one launch,
//! always (two rows with one slot would write one cache slot from two threads, the property the
//! kernel's safety relies on; it holds because a block written in a step is in one table only,
//! which the batch refuses first), each position inside the angle table and each slot inside the
//! cache (except for the constructor that exists to test the kernel's own range checks). Two
//! rows of different requests may share a position: only slots must differ. The kernel checks
//! the ranges itself, as a launch contract cannot see device memory.

use std::sync::Arc;

use cuda_core::{CudaContext, CudaStream, DeviceBuffer, LaunchConfig1D};
use cuda_device::{DisjointSlice, cuda_module, kernel, launch_contract, thread};
use torclm_gpu::{
    FixedInput, GpuError, KernelResources, StagingArea, UploadBuffer, kernel_resources,
};

use crate::paged::Uploader;
use crate::registry::ModuleInfo;
use crate::{Bf16, Strided};

/// Threads in a block: the kernel's `block = (256, 1, 1)`, kept equal by hand.
pub const BLOCK_THREADS: u32 = 256;

/// This module in the [registry](crate::registry).
pub const INFO: ModuleInfo = ModuleInfo {
    name: "rope",
    kernels: &["rope_apply_and_store"],
};

#[cuda_module]
mod kernels {
    use super::*;

    /// One thread per pair `(i, i + head_dim / 2)` of one head of one row, for the `heads`
    /// query heads and then the `kv_heads` key heads of each row. A row is one token: row `r`
    /// has position `positions[r]` (its angle) and slot `slots[r]` (where its key and value go);
    /// the table holds `cos` for `i < head_dim / 2` and then `sin` for the same, per position.
    ///
    /// The thread of a query pair writes the rotated pair to `q_out[r][head]`. The thread of a
    /// key pair writes the rotated pair to `k_cache[slot][kv_head]` and copies the two values of
    /// the same pair of `v` to `v_cache[slot][kv_head]`; row `r` of `v` starts at value
    /// `v_offset + r * v_stride` (the values inside the fused q/k/v projection's output). A
    /// position at or past `table_positions` or a slot at or past `slot_capacity` writes
    /// nothing, not even the row's query: the CPU refuses them first, and a launch contract
    /// cannot see device memory, so the kernel checks them too.
    #[kernel]
    #[allow(clippy::too_many_arguments)]
    #[launch_contract(
        domain = 1,
        block = (256, 1, 1),
        requires = (
            q.len() >= rows * heads * head_dim,
            k.len() >= rows * kv_heads * head_dim,
            v.len() + v_stride >= v_offset + rows * v_stride + kv_heads * head_dim,
            table.len() >= table_positions * head_dim,
            q_out.len() >= rows * heads * head_dim,
            k_cache.len() >= slot_capacity * kv_heads * head_dim,
            v_cache.len() >= slot_capacity * kv_heads * head_dim
        )
    )]
    pub fn rope_apply_and_store(
        q: &[Bf16],
        k: &[Bf16],
        v: &[Bf16],
        positions: &[u32],
        slots: &[u32],
        table: &[Bf16],
        rows: u64,
        heads: u64,
        kv_heads: u64,
        head_dim: u64,
        table_positions: u64,
        slot_capacity: u64,
        v_stride: u64,
        v_offset: u64,
        mut q_out: DisjointSlice<Bf16>,
        mut k_cache: DisjointSlice<Bf16>,
        mut v_cache: DisjointSlice<Bf16>,
    ) {
        let (rows, heads, kv_heads, head_dim) = (
            rows as usize,
            heads as usize,
            kv_heads as usize,
            head_dim as usize,
        );
        let half = head_dim / 2;
        // Pairs per row: the query heads, then the key heads.
        let per_row = (heads + kv_heads) * half;
        if per_row == 0 {
            return;
        }
        let t = thread::index_1d().get();
        let row = t / per_row;
        if row >= rows || row >= positions.len() || row >= slots.len() {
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
        let pair = t % per_row;
        let is_query = pair < heads * half;
        // The head (of the queries or of the keys) and the pair index `i` inside it.
        let (head, i) = if is_query {
            (pair / half, pair % half)
        } else {
            ((pair - heads * half) / half, (pair - heads * half) % half)
        };

        // SAFETY: position < table_positions and i < half, so position * head_dim + i <
        // table_positions * head_dim <= table.len() (launch contract); the sin entry is `half`
        // further, still inside the position's row of `head_dim` values.
        let (cos, sin) = unsafe {
            (
                table.get_unchecked(position * head_dim + i).to_f32(),
                table.get_unchecked(position * head_dim + half + i).to_f32(),
            )
        };

        if is_query {
            let at = (row * heads + head) * head_dim + i;
            // SAFETY: row < rows and head < heads, so at + half < rows * heads * head_dim <=
            // q.len() and q_out.len() (launch contract). Only this thread reads and writes this
            // pair of `q_out`: one thread per (row, head, i).
            unsafe {
                let (a, b) = (
                    q.get_unchecked(at).to_f32(),
                    q.get_unchecked(at + half).to_f32(),
                );
                *q_out.get_unchecked_mut(at) = rotate_first(a, b, cos, sin);
                *q_out.get_unchecked_mut(at + half) = rotate_second(a, b, cos, sin);
            }
        } else {
            let from = (row * kv_heads + head) * head_dim + i;
            let v_from = v_offset as usize + row * v_stride as usize + head * head_dim + i;
            let to = (slot * kv_heads + head) * head_dim + i;
            // SAFETY: row < rows and head < kv_heads, so from + half < rows * kv_heads *
            // head_dim <= k.len(), and v_from + half < v_offset + (rows - 1) v_stride + kv_heads
            // * head_dim <= v.len(); slot < slot_capacity, so to + half <
            // slot_capacity * kv_heads * head_dim <= k_cache.len() and v_cache.len() (launch
            // contract). The rows of one launch have distinct slots (the invariant of
            // `RopeRows`, the only way the host launcher gets slots), so only this thread
            // writes these four values.
            unsafe {
                let (a, b) = (
                    k.get_unchecked(from).to_f32(),
                    k.get_unchecked(from + half).to_f32(),
                );
                *k_cache.get_unchecked_mut(to) = rotate_first(a, b, cos, sin);
                *k_cache.get_unchecked_mut(to + half) = rotate_second(a, b, cos, sin);
                *v_cache.get_unchecked_mut(to) = *v.get_unchecked(v_from);
                *v_cache.get_unchecked_mut(to + half) = *v.get_unchecked(v_from + half);
            }
        }
    }
}

/// The first half of a rotated pair `(a, b)`: `round(round(a * cos) + round(-b * sin))`,
/// the model's `(x * cos) + (rotate_half(x) * sin)` where `rotate_half` puts `-b` there.
/// Each product is exact in FP32 (two BF16 values) before its rounding to BF16. Device code,
/// shared by `rope_apply_and_store` and `qk_norm_rope_store`: one rotation for both.
#[inline(always)]
pub(crate) fn rotate_first(a: f32, b: f32, cos: f32, sin: f32) -> Bf16 {
    let ac = Bf16::from_f32(a * cos).to_f32();
    let bs = Bf16::from_f32(-b * sin).to_f32();
    Bf16::from_f32(ac + bs)
}

/// The second half: `round(round(b * cos) + round(a * sin))`.
#[inline(always)]
pub(crate) fn rotate_second(a: f32, b: f32, cos: f32, sin: f32) -> Bf16 {
    let bc = Bf16::from_f32(b * cos).to_f32();
    let a_s = Bf16::from_f32(a * sin).to_f32();
    Bf16::from_f32(bc + a_s)
}

/// The first problem with the rows of a RoPE launch, if any, as text naming the row: lengths
/// that differ, a position at or past `table_positions`, a slot at or past `slot_capacity`, or a
/// slot already used by an earlier row.
#[doc(hidden)] // the pure check behind `RopeRows::new`, public for the CPU tests and a graph replay
pub fn check_rope_rows(
    positions: &[u32],
    slots: &[u32],
    table_positions: usize,
    slot_capacity: usize,
) -> Result<(), String> {
    check_lengths(positions, slots)?;
    for (row, (&position, &slot)) in positions.iter().zip(slots).enumerate() {
        if position as usize >= table_positions {
            return Err(format!(
                "row {row}: position {position} is not below the table's {table_positions} positions"
            ));
        }
        if slot as usize >= slot_capacity {
            return Err(format!(
                "row {row}: slot {slot} is not below the slot capacity {slot_capacity}"
            ));
        }
    }
    check_distinct_slots(slots)
}

fn check_lengths(positions: &[u32], slots: &[u32]) -> Result<(), String> {
    if positions.len() != slots.len() {
        return Err(format!(
            "{} positions for {} slots",
            positions.len(),
            slots.len()
        ));
    }
    Ok(())
}

/// The first slot used twice, as text naming the later row, the slot and the earlier row.
fn check_distinct_slots(slots: &[u32]) -> Result<(), String> {
    let mut sorted: Vec<(u32, usize)> = slots.iter().copied().zip(0..).collect();
    sorted.sort_unstable();
    match sorted.windows(2).find(|w| w[0].0 == w[1].0) {
        Some(pair) => Err(format!(
            "row {}: slot {} is also the slot of row {}",
            pair[1].1, pair[0].0, pair[0].1
        )),
        None => Ok(()),
    }
}

/// The rows of one RoPE launch, checked on the CPU and uploaded: each row's position (its
/// angle) and slot (where its key and value are written). Invariant: no slot appears twice,
/// always (this is what makes the kernel's writes to the KV cache disjoint, the property its
/// safety relies on); and every position is below `table_positions` and every slot below
/// `slot_capacity`, unless built by `new_allowing_out_of_range`, which exists to test the
/// kernel's own range checks and is harmless because of them. [`RopeKernels::apply_and_store`]
/// takes this type, never raw buffers.
pub struct RopeRows {
    positions: DeviceBuffer<u32>,
    slots: DeviceBuffer<u32>,
    table_positions: usize,
    slot_capacity: usize,
}

impl RopeRows {
    /// Checks the rows ([`check_rope_rows`]) and uploads them, waiting for the copies. Refused
    /// with [`GpuError::KernelLaunch`] naming the row.
    pub fn new(
        stream: &CudaStream,
        positions: &[u32],
        slots: &[u32],
        table_positions: usize,
        slot_capacity: usize,
    ) -> Result<Self, GpuError> {
        check_rope_rows(positions, slots, table_positions, slot_capacity).map_err(Self::refusal)?;
        Self::upload(
            positions,
            slots,
            table_positions,
            slot_capacity,
            &mut |_, host| crate::paged::fresh(stream, host),
        )
        .and_then(|rows| crate::paged::waited(stream, rows, "waiting for RoPE rows"))
    }

    /// [`new`](Self::new), uploading into `buffers` (positions, then slots) instead of fresh
    /// allocations: a step's batch then costs no `cuMemAlloc` or `cuMemFree`. The same checks.
    pub fn new_in(
        stream: &CudaStream,
        buffers: &mut [UploadBuffer<u32>; 2],
        positions: &[u32],
        slots: &[u32],
        table_positions: usize,
        slot_capacity: usize,
    ) -> Result<Self, GpuError> {
        check_rope_rows(positions, slots, table_positions, slot_capacity).map_err(Self::refusal)?;
        Self::upload(
            positions,
            slots,
            table_positions,
            slot_capacity,
            &mut |i, host| buffers[i].upload(stream, host),
        )
        .and_then(|rows| crate::paged::waited(stream, rows, "waiting for RoPE rows"))
    }

    /// The checks of [`new`](Self::new) ([`check_rope_rows`], a slot twice included), alone, as
    /// the constructors refuse: what a caller runs before it gives up anything the constructor
    /// would replace.
    pub fn check(
        (positions, slots): (&[u32], &[u32]),
        table_positions: usize,
        slot_capacity: usize,
    ) -> Result<(), GpuError> {
        check_rope_rows(positions, slots, table_positions, slot_capacity).map_err(Self::refusal)
    }

    /// The same checks as [`new`](Self::new) (a slot twice included), then the positions and the
    /// slots staged into `inputs` through `area` ([`FixedInput::stage`]): queued on `stream`,
    /// **not waited for**.
    pub fn staged(
        stream: &CudaStream,
        inputs: (&mut FixedInput<u32>, &mut FixedInput<u32>),
        area: &mut StagingArea<'_>,
        (positions, slots): (&[u32], &[u32]),
        table_positions: usize,
        slot_capacity: usize,
    ) -> Result<Self, GpuError> {
        check_rope_rows(positions, slots, table_positions, slot_capacity).map_err(Self::refusal)?;
        let (a, b) = inputs;
        Self::upload(
            positions,
            slots,
            table_positions,
            slot_capacity,
            &mut |i, host| match i {
                0 => a.stage(stream, area, host),
                _ => b.stage(stream, area, host),
            },
        )
    }

    /// Like [`new`](Self::new) but accepting positions and slots out of range, which the kernel
    /// ignores: it exists to check that the kernel's own range checks work. Unequal lengths and
    /// a slot twice are still refused (a slot twice is what could make the kernel's writes
    /// race).
    #[doc(hidden)] // only for checking the kernel's own range checks; the slot check stays
    pub fn new_allowing_out_of_range(
        stream: &CudaStream,
        positions: &[u32],
        slots: &[u32],
        table_positions: usize,
        slot_capacity: usize,
    ) -> Result<Self, GpuError> {
        check_lengths(positions, slots)
            .and_then(|()| check_distinct_slots(slots))
            .map_err(Self::refusal)?;
        Self::upload(
            positions,
            slots,
            table_positions,
            slot_capacity,
            &mut |_, host| crate::paged::fresh(stream, host),
        )
        .and_then(|rows| crate::paged::waited(stream, rows, "waiting for RoPE rows"))
    }

    fn refusal(detail: String) -> GpuError {
        GpuError::KernelLaunch {
            kernel: "rope_apply_and_store",
            detail,
        }
    }

    /// Uploads checked rows with `up` (given the field's index and its values; it returns a
    /// buffer holding exactly those values: a private closure of this type's constructors).
    /// Waits for nothing: the constructors that promise the copies done wait after it.
    fn upload(
        positions: &[u32],
        slots: &[u32],
        table_positions: usize,
        slot_capacity: usize,
        up: Uploader<'_>,
    ) -> Result<Self, GpuError> {
        Ok(Self {
            positions: up(0, positions)?,
            slots: up(1, slots)?,
            table_positions,
            slot_capacity,
        })
    }

    /// The number of rows.
    pub fn len(&self) -> usize {
        self.positions.len()
    }

    /// True when there are no rows.
    pub fn is_empty(&self) -> bool {
        self.positions.is_empty()
    }

    /// The positions of the angle table these rows were checked against.
    pub fn table_positions(&self) -> usize {
        self.table_positions
    }

    /// The cache slots these rows were checked against.
    pub fn slot_capacity(&self) -> usize {
        self.slot_capacity
    }

    /// Each row's slot, on the device.
    pub fn slots(&self) -> &DeviceBuffer<u32> {
        &self.slots
    }

    /// Each row's position, on the device.
    pub fn positions(&self) -> &DeviceBuffer<u32> {
        &self.positions
    }
}

/// The RoPE kernel, loaded on a device.
pub struct RopeKernels {
    module: kernels::LoadedModule,
}

impl RopeKernels {
    /// Loads the kernels compiled into this program (`cargo oxide build`, never JIT).
    pub fn load(ctx: &Arc<CudaContext>) -> Result<Self, GpuError> {
        // SAFETY: the module is this crate's own `#[cuda_module]`, and the artifact that
        // `cargo oxide build` embeds is compiled from exactly this source.
        let module = unsafe { kernels::load(ctx) }.map_err(|e| GpuError::KernelModule {
            detail: e.to_string(),
        })?;
        Ok(Self { module })
    }

    /// Rotates `rows` tokens and stores them. `q` is `[row][heads][head_dim]`, `k` is
    /// `[row][kv_heads][head_dim]`, and `v`'s rows of `kv_heads * head_dim` values are where
    /// `v_at` says (the values of a fused q/k/v output, or [`Strided::contiguous`]); row `r` is
    /// at position `positions[r]` and goes to slot `slots[r]` of `rope_rows`. The rotated queries go to `q_out` (the shape of `q`), the
    /// rotated keys and the unchanged values to the caches, `[slot][kv_head][head_dim]` for the
    /// rows' `slot_capacity` slots. `table` holds, for each of the rows' `table_positions`
    /// positions, `head_dim / 2` values of `cos` and then as many of `sin`, BF16
    /// (`torclm_reference::ops::rope_table`, converted to BF16 by the engine). Asynchronous:
    /// ordered on `stream`.
    ///
    /// The rows were checked when built ([`RopeRows`]): no slot twice, so no two rows write one
    /// cache slot, and every position and slot in range (one out of range, possible only through
    /// the constructor that exists to test this, is ignored by the kernel and writes nothing).
    ///
    /// Refused ([`GpuError::KernelLaunch`]) when `head_dim` is zero or odd, `heads` or
    /// `kv_heads` is zero, `rope_rows` does not hold `rows` rows, `v_at`'s rows would overlap, or
    /// a buffer is shorter than the sizes above need.
    #[allow(clippy::too_many_arguments)]
    pub fn apply_and_store(
        &self,
        stream: &CudaStream,
        q: &DeviceBuffer<Bf16>,
        k: &DeviceBuffer<Bf16>,
        (v, v_at): (&DeviceBuffer<Bf16>, Strided),
        rope_rows: &RopeRows,
        table: &DeviceBuffer<Bf16>,
        rows: usize,
        heads: usize,
        kv_heads: usize,
        head_dim: usize,
        q_out: &mut DeviceBuffer<Bf16>,
        k_cache: &mut DeviceBuffer<Bf16>,
        v_cache: &mut DeviceBuffer<Bf16>,
    ) -> Result<(), GpuError> {
        let launch_error = |detail: String| GpuError::KernelLaunch {
            kernel: "rope_apply_and_store",
            detail,
        };
        if head_dim == 0 || !head_dim.is_multiple_of(2) || heads == 0 || kv_heads == 0 {
            return Err(launch_error(format!(
                "heads {heads}, kv_heads {kv_heads}, head_dim {head_dim}: all must be positive and head_dim even"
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
        // Sizes in u64 with overflow checks: a size that overflows is refused, not wrapped.
        let size = |a: usize, b: usize, c: usize| {
            a.checked_mul(b)
                .and_then(|x| x.checked_mul(c))
                .ok_or_else(|| launch_error(format!("{a} x {b} x {c} overflows")))
        };
        let need_q = size(rows, heads, head_dim)?;
        let need_kv = size(rows, kv_heads, head_dim)?;
        let v_width = size(kv_heads, head_dim, 1)?;
        v_at.check(v_width).map_err(launch_error)?;
        let need_v = v_at
            .needed(rows, v_width)
            .ok_or_else(|| launch_error(format!("{rows} rows of v at {v_at:?} overflow")))?;
        let need_cache = size(slot_capacity, kv_heads, head_dim)?;
        let need_table = size(table_positions, head_dim, 1)?;
        for (what, have, need) in [
            ("q", q.len(), need_q),
            ("q_out", q_out.len(), need_q),
            ("k", k.len(), need_kv),
            ("v", v.len(), need_v),
            ("k_cache", k_cache.len(), need_cache),
            ("v_cache", v_cache.len(), need_cache),
            ("table", table.len(), need_table),
        ] {
            if have < need {
                return Err(launch_error(format!(
                    "{what} holds {have} values, {need} are needed"
                )));
            }
        }
        let threads = size(rows, heads + kv_heads, head_dim / 2)?;
        let blocks = u32::try_from(threads.div_ceil(BLOCK_THREADS as usize))
            .map_err(|_| launch_error(format!("{threads} threads do not fit one grid")))?;
        if blocks == 0 {
            return Ok(());
        }
        let config = LaunchConfig1D::new(blocks, BLOCK_THREADS, 0);
        let prepared = self
            .module
            .prepare_rope_apply_and_store(config)
            .map_err(|e| launch_error(e.to_string()))?;
        crate::launches::record();
        self.module
            .rope_apply_and_store(
                stream,
                &prepared,
                q,
                k,
                v,
                &rope_rows.positions,
                &rope_rows.slots,
                table,
                rows as u64,
                heads as u64,
                kv_heads as u64,
                head_dim as u64,
                table_positions as u64,
                slot_capacity as u64,
                v_at.stride as u64,
                v_at.offset as u64,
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
