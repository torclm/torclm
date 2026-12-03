//! Rotary position embedding of the queries and keys, and the write of keys and values into the
//! KV cache, in one launch.
//!
//! Each new token has a position. Its query and key vectors are rotated by an angle that depends
//! on that position, pair by pair: element `i` of a head with element `i + head_dim / 2` ("rotate
//! half", not neighbours). The rotated query goes to `q_out` in the order of the batch; the
//! rotated key and the unchanged value go to the KV cache, in the slot of the token's position.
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
//! Positions are validated on the CPU by [`RopePositions`]: no position twice in one launch,
//! always (two rows with one position would write one cache slot from two threads, the property
//! the kernel's safety relies on), and each below the capacity (except for the constructor that
//! exists to test the kernel's own range check). The kernel checks the range itself, as a
//! launch contract cannot see device memory.

use std::sync::Arc;

use cuda_core::{CudaContext, CudaStream, DeviceBuffer, LaunchConfig1D};
use cuda_device::{DisjointSlice, cuda_module, kernel, launch_contract, thread};
use torclm_gpu::{GpuError, KernelResources, kernel_resources};

use crate::Bf16;
use crate::registry::ModuleInfo;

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
    /// has position `positions[r]`, and the table holds `cos` for `i < head_dim / 2` and then
    /// `sin` for the same, per position.
    ///
    /// The thread of a query pair writes the rotated pair to `q_out[r][head]`. The thread of a
    /// key pair writes the rotated pair to `k_cache[position][kv_head]` and copies the two
    /// values of the same pair of `v` to `v_cache[position][kv_head]`. A position at or past
    /// `capacity` writes nothing: the CPU refuses it first, and a launch contract cannot see
    /// device memory, so the kernel checks it too (the row's query is then left as it was).
    #[kernel]
    #[allow(clippy::too_many_arguments)]
    #[launch_contract(
        domain = 1,
        block = (256, 1, 1),
        requires = (
            q.len() >= rows * heads * head_dim,
            k.len() >= rows * kv_heads * head_dim,
            v.len() >= rows * kv_heads * head_dim,
            table.len() >= capacity * head_dim,
            q_out.len() >= rows * heads * head_dim,
            k_cache.len() >= capacity * kv_heads * head_dim,
            v_cache.len() >= capacity * kv_heads * head_dim
        )
    )]
    pub fn rope_apply_and_store(
        q: &[Bf16],
        k: &[Bf16],
        v: &[Bf16],
        positions: &[u32],
        table: &[Bf16],
        rows: u64,
        heads: u64,
        kv_heads: u64,
        head_dim: u64,
        capacity: u64,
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
        if row >= rows || row >= positions.len() {
            return;
        }
        // SAFETY: row < positions.len(), checked just above.
        let position = u64::from(unsafe { *positions.get_unchecked(row) });
        if position >= capacity {
            return;
        }
        let position = position as usize;
        let slot = t % per_row;
        let is_query = slot < heads * half;
        // The head (of the queries or of the keys) and the pair index `i` inside it.
        let (head, i) = if is_query {
            (slot / half, slot % half)
        } else {
            ((slot - heads * half) / half, (slot - heads * half) % half)
        };

        // SAFETY: position < capacity and i < half, so position * head_dim + i < capacity *
        // head_dim <= table.len() (launch contract); the sin entry is `half` further, still
        // inside the position's row of `head_dim` values.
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
            let to = (position * kv_heads + head) * head_dim + i;
            // SAFETY: row < rows and head < kv_heads, so from + half < rows * kv_heads *
            // head_dim <= k.len() and v.len(); position < capacity, so to + half < capacity *
            // kv_heads * head_dim <= k_cache.len() and v_cache.len() (launch contract). The
            // rows of one launch have distinct positions (the invariant of `RopePositions`, the only
            // way the host launcher gets positions), so only this thread writes these four values.
            unsafe {
                let (a, b) = (
                    k.get_unchecked(from).to_f32(),
                    k.get_unchecked(from + half).to_f32(),
                );
                *k_cache.get_unchecked_mut(to) = rotate_first(a, b, cos, sin);
                *k_cache.get_unchecked_mut(to + half) = rotate_second(a, b, cos, sin);
                *v_cache.get_unchecked_mut(to) = *v.get_unchecked(from);
                *v_cache.get_unchecked_mut(to + half) = *v.get_unchecked(from + half);
            }
        }
    }

    /// The first half of a rotated pair `(a, b)`: `round(round(a * cos) + round(-b * sin))`,
    /// the model's `(x * cos) + (rotate_half(x) * sin)` where `rotate_half` puts `-b` there.
    /// Each product is exact in FP32 (two BF16 values) before its rounding to BF16.
    #[inline(always)]
    fn rotate_first(a: f32, b: f32, cos: f32, sin: f32) -> Bf16 {
        let ac = Bf16::from_f32(a * cos).to_f32();
        let bs = Bf16::from_f32(-b * sin).to_f32();
        Bf16::from_f32(ac + bs)
    }

    /// The second half: `round(round(b * cos) + round(a * sin))`.
    #[inline(always)]
    fn rotate_second(a: f32, b: f32, cos: f32, sin: f32) -> Bf16 {
        let bc = Bf16::from_f32(b * cos).to_f32();
        let a_s = Bf16::from_f32(a * sin).to_f32();
        Bf16::from_f32(bc + a_s)
    }
}

/// The first problem with `positions` for a cache of `capacity` slots, if any, as text naming
/// the index and the value: a position at or past `capacity`, or one that appears twice.
#[doc(hidden)] // the pure check behind `RopePositions::new`, public only so its unit tests can run
pub fn check_positions(positions: &[u32], capacity: usize) -> Result<(), String> {
    if let Some((index, &position)) = positions
        .iter()
        .enumerate()
        .find(|&(_, &p)| p as usize >= capacity)
    {
        return Err(format!(
            "position {position} at index {index} is not below the capacity {capacity}"
        ));
    }
    check_distinct(positions)
}

/// The first position that appears twice, as text naming the value and both indices.
fn check_distinct(positions: &[u32]) -> Result<(), String> {
    let mut sorted: Vec<(u32, usize)> = positions.iter().copied().zip(0..).collect();
    sorted.sort_unstable();
    match sorted.windows(2).find(|w| w[0].0 == w[1].0) {
        Some(pair) => Err(format!(
            "position {} appears at indices {} and {}",
            pair[0].0, pair[0].1, pair[1].1
        )),
        None => Ok(()),
    }
}

/// The positions of the rows of one RoPE launch, checked on the CPU and uploaded. Invariant: no
/// position appears twice, always (this is what makes the kernel's writes to the KV cache
/// disjoint, the property its safety relies on); and every position is below `capacity`, unless
/// built by `new_allowing_out_of_range`, which exists to test the kernel's own range check and
/// is harmless because of it. [`RopeKernels::apply_and_store`] takes this type, never a raw
/// buffer.
pub struct RopePositions {
    buffer: DeviceBuffer<u32>,
    capacity: usize,
}

impl RopePositions {
    /// Checks `positions` against `capacity` ([`check_positions`]) and uploads them, waiting for
    /// the copy. Refused with [`GpuError::KernelLaunch`] naming the offending index and value.
    pub fn new(stream: &CudaStream, positions: &[u32], capacity: usize) -> Result<Self, GpuError> {
        check_positions(positions, capacity).map_err(Self::refusal)?;
        Self::upload(stream, positions, capacity)
    }

    /// Like [`new`](Self::new) but accepting positions at or past `capacity`, which the kernel
    /// ignores: it exists to check that the kernel's own range check works. Duplicates are still
    /// refused (they are what could make the kernel's writes race).
    #[doc(hidden)] // only for checking the kernel's own range check; the duplicate check stays
    pub fn new_allowing_out_of_range(
        stream: &CudaStream,
        positions: &[u32],
        capacity: usize,
    ) -> Result<Self, GpuError> {
        check_distinct(positions).map_err(Self::refusal)?;
        Self::upload(stream, positions, capacity)
    }

    fn refusal(detail: String) -> GpuError {
        GpuError::KernelLaunch {
            kernel: "rope_apply_and_store",
            detail,
        }
    }

    fn upload(stream: &CudaStream, positions: &[u32], capacity: usize) -> Result<Self, GpuError> {
        let buffer = DeviceBuffer::from_host(stream, positions)
            .map_err(GpuError::driver("uploading the positions"))?;
        // The copy must finish before the kernel reads (GB10 copy rule).
        stream
            .synchronize()
            .map_err(GpuError::driver("waiting for the positions"))?;
        Ok(Self { buffer, capacity })
    }

    /// The number of rows.
    pub fn len(&self) -> usize {
        self.buffer.len()
    }

    /// True when there are no rows.
    pub fn is_empty(&self) -> bool {
        self.buffer.is_empty()
    }

    /// The capacity these positions were checked against.
    pub fn capacity(&self) -> usize {
        self.capacity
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

    /// Rotates `rows` tokens and stores them. `q` is `[row][heads][head_dim]`, `k` and `v` are
    /// `[row][kv_heads][head_dim]`; row `r` is at `positions[r]`. The rotated queries go to
    /// `q_out` (the shape of `q`), the rotated keys and the unchanged values to the caches,
    /// `[position][kv_head][head_dim]` for `capacity` positions. `table` holds, for each of the
    /// `capacity` positions, `head_dim / 2` values of `cos` and then as many of `sin`, BF16
    /// (`torclm_reference::ops::rope_table`, converted to BF16 by the engine). Asynchronous: ordered on `stream`.
    ///
    /// `positions` were checked when built ([`RopePositions`]): none twice, so no two rows write
    /// one cache slot, and below `capacity` (a position at or past it, possible only through the
    /// constructor that exists to test this, is ignored by the kernel and writes nothing).
    ///
    /// Refused ([`GpuError::KernelLaunch`]) when `head_dim` is zero or odd, `heads` or
    /// `kv_heads` is zero, `positions` does not hold `rows` values, or a buffer is shorter than
    /// the sizes above need.
    #[allow(clippy::too_many_arguments)]
    pub fn apply_and_store(
        &self,
        stream: &CudaStream,
        q: &DeviceBuffer<Bf16>,
        k: &DeviceBuffer<Bf16>,
        v: &DeviceBuffer<Bf16>,
        positions: &RopePositions,
        table: &DeviceBuffer<Bf16>,
        rows: usize,
        heads: usize,
        kv_heads: usize,
        head_dim: usize,
        q_out: &mut DeviceBuffer<Bf16>,
        k_cache: &mut DeviceBuffer<Bf16>,
        v_cache: &mut DeviceBuffer<Bf16>,
        capacity: usize,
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
        if positions.len() != rows {
            return Err(launch_error(format!(
                "{} positions for {rows} rows",
                positions.len()
            )));
        }
        if positions.capacity() != capacity {
            return Err(launch_error(format!(
                "positions checked against a capacity of {}, launched with {capacity}",
                positions.capacity()
            )));
        }
        // Sizes in u64 with overflow checks: a size that overflows is refused, not wrapped.
        let size = |a: usize, b: usize, c: usize| {
            a.checked_mul(b)
                .and_then(|x| x.checked_mul(c))
                .ok_or_else(|| launch_error(format!("{a} x {b} x {c} overflows")))
        };
        let need_q = size(rows, heads, head_dim)?;
        let need_kv = size(rows, kv_heads, head_dim)?;
        let need_cache = size(capacity, kv_heads, head_dim)?;
        let need_table = size(capacity, head_dim, 1)?;
        for (what, have, need) in [
            ("q", q.len(), need_q),
            ("q_out", q_out.len(), need_q),
            ("k", k.len(), need_kv),
            ("v", v.len(), need_kv),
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
        self.module
            .rope_apply_and_store(
                stream,
                &prepared,
                q,
                k,
                v,
                &positions.buffer,
                table,
                rows as u64,
                heads as u64,
                kv_heads as u64,
                head_dim as u64,
                capacity as u64,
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
