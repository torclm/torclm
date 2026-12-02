//! Rotary position embedding of the queries and keys, and the write of keys and values into the
//! KV cache, in one launch.
//!
//! Each new token has a position. Its query and key vectors are rotated by an angle that depends
//! on that position, pair by pair: element `i` of a head with element `i + head_dim / 2` ("rotate
//! half", not neighbours). The rotated query goes to `q_out` in the order of the batch; the
//! rotated key and the unchanged value go to the KV cache, in the slot of the token's position.
//!
//! The angles come from a table of `cos` and `sin` per position, built once on the CPU by
//! `torclm_reference::ops::rope_table` and uploaded: the device never computes a `cos` or a
//! `sin`, so the kernel and the reference read the same BF16 values by construction.
//!
//! Rounding mirrors the model, which applies `(x * cos) + (rotate_half(x) * sin)` on BF16
//! tensors: each product is rounded to BF16, then their sum is rounded to BF16, three roundings.
//! A product of two BF16 values is exact in FP32, and so is a sum of two BF16 values whose
//! exponents are close, so the result equals the float64 reference bit for bit.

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
            // rows of one launch have distinct positions (the caller's contract), so only this
            // thread writes these four values.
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
    /// (`torclm_reference::ops::rope_table`). Asynchronous: ordered on `stream`.
    ///
    /// A position at or past `capacity` writes nothing for its row (callers refuse such
    /// positions first). Two rows must not have the same position: both would write the same
    /// cache slot.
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
        positions: &DeviceBuffer<u32>,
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
                positions,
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
