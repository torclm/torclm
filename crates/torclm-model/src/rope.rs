//! The RoPE angle table: the reference's one definition (`torclm_reference::ops::rope_table`),
//! converted to BF16 for the device.
//!
//! The device never computes a `cos` or a `sin`: it reads this table, so the kernel and the
//! model see the same BF16 values by construction.

use cuda_core::DeviceBuffer;
use torclm_gpu::{Gpu, GpuError};
use torclm_kernels::Bf16;
use torclm_reference::ops::Yarn;

/// For each of `positions` positions, `head_dim / 2` values of `cos` and then as many of `sin`,
/// BF16: `inv_freq[i] = 1 / theta^(2i / head_dim)` (with YaRN, its blended frequencies) and
/// `freq = pos * inv_freq`, both in `f32`; the `cos` and `sin` of that `f32` value (with YaRN,
/// times its attention factor in `f32`), rounded to BF16. Row `p` starts at `p * head_dim`, the
/// layout `RopeKernels::apply_and_store` reads. Without YaRN the table is the one it always was.
/// `pos_freqs` replaces the computed `theta^(2i / head_dim)` (a check running the engine on a
/// reference implementation's own frequencies; `None` everywhere else). Panics unless
/// `head_dim` is even and positive.
pub fn rope_table(
    theta: f64,
    head_dim: usize,
    yarn: Option<&Yarn>,
    pos_freqs: Option<&[f32]>,
    positions: usize,
) -> Vec<Bf16> {
    let all: Vec<usize> = (0..positions).collect();
    let own;
    let pos_freqs = match pos_freqs {
        Some(given) => given,
        None => {
            own = torclm_reference::ops::rope_pos_freqs(head_dim, theta);
            &own
        }
    };
    // The reference values are BF16-exact, so the conversion to `f32` and then `Bf16` is exact.
    torclm_reference::ops::rope_table_from(head_dim, theta, yarn, pos_freqs, &all)
        .into_iter()
        .map(|v| Bf16::from_f32(v as f32))
        .collect()
}

/// The bytes of the table on the device for `positions` positions: what [`upload_rope_table`]
/// allocates, and what the memory plan counts. An overflow gives `u64::MAX`.
pub fn rope_table_bytes(head_dim: usize, positions: usize) -> u64 {
    (head_dim as u64)
        .saturating_mul(positions as u64)
        .saturating_mul(std::mem::size_of::<Bf16>() as u64)
}

/// [`rope_table`] on the device, waiting for the copy. A family builds it once at `bind`, for
/// its `max_positions`: a table longer than the KV cache is fine.
pub fn upload_rope_table(
    gpu: &Gpu,
    theta: f64,
    head_dim: usize,
    yarn: Option<&Yarn>,
    pos_freqs: Option<&[f32]>,
    positions: usize,
) -> Result<DeviceBuffer<Bf16>, GpuError> {
    DeviceBuffer::from_host(
        gpu.stream(),
        &rope_table(theta, head_dim, yarn, pos_freqs, positions),
    )
    .map_err(GpuError::driver("uploading the RoPE table"))
}
