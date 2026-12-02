//! The RoPE angle table, built on the CPU the way the reference model builds it.
//!
//! The device never computes a `cos` or a `sin`: it reads this table, so the kernel and the
//! model see the same BF16 values by construction.

use cuda_core::DeviceBuffer;
use torclm_gpu::{Gpu, GpuError};
use torclm_kernels::Bf16;

/// For each of `positions` positions, `head_dim / 2` values of `cos` and then as many of `sin`,
/// BF16: `inv_freq[i] = 1 / theta^(2i / head_dim)` and `freq = pos * inv_freq`, both in `f32`;
/// the `cos` and `sin` of that `f32` value, rounded to BF16. Row `p` starts at `p * head_dim`,
/// the layout `RopeKernels::apply_and_store` reads. Panics unless `head_dim` is even and
/// positive.
pub fn rope_table(theta: f64, head_dim: usize, positions: usize) -> Vec<Bf16> {
    assert!(
        head_dim >= 2 && head_dim.is_multiple_of(2),
        "head_dim must be even"
    );
    let half = head_dim / 2;
    let inv_freq: Vec<f32> = (0..half)
        .map(|i| 1.0 / (theta as f32).powf((2 * i) as f32 / head_dim as f32))
        .collect();
    let mut table = Vec::with_capacity(positions * head_dim);
    for position in 0..positions {
        let angles: Vec<f32> = inv_freq.iter().map(|f| position as f32 * f).collect();
        table.extend(angles.iter().map(|a| Bf16::from_f32(a.cos())));
        table.extend(angles.iter().map(|a| Bf16::from_f32(a.sin())));
    }
    table
}

/// [`rope_table`] on the device, waiting for the copy. A family builds it once at `bind`, for
/// its `max_positions`: a table longer than the KV cache is fine.
pub fn upload_rope_table(
    gpu: &Gpu,
    theta: f64,
    head_dim: usize,
    positions: usize,
) -> Result<DeviceBuffer<Bf16>, GpuError> {
    DeviceBuffer::from_host(gpu.stream(), &rope_table(theta, head_dim, positions))
        .map_err(GpuError::driver("uploading the RoPE table"))
}
