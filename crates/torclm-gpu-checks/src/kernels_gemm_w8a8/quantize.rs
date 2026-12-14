//! `gemm_w8a8_quantize_matches_cpu`: the activation quantizer against
//! `fp8_rows::quantize_activations`, bound zero (Review Focus 2).

use std::path::Path;

use cuda_core::DeviceBuffer;
use torclm_gpu::Gpu;
use torclm_kernels::Bf16;
use torclm_reference::fp8_rows::quantize_activations;

use super::load;
use crate::kernels_kv_fp8::rows::{random_rows, vectors};
use crate::kernels_kv_fp8::to_host;
use crate::kernels_rows::text;

/// Values past the end of the outputs that must keep their sentinel.
const TAIL: usize = 64;
/// The sentinel the outputs start from.
const CODE_SENTINEL: u8 = 0x5a;
const SCALE_SENTINEL: f32 = -7.0;

/// Quantizes `x` (`m x k` BF16 bits) on the device into outputs [`TAIL`] values longer than
/// needed, filled with sentinels (the scales through a view of exactly `m · k / 128` values, the
/// launch's contract); returns the codes and scales, the tails checked untouched.
fn quantize(gpu: &Gpu, x: &[u16], m: usize, k: usize) -> Result<(Vec<u8>, Vec<f32>), String> {
    let kernels = load(gpu)?;
    let s = gpu.stream();
    let host: Vec<Bf16> = x.iter().map(|&b| Bf16::from_bits(b)).collect();
    let x = DeviceBuffer::from_host(s, &host).map_err(text)?;
    let blocks = m * k / 128;
    let mut codes = DeviceBuffer::from_host(s, &vec![CODE_SENTINEL; m * k + TAIL]).map_err(text)?;
    let mut scales =
        DeviceBuffer::from_host(s, &vec![SCALE_SENTINEL; blocks + TAIL]).map_err(text)?;
    s.synchronize().map_err(text)?;
    {
        let mut exact = torclm_gpu::prefix_mut(&mut scales, blocks).map_err(text)?;
        kernels
            .w8a8
            .quantize(s, &x, m, k, &mut codes, &mut exact)
            .map_err(text)?;
    }
    let (mut codes, mut scales) = (to_host(gpu, &codes)?, to_host(gpu, &scales)?);
    if codes[m * k..].iter().any(|&c| c != CODE_SENTINEL)
        || scales[blocks..].iter().any(|&v| v != SCALE_SENTINEL)
    {
        return Err(format!(
            "gemm_w8a8_quantize m {m} k {k}: wrote past m · k codes or m · k / 128 scales"
        ));
    }
    codes.truncate(m * k);
    scales.truncate(blocks);
    Ok((codes, scales))
}

/// The device's codes and scales against the CPU's; the error names the row, block and value.
fn compare(
    what: &str,
    (codes, scales): (&[u8], &[f32]),
    x: &[u16],
    (m, k): (usize, usize),
) -> Result<(), String> {
    let (want_codes, want_scales) = quantize_activations(x, m, k)?;
    let blocks = k / 128;
    if let Some(i) =
        (0..want_scales.len()).find(|&i| scales[i].to_bits() != want_scales[i].to_bits())
    {
        return Err(format!(
            "{what}: row {}, block {}: scale bits {:#010x}, the CPU's {:#010x}",
            i / blocks,
            i % blocks,
            scales[i].to_bits(),
            want_scales[i].to_bits()
        ));
    }
    if let Some(i) = (0..want_codes.len()).find(|&i| codes[i] != want_codes[i]) {
        return Err(format!(
            "{what}: row {}, value {} (BF16 {:#06x}): code {:#04x}, the CPU's {:#04x}",
            i / k,
            i % k,
            x[i],
            codes[i],
            want_codes[i]
        ));
    }
    Ok(())
}

/// The 520 committed vectors (K1's: an all-zero block, `−0`, `x / s` above 448, a subnormal
/// scale, ties, the byte order of a pair) as rows of 4 blocks (130 x 512) and of one block
/// (520 x 128), each equal to the CPU and to the committed codes and scale; then 1,048,576
/// random blocks of the same four kinds as rows of 16,384 values (8,192 x 16,384), and 7 rows of
/// 384 (a short odd tail of warps). Nothing is written past the outputs.
pub(super) fn gemm_w8a8_quantize_matches_cpu(gpu: &Gpu, _scratch: &Path) -> Result<(), String> {
    let vectors = vectors()?;
    let x: Vec<u16> = vectors
        .iter()
        .flat_map(|v| v.bf16.iter().copied())
        .collect();
    for (m, k) in [(130usize, 512usize), (520, 128)] {
        let (codes, scales) = quantize(gpu, &x, m, k)?;
        for (b, v) in vectors.iter().enumerate() {
            if scales[b].to_bits() != v.scale.to_bits() || codes[b * 128..][..128] != v.codes[..] {
                return Err(format!(
                    "gemm_w8a8_quantize m {m} k {k}, vector `{}` (row {}, block {}): not the \
                     committed codes and scale",
                    v.name,
                    b / (k / 128),
                    b % (k / 128)
                ));
            }
        }
        compare(
            &format!("gemm_w8a8_quantize vectors m {m} k {k}"),
            (&codes, &scales),
            &x,
            (m, k),
        )?;
    }
    let (m, k) = (8192usize, 16_384usize);
    let x = random_rows(0x0a8_0001, m * k / 128);
    let (codes, scales) = quantize(gpu, &x, m, k)?;
    compare(
        &format!("gemm_w8a8_quantize random m {m} k {k}"),
        (&codes, &scales),
        &x,
        (m, k),
    )?;
    let subnormal = scales.iter().filter(|s| s.is_subnormal()).count();
    let x = random_rows(0x0a8_0002, 7 * 3);
    let (codes, scales) = quantize(gpu, &x, 7, 384)?;
    compare(
        "gemm_w8a8_quantize m 7 k 384",
        (&codes, &scales),
        &x,
        (7, 384),
    )?;
    println!(
        "INFO gemm_w8a8_quantize: {} vectors as 130 x 512 and 520 x 128, {} random blocks as \
         {m} x {k} ({subnormal} with a subnormal scale) and 7 x 384 give the CPU's codes and \
         scale bits, nothing written past them",
        vectors.len(),
        m * k / 128
    );
    Ok(())
}
