//! `nvfp4_pair_conversion_equals_scalar_all_codes_and_scales` (0.9.0 W5): the dequantization of
//! `gemm_mma_nvfp4` on every E2M1 pair (the 256 bytes) under every E4M3 block scale a checkpoint
//! may hold (`0x00` to `0x7e` and `-0`, `0x80`; `check_block_scales` refuses the others) and each
//! global scale of [`GLOBALS`], against the CPU rule (`dequantize_reference`), bound zero.
//!
//! The kernel's dequantized values are read through the GEMM itself: row `r` of `x` is one-hot at
//! column `r`, so output `(r, c)` is weight `(c, r)` times 1 plus zeros, exact in FP32 and already
//! a BF16 value. Weight row `c` holds every byte (byte `j % 256` at byte `j`) under scale
//! `SCALES[c]` in every block. The GEMM sums `+0` accumulators, so a zero output is `+0` whatever
//! the weight's sign: zeros are compared as zeros (the sign of zero has its own fixed case in
//! `gemm_mma_nvfp4_equals_bf16_on_dequantized`).
//!
//! Coverage: at 512 and 1,024 rows (`large`, `deep`) every byte under every scale; at 16 rows
//! (`small`) the outputs read columns 0 to 15 of `w`, so bytes 0 to 7 under every scale.
//!
//! Planted (`nvfp4_planted_scale_applied_after_round`): the CPU values with the block scale
//! rounded to BF16 before the product (what a `bf16x2` scale multiply computes) must differ from
//! the kernel's, or the check could not see the fault.

use std::collections::BTreeSet;
use std::path::Path;

use torclm_gpu::Gpu;
use torclm_kernels::Bf16;
use torclm_model::nvfp4::e2m1_weight;
use torclm_reference::fp8::e4m3_to_f32;

use super::{Kernel, load};
use crate::kernels_gemm_mma_nvfp4::config;
use crate::kernels_gemv_fp8::{bits, upload_bf16};
use crate::kernels_gemv_nvfp4::{GLOBALS, Nvfp4Matrix};

/// `k`: 1,024 values a row, each of the 256 bytes four times.
const K: usize = 1024;
/// The launches' row counts: 16 (small), 512 (large) and 1,024 (deep: `k` above twice `n`).
const ROWS: [usize; 3] = [16, 512, 1024];

/// Every block scale a checkpoint may hold: `0x00` to `0x7e`, and `-0`.
fn scales() -> Vec<u8> {
    (0x00u8..=0x7e).chain([0x80]).collect()
}

/// The bits compared: `-0` read as `+0`.
fn zero_as_plus(b: u16) -> u16 {
    if b == 0x8000 { 0 } else { b }
}

pub(super) fn nvfp4_pair_conversion_equals_scalar_all_codes_and_scales(
    gpu: &Gpu,
    _scratch: &Path,
) -> Result<(), String> {
    let kernels = load(gpu)?;
    let scale_bytes = scales();
    let n = scale_bytes.len();
    let packed: Vec<u8> = (0..n * K / 2).map(|i| (i % 256) as u8).collect();
    let block_scales: Vec<u8> = (0..n * K / 16).map(|b| scale_bytes[b / (K / 16)]).collect();
    let most = ROWS.into_iter().max().unwrap_or(1);
    let x: Vec<Bf16> = (0..most * K)
        .map(|i| Bf16::from_f32(if i / K == i % K { 1.0 } else { 0.0 }))
        .collect();
    let x = upload_bf16(gpu, &x)?;
    let mut reached = BTreeSet::new();
    let mut planted_differs = 0usize;
    for global in GLOBALS {
        let w = Nvfp4Matrix::new(gpu, (n, K), packed.clone(), block_scales.clone(), global)?;
        let want = w.dequantized()?;
        // The planted fault's values: the scale rounded to BF16 first.
        let planted: Vec<u16> = (0..n * K)
            .map(|i| {
                let (c, v) = (i / K, i % K);
                let byte = packed[i / 2];
                let nibble = if v % 2 == 0 { byte & 0x0f } else { byte >> 4 };
                let scale = e4m3_to_f32(scale_bytes[c]).unwrap_or(0.0) * global;
                let rounded = Bf16::from_f32(scale).to_f32();
                Bf16::from_f32(e2m1_weight(nibble) * rounded).to_bits()
            })
            .collect();
        for m in ROWS {
            let got = bits(gpu, &kernels.run(gpu, Kernel::Mma, &x, &w, m)?)?;
            let name = Kernel::Mma.name(m, n, K);
            for r in 0..m {
                for c in 0..n {
                    let (g, e) = (
                        zero_as_plus(got[r * n + c]),
                        zero_as_plus(want[c * K + r].to_bits()),
                    );
                    if g != e {
                        return Err(format!(
                            "{name} m {m} global {global:e}: byte 0x{:02x} value {} under scale \
                             0x{:02x} gives {g:#06x}, the CPU rule {e:#06x}",
                            packed[(c * K + r) / 2],
                            r % 2,
                            scale_bytes[c]
                        ));
                    }
                    if g != zero_as_plus(planted[c * K + r]) {
                        planted_differs += 1;
                    }
                }
            }
            reached.insert(config(m, n, K) as u8);
            println!(
                "INFO {name} m {m} global {global:e}: every E2M1 pair under the {n} block scales \
                 equals the CPU rule"
            );
        }
    }
    if reached.len() != 3 {
        return Err(format!(
            "the pair conversion check reached {} of the three configurations",
            reached.len()
        ));
    }
    if planted_differs == 0 {
        return Err("nvfp4_planted_scale_applied_after_round: the check missed it".to_string());
    }
    println!(
        "INFO nvfp4_planted_scale_applied_after_round: {planted_differs} outputs differ from the \
         kernel's, so the check sees it"
    );
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;
    use torclm_kernels::gemm_mma_nvfp4::Config;

    #[test]
    fn the_rows_reach_every_configuration() {
        let n = scales().len();
        let configs: Vec<Config> = ROWS.iter().map(|&m| config(m, n, K)).collect();
        assert_eq!(configs, [Config::Small, Config::Large, Config::Deep]);
    }

    #[test]
    fn every_scale_a_checkpoint_may_hold_and_every_byte() {
        let s = scales();
        assert_eq!(s.len(), 128);
        assert!(torclm_model::nvfp4::check_block_scales("t", &s).is_ok());
        const { assert!(K / 2 >= 256) };
    }
}
