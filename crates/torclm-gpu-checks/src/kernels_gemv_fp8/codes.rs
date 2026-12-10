//! `fp8_dequantize_all_codes`: the conversion of every finite e4m3 code, by both routes, against
//! the CPU rule, bound zero.

use std::path::Path;

use torclm_gpu::Gpu;
use torclm_kernels::fp8::ConvertRoute;
use torclm_reference::fp8::dequantize;

use super::{Fp8Matrix, bits, finite_codes, load, same_bits};
use crate::kernels_rows::{text, zeroed};

/// The four scales, one per block of a `[256][256]` matrix: 1, `2^-9` (a BF16 scale; a power of
/// two, so the product is exact), 0.0123 as an FP32 (a ModelOpt-style scale: the FP32 product
/// rounds, then the BF16 rounding) and 1/448 as an FP32 (the scale of a block whose largest
/// magnitude is 1).
fn scales() -> [f32; 4] {
    [1.0, 2f32.powi(-9), 0.0123, 1.0 / 448.0]
}

/// The codes of the matrix: value `(r, c)` is code `(c + 3 r) mod 254` of the finite codes, so
/// in every block each code takes every position of a group (`c mod 8`) and both halves of a
/// pair, beside a different code (a swap of a pair's halves would show).
fn bytes(n: usize, k: usize) -> Vec<u8> {
    let codes = finite_codes();
    (0..n * k)
        .map(|i| codes[(i % k + 3 * (i / k)) % codes.len()])
        .collect()
}

/// Each of the 254 finite codes, under each of the four scales, through both routes, equals the
/// CPU rule (`torclm_reference::fp8::dequantize`) bit for bit, and the two routes' outputs are the
/// same bits.
pub(super) fn fp8_dequantize_all_codes(gpu: &Gpu, _scratch: &Path) -> Result<(), String> {
    const SIDE: usize = 256;
    let kernels = load(gpu)?;
    let w = Fp8Matrix::new(gpu, (SIDE, SIDE), bytes(SIDE, SIDE), scales().to_vec())?;
    let want = dequantize(&w.bytes, &w.grid, SIDE, SIDE)?;
    let mut outputs = Vec::new();
    for route in ConvertRoute::ALL {
        let mut out = zeroed(gpu, SIDE * SIDE)?;
        kernels
            .fp8
            .dequantize(gpu.stream(), &w.w, &w.scales, SIDE, SIDE, route, &mut out)
            .map_err(text)?;
        let got = bits(gpu, &out)?;
        same_bits(
            &format!("fp8_dequantize ({}) against the CPU rule", route.as_str()),
            &got,
            &want,
        )?;
        println!(
            "INFO fp8_dequantize ({}): the 254 finite codes x {:?}, {} values, the CPU rule's bits",
            route.as_str(),
            scales(),
            got.len()
        );
        outputs.push(got);
    }
    same_bits(
        "fp8_dequantize: cvt against integer",
        &outputs[0],
        &outputs[1],
    )
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn every_block_holds_every_code_in_every_position() {
        let (n, k) = (256usize, 256usize);
        let w = bytes(n, k);
        let codes = finite_codes();
        for (br, bc) in [(0, 0), (0, 1), (1, 0), (1, 1)] {
            let mut seen = std::collections::HashSet::new();
            for r in br * 128..(br + 1) * 128 {
                for c in bc * 128..(bc + 1) * 128 {
                    seen.insert((w[r * k + c], c % 8));
                }
            }
            assert_eq!(seen.len(), codes.len() * 8, "block ({br}, {bc})");
        }
        // Neighbours in a pair differ.
        assert!(w.chunks(2).all(|p| p[0] != p[1]));
    }

    #[test]
    fn the_scales_are_the_tasks() {
        let s = scales();
        assert_eq!(s[1].to_bits() & 0xffff, 0, "2^-9 is a BF16 value");
        assert_ne!(
            s[2].to_bits() & 0xffff,
            0,
            "0.0123 is an FP32 scale, not BF16"
        );
        assert_eq!(s[3], 1.0f32 / 448.0);
    }
}
