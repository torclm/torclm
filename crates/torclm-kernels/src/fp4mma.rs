//! `fp4mma`: the only inline PTX in the engine (design §5.8 of the main design; 0.6.0 design §5).
//! Three instructions cuda-oxide has no typed function for at the workspace's pin, each behind one
//! `#[inline(always)]` wrapper, and nothing else. `cargo xtask rules` refuses `ptx_asm!` and
//! `asm!` in any other file. When cuda-oxide exposes them, these wrappers go and the rule with
//! them.
//!
//! - [`mma_m16n8k64_nvf4`] runs `mma.sync.aligned.m16n8k64.row.col.kind::mxf4nvf4.block_scale
//!   .scale_vec::4X.f32.e2m1.e2m1.f32.ue4m3`, the NVFP4 tensor-core product (`sm_120a`,
//!   `sm_121a`): `D = A · B + C` for a `16 x 64` E2M1 tile `A`, a `64 x 8` E2M1 tile `B` (stored
//!   `[n][k]`, as a weight is), one UE4M3 scale per 16 values of `k` on each side, FP32
//!   accumulators. The LLVM intrinsic exists
//!   (`int_nvvm_mma_block_scale_m16n8k64_row_col_mxf4nvf4_scale_4x_f32_e2m1_e2m1_f32_ue4m3`);
//!   the Rust function does not.
//! - [`cvt_e2m1x2_f32`] runs `cvt.rn.satfinite.e2m1x2.f32`, two FP32 values to two E2M1 codes in one
//!   byte (round to nearest even, saturated to ±6), for the FP4 activation quantizer.
//! - [`cvt_f16x2_e2m1x4`] runs `cvt.rn.f16x2.e2m1x2` on each byte of a word: eight E2M1 codes to
//!   four FP16 pairs (exact: every E2M1 value is an FP16 value), for the W4A16 prompt GEMM's
//!   dequantization (0.9.0 W5).
//!
//! **Operand layouts** (lane `l`, `g = l / 4`, `t = l % 4`; each 32-bit register holds eight
//! E2M1 values, the lowest `k` in the lowest nibble):
//!
//! - `a[0]`: row `g`, `k` `8t` to `8t + 7`; `a[1]`: row `g + 8`, the same `k`; `a[2]`: row `g`,
//!   `k` `32 + 8t` to `32 + 8t + 7`; `a[3]`: row `g + 8`, the same `k`. So with `A` stored
//!   row-major, eight words a row, `a[0]` is word `t` of row `g` and `a[2]` word `4 + t`.
//! - `b[0]`: column `g`, `k` `8t` to `8t + 7`; `b[1]`: column `g`, `k` `32 + 8t` on: words `t`
//!   and `4 + t` of row `g` of `B` stored `[n][k]`.
//! - `sfa`: four UE4M3 scales, byte `j` for `k` `16j` to `16j + 15`, of row `g` in lanes with
//!   `t = 0` and of row `g + 8` in lanes with `t = 1` (the selectors are fixed at
//!   `byte-id 0, thread-id 0`; lanes with `t` 2 and 3 are not read). `sfb`: the same four scales
//!   for column `g`, read from lanes with `t = 0`.
//! - `c`, the result: `c[0]`, `c[1]` row `g`, columns `2t`, `2t + 1`; `c[2]`, `c[3]` row `g + 8`
//!   (the BF16 MMA's accumulator layout, `mma_tile::acc_coords`).
//!
//! The layout and the selectors are those M0's spike ran bit-exact (on sampled outputs); the
//! probe (`fp4mma_probe`) checks every output of a tile against a CPU product. bloomery, a Rust
//! engine on cuda-oxide, reaches the same two instructions the same way (see `CREDITS.md`).

use cuda_device::ptx_asm;

/// Floating-point operations of one `m16n8k64` MMA: `2 · 16 · 8 · 64`.
pub const FLOP_PER_MMA_K64: u64 = 2 * 16 * 8 * 64;

/// `k` of one NVFP4 MMA.
pub const NVF4_MMA_K: usize = 64;

/// Words (eight E2M1 values each) in a row of an NVFP4 fragment tile: 64 values of `k`.
pub const NVF4_ROW_WORDS: usize = NVF4_MMA_K / 8;

/// Four UE4M3 scales of 1.0 (`0x38`).
pub const UE4M3_ONES: u32 = 0x3838_3838;

/// `c + A · B` for one `m16n8k64` NVFP4 tile with block scales `sfa` (of `A`) and `sfb` (of
/// `B`), in the module documentation's layouts.
///
/// # Safety
/// Called by all 32 lanes of the warp together, outside divergent code, on `sm_120a` or
/// `sm_121a`, with every operand in the layout above.
#[inline(always)]
pub unsafe fn mma_m16n8k64_nvf4(
    a: [u32; 4],
    b: [u32; 2],
    sfa: u32,
    sfb: u32,
    c: [f32; 4],
) -> [f32; 4] {
    let (d0, d1, d2, d3): (f32, f32, f32, f32);
    // SAFETY: a register-only instruction; the caller's contract (the whole warp, converged).
    unsafe {
        ptx_asm!(
            "mma.sync.aligned.m16n8k64.row.col.kind::mxf4nvf4.block_scale.scale_vec::4X.f32.e2m1.e2m1.f32.ue4m3 {%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%10, %11, %12, %13}, %14, {0, 0}, %15, {0, 0};",
            out("=f") d0,
            out("=f") d1,
            out("=f") d2,
            out("=f") d3,
            in("r") a[0],
            in("r") a[1],
            in("r") a[2],
            in("r") a[3],
            in("r") b[0],
            in("r") b[1],
            in("f") c[0],
            in("f") c[1],
            in("f") c[2],
            in("f") c[3],
            in("r") sfa,
            in("r") sfb,
            options(register_only),
        );
    }
    [d0, d1, d2, d3]
}

/// The byte holding the E2M1 codes of `lo` (low nibble) and `hi` (high nibble), each rounded to
/// nearest even and saturated to ±6. On `sm_120a` or `sm_121a` only.
#[inline(always)]
pub fn cvt_e2m1x2_f32(lo: f32, hi: f32) -> u8 {
    let word: u32;
    // SAFETY: a register-only conversion with no memory access and no warp-level semantics. The
    // instruction puts its first source in the upper nibble, so `hi` goes first. The byte is
    // copied into all four bytes of the word (a `.b8` register cannot be an output operand),
    // and the lowest is kept.
    unsafe {
        ptx_asm!(
            "{ .reg .b8 q; cvt.rn.satfinite.e2m1x2.f32 q, %1, %2; mov.b32 %0, {q, q, q, q}; }",
            out("=r") word,
            in("f") hi,
            in("f") lo,
            options(register_only),
        );
    }
    word as u8
}

/// The eight E2M1 codes of `word` (value `j` in nibble `j`, little endian) as four FP16 pairs:
/// pair `b` holds the codes of byte `b`, its low nibble in the low half. Exact (every E2M1 value is
/// an FP16 value); code 8 gives `-0`. On `sm_120a` or `sm_121a` only.
#[inline(always)]
pub fn cvt_f16x2_e2m1x4(word: u32) -> [u32; 4] {
    let (p0, p1, p2, p3): (u32, u32, u32, u32);
    // SAFETY: register-only conversions with no memory access and no warp-level semantics. The
    // word is split into its four bytes (`mov.b32` unpacking into `.b8` registers, byte 0 first);
    // the instruction puts a byte's upper nibble in the upper half.
    unsafe {
        ptx_asm!(
            "{ .reg .b8 b0, b1, b2, b3; mov.b32 {b0, b1, b2, b3}, %4; cvt.rn.f16x2.e2m1x2 %0, b0; cvt.rn.f16x2.e2m1x2 %1, b1; cvt.rn.f16x2.e2m1x2 %2, b2; cvt.rn.f16x2.e2m1x2 %3, b3; }",
            out("=r") p0,
            out("=r") p1,
            out("=r") p2,
            out("=r") p3,
            in("r") word,
            options(register_only),
        );
    }
    [p0, p1, p2, p3]
}
