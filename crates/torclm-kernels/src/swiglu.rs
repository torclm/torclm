//! SwiGLU: `out = round(round(silu(gate)) * up)`, one thread per element.
//!
//! The input is the fused gate/up projection's output: each of `rows` rows holds the
//! `inter` gate values, then the `inter` up values (`[row][gate | up]`, as one matrix product
//! over the stacked `gate_proj` and `up_proj` weights writes it); the output is `[row][inter]`.
//!
//! `silu(g) = g / (1 + exp(-g))` is computed in FP32 and rounded to BF16 before the multiply by
//! `up`, then the product is rounded again: the two roundings the model makes. The kernel is its
//! own readable reference; a vectorised version would only move more values per thread.
//!
//! **`swiglu_apply_a8`** (0.4.0 K6, W8A8): the same values, quantized for the `down` projection
//! as they are made, so neither a BF16 `out` nor a separate quantizer pass touches memory again.
//! One warp a block of 128 values of a row: lane `l` makes values `4 l .. 4 l + 4` by
//! `swiglu_apply`'s two roundings, then the block's e4m3 codes and scale by
//! `gemm_w8a8_quantize`'s rule ([`quantize_four`]), bit for bit the quantizer's on
//! `swiglu_apply`'s output (`swiglu_a8_equals_standalone_quantize`). It writes the codes and the
//! scales only: under W8A8 nothing else reads the activation.

use std::sync::Arc;

use cuda_core::{CudaContext, CudaStream, DeviceBuffer, LaunchConfig1D};
use cuda_device::thread::ThreadIndex;
use cuda_device::vector::U32x2;
use cuda_device::{
    DisjointSlice, cuda_module, kernel, launch_contract, programmatic_dependent_launch, thread,
};
use torclm_gpu::{GpuError, KernelResources, kernel_resources};

use crate::Bf16;
use crate::fp8::BLOCK;
use crate::gemm_w8a8::{quantize_four, widen_four};
use crate::gemv::{ALIGNMENT, misaligned};
use crate::registry::ModuleInfo;

/// Threads in a block: the kernel's `block = (256, 1, 1)`, kept equal by hand.
pub const BLOCK_THREADS: u32 = 256;

/// This module in the [registry](crate::registry).
pub const INFO: ModuleInfo = ModuleInfo {
    name: "swiglu",
    kernels: &[
        "swiglu_apply",
        "swiglu_apply_a8",
        "swiglu_apply_pdl",
        "swiglu_apply_a8_pdl",
    ],
};

/// Blocks of 128 values a block of `swiglu_apply_a8` quantizes, one a warp.
const A8_BLOCKS_PER_BLOCK: usize = BLOCK_THREADS as usize / 32;

#[cuda_module]
mod kernels {
    use super::*;

    /// Thread `t` (`t < rows * inter`) is value `c = t % inter` of row `r = t / inter`: it
    /// writes `out[t] = round(round(silu(g)) * u)` with `g = gate_up[r][c]` and
    /// `u = gate_up[r][inter + c]` (rows of `2 inter` values).
    #[kernel]
    #[launch_contract(
        domain = 1,
        block = (256, 1, 1),
        requires = (gate_up.len() >= rows * inter * 2, out.len() >= rows * inter)
    )]
    pub fn swiglu_apply(gate_up: &[Bf16], rows: u64, inter: u64, mut out: DisjointSlice<Bf16>) {
        apply_body(gate_up, rows, inter, thread::index_1d(), &mut out);
    }

    /// `swiglu_apply` launched with programmatic dependent launch: the same body.
    #[kernel]
    #[launch_contract(
        domain = 1,
        block = (256, 1, 1),
        requires = (gate_up.len() >= rows * inter * 2, out.len() >= rows * inter)
    )]
    #[programmatic_dependent_launch]
    pub fn swiglu_apply_pdl(gate_up: &[Bf16], rows: u64, inter: u64, mut out: DisjointSlice<Bf16>) {
        apply_body(gate_up, rows, inter, thread::index_1d(), &mut out);
    }

    /// The body of `swiglu_apply` and its twin: waits first ([PDL contract](crate::pdl)), lets
    /// the kernel after it start once the value is made.
    #[inline(always)]
    fn apply_body(
        gate_up: &[Bf16],
        rows: u64,
        inter: u64,
        idx: ThreadIndex<'_>,
        out: &mut DisjointSlice<Bf16>,
    ) {
        crate::pdl::wait();
        let t = idx.get();
        let (rows, inter) = (rows as usize, inter as usize);
        if inter == 0 || t >= rows * inter {
            return;
        }
        let gate_at = (t / inter) * 2 * inter + t % inter;
        // SAFETY: t < rows * inter, so row t / inter < rows and gate_at + inter <
        // rows * 2 * inter <= gate_up.len() (launch contract).
        let (g, u) = unsafe {
            (
                gate_up.get_unchecked(gate_at).to_f32(),
                gate_up.get_unchecked(gate_at + inter).to_f32(),
            )
        };
        let silu = Bf16::from_f32(g / (1.0 + (-g).exp())).to_f32();
        crate::pdl::trigger(crate::pdl::TRIGGER_ROWS);
        // Each thread writes only the slot of its own index.
        if let Some(slot) = out.get_mut(idx) {
            *slot = Bf16::from_f32(silu * u);
        }
    }

    /// Warp `v` of block `b` makes block `q = 8 b + v` of the activation, flattened (row
    /// `q / (inter / 128)`, values `128 (q % (inter / 128)) ..` of it): lane `l` its values
    /// `4 l .. 4 l + 4`, each `round(round(silu(g)) * u)` as `swiglu_apply` makes it, then their
    /// codes to `codes[128 q + 4 l ..]` and lane 0 the block's scale to `scales[q]`. `inter` is a
    /// multiple of 128 and `gate_up` starts on a 16-byte boundary (host checks).
    #[kernel]
    #[launch_contract(
        domain = 1,
        block = (256, 1, 1),
        requires = (
            gate_up.len() >= rows * inter * 2,
            codes.len() >= rows * inter,
            scales.len() * 128 >= rows * inter
        )
    )]
    pub fn swiglu_apply_a8(
        gate_up: &[Bf16],
        rows: u64,
        inter: u64,
        mut codes: DisjointSlice<u8>,
        mut scales: DisjointSlice<f32>,
    ) {
        a8_body(gate_up, rows, inter, &mut codes, &mut scales);
    }

    /// `swiglu_apply_a8` launched with programmatic dependent launch: the same body.
    #[kernel]
    #[launch_contract(
        domain = 1,
        block = (256, 1, 1),
        requires = (
            gate_up.len() >= rows * inter * 2,
            codes.len() >= rows * inter,
            scales.len() * 128 >= rows * inter
        )
    )]
    #[programmatic_dependent_launch]
    pub fn swiglu_apply_a8_pdl(
        gate_up: &[Bf16],
        rows: u64,
        inter: u64,
        mut codes: DisjointSlice<u8>,
        mut scales: DisjointSlice<f32>,
    ) {
        a8_body(gate_up, rows, inter, &mut codes, &mut scales);
    }

    /// The body of `swiglu_apply_a8` and its twin: waits first ([PDL contract](crate::pdl)), lets
    /// the kernel after it start once the block's values are made.
    #[inline(always)]
    fn a8_body(
        gate_up: &[Bf16],
        rows: u64,
        inter: u64,
        codes: &mut DisjointSlice<u8>,
        scales: &mut DisjointSlice<f32>,
    ) {
        crate::pdl::wait();
        let tid = thread::threadIdx_x() as usize;
        let (rows, inter) = (rows as usize, inter as usize);
        let row_blocks = inter / BLOCK;
        let q = thread::blockIdx_x() as usize * A8_BLOCKS_PER_BLOCK + tid / 32;
        // The return depends on the warp only: a warp that reaches the butterfly has 32 lanes.
        if row_blocks == 0 || q >= rows * row_blocks {
            return;
        }
        let lane = tid % 32;
        let (row, c) = (q / row_blocks, (q % row_blocks) * BLOCK + 4 * lane);
        let gate_at = row * 2 * inter + c;
        // SAFETY: row < rows and c + 4 <= inter, so gate_at + inter + 4 <= rows * 2 * inter <=
        // gate_up.len() (launch contract); `gate_up` starts on a 16-byte boundary (host check) and
        // both indices are multiples of 4 values (inter a multiple of 128), so the 8 bytes are
        // aligned.
        let (g, u) = unsafe {
            let at = gate_up.as_ptr();
            (
                widen_four((*at.add(gate_at).cast::<U32x2>()).to_array()),
                widen_four((*at.add(gate_at + inter).cast::<U32x2>()).to_array()),
            )
        };
        let mut v = [0.0f32; 4];
        let mut j = 0usize;
        while j < 4 {
            crate::pdl::unroll!();
            // `swiglu_apply`'s two roundings, the same operations in the same order.
            let silu = Bf16::from_f32(g[j] / (1.0 + (-g[j]).exp())).to_f32();
            v[j] = Bf16::from_f32(silu * u[j]).to_f32();
            j += 1;
        }
        crate::pdl::trigger(crate::pdl::TRIGGER_ROWS);
        let (pairs, scale) = quantize_four(v);
        let at = q * BLOCK + 4 * lane;
        // SAFETY: at + 3 < rows * inter <= codes.len() and q < rows * inter / 128 <=
        // scales.len() (launch contract); each code has one writer (its lane), the scale one
        // (lane 0 of the block's warp).
        unsafe {
            *codes.get_unchecked_mut(at) = pairs[0] as u8;
            *codes.get_unchecked_mut(at + 1) = (pairs[0] >> 8) as u8;
            *codes.get_unchecked_mut(at + 2) = pairs[1] as u8;
            *codes.get_unchecked_mut(at + 3) = (pairs[1] >> 8) as u8;
            if lane == 0 {
                *scales.get_unchecked_mut(q) = scale;
            }
        }
    }
}

/// The SwiGLU kernel, loaded on a device.
pub struct SwigluKernels {
    module: kernels::LoadedModule,
    pdl: bool,
}

impl SwigluKernels {
    /// Loads the kernels compiled into this program (`cargo oxide build`, never JIT).
    pub fn load(ctx: &Arc<CudaContext>) -> Result<Self, GpuError> {
        // SAFETY: the module is this crate's own `#[cuda_module]`, and the artifact that
        // `cargo oxide build` embeds is compiled from exactly this source.
        let module = unsafe { kernels::load(ctx) }.map_err(|e| GpuError::KernelModule {
            detail: e.to_string(),
        })?;
        Ok(Self { module, pdl: false })
    }

    /// Launches the PDL entries (`swiglu_apply_pdl`, `swiglu_apply_a8_pdl`) from now on when `on`, the plain ones when off (the
    /// default).
    pub fn set_pdl(&mut self, on: bool) {
        self.pdl = on;
    }

    /// `out[r][c] = round(round(silu(gate_up[r][c])) * gate_up[r][inter + c])` for `rows` rows
    /// of `inter` values, `gate_up` holding rows of `2 inter` (the gate, then the up
    /// projection). Asynchronous: ordered on `stream`. Refused ([`GpuError::KernelLaunch`]) when
    /// `gate_up` holds fewer than `rows * 2 inter` values, `out` fewer than `rows * inter`, or a
    /// size overflows.
    pub fn swiglu(
        &self,
        stream: &CudaStream,
        gate_up: &DeviceBuffer<Bf16>,
        out: &mut DeviceBuffer<Bf16>,
        rows: usize,
        inter: usize,
    ) -> Result<(), GpuError> {
        let launch_error = |detail: String| GpuError::KernelLaunch {
            kernel: "swiglu_apply",
            detail,
        };
        let n = rows
            .checked_mul(inter)
            .filter(|n| n.checked_mul(2).is_some())
            .ok_or_else(|| launch_error(format!("{rows} rows of {inter} values overflow")))?;
        let blocks = u32::try_from(n.div_ceil(BLOCK_THREADS as usize))
            .map_err(|_| launch_error(format!("{n} values do not fit one grid")))?;
        if blocks == 0 {
            return Ok(());
        }
        let config = LaunchConfig1D::new(blocks, BLOCK_THREADS, 0);
        crate::pdl::launch_entry!(
            self.module,
            self.pdl,
            config,
            launch_error,
            [prepare_swiglu_apply, swiglu_apply],
            [prepare_swiglu_apply_pdl, swiglu_apply_pdl],
            stream,
            (gate_up, rows as u64, inter as u64, out,)
        )
    }

    /// `swiglu`'s values quantized for the W8A8 product that reads them (`swiglu_apply_a8`):
    /// each row's every block of 128 activations to e4m3 `codes` (`rows x inter`) with one FP32
    /// scale in `scales` (`[rows][inter / 128]`), bit for bit `gemm_w8a8_quantize` on what
    /// [`swiglu`](Self::swiglu) writes. No BF16 activation is written.
    ///
    /// Refused ([`GpuError::KernelLaunch`]), with nothing launched, when `inter` is zero or not a
    /// multiple of 128, a size overflows or the grid does not fit 32 bits, `gate_up` holds fewer
    /// than `rows · 2 inter` values, `codes` fewer than `rows · inter`, `scales` not exactly
    /// `rows · inter / 128` (the W8A8 product's contract), or `gate_up` does not start on a
    /// 16-byte boundary.
    pub fn swiglu_a8(
        &self,
        stream: &CudaStream,
        gate_up: &DeviceBuffer<Bf16>,
        (codes, scales): (&mut DeviceBuffer<u8>, &mut DeviceBuffer<f32>),
        rows: usize,
        inter: usize,
    ) -> Result<(), GpuError> {
        let launch_error = |detail: String| GpuError::KernelLaunch {
            kernel: "swiglu_apply_a8",
            detail,
        };
        let blocks = a8_grid(
            (rows, inter),
            (gate_up.len(), codes.len(), scales.len()),
            gate_up.cu_deviceptr(),
        )
        .map_err(launch_error)?;
        let Some(blocks) = blocks else {
            return Ok(());
        };
        let config = LaunchConfig1D::new(blocks, BLOCK_THREADS, 0);
        crate::pdl::launch_entry!(
            self.module,
            self.pdl,
            config,
            launch_error,
            [prepare_swiglu_apply_a8, swiglu_apply_a8],
            [prepare_swiglu_apply_a8_pdl, swiglu_apply_a8_pdl],
            stream,
            (gate_up, rows as u64, inter as u64, codes, scales,)
        )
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

/// The host checks of `swiglu_apply_a8`, in order: `inter`, the sizes, the lengths (`gate_up`,
/// `codes`, `scales`), `gate_up`'s address, the grid. Returns the number of blocks, `None` when
/// `rows` is zero.
fn a8_grid(
    (rows, inter): (usize, usize),
    (gate_up, codes, scales): (usize, usize, usize),
    gate_up_address: u64,
) -> Result<Option<u32>, String> {
    if inter == 0 || !inter.is_multiple_of(BLOCK) {
        return Err(format!(
            "rows of {inter} values; inter must be a non-zero multiple of {BLOCK}"
        ));
    }
    let values = rows
        .checked_mul(inter)
        .filter(|n| n.checked_mul(2).is_some())
        .ok_or_else(|| format!("{rows} rows of {inter} values overflow"))?;
    for (what, have, need) in [("gate_up", gate_up, 2 * values), ("codes", codes, values)] {
        if have < need {
            return Err(format!("{what} holds {have} values, {need} are needed"));
        }
    }
    if scales != values / BLOCK {
        return Err(format!(
            "scales holds {scales} values; [{rows}][{inter}] has exactly {}",
            values / BLOCK
        ));
    }
    if rows == 0 {
        return Ok(None);
    }
    if misaligned(gate_up_address) {
        return Err(format!(
            "gate_up starts at an address that is not a multiple of {ALIGNMENT}"
        ));
    }
    let blocks = (values / BLOCK).div_ceil(A8_BLOCKS_PER_BLOCK);
    u32::try_from(blocks)
        .map(Some)
        .map_err(|_| format!("{blocks} blocks do not fit one grid"))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a8_launches_are_refused_or_sized() {
        let (rows, inter) = (3usize, 256usize);
        let ok = (2 * rows * inter, rows * inter, rows * inter / 128);
        let at = 1u64 << 20;
        assert_eq!(a8_grid((rows, inter), ok, at), Ok(Some(1)));
        assert_eq!(
            a8_grid(
                (4096, 12_288),
                (2 * 4096 * 12_288, 4096 * 12_288, 4096 * 96),
                at
            ),
            Ok(Some(4096 * 96 / 8))
        );
        assert_eq!(a8_grid((0, inter), (0, 0, 0), at), Ok(None));
        let refused = |r: Result<Option<u32>, String>, why: &str| {
            let err = r.unwrap_err();
            assert!(err.contains(why), "{why}: {err}");
        };
        refused(a8_grid((rows, 192), ok, at), "multiple of 128");
        refused(a8_grid((rows, 0), ok, at), "multiple of 128");
        refused(a8_grid((usize::MAX, inter), ok, at), "overflow");
        refused(
            a8_grid((rows, inter), (ok.0 - 1, ok.1, ok.2), at),
            "gate_up holds",
        );
        refused(
            a8_grid((rows, inter), (ok.0, ok.1 - 1, ok.2), at),
            "codes holds",
        );
        for scales in [ok.2 - 1, ok.2 + 1] {
            refused(
                a8_grid((rows, inter), (ok.0, ok.1, scales), at),
                "exactly 6",
            );
        }
        refused(a8_grid((rows, inter), ok, at + 8), "gate_up starts");
    }
}
