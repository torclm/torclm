//! The activations' scratch of the quantized products (W8A8, W4A4) and the mark a producer
//! leaves on it. Re-exported by [`linear`](super).

use cuda_core::DeviceBuffer;
use torclm_gpu::{Gpu, PrefixMut, prefix_mut};
use torclm_kernels::Bf16;

use super::super::{holds, product, shape_error};
use crate::ModelError;

/// What a producer's codes stand for.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(super) enum A8Source {
    /// The BF16 buffer at this device address, which the producer also wrote.
    Buffer(u64),
    /// No BF16 copy: the producer wrote only the codes and scales ([`linear_from_a8`] reads them).
    CodesOnly,
}

/// The input of a W8A8 product, as a producer wrote it: what it stands for, how many rows of how
/// many values.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(super) struct A8Ready {
    pub(super) source: A8Source,
    pub(super) rows: usize,
    pub(super) k: usize,
    /// The bits of the static `input_scale` the codes were made with (W4A4); 0 for W8A8, whose
    /// scales are per block, dynamic.
    pub(super) scale: u32,
}

/// Takes `mark` for a product that reads `want` (`rows x k`): `Ok(true)` when the scratch holds
/// exactly that input, `Ok(false)` when it holds nothing for it (the product quantizes its input
/// itself), refused when it holds codes with no BF16 copy for a product that reads a BF16 buffer,
/// or when a product from the codes finds none (`want` [`A8Source::CodesOnly`]).
pub(super) fn take_mark(
    mark: Option<A8Ready>,
    want: A8Source,
    rows: usize,
    k: usize,
) -> Result<bool, ModelError> {
    take_mark_scaled(mark, want, rows, k, 0)
}

/// [`take_mark`] for codes made with a static input scale (W4A4, `scale` its bits): a mark made
/// with another scale is not the product's input (a BF16 product quantizes again; a product from
/// the codes is refused).
pub(super) fn take_mark_scaled(
    mark: Option<A8Ready>,
    want: A8Source,
    rows: usize,
    k: usize,
    scale: u32,
) -> Result<bool, ModelError> {
    let want = A8Ready {
        source: want,
        rows,
        k,
        scale,
    };
    match (mark, want.source) {
        (Some(mark), _) if mark == want => Ok(true),
        (Some(mark), A8Source::Buffer(_)) if mark.source == A8Source::CodesOnly => {
            Err(shape_error(
                "a8",
                format!(
                    "the scratch holds the codes of {} x {} values with no BF16 copy, and the next \
                 product reads a BF16 input; only `linear_from_a8` reads such codes",
                    mark.rows, mark.k
                ),
            ))
        }
        (_, A8Source::Buffer(_)) => Ok(false),
        (_, A8Source::CodesOnly) => Err(shape_error(
            "a8",
            format!("no producer wrote the codes of {rows} x {k} values for `linear_from_a8`"),
        )),
    }
}

/// FP8 activations for the W8A8 product: the e4m3 codes (`rows x k`) and the FP32 scales
/// (`[rows][k / 128]`) of a projection's input, in buffers sized once for the most rows of a
/// step and the widest input; each launch takes views of exactly its `rows x k`
/// ([`torclm_gpu::prefix_mut`]), the W8A8 kernels' contract. Empty (and never used) unless
/// [`A8Scratch::new`] made it with room: the workspace's under `gemm_a=fp8`
/// (`Workspace::enable_a8`).
pub struct A8Scratch {
    /// The codes, one byte a value (W4A4: the packed codes, two values a byte).
    pub codes: DeviceBuffer<u8>,
    /// The scales, one per row and 128 values (W8A8; empty under W4A4).
    pub scales: DeviceBuffer<f32>,
    /// The E4M3 block scales of W4A4, one per row and 16 values (empty under W8A8).
    pub a4_scales: DeviceBuffer<u8>,
    /// Set by a producer that wrote the codes of its output; taken by the next [`linear`].
    pub(super) ready: Option<A8Ready>,
}

impl A8Scratch {
    /// Bytes of a scratch for `rows` rows of up to `max_k` values: `rows · max_k` codes and
    /// `rows · max_k / 128` FP32 scales. `None` when it overflows.
    pub fn bytes(rows: usize, max_k: usize) -> Option<u64> {
        let codes = (rows as u64).checked_mul(max_k as u64)?;
        codes.checked_add(codes.checked_div(128)?.checked_mul(4)?)
    }

    /// No room: the scratch of a workspace without W8A8 (nothing is allocated).
    pub fn empty(gpu: &Gpu) -> Result<A8Scratch, ModelError> {
        A8Scratch::new(gpu, 0, 0)
    }

    /// A scratch for `rows` rows of up to `max_k` values (`max_k` a multiple of 128; refused
    /// otherwise), zeroed.
    pub fn new(gpu: &Gpu, rows: usize, max_k: usize) -> Result<A8Scratch, ModelError> {
        if !max_k.is_multiple_of(128) {
            return Err(shape_error(
                "a8",
                format!("rows of {max_k} values; W8A8 inputs are multiples of 128"),
            ));
        }
        let codes = product("a8", rows, max_k)?;
        Ok(A8Scratch {
            codes: torclm_gpu::alloc::zeroed(gpu.stream(), codes)?,
            scales: torclm_gpu::alloc::zeroed(gpu.stream(), codes / 128)?,
            a4_scales: torclm_gpu::alloc::zeroed(gpu.stream(), 0)?,
            ready: None,
        })
    }

    /// Bytes of a W4A4 scratch for `rows` rows of up to `max_k` values: `rows · max_k / 2` packed
    /// codes and `rows · max_k / 16` block scales. `None` when it overflows.
    pub fn bytes_a4(rows: usize, max_k: usize) -> Option<u64> {
        let values = (rows as u64).checked_mul(max_k as u64)?;
        (values / 2).checked_add(values / 16)
    }

    /// A W4A4 scratch (FP4 activations, `gemm_a=fp4`) for `rows` rows of up to `max_k` values
    /// (`max_k` a multiple of 128; refused otherwise), zeroed: the packed codes in
    /// [`codes`](Self::codes), the block scales in [`a4_scales`](Self::a4_scales).
    pub fn new_a4(gpu: &Gpu, rows: usize, max_k: usize) -> Result<A8Scratch, ModelError> {
        if !max_k.is_multiple_of(128) {
            return Err(shape_error(
                "a4",
                format!("rows of {max_k} values; W4A4 inputs are multiples of 128"),
            ));
        }
        let values = product("a4", rows, max_k)?;
        Ok(A8Scratch {
            codes: torclm_gpu::alloc::zeroed(gpu.stream(), values / 2)?,
            scales: torclm_gpu::alloc::zeroed(gpu.stream(), 0)?,
            a4_scales: torclm_gpu::alloc::zeroed(gpu.stream(), values / 16)?,
            ready: None,
        })
    }

    /// The packed codes and block scales of `rows x k` FP4 activations: views of exactly
    /// `rows · k / 2` and `rows · k / 16` bytes. Refused when the scratch is smaller, or `k` is
    /// not a multiple of 128.
    #[allow(clippy::type_complexity)]
    pub fn a4_views(
        &mut self,
        rows: usize,
        k: usize,
    ) -> Result<(PrefixMut<'_, u8>, PrefixMut<'_, u8>), ModelError> {
        if !k.is_multiple_of(128) {
            return Err(shape_error(
                "a4",
                format!("rows of {k} values; W4A4 inputs are multiples of 128"),
            ));
        }
        let values = product("a4", rows, k)?;
        holds("a4", "packed codes", self.codes.len(), values / 2)?;
        holds("a4", "block scales", self.a4_scales.len(), values / 16)?;
        Ok((
            prefix_mut(&mut self.codes, values / 2)?,
            prefix_mut(&mut self.a4_scales, values / 16)?,
        ))
    }

    /// The codes and scales of `rows x k` activations: views of exactly `rows · k` codes and
    /// `rows · k / 128` scales. Refused when the scratch is smaller, or `k` is not a multiple of
    /// 128.
    #[allow(clippy::type_complexity)]
    pub fn views(
        &mut self,
        rows: usize,
        k: usize,
    ) -> Result<(PrefixMut<'_, u8>, PrefixMut<'_, f32>), ModelError> {
        if !k.is_multiple_of(128) {
            return Err(shape_error(
                "a8",
                format!("rows of {k} values; W8A8 inputs are multiples of 128"),
            ));
        }
        let values = product("a8", rows, k)?;
        holds("a8", "codes", self.codes.len(), values)?;
        holds("a8", "scales", self.scales.len(), values / 128)?;
        Ok((
            prefix_mut(&mut self.codes, values)?,
            prefix_mut(&mut self.scales, values / 128)?,
        ))
    }

    /// Records that the codes and scales now hold `rows x k` values of `source`, quantized, and
    /// that `source` holds the same values in BF16: what a producer that quantizes as it writes
    /// both calls after its launch.
    pub fn mark_ready(&mut self, source: &DeviceBuffer<Bf16>, rows: usize, k: usize) {
        self.ready = Some(A8Ready {
            source: A8Source::Buffer(source.cu_deviceptr()),
            rows,
            k,
            scale: 0,
        });
    }

    /// [`mark_ready`](Self::mark_ready) for NVFP4 codes made with the static `input_scale` (W4A4):
    /// only a W4A4 product with that input scale takes them.
    pub fn mark_ready_a4(
        &mut self,
        source: &DeviceBuffer<Bf16>,
        rows: usize,
        k: usize,
        input_scale: f32,
    ) {
        self.ready = Some(A8Ready {
            source: A8Source::Buffer(source.cu_deviceptr()),
            rows,
            k,
            scale: input_scale.to_bits(),
        });
    }

    /// [`mark_codes_only`](Self::mark_codes_only) for NVFP4 codes made with the static
    /// `input_scale` (W4A4): only [`linear_from_a4`](super::linear_from_a4) with that input scale
    /// takes them.
    pub fn mark_codes_only_a4(&mut self, rows: usize, k: usize, input_scale: f32) {
        self.ready = Some(A8Ready {
            source: A8Source::CodesOnly,
            rows,
            k,
            scale: input_scale.to_bits(),
        });
    }

    /// Records that the codes and scales now hold `rows x k` quantized values that no BF16 buffer
    /// holds: what a producer that writes only the codes calls after its launch. Only
    /// [`linear_from_a8`] takes this mark; any other product refuses it.
    pub fn mark_codes_only(&mut self, rows: usize, k: usize) {
        self.ready = Some(A8Ready {
            source: A8Source::CodesOnly,
            rows,
            k,
            scale: 0,
        });
    }

    /// True (once: the mark is taken) when the scratch holds `x`'s `rows x k` values, quantized;
    /// refused when it holds codes with no BF16 copy.
    pub(super) fn take_ready_for(
        &mut self,
        x: &DeviceBuffer<Bf16>,
        rows: usize,
        k: usize,
        scale: u32,
    ) -> Result<bool, ModelError> {
        take_mark_scaled(
            self.ready.take(),
            A8Source::Buffer(x.cu_deviceptr()),
            rows,
            k,
            scale,
        )
    }
}
