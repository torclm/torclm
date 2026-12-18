//! Checks of the FP8 KV cache's kernels (0.4.0): the row roundings (`kv_fp8_quantize`,
//! `kv_fp8_dequantize`), the store into an FP8 pool (`qk_norm_rope_store_fp8`) and the decode
//! attention over it (`attention_decode_split_fp8`, then `attention_decode_merge`).
//!
//! The bounds, committed before the kernels first ran, and never loosened:
//!
//! - **The roundings: zero.** Codes and scale bits must equal `torclm_reference::fp8_rows` on the
//!   committed vectors (the edges of the rounding: an all-zero row, `−0`, `x / s` just above 448,
//!   a subnormal scale, ties, the byte order of a pair) and on 1,048,576 random rows; the values
//!   read back must equal `kv_read`'s bits.
//! - **The store: zero.** Every row it writes is, bit for bit, `kv_fp8_quantize` of the BF16 row
//!   `qk_norm_rope_store` writes (the queries equal too), and every slot it does not write keeps
//!   its bytes.
//! - **The decode attention: the BF16 kernel's own bound, on the dequantized values.** Over an FP8
//!   pool it must equal, bit for bit, `attention_decode` over the pool `kv_fp8_dequantize` makes
//!   of it, at every context and batch the BF16 kernel is checked at; against float64 it is held
//!   to `bounds::attention_rescaled` with the decode kernel's depth and rescales, the reference
//!   computed on the CPU's reading of the codes (`kv_read`); the exact-input case (equal scores,
//!   integer values that the FP8 rows hold exactly) to zero. A decode row's bits do not depend
//!   on the rows beside it.
//! - **Planted faults** (`kv_fp8_planted`), each of which must fail the same comparator at the
//!   planted row and key/value head and nowhere else: the neighbour head's scale, the previous
//!   position's scale, an inverted scale (`1 / s`), one code byte flipped, for the keys and for
//!   the values.
//! - **Refusals** (`kv_fp8_refuses_bad_shapes`), with nothing launched.
//! - **The sanitizer's reduced case** (`kv_fp8_small`): the four kernels on a few rows, with the
//!   comparisons above.

mod bench;
mod decode;
mod planted;
mod refusals;
pub(crate) mod rows;
mod small;
mod store;

use cuda_core::{DeviceBuffer, DeviceCopy};
use torclm_gpu::Gpu;
use torclm_kernels::Bf16;
use torclm_kernels::attention_decode::AttentionDecodeKernels;
use torclm_kernels::kv_fp8::{KvFp8, KvFp8Kernels, ROW};
use torclm_kernels::paged::{BLOCK_SIZE, PagedRows, RowSet};
use torclm_reference::fp8_rows::{bf16_to_f32, kv_read};

use crate::checks::Check;
use crate::kernels_attention::{HEAD_DIM, HEADS, KV_HEADS, SLOT, scale, table_matrix};
use crate::kernels_attention_fast::{Launch, Pool, decode_scratch, exact_splits};
use crate::kernels_rows::text;
use crate::kit::{download, random_bf16, splitmix, upload};

/// Every check of the FP8 KV kernels, in the order they run.
pub fn all() -> Vec<Check> {
    vec![
        (
            "kv_fp8_quantize_matches_cpu",
            rows::kv_fp8_quantize_matches_cpu,
        ),
        (
            "kv_fp8_dequantize_matches_cpu",
            rows::kv_fp8_dequantize_matches_cpu,
        ),
        (
            "qk_norm_rope_store_fp8_equals_quantized_bf16",
            store::qk_norm_rope_store_fp8_equals_quantized_bf16,
        ),
        (
            "attention_decode_fp8_equals_bf16_on_dequantized",
            decode::attention_decode_fp8_equals_bf16_on_dequantized,
        ),
        (
            "attention_decode_fp8_matches_cpu",
            decode::attention_decode_fp8_matches_cpu,
        ),
        (
            "attention_decode_fp8_batch_invariance",
            decode::attention_decode_fp8_batch_invariance,
        ),
        ("kv_fp8_planted", planted::kv_fp8_planted),
        ("kv_fp8_small", small::kv_fp8_small),
        (
            "kv_fp8_refuses_bad_shapes",
            refusals::kv_fp8_refuses_bad_shapes,
        ),
        ("kv_fp8_bench", bench::kv_fp8_bench),
    ]
}

/// An FP8 pool on the device and its contents on the host: codes `[slot][kv_head][128]` and
/// scales `[slot][kv_head]`, keys and values.
pub(crate) struct Fp8Pool {
    pub(crate) blocks: usize,
    pub(crate) k: Vec<u8>,
    pub(crate) k_scales: Vec<f32>,
    pub(crate) v: Vec<u8>,
    pub(crate) v_scales: Vec<f32>,
    pub(crate) k_device: DeviceBuffer<u8>,
    pub(crate) k_scales_device: DeviceBuffer<f32>,
    pub(crate) v_device: DeviceBuffer<u8>,
    pub(crate) v_scales_device: DeviceBuffer<f32>,
}

impl Fp8Pool {
    /// The pool `kv_fp8_quantize` makes of a BF16 pool of `blocks` blocks.
    pub(crate) fn quantized(
        gpu: &Gpu,
        kernels: &KvFp8Kernels,
        blocks: usize,
        (k, v): (&DeviceBuffer<Bf16>, &DeviceBuffer<Bf16>),
    ) -> Result<Fp8Pool, String> {
        let rows = blocks * BLOCK_SIZE * KV_HEADS;
        let s = gpu.stream();
        let codes = || DeviceBuffer::<u8>::zeroed(s, rows * ROW).map_err(text);
        let scales = || DeviceBuffer::<f32>::zeroed(s, rows).map_err(text);
        let (mut k_device, mut k_scales_device) = (codes()?, scales()?);
        let (mut v_device, mut v_scales_device) = (codes()?, scales()?);
        kernels
            .quantize(s, k, rows, &mut k_device, &mut k_scales_device)
            .map_err(text)?;
        kernels
            .quantize(s, v, rows, &mut v_device, &mut v_scales_device)
            .map_err(text)?;
        Ok(Fp8Pool {
            blocks,
            k: to_host(gpu, &k_device)?,
            k_scales: to_host(gpu, &k_scales_device)?,
            v: to_host(gpu, &v_device)?,
            v_scales: to_host(gpu, &v_scales_device)?,
            k_device,
            k_scales_device,
            v_device,
            v_scales_device,
        })
    }

    /// The pool of the given host contents, uploaded.
    pub(crate) fn from_host(
        gpu: &Gpu,
        blocks: usize,
        (k, k_scales): (Vec<u8>, Vec<f32>),
        (v, v_scales): (Vec<u8>, Vec<f32>),
    ) -> Result<Fp8Pool, String> {
        let s = gpu.stream();
        let pool = Fp8Pool {
            blocks,
            k_device: DeviceBuffer::from_host(s, &k).map_err(text)?,
            k_scales_device: DeviceBuffer::from_host(s, &k_scales).map_err(text)?,
            v_device: DeviceBuffer::from_host(s, &v).map_err(text)?,
            v_scales_device: DeviceBuffer::from_host(s, &v_scales).map_err(text)?,
            k,
            k_scales,
            v,
            v_scales,
        };
        s.synchronize().map_err(text)?;
        Ok(pool)
    }

    /// The device pool, as the kernels take it.
    pub(crate) fn view(&self) -> KvFp8<'_> {
        KvFp8 {
            k: &self.k_device,
            k_scales: &self.k_scales_device,
            v: &self.v_device,
            v_scales: &self.v_scales_device,
        }
    }

    /// The BF16 pool the CPU reads from these codes (`kv_read`, each value as float64) beside the
    /// one `kv_fp8_dequantize` makes on the device. Fails when the two differ in any bit: the
    /// float64 reference and the BF16 kernel then read the same values.
    pub(crate) fn dequantized(&self, gpu: &Gpu, kernels: &KvFp8Kernels) -> Result<Pool, String> {
        let rows = self.k_scales.len();
        let s = gpu.stream();
        let mut halves = Vec::new();
        for (codes, scales, codes_d, scales_d) in [
            (
                &self.k,
                &self.k_scales,
                &self.k_device,
                &self.k_scales_device,
            ),
            (
                &self.v,
                &self.v_scales,
                &self.v_device,
                &self.v_scales_device,
            ),
        ] {
            let mut out = DeviceBuffer::<Bf16>::zeroed(s, rows * ROW).map_err(text)?;
            kernels
                .dequantize(s, codes_d, scales_d, rows, &mut out)
                .map_err(text)?;
            let got = download(gpu, &out)?;
            let want = cpu_read(codes, scales);
            if let Some(i) = (0..want.len()).find(|&i| got[i].to_bits() != want[i].to_bits()) {
                return Err(format!(
                    "kv_fp8_dequantize: value {i} (row {}) is {}, kv_read says {}",
                    i / ROW,
                    got[i],
                    want[i]
                ));
            }
            halves.push((want, out));
        }
        let (v, v_device) = halves.pop().expect("two halves");
        let (k, k_device) = halves.pop().expect("two halves");
        Ok(Pool {
            blocks: self.blocks,
            k,
            v,
            k_device,
            v_device,
        })
    }
}

/// The values the CPU reads from `codes` with their row's scale (`kv_read`), as float64.
pub(crate) fn cpu_read(codes: &[u8], scales: &[f32]) -> Vec<f64> {
    codes
        .iter()
        .enumerate()
        .map(|(i, &c)| f64::from(bf16_to_f32(kv_read(c, scales[i / ROW]))))
        .collect()
}

/// A buffer's contents, after the queued work.
pub(crate) fn to_host<T: DeviceCopy>(
    gpu: &Gpu,
    buffer: &DeviceBuffer<T>,
) -> Result<Vec<T>, String> {
    let host = buffer.to_host_vec(gpu.stream()).map_err(text)?;
    gpu.stream().synchronize().map_err(text)?;
    Ok(host)
}

/// `n` BF16-exact values in `[-max, max]` from `seed`, each row of 128 multiplied by its own power
/// of two from `2^-6` to `2^2`, so the pool's scales differ from row to row (by up to 2^8) and a
/// scale read for the wrong row shows.
pub(crate) fn varied_rows(seed: u64, n: usize, max: f64) -> Vec<f64> {
    let mut values = random_bf16(seed, n, max);
    let mut state = seed ^ 0x5bd1_e995;
    for row in values.chunks_mut(ROW) {
        let factor = 2f64.powi((splitmix(&mut state) % 9) as i32 - 6);
        for x in row {
            *x *= factor;
        }
    }
    values
}

/// A BF16 pool of `blocks` blocks of [`varied_rows`] keys (up to 1) and values (up to 2).
pub(crate) fn varied_pool(gpu: &Gpu, seed: u64, blocks: usize) -> Result<Pool, String> {
    let n = blocks * BLOCK_SIZE * SLOT;
    Pool::new(
        gpu,
        blocks,
        varied_rows(seed, n, 1.0),
        varied_rows(seed + 1, n, 2.0),
    )
}

/// The FP8 decode attention over `fp8` for the rows `rows` of `launch` (every row when `None`),
/// with the softmax scale `softmax_scale` (the checks' `scale()` when `None`); returns the output,
/// which starts as zeros.
pub(crate) fn run_fp8(
    gpu: &Gpu,
    fp8: &Fp8Pool,
    launch: &Launch,
    rows: Option<&[u32]>,
    softmax_scale: Option<f32>,
) -> Result<Vec<f64>, String> {
    let s = gpu.stream();
    let (matrix, width) = table_matrix(&launch.tables);
    let paged = PagedRows::new(
        s,
        &launch.positions,
        &launch.seq,
        &matrix,
        width,
        fp8.blocks,
    )
    .map_err(text)?;
    let all: Vec<u32> = (0..launch.rows() as u32).collect();
    let set = RowSet::new(s, rows.unwrap_or(&all), launch.rows()).map_err(text)?;
    let kernels = AttentionDecodeKernels::load(gpu.context()).map_err(text)?;
    let q = upload(gpu, &launch.q)?;
    let mut out = upload(gpu, &vec![0.0; launch.q.len()])?;
    let mut scratch = decode_scratch(gpu, paged.positions_end())?;
    kernels
        .attention_fp8(
            s,
            &q,
            fp8.view(),
            &paged,
            &set,
            launch.heads,
            KV_HEADS,
            HEAD_DIM,
            softmax_scale.unwrap_or_else(scale),
            &mut scratch,
            &mut out,
            exact_splits(&paged),
        )
        .map_err(text)?;
    download(gpu, &out)
}

/// The value index of (row, head, dimension) in an output of [`HEADS`] heads a row.
pub(crate) fn row_of(index: usize) -> (usize, usize) {
    (index / (HEADS * HEAD_DIM), index / HEAD_DIM % HEADS)
}
