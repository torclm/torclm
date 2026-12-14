//! Checks of the fused projections: q, k and v as one matrix product, gate and up as one, and
//! the row kernels that read the fused output where it is.
//!
//! - `fused_linear_equals_separate`: for every kernel `blocks::linear` picks (one row on
//!   `gemv_reference`, 2 to 16 on `gemv_rows`, more on `gemm_mma`, and `gemm_mma` for every row
//!   count in the reproducible mode), at the served model's widths, the fused product's columns have
//!   the bits of the separate products, every value compared. Each output is one row of `x`
//!   against one row of `w` with the kernel's own arithmetic, which a wider `n` does not touch;
//!   this check is what shows it. A planted change of one value of the fused weight's key rows
//!   must then differ in that column only.
//! - `rmsnorm_strided_equals_contiguous`: the per-head norm of the queries and of the keys read
//!   straight out of fused q/k/v rows gives the bits of the norm of contiguous copies; a planted
//!   change of one key value in the fused rows changes that head's row only.

use std::path::Path;

use cuda_core::DeviceBuffer;
use torclm_gpu::Gpu;
use torclm_kernels::registry::{Kernels, LinearRoute, Projection};
use torclm_kernels::rmsnorm::RmsnormKernels;
use torclm_kernels::{Bf16, Strided};
use torclm_model::blocks::{A8Scratch, LinearWeight, linear};

use crate::checks::Check;
use crate::gemm_inputs::CHUNK_VALUES;
use crate::kernels_rows::{EPS, text, zeroed};
use crate::kit::random_bf16;

/// Every check of the fused projections, in the order they run.
pub fn all() -> Vec<Check> {
    vec![
        ("fused_linear_equals_separate", fused_linear_equals_separate),
        (
            "rmsnorm_strided_equals_contiguous",
            rmsnorm_strided_equals_contiguous,
        ),
    ]
}

/// The served model's hidden size, queries' and keys' widths, and intermediate size.
const HIDDEN: usize = 4096;
const Q: usize = 4096;
const KV: usize = 1024;
const INTER: usize = 12_288;

/// Row counts under the default route (one row, `gemv_rows`' range and its ends, the GEMM's
/// first row count and prompts), and under the reproducible one (the GEMM for all).
const DEFAULT_ROWS: [usize; 8] = [1, 2, 7, 16, 17, 128, 1143, 2048];
const REPRODUCIBLE_ROWS: [usize; 5] = [1, 2, 16, 17, 1143];

/// `n` random BF16 values in `[-scale, scale]`, generated a chunk at a time (no float64 copy of a
/// big matrix).
fn host_bf16(seed: u64, n: usize, scale: f64) -> Vec<Bf16> {
    let mut host = Vec::with_capacity(n);
    let mut chunk = 0u64;
    while host.len() < n {
        let len = CHUNK_VALUES.min(n - host.len());
        let fresh = random_bf16(seed.wrapping_mul(1_000_003).wrapping_add(chunk), len, scale);
        host.extend(fresh.iter().map(|&v| Bf16::from_f32(v as f32)));
        chunk += 1;
    }
    host
}

fn device(gpu: &Gpu, host: &[Bf16]) -> Result<DeviceBuffer<Bf16>, String> {
    let buffer = DeviceBuffer::from_host(gpu.stream(), host).map_err(text)?;
    gpu.stream().synchronize().map_err(text)?;
    Ok(buffer)
}

/// The first `len` values of `buffer` as raw BF16 bits, after the queued work.
fn bits(gpu: &Gpu, buffer: &DeviceBuffer<Bf16>, len: usize) -> Result<Vec<u16>, String> {
    let host = buffer.to_host_vec(gpu.stream()).map_err(text)?;
    Ok(host[..len].iter().map(|v| v.to_bits()).collect())
}

/// A fused weight's members on the device, each its own buffer, and the fused weight: the
/// members' rows stacked in order (what the loader places back to back).
struct Weights {
    widths: Vec<usize>,
    parts: Vec<DeviceBuffer<Bf16>>,
    fused: Vec<Bf16>,
}

impl Weights {
    fn new(gpu: &Gpu, seed: u64, widths: &[usize]) -> Result<Weights, String> {
        let total: usize = widths.iter().sum();
        let fused = host_bf16(seed, total * HIDDEN, 1.0);
        let mut parts = Vec::with_capacity(widths.len());
        let mut start = 0;
        for &width in widths {
            parts.push(device(
                gpu,
                &fused[start * HIDDEN..(start + width) * HIDDEN],
            )?);
            start += width;
        }
        Ok(Weights {
            widths: widths.to_vec(),
            parts,
            fused,
        })
    }

    fn total(&self) -> usize {
        self.widths.iter().sum()
    }
}

/// `y = x . w^T` for `rows` rows through `blocks::linear` (the route of `kernels`): the bits.
fn product(
    gpu: &Gpu,
    kernels: &Kernels,
    x: &DeviceBuffer<Bf16>,
    w: &DeviceBuffer<Bf16>,
    rows: usize,
    n: usize,
) -> Result<Vec<u16>, String> {
    let mut y = zeroed(gpu, rows * n)?;
    // BF16 weights: never W8A8, so the scratch stays empty (and the projection's name is moot).
    let mut a8 = A8Scratch::empty(gpu).map_err(text)?;
    linear(
        gpu,
        kernels,
        x,
        LinearWeight::Bf16(w),
        Projection::Qkv,
        &mut a8,
        rows,
        n,
        HIDDEN,
        &mut y,
    )
    .map_err(text)?;
    bits(gpu, &y, rows * n)
}

/// The first value where the fused output (`rows x total`) and the members' outputs disagree,
/// as `(row, column of the fused output, fused bits, member bits)`.
fn first_difference(
    fused: &[u16],
    parts: &[Vec<u16>],
    widths: &[usize],
    rows: usize,
) -> Option<(usize, usize, u16, u16)> {
    let total: usize = widths.iter().sum();
    for row in 0..rows {
        let mut start = 0;
        for (part, &width) in parts.iter().zip(widths) {
            for j in 0..width {
                let (a, b) = (fused[row * total + start + j], part[row * width + j]);
                if a != b {
                    return Some((row, start + j, a, b));
                }
            }
            start += width;
        }
    }
    None
}

fn fused_linear_equals_separate(gpu: &Gpu, _scratch: &Path) -> Result<(), String> {
    let mut kernels = Kernels::load(gpu.context()).map_err(text)?;
    let shapes: [(&str, Vec<usize>); 2] = [("q/k/v", vec![Q, KV, KV]), ("gate/up", vec![INTER; 2])];
    for (case, (name, widths)) in shapes.into_iter().enumerate() {
        let w = Weights::new(gpu, 300 + case as u64, &widths)?;
        let fused = device(gpu, &w.fused)?;
        let total = w.total();
        for (route, row_counts) in [
            (LinearRoute::GemvForSmallBatches, &DEFAULT_ROWS[..]),
            (LinearRoute::MmaAlways, &REPRODUCIBLE_ROWS[..]),
        ] {
            kernels.linear_route = route;
            for &rows in row_counts {
                let x = device(gpu, &host_bf16(310 + rows as u64, rows * HIDDEN, 1.0))?;
                let got = product(gpu, &kernels, &x, &fused, rows, total)?;
                let parts = w
                    .parts
                    .iter()
                    .zip(&w.widths)
                    .map(|(part, &width)| product(gpu, &kernels, &x, part, rows, width))
                    .collect::<Result<Vec<_>, _>>()?;
                if let Some((row, col, a, b)) = first_difference(&got, &parts, &w.widths, rows) {
                    return Err(format!(
                        "{name} {route:?} {rows} rows: fused output ({row}, {col}) has bits \
                         {a:#06x}, the separate product {b:#06x}"
                    ));
                }
            }
            println!(
                "INFO fused {name} ({total} x {HIDDEN}) {route:?}: bit-identical to the separate \
                 products at {} rows, every value",
                row_counts
                    .iter()
                    .map(usize::to_string)
                    .collect::<Vec<_>>()
                    .join(", ")
            );
        }
        // The planted fault: one value of the fused weight changed (in the q/k/v case a key row,
        // in the gate/up case an up row), the members left alone. Only that weight row's column
        // may differ, and it must.
        let column = widths[0] + 100;
        let mut planted = w.fused.clone();
        planted[column * HIDDEN + 2053] = Bf16::from_f32(64.0);
        let planted = device(gpu, &planted)?;
        kernels.linear_route = LinearRoute::GemvForSmallBatches;
        for rows in [1usize, 7, 17] {
            let x = device(gpu, &host_bf16(320 + rows as u64, rows * HIDDEN, 1.0))?;
            let got = product(gpu, &kernels, &x, &planted, rows, total)?;
            let parts = w
                .parts
                .iter()
                .zip(&w.widths)
                .map(|(part, &width)| product(gpu, &kernels, &x, part, rows, width))
                .collect::<Result<Vec<_>, _>>()?;
            // The first difference may be in any row (a row whose `x` is zero at the planted
            // place does not move), but it must be in the planted column.
            match first_difference(&got, &parts, &w.widths, rows) {
                Some((_, col, ..)) if col == column => {}
                Some((row, col, ..)) => {
                    return Err(format!(
                        "{name} {rows} rows, planted at column {column}: the first difference is \
                         at ({row}, {col})"
                    ));
                }
                None => {
                    return Err(format!(
                        "{name} {rows} rows: the planted weight value changed nothing"
                    ));
                }
            }
            // Nothing else moved: with the planted column put back, the rest is identical.
            let mut repaired = got.clone();
            let mut start = 0;
            for (part, &width) in parts.iter().zip(&w.widths) {
                if (start..start + width).contains(&column) {
                    for row in 0..rows {
                        repaired[row * total + column] = part[row * width + column - start];
                    }
                }
                start += width;
            }
            if let Some((row, col, ..)) = first_difference(&repaired, &parts, &w.widths, rows) {
                return Err(format!(
                    "{name} {rows} rows: the planted value also moved ({row}, {col})"
                ));
            }
        }
    }
    Ok(())
}

fn rmsnorm_strided_equals_contiguous(gpu: &Gpu, _scratch: &Path) -> Result<(), String> {
    const HEAD_DIM: usize = 128;
    let kernels = RmsnormKernels::load(gpu.context()).map_err(text)?;
    let s = gpu.stream();
    let row = Q + 2 * KV;
    for tokens in [1usize, 17, 1143] {
        let fused = host_bf16(330 + tokens as u64, tokens * row, 4.0);
        let fused_device = device(gpu, &fused)?;
        for (name, offset, width, seed) in [("queries", 0, Q, 340), ("keys", Q, KV, 341)] {
            let heads = width / HEAD_DIM;
            let weight = device(gpu, &host_bf16(seed, HEAD_DIM, 2.0))?;
            let copy: Vec<Bf16> = fused
                .chunks(row)
                .flat_map(|r| r[offset..offset + width].iter().copied())
                .collect();
            let mut want = zeroed(gpu, tokens * width)?;
            kernels
                .rmsnorm(
                    s,
                    &device(gpu, &copy)?,
                    &weight,
                    &mut want,
                    tokens * heads,
                    HEAD_DIM,
                    EPS,
                )
                .map_err(text)?;
            let want = bits(gpu, &want, tokens * width)?;
            let at = Strided {
                offset,
                stride: row,
            };
            let run = |x: &DeviceBuffer<Bf16>| -> Result<Vec<u16>, String> {
                let mut out = zeroed(gpu, tokens * width)?;
                kernels
                    .rmsnorm_strided(
                        s,
                        (x, at),
                        &weight,
                        &mut out,
                        (tokens, heads),
                        HEAD_DIM,
                        EPS,
                    )
                    .map_err(text)?;
                bits(gpu, &out, tokens * width)
            };
            let got = run(&fused_device)?;
            if let Some(i) = (0..got.len()).find(|&i| got[i] != want[i]) {
                return Err(format!(
                    "{name}, {tokens} tokens: strided output {i} has bits {:#06x}, the norm of a \
                     contiguous copy {:#06x}",
                    got[i], want[i]
                ));
            }
            // The planted fault: one value of the last token's head 3 changed in the fused rows.
            let (token, head) = (tokens - 1, 3);
            let mut planted = fused.clone();
            let at_value = token * row + offset + head * HEAD_DIM + 5;
            planted[at_value] = Bf16::from_f32(-planted[at_value].to_f32() - 8.0);
            let got = run(&device(gpu, &planted)?)?;
            let changed: Vec<usize> = (0..got.len())
                .filter(|&i| got[i] != want[i])
                .map(|i| i / HEAD_DIM)
                .collect();
            let planted_row = token * heads + head;
            if changed.is_empty() || changed.iter().any(|&r| r != planted_row) {
                return Err(format!(
                    "{name}, {tokens} tokens: a value planted in row {planted_row} changed rows \
                     {:?}",
                    changed.first().zip(changed.last())
                ));
            }
        }
        println!(
            "INFO rmsnorm strided, {tokens} tokens: queries and keys read from fused rows are \
             bit-identical to contiguous copies; a planted key value changed its head's row only"
        );
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn the_first_difference_is_found_in_fused_columns() {
        // Two rows; members of 2 and 1 columns.
        let parts = vec![vec![1, 2, 3, 4], vec![5, 6]];
        let fused = vec![1, 2, 5, 3, 4, 6];
        assert_eq!(first_difference(&fused, &parts, &[2, 1], 2), None);
        let mut off = fused.clone();
        off[5] = 7;
        assert_eq!(
            first_difference(&off, &parts, &[2, 1], 2),
            Some((1, 2, 7, 6))
        );
    }
}
