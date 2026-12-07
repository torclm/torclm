//! The pieces the GEMM checks share (`kernels_gemm` for the reference GEMM, `kernels_gemm_mma`
//! for the tensor-core one): the served shapes, random matrices kept in float64 in full or at
//! sampled rows, the plan of which outputs a comparison covers, and the float64 reference over
//! that plan. A product whose float64 reference costs more than 2^31 multiply-adds (or whose
//! weight is above 2^27 values) is compared on 4,096 sampled outputs: rows 0 and `m - 1` and 30
//! evenly spaced rows, columns 0 and `n - 1` and 126 evenly spaced columns, each a full float64
//! dot product over `k`.

use cuda_core::DeviceBuffer;
use torclm_gpu::Gpu;
use torclm_kernels::Bf16;
use torclm_reference::ops::matmul_t;

use crate::kernels_rows::text;
use crate::kit::random_bf16;

/// Above this many multiply-adds the float64 reference is sampled.
const FULL_REFERENCE_LIMIT: usize = 1 << 31;
/// Above this many weight values the reference is sampled too, whatever `m` is: the whole weight
/// in float64 would be 1 GiB (`lm_head`, with 622 million values, would be 5 GiB), and the
/// machine that runs the checks is shared; `lm_head` at one row is streamed instead (below).
const FULL_WEIGHT_LIMIT: usize = 1 << 27;
/// Rows and columns sampled besides the first and the last.
const SAMPLED_ROWS_BETWEEN: usize = 30;
pub(crate) const SAMPLED_COLUMNS_BETWEEN: usize = 126;
/// Values generated and converted at a time, so no float64 copy of a big matrix exists.
pub(crate) const CHUNK_VALUES: usize = 1 << 22;

/// A layer's projections as served, `(n, k)`: the fused q/k/v (4,096 + 2 x 1,024 rows), the
/// output, the fused gate/up (2 x 12,288), down.
pub(crate) const PROJECTIONS: [(usize, usize); 4] =
    [(6144, 4096), (4096, 4096), (24_576, 4096), (4096, 12_288)];
/// `lm_head`: the vocabulary by the hidden size.
pub(crate) const LM_HEAD: (usize, usize) = (151_936, 4096);

/// Values of `0..len` for sampling: 0, `len - 1` and `between` evenly spaced values in
/// between, ascending, without repeats.
pub(crate) fn sample(len: usize, between: usize) -> Vec<usize> {
    let mut picks = vec![0, len - 1];
    picks.extend((1..=between).map(|i| i * (len - 1) / (between + 1)));
    picks.sort_unstable();
    picks.dedup();
    picks
}

/// Which rows of a matrix are kept in float64.
pub(crate) enum Keep {
    All,
    Rows(Vec<usize>),
}

/// A `rows x cols` matrix of BF16-exact values in `[-scale, scale]`, on the device, with some of
/// its rows (all of them, or the sampled ones) in float64 on the host. `on_chunk` sees each
/// generated chunk of whole rows before it is dropped, which is how a matrix too big for float64
/// is still checked in full.
pub(crate) struct Mat {
    pub(crate) cols: usize,
    pub(crate) device: DeviceBuffer<Bf16>,
    /// The kept rows, ascending, and their values one row after the other.
    kept: Vec<usize>,
    pub(crate) values: Vec<f64>,
}

impl Mat {
    pub(crate) fn random(
        gpu: &Gpu,
        seed: u64,
        rows: usize,
        cols: usize,
        scale: f64,
        keep: Keep,
        mut on_chunk: impl FnMut(&[f64]),
    ) -> Result<Self, String> {
        let kept = match keep {
            Keep::All => (0..rows).collect(),
            Keep::Rows(rows) => rows,
        };
        let chunk_rows = (CHUNK_VALUES / cols).max(1);
        let mut host = Vec::with_capacity(rows * cols);
        let mut values = Vec::with_capacity(kept.len() * cols);
        for (chunk, first) in (0..rows).step_by(chunk_rows).enumerate() {
            let last = (first + chunk_rows).min(rows);
            let fresh = random_bf16(
                seed.wrapping_mul(1_000_003).wrapping_add(chunk as u64),
                (last - first) * cols,
                scale,
            );
            // A BF16-exact value converts to FP32 and to BF16 without a change.
            host.extend(fresh.iter().map(|&v| Bf16::from_f32(v as f32)));
            on_chunk(&fresh);
            for row in first..last {
                if kept.binary_search(&row).is_ok() {
                    values.extend_from_slice(&fresh[(row - first) * cols..][..cols]);
                }
            }
        }
        let device = DeviceBuffer::from_host(gpu.stream(), &host).map_err(text)?;
        gpu.stream().synchronize().map_err(text)?;
        Ok(Self {
            cols,
            device,
            kept,
            values,
        })
    }

    /// The float64 values of the given rows, one after the other; they must be kept ones.
    fn rows(&self, rows: &[usize]) -> Vec<f64> {
        rows.iter()
            .flat_map(|r| {
                let at = self.kept.binary_search(r).expect("a row that was kept");
                self.values[at * self.cols..][..self.cols].iter().copied()
            })
            .collect()
    }
}

/// The rows of `x` and columns of `y` (rows of `w`) a comparison covers.
pub(crate) struct Plan {
    pub(crate) full: bool,
    pub(crate) rows: Vec<usize>,
    pub(crate) columns: Vec<usize>,
}

impl Plan {
    pub(crate) fn new(m: usize, n: usize, k: usize) -> Self {
        let full = m * n * k <= FULL_REFERENCE_LIMIT && n * k <= FULL_WEIGHT_LIMIT;
        if full {
            Self {
                full,
                rows: (0..m).collect(),
                columns: (0..n).collect(),
            }
        } else {
            Self {
                full,
                rows: sample(m, SAMPLED_ROWS_BETWEEN),
                columns: sample(n, SAMPLED_COLUMNS_BETWEEN),
            }
        }
    }

    pub(crate) fn keep_x(&self) -> Keep {
        if self.full {
            Keep::All
        } else {
            Keep::Rows(self.rows.clone())
        }
    }
}

/// What a comparison needs, for the outputs of a plan in its order (row, then column).
pub(crate) struct Outputs {
    /// The kernel's outputs.
    pub(crate) got: Vec<f64>,
    /// The float64 reference.
    pub(crate) want: Vec<f64>,
    /// Each output's sum of the magnitudes of its products.
    pub(crate) sum_abs: Vec<f64>,
}

/// The float64 reference over the plan and the kernel's outputs at the same places.
pub(crate) fn gather(
    gpu: &Gpu,
    plan: &Plan,
    (x, w): (&Mat, &Mat),
    y: &DeviceBuffer<Bf16>,
    n: usize,
) -> Result<Outputs, String> {
    let k = x.cols;
    let (want, sum_abs) = matmul_t(
        &x.rows(&plan.rows),
        &w.rows(&plan.columns),
        plan.rows.len(),
        k,
        plan.columns.len(),
    );
    let host = y.to_host_vec(gpu.stream()).map_err(text)?;
    gpu.stream().synchronize().map_err(text)?;
    let got = plan
        .rows
        .iter()
        .flat_map(|&r| {
            let host = &host;
            plan.columns
                .iter()
                .map(move |&c| f64::from(host[r * n + c].to_f32()))
        })
        .collect();
    Ok(Outputs { got, want, sum_abs })
}

/// A weight of `n x k`, kept whole in float64 when any of the `ms` is compared in full, and
/// otherwise only at the sampled columns.
pub(crate) fn weight(
    gpu: &Gpu,
    seed: u64,
    n: usize,
    k: usize,
    ms: &[usize],
) -> Result<Mat, String> {
    let any_full = ms.iter().any(|&m| Plan::new(m, n, k).full);
    let keep = if any_full {
        Keep::All
    } else {
        Keep::Rows(sample(n, SAMPLED_COLUMNS_BETWEEN))
    };
    Mat::random(gpu, seed, n, k, 1.0, keep, |_| {})
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn sampling_takes_the_ends_and_evenly_spaced_values() {
        let rows = sample(1143, SAMPLED_ROWS_BETWEEN);
        assert_eq!((rows[0], *rows.last().unwrap(), rows.len()), (0, 1142, 32));
        let columns = sample(4096, SAMPLED_COLUMNS_BETWEEN);
        assert_eq!(columns.len(), 128);
        assert!(columns.windows(2).all(|p| p[0] < p[1]));
        // A single row is sampled once, and a short one without repeats.
        assert_eq!(sample(1, SAMPLED_ROWS_BETWEEN), vec![0]);
        assert_eq!(sample(5, SAMPLED_ROWS_BETWEEN), vec![0, 1, 2, 3, 4]);
    }

    #[test]
    fn the_reference_is_full_up_to_two_to_the_31_and_sampled_beyond() {
        // Largest sampled shapes still cost little: 4,096 outputs of k terms.
        assert!(Plan::new(1, 12_288, 4096).full);
        assert!(Plan::new(17, 12_288, 4096).full);
        assert!(!Plan::new(1143, 4096, 4096).full);
        assert!(!Plan::new(64, LM_HEAD.0, LM_HEAD.1).full);
        // One row of lm_head is under 2^31 multiply-adds but its weight is too big to keep
        // whole in float64: `gemm_matches_cpu` streams that case.
        assert!(!Plan::new(1, LM_HEAD.0, LM_HEAD.1).full);
    }
}
