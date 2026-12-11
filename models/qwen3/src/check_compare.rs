//! The comparison the family's checks share: rows of the GPU's values against the float64
//! reference's, each value within its bound (`checks`' module documentation; the logits' derived
//! terms come from [`logits_bound`](crate::logits_bound)).

use torclm_reference::bf16;
use torclm_reference::compare::{Mismatch, compare};

use crate::reference::LayerParts;

/// The bound's share of a row's RMS.
pub(crate) const ROW_RMS_SHARE: f64 = 1.0 / 32.0;

/// Where a comparison of rows of `width` values failed, or how close it came.
pub(crate) struct RowReport {
    /// The comparator's verdict.
    pub(crate) verdict: Result<(), (usize, usize, Mismatch)>,
    /// The largest `|got - want| / bound`, and its row and column.
    pub(crate) worst: (f64, usize, usize),
    /// Values that differ from the reference at all.
    pub(crate) differ: usize,
    /// Values more than one BF16 step from the reference.
    pub(crate) beyond_ulp: usize,
    /// Values outside their bound.
    pub(crate) outside: usize,
}

/// The bound of each value (see the module documentation).
#[derive(Clone, Copy)]
pub(crate) enum Bound<'a> {
    /// `2^-5 · rms(row)` plus one BF16 step of the value and of each computed value of the
    /// layer's two residual adds, `o`, `h` and `a`: hidden states.
    Hidden {
        /// The reference's `o`, `h` and `a`.
        parts: &'a LayerParts,
    },
    /// `2^-5 · rms(row) + one BF16 step of the value + extra[i]`: logits, `extra` the derived
    /// terms of `logits_bound` for each value.
    Logits {
        /// The derived terms, one per value.
        extra: &'a [f64],
    },
}

/// Compares `got` with `want` (rows of `width`) through the comparator, each value within its
/// `bound`, computed from the reference.
pub(crate) fn compare_rows(got: &[f64], want: &[f64], width: usize, kind: Bound<'_>) -> RowReport {
    let rms: Vec<f64> = (0..want.len() / width)
        .map(|row| row_rms(want, row, width))
        .collect();
    let bound = |i: usize| {
        let (share, step) = (ROW_RMS_SHARE * rms[i / width], bf16::ulp(want[i]));
        match kind {
            Bound::Hidden { parts } => {
                let (o, h, a) = (parts.attn[i], parts.residual[i], parts.mlp[i]);
                share + step + bf16::ulp(o) + bf16::ulp(h) + bf16::ulp(a)
            }
            Bound::Logits { extra } => share + step + extra[i],
        }
    };
    let verdict = compare(got, want, &bound)
        .map(|_| ())
        .map_err(|m| (m.index / width, m.index % width, m));
    let mut worst = (0.0, 0, 0);
    let (mut differ, mut beyond_ulp, mut outside) = (0, 0, 0);
    for (i, (g, w)) in got.iter().zip(want).enumerate() {
        let diff = (g - w).abs();
        if diff / bound(i) > worst.0 {
            worst = (diff / bound(i), i / width, i % width);
        }
        differ += usize::from(diff > 0.0);
        beyond_ulp += usize::from(diff > bf16::ulp(*w));
        outside += usize::from(diff > bound(i));
    }
    RowReport {
        verdict,
        worst,
        differ,
        beyond_ulp,
        outside,
    }
}

pub(crate) fn describe((row, column, m): &(usize, usize, Mismatch)) -> String {
    format!(
        "row {row}, column {column}: got {}, reference {}, bound {:.3e}",
        m.got, m.want, m.bound
    )
}

/// The RMS of row `row` of `values` (rows of `width`).
pub(crate) fn row_rms(values: &[f64], row: usize, width: usize) -> f64 {
    let row = &values[row * width..][..width];
    (row.iter().map(|v| v * v).sum::<f64>() / width as f64).sqrt()
}
