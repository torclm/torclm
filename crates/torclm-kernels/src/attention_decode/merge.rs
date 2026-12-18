//! The body of `attention_decode_merge` and its PDL twin: the wait first ([PDL
//! contract](crate::pdl)), the checks of the row, the splits merged in order; the kernel after it
//! may start before the merged value is written.

use super::*;

/// The body; see the module documentation.
#[inline(always)]
#[allow(clippy::too_many_arguments)]
pub(super) fn body(
    positions: &[u32],
    rows: &[u32],
    first: u64,
    group_rows: u64,
    n_rows: u64,
    heads: u64,
    head_dim: u64,
    max_splits: u64,
    scratch: &[f32],
    out: &mut DisjointSlice<Bf16>,
) {
    crate::pdl::wait();
    let (n_rows, heads, max_splits) = (n_rows as usize, heads as usize, max_splits as usize);
    if head_dim != 128 || heads == 0 {
        return;
    }
    let d = thread::threadIdx_x() as usize;
    let b = thread::blockIdx_x() as usize;
    let (g, head) = (b / heads, b % heads);
    if g >= group_rows as usize || g >= DECODE_GROUP {
        return;
    }
    let row = rows.get(first as usize + g).map(|&r| r as usize);
    let Some(row) = row.filter(|&r| r < n_rows) else {
        return;
    };
    let Some(&position) = positions.get(row) else {
        return;
    };
    let splits = position as usize / SPLIT + 1;
    if splits > max_splits {
        return;
    }
    let base = (g * heads + head) * max_splits * PARTIAL;
    let mut top = f32::NEG_INFINITY;
    let mut s = 0usize;
    while s < splits {
        // SAFETY: s < splits <= max_splits, g < 16, head < heads, so base + s * 130 + 2 + d <
        // 16 * heads * max_splits * 130 <= scratch.len() (launch contract); the same holds
        // for every scratch read below.
        let (m, l) = unsafe {
            (
                *scratch.get_unchecked(base + s * PARTIAL),
                *scratch.get_unchecked(base + s * PARTIAL + 1),
            )
        };
        if l == IGNORED {
            return;
        }
        if m > top {
            top = m;
        }
        s += 1;
    }
    let mut l = 0.0f32;
    let mut o = 0.0f32;
    let mut s = 0usize;
    while s < splits {
        // SAFETY: as above.
        let (m_s, l_s, o_s) = unsafe {
            (
                *scratch.get_unchecked(base + s * PARTIAL),
                *scratch.get_unchecked(base + s * PARTIAL + 1),
                *scratch.get_unchecked(base + s * PARTIAL + 2 + d),
            )
        };
        let w = if m_s < top { (m_s - top).exp() } else { 1.0 };
        l = l_s.mul_add(w, l);
        o = o_s.mul_add(w, o);
        s += 1;
    }
    crate::pdl::trigger(crate::pdl::TRIGGER_ATTENTION);
    // SAFETY: row < n_rows, head < heads, d < 128: below n_rows * heads * 128 <= out.len()
    // (launch contract). The rows of a row set are distinct (`RowSet`) and a group's entries
    // are distinct entries, so this thread alone writes this value.
    unsafe {
        *out.get_unchecked_mut((row * heads + head) * HEAD_DIM + d) = Bf16::from_f32(o / l);
    }
}
