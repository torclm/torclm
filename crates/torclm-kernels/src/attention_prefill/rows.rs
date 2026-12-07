//! Device helpers of the prefill kernel: a tile's rows, and writing a row's output.

use cuda_device::DisjointSlice;

use crate::Bf16;
use crate::paged::BLOCK_SIZE;

/// Writes this thread's eight values of one row, `o / l` rounded to BF16, at dimensions
/// `2 (tx + 16 e)` and the next of `out[at..]`, if the row is valid (`seen > 0`).
///
/// # Safety
/// When `seen > 0`, `at` is `(row * heads + head) * 128` for a row below `n_rows` and a head
/// below `heads`, so `at + 127 < n_rows * heads * 128 <= out.len()` (launch contract). The rows
/// of a row set are distinct (`RowSet`) and a tile's entries are distinct entries, so this
/// thread is the only one writing these values.
#[inline(always)]
pub(super) unsafe fn store_row(
    out: &mut DisjointSlice<Bf16>,
    at: usize,
    tx: usize,
    seen: usize,
    o: [f32; 8],
    l: f32,
) {
    if seen == 0 {
        return;
    }
    let mut e = 0usize;
    while e < 4 {
        let d = 2 * (tx + 16 * e);
        // `+ 0.0` turns a zero's sign positive, so it never depends on the keys past the
        // row's position (masked, but multiplied by 0 all the same).
        let (a, b) = (o[2 * e] / l + 0.0, o[2 * e + 1] / l + 0.0);
        // SAFETY: d + 1 < 128; the caller's contract.
        unsafe {
            *out.get_unchecked_mut(at + d) = Bf16::from_f32(a);
            *out.get_unchecked_mut(at + d + 1) = Bf16::from_f32(b);
        }
        e += 1;
    }
}

/// The tile's row `r` (`r < count`), if it is a valid row of the tile's sequence: its index
/// in the launch and its position.
#[inline(always)]
#[allow(clippy::too_many_arguments)]
pub(crate) fn tile_row(
    rows: &[u32],
    positions: &[u32],
    seq: &[u32],
    n_rows: usize,
    start: usize,
    r: usize,
    sequence: u32,
    width: usize,
) -> Option<(usize, usize)> {
    // start + r < rows.len(): the kernel checked start + count <= rows.len() and r < count.
    let row = *rows.get(start + r)? as usize;
    if row >= n_rows {
        return None;
    }
    let (position, s) = (*positions.get(row)?, *seq.get(row)?);
    if s != sequence || position == u32::MAX || position as usize / BLOCK_SIZE >= width {
        return None;
    }
    Some((row, position as usize))
}
