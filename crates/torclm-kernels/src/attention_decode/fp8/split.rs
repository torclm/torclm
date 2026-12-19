//! The body of `attention_decode_split_fp8` and its PDL twin (the kernel's documentation is on
//! the entries, in the parent module).

use super::*;

/// The body of `attention_decode_split_fp8` and its twin: waits first ([PDL contract](crate::pdl)), lets the kernel after it start once the weighted values are added.
#[inline(always)]
#[allow(clippy::too_many_arguments)]
pub(super) fn body(
    q: &[Bf16],
    k_cache: &[u8],
    k_scales: &[f32],
    v_cache: &[u8],
    v_scales: &[f32],
    positions: &[u32],
    seq: &[u32],
    tables: &[u32],
    rows: &[u32],
    first: u64,
    group_rows: u64,
    n_rows: u64,
    heads: u64,
    kv_heads: u64,
    head_dim: u64,
    table_width: u64,
    pool_blocks: u64,
    splits: u64,
    max_splits: u64,
    heads_per_block: u64,
    scale: f32,
    scratch: &mut DisjointSlice<f32>,
) {
    /// The scores, then the weights, `[head][key]`.
    static mut S: SharedArray<f32, S_LEN> = SharedArray::UNINIT;
    /// The four quarters' weighted values, `[quarter][head][dimension]`.
    static mut PART: SharedArray<f32, PART_LEN> = SharedArray::UNINIT;
    /// `m_s` and `l_s` of each head; then whether a table entry is outside the pool.
    static mut ML: SharedArray<f32, ML_LEN> = SharedArray::UNINIT;
    /// The split's table entries, entry `e` for positions `start + 16 e ..`.
    static mut TABLE: SharedArray<u32, ENTRIES> = SharedArray::UNINIT;

    crate::pdl::wait();
    let (n_rows, heads, kv_heads) = (n_rows as usize, heads as usize, kv_heads as usize);
    let (splits, max_splits) = (splits as usize, max_splits as usize);
    let hpb = heads_per_block as usize;
    if head_dim != 128
        || heads == 0
        || kv_heads == 0
        || heads % kv_heads != 0
        || splits == 0
        || hpb == 0
        || hpb > HEADS_PER_BLOCK
    {
        return;
    }
    let group = heads / kv_heads;
    let subgroups = group.div_ceil(hpb);
    let tid = thread::threadIdx_x() as usize;
    let (lane, warp_id) = (tid % 32, tid / 32);
    let mut b = thread::blockIdx_x() as usize;
    let split = b % splits;
    b /= splits;
    let sub = b % subgroups;
    b /= subgroups;
    let kv = b % kv_heads;
    let g = b / kv_heads;
    if g >= group_rows as usize || g >= DECODE_GROUP {
        return;
    }
    let h0 = kv * group + sub * hpb;
    let nh = if group - sub * hpb < hpb {
        group - sub * hpb
    } else {
        hpb
    };
    let width = table_width as usize;
    let row = rows.get(first as usize + g).map(|&r| r as usize);
    let Some(row) = row.filter(|&r| r < n_rows) else {
        return;
    };
    let Some(&position) = positions.get(row) else {
        return;
    };
    let position = position as usize;
    let start = split * SPLIT;
    if start > position || split >= max_splits {
        return;
    }
    // The partial result of head h0 + h starts at base(h).
    let base = |h: usize| ((g * heads + h0 + h) * max_splits + split) * PARTIAL;
    let found = group_row(
        rows,
        positions,
        seq,
        tables.len(),
        n_rows,
        first as usize,
        g,
        width,
    );
    let ok = found.is_some() && position / SPLIT < max_splits;
    let table = found.map_or(0, |(_, _, t)| t);
    let keys = if position + 1 - start < SPLIT {
        position + 1 - start
    } else {
        SPLIT
    };
    // The table entries of the split are blocks of the pool: warp 0 reads and checks the (at
    // most 32) entries, lane e entry start / 16 + e, and keeps them for the loops below.
    if warp_id == 0 {
        let entries = (start + keys - 1) / BLOCK_SIZE - start / BLOCK_SIZE + 1;
        let read = ok && lane < entries;
        let entry = if read {
            // SAFETY: ok means the row's position is inside its table (start / 16 + e <=
            // position / 16 < width), so table + start / 16 + e < tables.len().
            unsafe { *tables.get_unchecked(table + start / BLOCK_SIZE + lane) }
        } else {
            0
        };
        if read {
            // SAFETY: lane < entries <= 32 = ENTRIES (keys <= SPLIT); one writer a slot,
            // read after the barrier below.
            unsafe { TABLE[lane] = entry };
        }
        let bad = read && u64::from(entry) >= pool_blocks;
        let any_bad = warp::ballot_sync(u32::MAX, bad) != 0;
        if lane == 0 {
            // SAFETY: index 8 < 9; one writer, read after the barrier.
            unsafe { ML[2 * HEADS_PER_BLOCK] = if any_bad { 1.0 } else { 0.0 } };
        }
    }
    thread::sync_threads();
    // SAFETY: written before the barrier above; the next write to it is in another launch.
    let refused = !ok || unsafe { ML[2 * HEADS_PER_BLOCK] } != 0.0;
    if refused {
        if tid < nh {
            // SAFETY: base(tid) + 1 is below 16 * heads * max_splits * 130 <= scratch.len()
            // (g < 16, h0 + tid < heads, split < max_splits; launch contract); one thread a
            // head writes it.
            unsafe { *scratch.get_unchecked_mut(base(tid) + 1) = IGNORED };
        }
        return;
    }

    // The slot of key j of the split. Each call has j < keys, so start + j <= position, whose
    // table entry warp 0 kept (entry j / 16, start being a multiple of 16) and checked to be
    // a block of the pool: the slot is below pool_blocks * 16.
    let slot = |j: usize| -> usize {
        // SAFETY: j / 16 < entries <= ENTRIES, written before the barrier above.
        let entry = unsafe { TABLE[j / BLOCK_SIZE] } as usize;
        entry * BLOCK_SIZE + j % BLOCK_SIZE
    };

    // The query: lane i holds dimensions 4 i .. 4 i + 4 of each head.
    let mut qf = [[0.0f32; 4]; HEADS_PER_BLOCK];
    let mut h = 0usize;
    while h < HEADS_PER_BLOCK {
        if h < nh {
            // SAFETY: row < n_rows, h0 + h < heads: the 8 bytes at (row * heads + h0 + h) *
            // 128 + 4 lane are below n_rows * heads * 128 <= q.len() (launch contract) and
            // 8-byte aligned (q starts 16-byte aligned, host check).
            let w = unsafe {
                (*q.as_ptr()
                    .add((row * heads + h0 + h) * HEAD_DIM + 4 * lane)
                    .cast::<U32x2>())
                .to_array()
            };
            qf[h] = [lo(w[0]), hi(w[0]), lo(w[1]), hi(w[1])];
        }
        h += 1;
    }

    // Scores: warp v takes keys `chunk v .. chunk (v + 1)`, four at a time, `chunk` the keys
    // rounded up to 32 over the 8 warps (64 for a whole split), so a short split spreads over
    // the warps. Each score is the same arithmetic whichever warp does it.
    let chunk = keys.div_ceil(32) * 4;
    let mut j0 = warp_id * chunk;
    while j0 < warp_id * chunk + chunk {
        let mut kw = [0u32; 4];
        let mut ks = [0.0f32; 4];
        let mut u = 0usize;
        while u < 4 {
            crate::pdl::unroll!();
            if j0 + u < keys {
                let row = slot(j0 + u) * kv_heads + kv;
                let at = row * HEAD_DIM + 4 * lane;
                // SAFETY: the slot is below pool_blocks * 16 and kv < kv_heads, so the row is
                // below pool_blocks * 16 * kv_heads <= k_scales.len() and the 4 code bytes at
                // `at` are inside k_cache (launch contract), 4-byte aligned (the codes start
                // on a 16-byte boundary, host check).
                unsafe {
                    kw[u] = *k_cache.as_ptr().add(at).cast::<u32>();
                    ks[u] = *k_scales.get_unchecked(row);
                }
            }
            u += 1;
        }
        let mut u = 0usize;
        while u < 4 {
            crate::pdl::unroll!();
            if j0 + u < keys {
                let (k0, k1) = dequant(kw[u] as u16, ks[u]);
                let (k2, k3) = dequant((kw[u] >> 16) as u16, ks[u]);
                let k = [k0, k1, k2, k3];
                let mut h = 0usize;
                while h < HEADS_PER_BLOCK {
                    if h < nh {
                        let mut dot = qf[h][0] * k[0];
                        dot = qf[h][1].mul_add(k[1], dot);
                        dot = qf[h][2].mul_add(k[2], dot);
                        dot = qf[h][3].mul_add(k[3], dot);
                        let dot = warp::reduce_sum_f32(dot);
                        if lane == h {
                            // SAFETY: h < 4, j0 + u < keys <= 512: inside S; one writer a
                            // slot.
                            unsafe { S[h * SPLIT + j0 + u] = dot * scale };
                        }
                    }
                    h += 1;
                }
            }
            u += 1;
        }
        j0 += 4;
    }
    thread::sync_threads();

    // Per head (warp h): the largest score, the weights, their sum.
    if warp_id < nh {
        let h = warp_id;
        let mut top = f32::NEG_INFINITY;
        let mut j = lane;
        while j < keys {
            // SAFETY: h < 4, j < 512, written before the barrier above.
            let s = unsafe { S[h * SPLIT + j] };
            if s > top {
                top = s;
            }
            j += 32;
        }
        let mut lanes = 16u32;
        while lanes > 0 {
            let other = warp::shuffle_xor_f32(top, lanes);
            if other > top {
                top = other;
            }
            lanes /= 2;
        }
        let mut sum = 0.0f32;
        let mut j = lane;
        while j < keys {
            // SAFETY: as above; this lane is the only reader and writer of slot j of head h
            // from here to the barrier below.
            unsafe {
                let p = (S[h * SPLIT + j] - top).exp();
                S[h * SPLIT + j] = p;
                sum += p;
            }
            j += 32;
        }
        let sum = warp::reduce_sum_f32(sum);
        if lane == 0 {
            // SAFETY: 2 h + 1 < 8; one writer, read after the barrier below.
            unsafe {
                ML[2 * h] = top;
                ML[2 * h + 1] = sum;
            }
        }
    }
    thread::sync_threads();

    // Weighted values: thread t takes dimensions 2 (t % 64) and the next, over the keys of
    // quarter t / 64 (keys 128 (t / 64) ..), in increasing order; the values of 8 keys are
    // loaded together, then weighed one key after the other.
    let (quarter, pair) = (tid / 64, tid % 64);
    let mut acc = [[0.0f32; 2]; HEADS_PER_BLOCK];
    let end = if (quarter + 1) * QUARTER < keys {
        (quarter + 1) * QUARTER
    } else {
        keys
    };
    let mut j = quarter * QUARTER;
    while j < end {
        let mut vw = [0u16; VALUE_BATCH];
        let mut vs = [0.0f32; VALUE_BATCH];
        let mut u = 0usize;
        while u < VALUE_BATCH {
            crate::pdl::unroll!();
            if j + u < end {
                let row = slot(j + u) * kv_heads + kv;
                let at = row * HEAD_DIM + 2 * pair;
                // SAFETY: as for the keys, in v_cache and v_scales, 2-byte aligned.
                unsafe {
                    vw[u] = *v_cache.as_ptr().add(at).cast::<u16>();
                    vs[u] = *v_scales.get_unchecked(row);
                }
            }
            u += 1;
        }
        let mut u = 0usize;
        while u < VALUE_BATCH {
            crate::pdl::unroll!();
            if j + u < end {
                let (a, c) = dequant(vw[u], vs[u]);
                let mut h = 0usize;
                while h < HEADS_PER_BLOCK {
                    if h < nh {
                        // SAFETY: h < 4, j + u < keys <= 512: inside S, written before the
                        // barrier above.
                        let p = unsafe { S[h * SPLIT + j + u] };
                        acc[h][0] = p.mul_add(a, acc[h][0]);
                        acc[h][1] = p.mul_add(c, acc[h][1]);
                    }
                    h += 1;
                }
            }
            u += 1;
        }
        j += VALUE_BATCH;
    }
    crate::pdl::trigger(crate::pdl::TRIGGER_ATTENTION);
    let mut h = 0usize;
    while h < HEADS_PER_BLOCK {
        // SAFETY: inside PART (quarter < 4, h < 4, 2 pair + 1 < 128); one writer a slot.
        unsafe {
            PART[(quarter * HEADS_PER_BLOCK + h) * HEAD_DIM + 2 * pair] = acc[h][0];
            PART[(quarter * HEADS_PER_BLOCK + h) * HEAD_DIM + 2 * pair + 1] = acc[h][1];
        }
        h += 1;
    }
    thread::sync_threads();

    // The four quarters added in order, and the partial result written.
    let mut idx = tid;
    while idx < HEADS_PER_BLOCK * HEAD_DIM {
        let (h, d) = (idx / HEAD_DIM, idx % HEAD_DIM);
        if h < nh {
            // SAFETY: indices inside PART and ML, written before the barriers above; the
            // scratch index base(h) + 2 + d < base(h) + 130 is below 16 * heads * max_splits
            // * 130 <= scratch.len() (launch contract), written by this thread alone (each
            // block owns its (row, head, split) results).
            unsafe {
                let o = ((PART[h * HEAD_DIM + d] + PART[(HEADS_PER_BLOCK + h) * HEAD_DIM + d])
                    + PART[(2 * HEADS_PER_BLOCK + h) * HEAD_DIM + d])
                    + PART[(3 * HEADS_PER_BLOCK + h) * HEAD_DIM + d];
                *scratch.get_unchecked_mut(base(h) + 2 + d) = o;
                if d == 0 {
                    *scratch.get_unchecked_mut(base(h)) = ML[2 * h];
                    *scratch.get_unchecked_mut(base(h) + 1) = ML[2 * h + 1];
                }
            }
        }
        idx += SPLIT_THREADS as usize;
    }
}
