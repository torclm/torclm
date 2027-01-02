//! The block-wide pieces of the sampler kernel: reductions and scans every thread of the block
//! calls together (each starts with a barrier, so it may reuse its shared slots), and the
//! bitonic sort of the gathered keys.

use cuda_device::{SharedArray, thread, warp};

use super::WARPS;
use super::draw::Race;

/// Sorts `keys[..size]` (`size` a power of two, at most `2 * BLOCK_THREADS`) highest first:
/// a bitonic network, one compare-exchange a thread a stage, a barrier after each.
#[inline(always)]
pub(super) fn bitonic_descending(keys: *mut u64, size: usize, tid: usize) {
    let mut width = 2usize;
    while width <= size {
        let mut stride = width / 2;
        while stride > 0 {
            if tid < size / 2 {
                let i = 2 * stride * (tid / stride) + tid % stride;
                let j = i + stride;
                // SAFETY: i < j < size <= CAPACITY; each pair belongs to one thread this stage.
                let (a, b) = unsafe { (keys.add(i).read(), keys.add(j).read()) };
                let descending = i & width == 0;
                if (a < b) == descending {
                    // SAFETY: as the reads above.
                    unsafe {
                        keys.add(i).write(b);
                        keys.add(j).write(a);
                    }
                }
            }
            thread::sync_threads();
            stride /= 2;
        }
        width *= 2;
    }
}

/// The block's largest value (ties to the lowest id), its id and the lowest non-finite id,
/// in every thread.
#[inline(always)]
pub(super) fn block_argmax(mut best: f32, mut at: u32, mut bad: u32) -> (f32, u32, u32) {
    static mut BEST: SharedArray<f32, WARPS> = SharedArray::UNINIT;
    static mut AT: SharedArray<u32, WARPS> = SharedArray::UNINIT;
    static mut BAD: SharedArray<u32, WARPS> = SharedArray::UNINIT;
    let mut lanes = 16u32;
    while lanes > 0 {
        let (ob, oa, od) = (
            warp::shuffle_xor_f32(best, lanes),
            warp::shuffle_xor(at, lanes),
            warp::shuffle_xor(bad, lanes),
        );
        if beats(ob, oa, best, at) {
            (best, at) = (ob, oa);
        }
        if od < bad {
            bad = od;
        }
        lanes /= 2;
    }
    let w = thread::threadIdx_x() as usize / 32;
    thread::sync_threads();
    if warp::lane_id() == 0 {
        // SAFETY: w < WARPS; one lane a warp writes its slots, ordered by the barriers.
        unsafe {
            BEST[w] = best;
            AT[w] = at;
            BAD[w] = bad;
        }
    }
    thread::sync_threads();
    let (mut best, mut at, mut bad) = (f32::NEG_INFINITY, u32::MAX, u32::MAX);
    let mut i = 0;
    while i < WARPS {
        // SAFETY: i < WARPS, written before the barrier.
        let (v, a, d) = unsafe { (BEST[i], AT[i], BAD[i]) };
        if beats(v, a, best, at) {
            (best, at) = (v, a);
        }
        if d < bad {
            bad = d;
        }
        i += 1;
    }
    (best, at, bad)
}

/// Whether `(v, i)` beats `(w, j)`: a kept value beats none, a larger value a smaller one,
/// and of equal values the lower id wins.
#[inline(always)]
pub(super) fn beats(v: f32, i: u32, w: f32, j: u32) -> bool {
    i != u32::MAX && (j == u32::MAX || v > w || (v == w && i < j))
}

/// The block's race, in every thread.
#[inline(always)]
pub(super) fn block_race(mut r: Race) -> Race {
    static mut BEST: SharedArray<f64, WARPS> = SharedArray::UNINIT;
    static mut ID: SharedArray<u32, WARPS> = SharedArray::UNINIT;
    static mut SECOND: SharedArray<f64, WARPS> = SharedArray::UNINIT;
    let mut lanes = 16u32;
    while lanes > 0 {
        let other = Race {
            best: warp::shuffle_xor_f64(r.best, lanes),
            id: warp::shuffle_xor(r.id, lanes),
            second: warp::shuffle_xor_f64(r.second, lanes),
        };
        r = r.merge(other);
        lanes /= 2;
    }
    let w = thread::threadIdx_x() as usize / 32;
    thread::sync_threads();
    if warp::lane_id() == 0 {
        // SAFETY: as in `block_argmax`.
        unsafe {
            BEST[w] = r.best;
            ID[w] = r.id;
            SECOND[w] = r.second;
        }
    }
    thread::sync_threads();
    let mut all = Race::EMPTY;
    let mut i = 0;
    while i < WARPS {
        // SAFETY: i < WARPS, written before the barrier.
        let part = unsafe {
            Race {
                best: BEST[i],
                id: ID[i],
                second: SECOND[i],
            }
        };
        all = all.merge(part);
        i += 1;
    }
    all
}

/// The block's smallest value, in every thread.
#[inline(always)]
pub(super) fn block_min_u32(mut v: u32) -> u32 {
    static mut PART: SharedArray<u32, WARPS> = SharedArray::UNINIT;
    let mut lanes = 16u32;
    while lanes > 0 {
        let o = warp::shuffle_xor(v, lanes);
        if o < v {
            v = o;
        }
        lanes /= 2;
    }
    let w = thread::threadIdx_x() as usize / 32;
    thread::sync_threads();
    if warp::lane_id() == 0 {
        // SAFETY: as in `block_argmax`.
        unsafe { PART[w] = v };
    }
    thread::sync_threads();
    let mut out = u32::MAX;
    let mut i = 0;
    while i < WARPS {
        // SAFETY: i < WARPS, written before the barrier.
        let o = unsafe { PART[i] };
        if o < out {
            out = o;
        }
        i += 1;
    }
    out
}

/// The block's sum (exact: counts below `2^32`), in every thread.
#[inline(always)]
pub(super) fn block_sum_u32(v: u32) -> u32 {
    let (_, _, total) = scan_pair_u32(v, 0);
    total
}

/// The block's sum, in every thread: a butterfly in each warp, then the warps in order (the
/// same order every launch).
#[inline(always)]
pub(super) fn block_sum_f64(mut v: f64) -> f64 {
    static mut PART: SharedArray<f64, WARPS> = SharedArray::UNINIT;
    let mut lanes = 16u32;
    while lanes > 0 {
        v += warp::shuffle_xor_f64(v, lanes);
        lanes /= 2;
    }
    let w = thread::threadIdx_x() as usize / 32;
    thread::sync_threads();
    if warp::lane_id() == 0 {
        // SAFETY: as in `block_argmax`.
        unsafe { PART[w] = v };
    }
    thread::sync_threads();
    let mut out = 0f64;
    let mut i = 0;
    while i < WARPS {
        // SAFETY: i < WARPS, written before the barrier.
        out += unsafe { PART[i] };
        i += 1;
    }
    out
}

/// The inclusive prefix sums at this thread's two values `2 tid` and `2 tid + 1` of the
/// block's `2 * BLOCK_THREADS`, and the block's total, in every thread. Exact.
#[inline(always)]
pub(super) fn scan_pair_u32(a0: u32, a1: u32) -> (u32, u32, u32) {
    static mut PART: SharedArray<u32, WARPS> = SharedArray::UNINIT;
    let pair = a0 + a1;
    let mut incl = pair;
    let lane = warp::lane_id();
    let mut d = 1u32;
    while d < 32 {
        let y = warp::shuffle_up(incl, d);
        if lane >= d {
            incl += y;
        }
        d *= 2;
    }
    let w = thread::threadIdx_x() as usize / 32;
    thread::sync_threads();
    if lane == 31 {
        // SAFETY: as in `block_argmax`.
        unsafe { PART[w] = incl };
    }
    thread::sync_threads();
    let (mut offset, mut total) = (0u32, 0u32);
    let mut i = 0;
    while i < WARPS {
        // SAFETY: i < WARPS, written before the barrier.
        let part = unsafe { PART[i] };
        if i < w {
            offset += part;
        }
        total += part;
        i += 1;
    }
    let before = offset + incl - pair;
    (before + a0, before + pair, total)
}

/// [`scan_pair_u32`] in FP32 (rounded: the mass bounds' slack covers it).
#[inline(always)]
pub(super) fn scan_pair_f32(a0: f32, a1: f32) -> (f32, f32, f32) {
    static mut PART: SharedArray<f32, WARPS> = SharedArray::UNINIT;
    let pair = a0 + a1;
    let mut incl = pair;
    let lane = warp::lane_id();
    let mut d = 1u32;
    while d < 32 {
        let y = warp::shuffle_up_f32(incl, d);
        if lane >= d {
            incl += y;
        }
        d *= 2;
    }
    let excl = warp::shuffle_up_f32(incl, 1);
    let excl = if lane == 0 { 0.0 } else { excl };
    let w = thread::threadIdx_x() as usize / 32;
    thread::sync_threads();
    if lane == 31 {
        // SAFETY: as in `block_argmax`.
        unsafe { PART[w] = incl };
    }
    thread::sync_threads();
    let (mut offset, mut total) = (0f32, 0f32);
    let mut i = 0;
    while i < WARPS {
        // SAFETY: i < WARPS, written before the barrier.
        let part = unsafe { PART[i] };
        if i < w {
            offset += part;
        }
        total += part;
        i += 1;
    }
    let s0 = offset + excl + a0;
    (s0, s0 + a1, total)
}

/// [`scan_pair_f32`] in `f64` (rounded: the cut's margin covers it).
#[inline(always)]
pub(super) fn scan_pair_f64(a0: f64, a1: f64) -> (f64, f64, f64) {
    static mut PART: SharedArray<f64, WARPS> = SharedArray::UNINIT;
    let pair = a0 + a1;
    let mut incl = pair;
    let lane = warp::lane_id();
    let mut d = 1u32;
    while d < 32 {
        let y = warp::shuffle_up_f64(incl, d);
        if lane >= d {
            incl += y;
        }
        d *= 2;
    }
    let excl = warp::shuffle_up_f64(incl, 1);
    let excl = if lane == 0 { 0.0 } else { excl };
    let w = thread::threadIdx_x() as usize / 32;
    thread::sync_threads();
    if lane == 31 {
        // SAFETY: as in `block_argmax`.
        unsafe { PART[w] = incl };
    }
    thread::sync_threads();
    let (mut offset, mut total) = (0f64, 0f64);
    let mut i = 0;
    while i < WARPS {
        // SAFETY: i < WARPS, written before the barrier.
        let part = unsafe { PART[i] };
        if i < w {
            offset += part;
        }
        total += part;
        i += 1;
    }
    let s0 = offset + excl + a0;
    (s0, s0 + a1, total)
}
