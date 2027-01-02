//! One row of the sampler kernel, in its four passes (the module's documentation): the body
//! `sample_rows` runs in every block.

use cuda_device::atomic::{AtomicOrdering, BlockAtomicU32};
use cuda_device::{SharedArray, thread};

use super::block::{
    bitonic_descending, block_argmax, block_min_u32, block_race, block_sum_f64, block_sum_u32,
    scan_pair_f32, scan_pair_f64, scan_pair_u32,
};
use super::draw::{self, Race};
use super::model::resolve;
use super::select::{self, BINS, CAPACITY, CUT_MARGIN, FLAG_HOST, MASS_SLACK, PARAM_WORDS, Params};
use super::{BLOCK_THREADS, Fallback};
use crate::Bf16;

/// taken on block-wide values, so the block takes every branch together and every thread
/// reaches every barrier).
#[inline(always)]
pub(super) fn sample_row(
    x: &[Bf16],
    vocab: usize,
    row: usize,
    params: &[u32],
    limit: usize,
) -> u32 {
    let tid = thread::threadIdx_x() as usize;
    // Read word by word: no array in local memory.
    if param(params, row, 6) & FLAG_HOST != 0 {
        return Fallback::Host.word();
    }
    let p = Params {
        seed: u64::from(param(params, row, 0)) | (u64::from(param(params, row, 1)) << 32),
        position: param(params, row, 2),
        temperature: f32::from_bits(param(params, row, 3)),
        top_k: param(params, row, 4),
        top_p: f32::from_bits(param(params, row, 5)),
        host: false,
    };
    let base = row * vocab;

    // Pass 1: the largest value, ties to the lowest id, and the first non-finite one.
    let (mut best, mut at, mut bad) = (f32::NEG_INFINITY, u32::MAX, u32::MAX);
    let mut j = tid;
    while j < vocab {
        // SAFETY: row < rows and j < vocab, so base + j < rows * vocab <= x.len().
        let v = unsafe { x.get_unchecked(base + j) }.to_f32();
        #[allow(clippy::eq_op)]
        let finite = v - v == 0.0;
        if !finite {
            if (j as u32) < bad {
                bad = j as u32;
            }
        } else if at == u32::MAX || v > best {
            best = v;
            at = j as u32;
        }
        j += BLOCK_THREADS as usize;
    }
    let (max, at, bad) = block_argmax(best, at, bad);
    if bad != u32::MAX {
        return Fallback::NotFinite.word();
    }
    if p.temperature == 0.0 {
        return at;
    }
    let top_k = p.top_k > 0 && (p.top_k as usize) < vocab;
    let nucleus = p.top_p < 1.0;
    if !top_k && !nucleus {
        return Fallback::Full.word();
    }
    let k = p.top_k as usize;
    if top_k && k > limit {
        return Fallback::Limit.word();
    }

    // Pass 2: the histogram, then the gathered set's last bin.
    static mut HIST: SharedArray<u32, BINS> = SharedArray::UNINIT;
    // SAFETY: the raw pointer of this kernel's own shared array; each thread touches its
    // own two bins here, and the barrier orders the zeros before every atomic add.
    let hist = unsafe { SharedArray::as_raw_mut_ptr(&raw mut HIST) };
    // SAFETY: 2 * tid + 1 < 2 * BLOCK_THREADS = BINS; this thread's own two bins.
    unsafe {
        hist.add(2 * tid).write(0);
        hist.add(2 * tid + 1).write(0);
    }
    thread::sync_threads();
    let mut j = tid;
    while j < vocab {
        // SAFETY: as in pass 1.
        let v = unsafe { x.get_unchecked(base + j) }.to_f32();
        let b = select::bin(max, v);
        // SAFETY: b < BINS; the bins are only added to atomically until the barrier below.
        unsafe { BlockAtomicU32::from_ptr(hist.add(b)) }.fetch_add(1, AtomicOrdering::Relaxed);
        j += BLOCK_THREADS as usize;
    }
    thread::sync_threads();
    // SAFETY: 2 * tid + 1 < BINS; every add happened before the barrier.
    let (c0, c1) = unsafe { (hist.add(2 * tid).read(), hist.add(2 * tid + 1).read()) };
    let last_bin = if top_k {
        let (s0, s1, _) = scan_pair_u32(c0, c1);
        let first = if s0 as usize >= k {
            2 * tid as u32
        } else if s1 as usize >= k {
            2 * tid as u32 + 1
        } else {
            u32::MAX
        };
        block_min_u32(first)
    } else {
        let (l0, u0) = select::mass_bounds(2 * tid, c0, p.temperature);
        let (l1, u1) = select::mass_bounds(2 * tid + 1, c1, p.temperature);
        let (_, _, upper) = scan_pair_f32(u0, u1);
        let (s0, s1, _) = scan_pair_f32(l0, l1);
        let target = p.top_p * upper * (1.0 + MASS_SLACK);
        let first = if s0 * (1.0 - MASS_SLACK) >= target {
            2 * tid as u32
        } else if s1 * (1.0 - MASS_SLACK) >= target {
            2 * tid as u32 + 1
        } else {
            u32::MAX
        };
        block_min_u32(first)
    };
    if last_bin == u32::MAX {
        return Fallback::Exhausted.word();
    }
    let last_bin = last_bin as usize;
    let mine = if 2 * tid <= last_bin { c0 } else { 0 } + if 2 * tid < last_bin { c1 } else { 0 };
    let gathered = block_sum_u32(mine) as usize;
    if gathered > limit {
        return Fallback::Limit.word();
    }

    // Pass 3: gather the set's keys, the nucleus's FP32 rest; sort the keys, highest first.
    static mut KEYS: SharedArray<u64, CAPACITY> = SharedArray::UNINIT;
    static mut COUNT: SharedArray<u32, 1> = SharedArray::UNINIT;
    // SAFETY: this kernel's own shared arrays; the accesses are ordered by the barriers.
    let keys = unsafe { SharedArray::as_raw_mut_ptr(&raw mut KEYS) };
    // SAFETY: as `keys`.
    let count = unsafe { SharedArray::as_raw_mut_ptr(&raw mut COUNT) };
    if tid == 0 {
        // SAFETY: one thread zeroes the counter; the barrier below orders it before the adds.
        unsafe { count.write(0) };
    }
    thread::sync_threads();
    let (mut rest, mut rest_err) = (0f64, 0f64);
    let mut j = tid;
    while j < vocab {
        // SAFETY: as in pass 1.
        let v = unsafe { x.get_unchecked(base + j) };
        let f = v.to_f32();
        if select::bin(max, f) <= last_bin {
            // SAFETY: `gathered` values fall in these bins, at most `limit <= CAPACITY`, so
            // every slot is below CAPACITY; one thread writes each slot.
            let slot = unsafe { BlockAtomicU32::from_ptr(count) }
                .fetch_add(1, AtomicOrdering::Relaxed) as usize;
            // SAFETY: slot < gathered <= CAPACITY (above), and no other thread has it.
            unsafe { keys.add(slot).write(select::key(v.to_bits(), j as u32)) };
        } else if !top_k {
            let xf = (f - max) / p.temperature;
            let e = xf.exp();
            rest += e as f64;
            rest_err += e as f64 * select::rest_error(xf);
        }
        j += BLOCK_THREADS as usize;
    }
    let mut size = 1usize;
    while size < gathered {
        size *= 2;
    }
    thread::sync_threads();
    let mut i = gathered + tid;
    while i < size {
        // SAFETY: i < size <= CAPACITY (gathered <= limit <= CAPACITY, a power of two).
        unsafe { keys.add(i).write(0) };
        i += BLOCK_THREADS as usize;
    }
    thread::sync_threads();
    bitonic_descending(keys, size, tid);
    let m = if top_k { k } else { gathered };

    // Pass 4: the f64 phase, candidates 2 tid and 2 tid + 1.
    static mut PREFIX: SharedArray<f64, CAPACITY> = SharedArray::UNINIT;
    // SAFETY: this kernel's own shared array; each thread writes its two entries, and the
    // barrier in `scan_pair_f64` is not enough for them: one follows the writes below.
    let prefix = unsafe { SharedArray::as_raw_mut_ptr(&raw mut PREFIX) };
    let (m64, t64) = (max as f64, p.temperature as f64);
    let (i0, i1) = (2 * tid, 2 * tid + 1);
    let k0 = candidate(keys, i0, m);
    let k1 = candidate(keys, i1, m);
    let e0 = weight(k0, i0 < m, m64, t64);
    let e1 = weight(k1, i1 < m, m64, t64);
    let (s0, s1, sum) = scan_pair_f64(e0, e1);
    // SAFETY: i1 < 2 * BLOCK_THREADS = CAPACITY; one thread writes each entry.
    unsafe {
        prefix.add(i0).write(s0);
        prefix.add(i1).write(s1);
    }
    let total = sum + block_sum_f64(rest);
    let margin = block_sum_f64(rest_err) + CUT_MARGIN * total;
    let kept = if nucleus {
        let target = p.top_p as f64 * total;
        let before0 = if i0 == 0 {
            0.0
        } else {
            // SAFETY: i0 - 1 < CAPACITY, written before the barriers of `block_sum_f64`.
            unsafe { prefix.add(i0 - 1).read() }
        };
        // The first index whose prefix sum reaches the target, and whether any crossing is
        // inside the margin (rounded prefixes may cross more than once, only within it).
        let (mut first, mut near) = (u32::MAX, false);
        if i1 < m && s1 >= target && s0 < target {
            first = i1 as u32;
            near = s1 - target <= margin || target - s0 <= margin;
        }
        if i0 < m && s0 >= target && before0 < target {
            first = i0 as u32;
            near = near || s0 - target <= margin || target - before0 <= margin;
        }
        let first = block_min_u32(first);
        let near = block_min_u32(if near { 0 } else { 1 }) == 0;
        if near {
            return Fallback::Cut.word();
        }
        if first == u32::MAX {
            if !top_k {
                return Fallback::Exhausted.word();
            }
            if target - sum <= margin {
                return Fallback::Cut.word();
            }
            m
        } else {
            first as usize + 1
        }
    } else {
        m
    };
    let race = enter(Race::EMPTY, i0 < kept, k0, e0, total, &p);
    let race = enter(race, i1 < kept, k1, e1, total, &p);
    resolve(block_race(race))
}

/// Word `i` of row `row`'s parameters.
#[inline(always)]
fn param(params: &[u32], row: usize, i: usize) -> u32 {
    // SAFETY: row < rows and i < 8, so row * 8 + i < rows * 8 <= params.len() (launch
    // contract).
    unsafe { *params.get_unchecked(row * PARAM_WORDS + i) }
}

/// Candidate `i`'s key, 0 past the `m` candidates.
#[inline(always)]
fn candidate(keys: *mut u64, i: usize, m: usize) -> u64 {
    if i >= m {
        return 0;
    }
    // SAFETY: i < m <= gathered <= CAPACITY, written before the sort's last barrier.
    unsafe { keys.add(i).read() }
}

/// A candidate's term `exp((v - max) / t)` in `f64`, the host's formula; 0 past the
/// candidates.
#[inline(always)]
fn weight(key: u64, inside: bool, max: f64, t: f64) -> f64 {
    if !inside {
        return 0.0;
    }
    ((select::key_value(key) as f64 - max) / t).exp()
}

/// `race` with a kept candidate entered: the host's time `-ln(u) / (e / total)`, when its
/// probability is positive.
#[inline(always)]
fn enter(race: Race, kept: bool, key: u64, e: f64, total: f64, p: &Params) -> Race {
    let w = e / total;
    if !kept || w <= 0.0 {
        return race;
    }
    let id = select::key_id(key);
    race.meet(-draw::uniform(p.seed, p.position, id).ln() / w, id)
}
