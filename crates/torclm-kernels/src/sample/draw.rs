//! The keyed draws, one function for the host and the kernels: Philox 4x32 with 10 rounds (Salmon
//! et al., "Parallel random numbers: as easy as 1, 2, 3", SC 2011), as cuRAND, PyTorch and JAX
//! use it, and the 53-bit uniform the plain sampler races with (0.7.0's rule, unchanged).
//!
//! Written from the Random123 specification, not taken from a crate. The engine's `philox`
//! module re-exports these, so the host sampler and the device sampler call the same code; the
//! known answers of Random123's `kat_vectors` are in the engine's `tests/sample.rs`. Only integer
//! arithmetic and one exact conversion: the device computes the same bits.

const M0: u32 = 0xD251_1F53;
const M1: u32 = 0xCD9E_8D57;
/// The key schedule's increments (the golden ratio and sqrt(3) - 1, scaled to 32 bits).
const W0: u32 = 0x9E37_79B9;
const W1: u32 = 0xBB67_AE85;

/// `2^-53`, exact.
const TWO_POW_M53: f64 = 1.0 / 9_007_199_254_740_992.0;

/// The high and low halves of the 64-bit product.
#[inline(always)]
fn mulhilo(a: u32, b: u32) -> (u32, u32) {
    let p = u64::from(a) * u64::from(b);
    ((p >> 32) as u32, p as u32)
}

/// One block of Philox 4x32-10: four random words from a counter and a key.
#[inline(always)]
pub fn philox4x32_10(counter: [u32; 4], key: [u32; 2]) -> [u32; 4] {
    let [mut c0, mut c1, mut c2, mut c3] = counter;
    let [mut k0, mut k1] = key;
    let mut round = 0;
    while round < 10 {
        if round > 0 {
            k0 = k0.wrapping_add(W0);
            k1 = k1.wrapping_add(W1);
        }
        let (hi0, lo0) = mulhilo(M0, c0);
        let (hi1, lo1) = mulhilo(M1, c2);
        (c0, c1, c2, c3) = (hi1 ^ c1 ^ k0, lo1, hi0 ^ c3 ^ k1, lo0);
        round += 1;
    }
    [c0, c1, c2, c3]
}

/// The uniform draw in (0, 1] for one token at one position under one seed: key = (seed low 32
/// bits, seed high 32 bits), counter = (position, token, 0, 0); the first two output words give
/// 53 bits, `((o0 << 21 | o1 >> 11) + 1) * 2^-53`. Never zero, so `-ln(u)` is finite.
#[inline(always)]
pub fn uniform(seed: u64, position: u32, token: u32) -> f64 {
    let out = philox4x32_10([position, token, 0, 0], [seed as u32, (seed >> 32) as u32]);
    unit_from_bits((u64::from(out[0]) << 21) | (u64::from(out[1]) >> 11))
}

/// The map from 53 random bits to (0, 1]: `(bits + 1) * 2^-53`, exact in `f64`.
#[inline(always)]
pub fn unit_from_bits(bits: u64) -> f64 {
    debug_assert!(bits < 1 << 53);
    (bits + 1) as f64 * TWO_POW_M53
}

/// One entry of the race: a time and its id. The earliest time wins, ties to the lower id (the
/// host's rule); `second` is the next time, for the margin test.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Race {
    /// The earliest time so far (`f64::INFINITY` before any).
    pub best: f64,
    /// Its id (`u32::MAX` before any).
    pub id: u32,
    /// The second earliest time (`f64::INFINITY` before two).
    pub second: f64,
}

impl Race {
    /// No entry yet.
    pub const EMPTY: Race = Race {
        best: f64::INFINITY,
        id: u32::MAX,
        second: f64::INFINITY,
    };

    /// `self` with the entry `(time, id)` met.
    #[inline(always)]
    pub fn meet(self, time: f64, id: u32) -> Race {
        self.merge(Race {
            best: time,
            id,
            second: f64::INFINITY,
        })
    }

    /// The race of both entries' sets (any order of merging gives the same `best` and `id`, and
    /// the same `second`: each is a minimum).
    #[inline(always)]
    pub fn merge(self, other: Race) -> Race {
        let other_wins = other.id != u32::MAX
            && (self.id == u32::MAX
                || other.best < self.best
                || (other.best == self.best && other.id < self.id));
        if other_wins {
            Race {
                best: other.best,
                id: other.id,
                second: min_f64(self.best, other.second),
            }
        } else {
            Race {
                best: self.best,
                id: self.id,
                second: min_f64(self.second, other.best),
            }
        }
    }
}

#[inline(always)]
fn min_f64(a: f64, b: f64) -> f64 {
    if b < a { b } else { a }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn race_merges_are_order_free_and_tie_to_the_lower_id() {
        let entries = [(3.0, 7), (1.0, 9), (1.0, 4), (2.0, 1), (f64::INFINITY, 2)];
        let forward = entries.iter().fold(Race::EMPTY, |r, &(t, i)| r.meet(t, i));
        let backward = entries
            .iter()
            .rev()
            .fold(Race::EMPTY, |r, &(t, i)| r.meet(t, i));
        assert_eq!(forward, backward);
        assert_eq!((forward.best, forward.id, forward.second), (1.0, 4, 1.0));
        let (a, b) = entries.split_at(2);
        let left = a.iter().fold(Race::EMPTY, |r, &(t, i)| r.meet(t, i));
        let right = b.iter().fold(Race::EMPTY, |r, &(t, i)| r.meet(t, i));
        assert_eq!(left.merge(right), forward);
        assert_eq!(Race::EMPTY.merge(Race::EMPTY), Race::EMPTY);
    }
}
