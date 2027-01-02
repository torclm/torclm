//! The candidate selection's pieces, one definition for the kernel and its CPU model: a row's
//! parameters, the greedy order's keys, the bins of the histogram and the bounds of the
//! nucleus's mass.
//!
//! **The bins.** A value `v` of a row whose largest value is `m` falls in bin
//! `floor((m - v) · 32)` (FP32 difference), capped at [`BINS`] - 1. The bin never decreases as
//! `v` decreases (both operations round monotonically), so the ids of the bins up to `b` are a
//! prefix of the greedy order (highest value first, ties to the lowest id), equal values always
//! together: the host's top-k ids and nucleus are prefixes of that order, so they are prefixes of
//! the gathered set once it is sorted.

/// Words of one row's parameters: seed (low, high), position, temperature bits, `top_k`, `top_p`
/// bits, flags, a spare zero.
pub const PARAM_WORDS: usize = 8;

/// The flag of a row the host samples (penalties, log-probabilities, forced ids, captured
/// logits): the kernel writes [`super::FALLBACK`] `|` [`super::Fallback::Host`] and nothing else.
pub const FLAG_HOST: u32 = 1;

/// The histogram's bins: 1/32 of a logit wide, the last one holding everything 64 or more below
/// the largest value.
pub const BINS: usize = 2048;

/// Bins a logit: the histogram's resolution.
pub const BIN_SCALE: f32 = 32.0;

/// The most candidates the kernel sorts in shared memory: its capacity (16 KiB of keys and 16
/// KiB of weights). A row needing more is the host's.
pub const CAPACITY: usize = 2048;

/// One row's sampling parameters, as the kernel reads them ([`PARAM_WORDS`] words).
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Params {
    /// The key of the draws.
    pub seed: u64,
    /// The generated id's position.
    pub position: u32,
    /// Softmax temperature; 0 is greedy.
    pub temperature: f32,
    /// Keep the `k` best; 0 (or the vocabulary or more) is off.
    pub top_k: u32,
    /// Nucleus mass in `(0, 1]`.
    pub top_p: f32,
    /// The host samples this row ([`FLAG_HOST`]).
    pub host: bool,
}

impl Params {
    /// The words the kernel reads.
    pub fn words(&self) -> [u32; PARAM_WORDS] {
        [
            self.seed as u32,
            (self.seed >> 32) as u32,
            self.position,
            self.temperature.to_bits(),
            self.top_k,
            self.top_p.to_bits(),
            if self.host { FLAG_HOST } else { 0 },
            0,
        ]
    }

    /// The parameters of `words` (the inverse of [`Params::words`]).
    pub fn from_words(w: &[u32; PARAM_WORDS]) -> Params {
        Params {
            seed: u64::from(w[0]) | (u64::from(w[1]) << 32),
            position: w[2],
            temperature: f32::from_bits(w[3]),
            top_k: w[4],
            top_p: f32::from_bits(w[5]),
            host: w[6] & FLAG_HOST != 0,
        }
    }
}

/// The greedy order's key of a finite BF16 value (its bits) at `id`: a larger key is a higher
/// value, or an equal value at a lower id. `-0` counts as `+0`, as the host's comparison does.
#[inline(always)]
pub fn key(bits: u16, id: u32) -> u64 {
    let bits = if bits == 0x8000 { 0 } else { bits };
    let ordered = if bits & 0x8000 != 0 {
        !bits
    } else {
        bits | 0x8000
    };
    (u64::from(ordered) << 32) | u64::from(u32::MAX - id)
}

/// The id of a key.
#[inline(always)]
pub fn key_id(key: u64) -> u32 {
    u32::MAX - key as u32
}

/// The value of a key, as an `f32` (exact).
#[inline(always)]
pub fn key_value(key: u64) -> f32 {
    let ordered = (key >> 32) as u16;
    let bits = if ordered & 0x8000 != 0 {
        ordered & 0x7fff
    } else {
        !ordered
    };
    f32::from_bits(u32::from(bits) << 16)
}

/// The bin of value `v` in a row whose largest value is `max` (both finite, `v <= max`).
#[inline(always)]
pub fn bin(max: f32, v: f32) -> usize {
    let scaled = (max - v) * BIN_SCALE;
    if scaled >= (BINS - 1) as f32 {
        BINS - 1
    } else {
        scaled as usize
    }
}

/// The relative slack of the bins' FP32 mass bounds, a heuristic: below a temperature of about
/// 0.01 the bin edge's FP32 rounding over `t` exceeds it, and a set that misses the nucleus falls
/// back (`Exhausted`), never a wrong id. It covers `expf` (2 ulp), the rounding of the
/// bin edge over the temperature, and a serial FP32 sum of 2,048 bounds (2,048 · 2^-24 = 2^-13).
pub const MASS_SLACK: f32 = 1.0 / 2048.0;

/// What one bin holding `count` values contributes to the nucleus's mass bounds, relative to
/// the largest value's term (1): at least `lower`, at most `upper`. The last bin has no lower
/// edge (`lower` 0). `upper` never underflows to 0 for a non-empty bin: a floor of `2^-126` a
/// value (a term that small moves nothing the margins see).
#[inline(always)]
pub fn mass_bounds(b: usize, count: u32, temperature: f32) -> (f32, f32) {
    if count == 0 {
        return (0.0, 0.0);
    }
    let n = count as f32;
    let edge = |e: usize| (-(e as f32) / BIN_SCALE / temperature).exp();
    let upper = n * (edge(b) * (1.0 + MASS_SLACK) + f32::MIN_POSITIVE);
    let lower = if b + 1 >= BINS {
        0.0
    } else {
        n * edge(b + 1) * (1.0 - MASS_SLACK)
    };
    (lower, upper)
}

/// The margins of the exact phase (the reasoning is in `docs/kernels.md`, "The sampler"). The
/// device's `exp` and `ln` (libdevice, 1 ulp) and the host's (the platform's, under 1 ulp) may
/// differ by 2 ulps a value, and the device adds in a tree where the host adds in sequence
/// (at most `n · 2^-53` relative each, `n` up to the vocabulary); a decision closer than these
/// margins is left to the host.
///
/// `2^-32` of the total for the nucleus's cut: the summation errors over 151,936 values are
/// below `2^-35` of it.
pub const CUT_MARGIN: f64 = 1.0 / 4_294_967_296.0;

/// `2^-40`, relative, between the race's two earliest times: each time is two or three correctly
/// rounded operations on values within 2 ulps (`2^-51`) of the host's, a few `2^-52` in all,
/// and the total's difference scales every time alike.
pub const RACE_MARGIN: f64 = 1.0 / 1_099_511_627_776.0;

/// The per-term relative error bound of an FP32 term `expf((v - m) / t)` against the exact one,
/// as a function of its FP32 argument `x`: `expf`'s 2 ulps (`2^-22`) and the argument's two
/// roundings (`|x| · 2^-23`), doubled. Only the mass outside the gathered set takes FP32 terms.
#[inline(always)]
pub fn rest_error(x: f32) -> f64 {
    let ax = if x < 0.0 { -x } else { x };
    2.0 * (f64::from(ax) * (1.0 / 8_388_608.0) + 1.0 / 4_194_304.0)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::Bf16;

    #[test]
    fn keys_order_as_the_greedy_order() {
        let values = [-3.5f32, -0.0, 0.0, 1.0e-30, 2.0, 2.0, -1.0e30, 7.25];
        let bits: Vec<u16> = values
            .iter()
            .map(|&v| Bf16::from_f32(v).to_bits())
            .collect();
        for i in 0..values.len() {
            for j in 0..values.len() {
                let (a, b) = (
                    Bf16::from_bits(bits[i]).to_f32(),
                    Bf16::from_bits(bits[j]).to_f32(),
                );
                let greedy_before = a > b || (a == b && i < j);
                assert_eq!(
                    key(bits[i], i as u32) > key(bits[j], j as u32),
                    greedy_before,
                    "{a} at {i} vs {b} at {j}"
                );
            }
            let k = key(bits[i], i as u32);
            assert_eq!(key_id(k), i as u32);
            assert_eq!(key_value(k), Bf16::from_bits(bits[i]).to_f32() + 0.0);
        }
    }

    #[test]
    fn bins_never_decrease_as_the_value_decreases() {
        let max = 17.5f32;
        let mut last = 0;
        let mut v = max;
        while v > -200.0 {
            let b = bin(max, v);
            assert!(b >= last && b < BINS);
            last = b;
            v -= 0.013;
        }
        assert_eq!(bin(max, max), 0);
        assert_eq!(bin(max, -1.0e30), BINS - 1);
    }

    #[test]
    fn params_round_trip() {
        let p = Params {
            seed: 0x1234_5678_9abc_def0,
            position: 77,
            temperature: 0.6,
            top_k: 20,
            top_p: 0.95,
            host: true,
        };
        assert_eq!(Params::from_words(&p.words()), p);
    }

    #[test]
    fn mass_bounds_bracket_the_terms() {
        for &t in &[0.05f32, 0.6, 1.0, 2.0] {
            for b in [0usize, 1, 100, 2046, 2047] {
                let (lo, hi) = mass_bounds(b, 3, t);
                let lo_edge = b as f64 / 32.0;
                let exact_hi = 3.0 * (-lo_edge / f64::from(t)).exp();
                assert!(f64::from(hi) >= exact_hi, "t {t} b {b}");
                if b + 1 < BINS {
                    let exact_lo = 3.0 * (-(lo_edge + 1.0 / 32.0) / f64::from(t)).exp();
                    assert!(f64::from(lo) <= exact_lo, "t {t} b {b}");
                }
            }
        }
    }
}
