//! A RoPE table against another implementation's, frequency by frequency (the owner's decision of
//! 6 December 2026: "RoPE frequencies stay correctly rounded").
//!
//! Every value of a RoPE table derives from one frequency pair's `pos_freq = theta^(2i / d)`, an
//! FP32 `pow`. The engine's is correctly rounded ([`ops::rope_pos_freqs`]); another
//! implementation's FP32 `pow` may be one FP32 step away (PyTorch's vectorized `pow`, at
//! one pair of the checked model). Which `pos_freq` another table was built from is found by
//! building pair `i` from each candidate near ours and counting the BF16 values that differ
//! from that table: the candidate with the fewest is the other implementation's
//! ([`reference_pos_freqs`]). The
//! rule built on it (a frequency one FP32 step away is accepted and listed; with the accepted
//! frequencies, every other value must be equal or an exact BF16 halfway tie) is general: any
//! base, any head size, with or without YaRN.

use crate::bf16::round;
use crate::ops::{self, Yarn};

/// The BF16 bits of an FP32 value rounded to BF16 (to nearest, ties to even).
pub fn bf16_bits(value: f32) -> u16 {
    ((round(f64::from(value)) as f32).to_bits() >> 16) as u16
}

/// The `pos_freq` `steps` FP32 steps from `value` (toward larger magnitude when positive).
pub fn step_from(value: f32, steps: i32) -> f32 {
    f32::from_bits(value.to_bits().wrapping_add_signed(steps))
}

/// The error bound of FP32 `cosf` and `sinf` on NVIDIA GPUs: 2 FP32 steps (units in the last
/// place) over the whole range, as NVIDIA's CUDA Math API documents it ("Single Precision
/// Mathematical Functions": `cosf`, `sinf`, maximum ulp error 2). A reference table computed on a
/// GPU may round a `cos` or `sin` that far from the correctly rounded value.
pub const CUDA_COS_SIN_STEPS: i32 = 2;

/// Whether an FP32 `cos` or `sin` within `max` FP32 steps of ours (`raw`, before the attention
/// factor) gives the other table's BF16 value `theirs` once scaled and rounded as the engine does
/// (`raw · m` in FP32, then BF16 to nearest even): the fewest steps that do, or `None`.
pub fn steps_to_reach(raw: f32, scale: Option<f32>, theirs: u16, max: i32) -> Option<i32> {
    (0..=max).find(|&k| {
        [k, -k].into_iter().any(|steps| {
            let v = step_from(raw, steps);
            bf16_bits(scale.map_or(v, |m| v * m)) == theirs
        })
    })
}

/// For one frequency pair: our `pos_freq`, the other table's, and how many of the pair's BF16
/// values (`cos` and `sin` at every position) each one leaves different from the other table.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct PairMatch {
    /// The pair.
    pub pair: usize,
    /// Our `pos_freq` ([`ops::rope_pos_freqs`]).
    pub ours: f32,
    /// The `pos_freq` that best explains the other table: the candidate with the fewest
    /// differing values, the closest to ours among equals.
    pub reference: f32,
    /// FP32 steps from ours to the reference's.
    pub steps: i32,
    /// The pair's values that differ with our `pos_freq`.
    pub differ_with_ours: usize,
    /// The pair's values that differ with the reference's.
    pub differ_with_reference: usize,
}

/// Another implementation's table, as BF16 bits: row `p` of `cos` holds `cos` of pair `i` at
/// column `i`, and the same for `sin` (the reference implementation's `[position][head_dim]`
/// tables, whose second half repeats the first, fit as they are).
pub struct OtherTable<'a> {
    /// The YaRN it was built with (`None`: plain RoPE).
    pub yarn: Option<&'a Yarn>,
    /// `cos`, BF16 bits, `positions x head_dim`.
    pub cos: &'a [u16],
    /// `sin`, BF16 bits, `positions x head_dim`.
    pub sin: &'a [u16],
    /// Positions (rows).
    pub positions: usize,
}

/// For each pair, the `pos_freq` within `search` FP32 steps of ours that best explains the
/// `others` tables together (see the module documentation). `theta^(2i / d)` comes before any
/// scaling, so one value per pair must explain every table of the same base and head size (a
/// dump at several YaRN factors): counting over all of them keeps a single last-bit flip of one
/// table from passing for a frequency. Pairs are independent: pair `i`'s values depend on its own
/// `pos_freq` and on constants only.
pub fn reference_pos_freqs(
    head_dim: usize,
    theta: f64,
    others: &[OtherTable<'_>],
    search: i32,
) -> Vec<PairMatch> {
    let ours = ops::rope_pos_freqs(head_dim, theta);
    let differing = |i: usize, pos_freq: f32| {
        others
            .iter()
            .map(|other| {
                let m = other.yarn.map(|y| y.attention_factor() as f32);
                let scaled = |v: f32| m.map_or(v, |m| v * m);
                let inv = ops::rope_inv_freq_of(i, head_dim, theta, other.yarn, pos_freq);
                (0..other.positions)
                    .map(|p| {
                        let angle = p as f32 * inv;
                        let at = p * head_dim + i;
                        usize::from(bf16_bits(scaled(angle.cos())) != other.cos[at])
                            + usize::from(bf16_bits(scaled(angle.sin())) != other.sin[at])
                    })
                    .sum::<usize>()
            })
            .sum::<usize>()
    };
    ours.iter()
        .enumerate()
        .map(|(i, &own)| {
            let with_ours = differing(i, own);
            let mut best = (with_ours, 0i32);
            if with_ours > 0 {
                // Nearest first, so a tie in the count keeps the closer candidate.
                for distance in 1..=search {
                    for steps in [-distance, distance] {
                        let n = differing(i, step_from(own, steps));
                        if n < best.0 {
                            best = (n, steps);
                        }
                    }
                }
            }
            PairMatch {
                pair: i,
                ours: own,
                reference: step_from(own, best.1),
                steps: best.1,
                differ_with_ours: with_ours,
                differ_with_reference: best.0,
            }
        })
        .collect()
}

#[cfg(test)]
mod tests {
    use super::*;

    /// A table built from `pos_freqs`, in the layout of [`OtherTable`] (pairs in both halves).
    fn table(
        head_dim: usize,
        theta: f64,
        yarn: Option<&Yarn>,
        pos_freqs: &[f32],
        positions: usize,
    ) -> (Vec<u16>, Vec<u16>) {
        let all: Vec<usize> = (0..positions).collect();
        let values = ops::rope_values_from(head_dim, theta, yarn, pos_freqs, &all);
        let half = head_dim / 2;
        let (mut cos, mut sin) = (Vec::new(), Vec::new());
        for row in values.chunks(head_dim) {
            for _ in 0..2 {
                cos.extend(row[..half].iter().map(|&v| bf16_bits(v)));
                sin.extend(row[half..].iter().map(|&v| bf16_bits(v)));
            }
        }
        (cos, sin)
    }

    #[test]
    fn a_frequency_one_step_away_is_found_and_the_others_are_ours() {
        let yarn = Yarn {
            factor: 4.0,
            original_positions: 1024,
        };
        for yarn in [None, Some(&yarn)] {
            let (head_dim, theta, positions) = (16, 10_000.0, 8192);
            let ours = ops::rope_pos_freqs(head_dim, theta);
            let mut theirs = ours.clone();
            theirs[5] = step_from(ours[5], 1);
            theirs[6] = step_from(ours[6], -2);
            let (cos, sin) = table(head_dim, theta, yarn, &theirs, positions);
            let other = OtherTable {
                yarn,
                cos: &cos,
                sin: &sin,
                positions,
            };
            let found = reference_pos_freqs(head_dim, theta, &[other], 3);
            for m in &found {
                let want = match m.pair {
                    5 => 1,
                    6 => -2,
                    _ => 0,
                };
                assert_eq!(m.steps, want, "pair {} with {yarn:?}", m.pair);
                assert_eq!(m.reference, theirs[m.pair]);
                assert_eq!(m.differ_with_reference, 0);
            }
            assert!(found[5].differ_with_ours > 0 && found[6].differ_with_ours > 0);
            // The same table built from our frequencies: nothing to find.
            let (cos, sin) = table(head_dim, theta, yarn, &ours, positions);
            let other = OtherTable {
                yarn,
                cos: &cos,
                sin: &sin,
                positions,
            };
            assert!(
                reference_pos_freqs(head_dim, theta, &[other], 3)
                    .iter()
                    .all(|m| m.steps == 0 && m.differ_with_ours == 0)
            );
        }
    }

    #[test]
    fn steps_and_bits() {
        assert_eq!(step_from(1.0, 1).to_bits(), 1.0f32.to_bits() + 1);
        assert_eq!(step_from(1.0, -1).to_bits(), 1.0f32.to_bits() - 1);
        // 1 + 2^-8 is halfway between two BF16 values: ties to even, down to 1.
        assert_eq!(bf16_bits(1.0 + 1.0 / 256.0), 0x3f80);
        assert_eq!(bf16_bits(1.0 + 3.0 / 256.0), 0x3f82);
    }
}

#[cfg(test)]
mod joint {
    use super::*;

    /// A table built from `pos_freqs` with `yarn`, in the layout of [`OtherTable`].
    fn bits(
        yarn: &Yarn,
        pos_freqs: &[f32],
        head_dim: usize,
        positions: usize,
    ) -> (Vec<u16>, Vec<u16>) {
        let all: Vec<usize> = (0..positions).collect();
        let v = ops::rope_values_from(head_dim, 10_000.0, Some(yarn), pos_freqs, &all);
        let half = head_dim / 2;
        let (mut c, mut s) = (Vec::new(), Vec::new());
        for row in v.chunks(head_dim) {
            for _ in 0..2 {
                c.extend(row[..half].iter().map(|&x| bf16_bits(x)));
                s.extend(row[half..].iter().map(|&x| bf16_bits(x)));
            }
        }
        (c, s)
    }

    #[test]
    fn one_frequency_explains_every_table() {
        let (head_dim, theta, positions) = (16, 10_000.0, 8192);
        let two = Yarn {
            factor: 2.0,
            original_positions: 1024,
        };
        let four = Yarn {
            factor: 4.0,
            original_positions: 1024,
        };
        let ours = ops::rope_pos_freqs(head_dim, theta);
        let mut theirs = ours.clone();
        theirs[3] = step_from(ours[3], 1);
        let ((c2, s2), (c4, s4)) = (
            bits(&two, &theirs, head_dim, positions),
            bits(&four, &theirs, head_dim, positions),
        );
        let tables = [
            OtherTable {
                yarn: Some(&two),
                cos: &c2,
                sin: &s2,
                positions,
            },
            OtherTable {
                yarn: Some(&four),
                cos: &c4,
                sin: &s4,
                positions,
            },
        ];
        let found = reference_pos_freqs(head_dim, theta, &tables, 3);
        assert!(found.iter().all(|m| m.steps == i32::from(m.pair == 3)));
        assert_eq!(found[3].differ_with_reference, 0);
    }
}

#[cfg(test)]
mod cos_sin_steps {
    use super::*;

    #[test]
    fn a_value_two_steps_away_is_reached_and_three_is_not() {
        // 1 + 2^-8 is halfway between the BF16 values 1 and 1 + 2^-7.
        let halfway = 1.0f32 + 1.0 / 256.0;
        let below = step_from(halfway, -2);
        // Ours rounds down to 1 (0x3f80); the other table has 1 + 2^-7 (0x3f81).
        assert_eq!(bf16_bits(below), 0x3f80);
        assert_eq!(steps_to_reach(below, None, 0x3f81, 2), None);
        assert_eq!(
            steps_to_reach(step_from(halfway, -1), None, 0x3f81, 2),
            Some(2)
        );
        assert_eq!(steps_to_reach(below, None, 0x3f81, 3), Some(3));
        assert_eq!(steps_to_reach(below, None, 0x3f80, 2), Some(0));
        // A value far from any halfway point reaches only its own BF16 value.
        assert_eq!(steps_to_reach(1.2, None, bf16_bits(1.2) + 1, 2), None);
        // With an attention factor, the steps are taken before it.
        assert_eq!(steps_to_reach(1.0, Some(2.0), bf16_bits(2.0), 2), Some(0));
    }
}
