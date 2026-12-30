//! The drafter's side of a full-distribution draft (0.8.0 W4): for a sampled request, the
//! EAGLE-3 head's logits row through the plain sampler's transforms gives `q`
//! ([`draft_distribution`]), the draft is drawn from it at [`Purpose::Draft`] ([`draw_draft`]),
//! and both travel in one [`Draft::Dist`] ([`draft_from`]) to the rejection sampler
//! ([`crate::spec::reject`]).

use std::collections::HashMap;

use crate::sample::{Order, Probs, Sampling, probabilities_in};
use crate::spec::reject::{Draft, DrawKey, Purpose};

/// The draft side's temperature as a share of the request's (0.8.0 W4's one try): `q` is the
/// head's row at `temperature x DRAFT_TEMPERATURE_SCALE`. Any `q` keeps the target's
/// distribution (the rejection sampler is given the `q` the draft came from); a sharper one can
/// be kept more often where the head's row is flatter than the target's. Internal: no option.
pub(crate) const DRAFT_TEMPERATURE_SCALE: f32 = 1.0;

/// The drafter's distribution `q` over the target's vocabulary for one row of its `logits`
/// (draft ids, target id = draft id + `d2t[id]`): the same function as the target's `p`
/// ([`probabilities`](crate::sample::probabilities): penalties, top-k, temperature, top-p) over
/// the draft ids, the reply's `counts` (target ids) moved onto the draft ids that map to them;
/// then mapped, ids outside `0..vocab` dropped and the rest renormalized. Zero outside the
/// mapped ids. `None` when the row is not finite, its length is not `d2t`'s, or no kept id maps
/// into the vocabulary (no draft).
#[cfg_attr(not(test), allow(dead_code))]
pub(crate) fn draft_distribution(
    logits: &[f32],
    d2t: &[i64],
    settings: &Sampling,
    counts: &HashMap<u32, u32>,
    vocab: usize,
) -> Option<Probs> {
    draft_distribution_in(
        logits,
        d2t,
        settings,
        counts,
        vocab,
        DRAFT_TEMPERATURE_SCALE,
        DraftFault::None,
    )
}

fn target(id: usize, offset: i64, vocab: usize) -> Option<u32> {
    let t = i64::try_from(id).ok()?.checked_add(offset)?;
    let t = u32::try_from(t).ok()?;
    ((t as usize) < vocab).then_some(t)
}

fn draft_distribution_in(
    logits: &[f32],
    d2t: &[i64],
    settings: &Sampling,
    counts: &HashMap<u32, u32>,
    vocab: usize,
    scale: f32,
    fault: DraftFault,
) -> Option<Probs> {
    if logits.len() != d2t.len() {
        return None;
    }
    let s = match fault {
        #[cfg(test)]
        DraftFault::QWithoutTemperature => Sampling {
            temperature: 1.0,
            ..*settings
        },
        _ => Sampling {
            temperature: settings.temperature * scale,
            ..*settings
        },
    };
    let draft_counts: HashMap<u32, u32> = if s.penalized() && !counts.is_empty() {
        d2t.iter()
            .enumerate()
            .filter_map(|(i, &offset)| {
                let c = counts.get(&target(i, offset, vocab)?)?;
                Some((u32::try_from(i).ok()?, *c))
            })
            .collect()
    } else {
        HashMap::new()
    };
    #[cfg(test)]
    let draft_counts = if fault == DraftFault::PenaltiesOnPOnly {
        HashMap::new()
    } else {
        draft_counts
    };
    let q = probabilities_in(logits, &s, &draft_counts, Order::Shared).ok()?;
    let shift = match fault {
        #[cfg(test)]
        DraftFault::D2tShiftedByOne => 1,
        _ => 0,
    };
    let (ids, w): (Vec<u32>, Vec<f64>) = q
        .ids()
        .iter()
        .zip(q.probs())
        .filter_map(|(&id, x)| {
            let t = target(id as usize, d2t[id as usize] + shift, vocab)?;
            Some((t, x))
        })
        .unzip();
    Probs::new(ids, w)
}

/// The draft drawn from `q` under `key` ([`Purpose::Draft`]): one uniform, the first id whose
/// cumulative probability in `q`'s order reaches it. `None` when `q` has no mass.
pub(crate) fn draw_draft(q: &Probs, key: DrawKey) -> Option<u32> {
    let total: f64 = q.probs().sum();
    if total.is_nan() || total <= 0.0 {
        return None;
    }
    let target = key.uniform() * total;
    let mut cumulative = 0.0;
    let mut last = None;
    for (&id, x) in q.ids().iter().zip(q.probs()) {
        if x <= 0.0 {
            continue;
        }
        cumulative += x;
        last = Some(id);
        if cumulative >= target {
            return Some(id);
        }
    }
    last
}

/// The draft of one drafter row on a sampled request: `q` ([`draft_distribution`]) and `d`
/// drawn from it at `(seed, position, Draft)`, both in one [`Draft::Dist`] so the test is given
/// the `q` `d` came from. `None`: no draft.
pub(crate) fn draft_from(
    logits: &[f32],
    d2t: &[i64],
    settings: &Sampling,
    counts: &HashMap<u32, u32>,
    vocab: usize,
    position: u32,
) -> Option<Draft> {
    draft_from_with(
        logits,
        d2t,
        settings,
        counts,
        vocab,
        position,
        DRAFT_TEMPERATURE_SCALE,
        DraftFault::None,
    )
}

#[allow(clippy::too_many_arguments)]
pub(crate) fn draft_from_with(
    logits: &[f32],
    d2t: &[i64],
    settings: &Sampling,
    counts: &HashMap<u32, u32>,
    vocab: usize,
    position: u32,
    scale: f32,
    fault: DraftFault,
) -> Option<Draft> {
    let q = draft_distribution_in(
        logits,
        d2t,
        settings,
        counts,
        vocab,
        scale,
        DraftFault::None,
    )?;
    let key = DrawKey {
        seed: settings.seed,
        position,
        purpose: Purpose::Draft,
    };
    let d = match fault {
        #[cfg(test)]
        DraftFault::DraftIsArgmax => {
            let best = q.probs().fold(f64::NEG_INFINITY, f64::max);
            q.ids()
                .iter()
                .zip(q.probs())
                .find(|(_, x)| *x == best)?
                .0
                .to_owned()
        }
        _ => draw_draft(&q, key)?,
    };
    let given = match fault {
        DraftFault::None => q,
        #[cfg(test)]
        DraftFault::DraftIsArgmax => q,
        #[cfg(test)]
        _ => draft_distribution_in(logits, d2t, settings, counts, vocab, scale, fault)?,
    };
    Some(Draft::Dist(given, d))
}

/// A planted fault of the draft side, for the tests that must catch it: each makes the `q` the
/// test is given differ from the law `d` was drawn by (a `q` consistently built otherwise is
/// still exact: it only changes the acceptance).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum DraftFault {
    None,
    /// `d` is `q`'s most probable id, not a draw.
    #[cfg(test)]
    DraftIsArgmax,
    /// The test's `q` skips the temperature (softmax at 1).
    #[cfg(test)]
    QWithoutTemperature,
    /// The test's `q` maps its ids one past `d2t`.
    #[cfg(test)]
    D2tShiftedByOne,
    /// The test's `q` skips the penalties (they reach `p` and the draw only).
    #[cfg(test)]
    PenaltiesOnPOnly,
}

#[cfg(test)]
mod tests {
    use std::collections::HashMap;

    use super::*;
    use crate::sample::probabilities;
    use crate::spec::reject::tests::{Q0, V, as_dense, chi_square, dense, threshold};
    use crate::spec::reject::{Draws, Fault, accept, accept_with};

    // 0.8.0 W4: full-distribution drafts built from drafter rows. Draft vocabulary 6, mapped into
    // the target's 8 ids by `d2t` (targets 1 and 5 have no draft id).
    const MAP: [u32; 6] = [0, 2, 3, 4, 6, 7];
    const DRAFT_ROWS: [[f32; 6]; 2] = [
        [1.2, 0.3, 2.0, 0.1, -0.4, 0.8],
        [0.2, 1.5, 0.4, 1.1, 0.9, -0.3],
    ];
    const TARGET_ROWS: [[f32; V]; 3] = [
        [2.0, 1.5, 1.4, 1.0, 0.9, 0.2, -0.5, -1.0],
        [0.1, 0.8, 1.9, 1.7, 1.2, 0.6, 0.4, -0.2],
        [0.0, 0.3, 0.6, 0.9, 1.2, 1.5, 1.8, 2.1],
    ];
    /// The reply's counts before the drafts (target ids 0 and 4: draft ids 0 and 3).
    const COUNTS: [(u32, u32); 2] = [(0, 2), (4, 1)];

    fn d2t() -> Vec<i64> {
        MAP.iter()
            .enumerate()
            .map(|(i, &t)| i64::from(t) - i as i64)
            .collect()
    }

    /// The sampled default temperature of the 0.8.0 lines (0.6), top-p 0.95, penalties when `penalized`.
    fn settings(penalized: bool, seed: u64) -> Sampling {
        let pen = |x: f32| if penalized { x } else { 0.0 };
        Sampling {
            temperature: 0.6,
            top_k: 0,
            top_p: 0.95,
            presence_penalty: pen(0.8),
            frequency_penalty: pen(0.6),
            seed,
        }
    }

    /// `n` seeds of two drafts drawn from the drafter's rows (through `fault`) over the target
    /// rows through the same transforms. Without penalties, the first and second emitted ids are
    /// tested (against `p[0]`, and `p[1]` when the first draft was kept); with them, `p[1]` moves
    /// with the first draft's count, so the first id alone is.
    fn dist_trial(n: u64, penalized: bool, fault: DraftFault) -> (f64, f64) {
        dist_trial_at(n, penalized, 1.0, fault)
    }

    /// [`dist_trial`] with the draft side's temperature scaled by `scale`.
    fn dist_trial_at(n: u64, penalized: bool, scale: f32, fault: DraftFault) -> (f64, f64) {
        let map = d2t();
        let counts0: HashMap<u32, u32> = if penalized {
            HashMap::from(COUNTS)
        } else {
            HashMap::new()
        };
        let p = |j: usize, counts: &HashMap<u32, u32>| {
            probabilities(&TARGET_ROWS[j], &settings(penalized, 0), counts).expect("finite")
        };
        let p0 = p(0, &counts0);
        let fixed1 = p(1, &counts0);
        let p2 = p(2, &counts0);
        let mut first = [0u64; V];
        let mut second = [0u64; V];
        for seed in 0..n {
            let s = settings(penalized, seed);
            let d0 = draft_from_with(&DRAFT_ROWS[0], &map, &s, &counts0, V, 100, scale, fault)
                .expect("a draft");
            let mut counts1 = counts0.clone();
            if penalized {
                *counts1.entry(d0.id()).or_insert(0) += 1;
            }
            let d1 = draft_from_with(&DRAFT_ROWS[1], &map, &s, &counts1, V, 101, scale, fault)
                .expect("a draft");
            let p1 = if penalized {
                p(1, &counts1)
            } else {
                fixed1.clone()
            };
            let rows = [p0.clone(), p1, p2.clone()];
            let q = [d0, d1];
            let rng = Draws {
                seed,
                position: 100,
            };
            let out: Result<_, ()> = accept_with(&q, &rng, |j| Ok(rows[j].clone()), Fault::None);
            let (kept, next) = out.expect("given");
            let emitted: Vec<u32> = q[..kept].iter().map(Draft::id).chain([next]).collect();
            first[emitted[0] as usize] += 1;
            if kept >= 1 && !penalized {
                second[emitted[1] as usize] += 1;
            }
        }
        let (a, da) = chi_square(&first, &as_dense(&p0));
        if penalized {
            return (a, threshold(da));
        }
        let (b, db) = chi_square(&second, &as_dense(&fixed1));
        (a + b, threshold(da + db))
    }

    #[test]
    fn rejection_dist_preserves_distribution() {
        for penalized in [false, true] {
            let (stat, max) = dist_trial(1_000_000, penalized, DraftFault::None);
            assert!(stat <= max, "penalized {penalized}: {stat} > {max}");
        }
    }

    /// A sharper `q` (the draft side at a lower temperature than the request's, down to the
    /// point mass on the head's argmax at 0) keeps `p` as well.
    #[test]
    fn rejection_dist_sharpened_preserves_distribution() {
        for scale in [0.5, 0.25, 0.0] {
            for penalized in [false, true] {
                let (stat, max) = dist_trial_at(400_000, penalized, scale, DraftFault::None);
                assert!(
                    stat <= max,
                    "scale {scale} penalized {penalized}: {stat} > {max}"
                );
            }
        }
    }

    #[test]
    fn dist_planted_draft_is_argmax() {
        let (stat, max) = dist_trial(200_000, false, DraftFault::DraftIsArgmax);
        assert!(stat > max, "argmax draft passed: {stat} <= {max}");
    }

    #[test]
    fn dist_planted_q_without_temperature() {
        let (stat, max) = dist_trial(200_000, false, DraftFault::QWithoutTemperature);
        assert!(stat > max, "q without temperature passed: {stat} <= {max}");
    }

    #[test]
    fn dist_planted_d2t_shifted_by_one() {
        let (stat, max) = dist_trial(200_000, false, DraftFault::D2tShiftedByOne);
        assert!(stat > max, "d2t shifted passed: {stat} <= {max}");
    }

    #[test]
    fn dist_planted_penalties_on_p_only() {
        let (stat, max) = dist_trial(200_000, true, DraftFault::PenaltiesOnPOnly);
        assert!(stat > max, "penalties on p only passed: {stat} <= {max}");
    }

    /// A top-p that keeps only draft ids mapped outside the target's vocabulary leaves `q`
    /// empty: no draft, not a draft of zero probability.
    #[test]
    fn dist_q_empty_after_top_p_no_draft() {
        let mut map = d2t();
        // Draft 2 (the best logit, about 0.7 of q at temperature 0.6) maps to target 9.
        map[2] = 9 - 2;
        let s = Sampling {
            top_p: 0.3,
            ..settings(false, 7)
        };
        let none = HashMap::new();
        assert_eq!(draft_distribution(&DRAFT_ROWS[0], &map, &s, &none, V), None);
        assert_eq!(draft_from(&DRAFT_ROWS[0], &map, &s, &none, V, 100), None);
        // The whole row: the other ids remain.
        let all = Sampling { top_p: 1.0, ..s };
        let q = draft_distribution(&DRAFT_ROWS[0], &map, &all, &none, V).expect("a q");
        assert_eq!(q.get(9), 0.0);
        assert!((q.probs().sum::<f64>() - 1.0).abs() < 1e-12);
        // A row of the wrong length or not finite: none either.
        assert_eq!(
            draft_distribution(&DRAFT_ROWS[0][..5], &map, &all, &none, V),
            None
        );
        let mut nan = DRAFT_ROWS[0];
        nan[1] = f32::NAN;
        assert_eq!(draft_distribution(&nan, &map, &all, &none, V), None);
    }

    /// A draft `p` gives zero is rejected every time, and the id emitted is in `p`'s support.
    #[test]
    fn dist_q_support_outside_p_rejected_exactly() {
        let p = Probs::new(vec![0, 1], vec![0.6, 0.4]).expect("p");
        let q = dense(Q0);
        let mut outside = 0;
        for seed in 0..20_000 {
            let key = DrawKey {
                seed,
                position: 100,
                purpose: Purpose::Draft,
            };
            let d = draw_draft(&q, key).expect("a draft");
            let rng = Draws {
                seed,
                position: 100,
            };
            let (kept, next) = accept(&[p.clone(), p.clone()], &[Draft::Dist(q.clone(), d)], &rng);
            if d > 1 {
                outside += 1;
                assert_eq!(kept, 0, "seed {seed}: draft {d} kept");
            }
            assert!(next <= 1, "seed {seed}: emitted {next}");
        }
        assert!(outside > 10_000, "{outside}");
    }

    /// The draft's draw never shares a counter with the acceptance or residual draws, nor with
    /// any vocabulary id's race slot.
    #[test]
    fn draft_draw_key_distinct_from_accept_and_residual() {
        let slots = [Purpose::Accept, Purpose::Residual, Purpose::Draft].map(Purpose::slot);
        assert_eq!(slots, [u32::MAX, u32::MAX - 1, u32::MAX - 2]);
        assert!(
            slots.iter().all(|&s| s > 1 << 24),
            "past every vocabulary id"
        );
        for seed in 0..1000 {
            let u = |purpose| {
                DrawKey {
                    seed,
                    position: 100,
                    purpose,
                }
                .uniform()
            };
            let (a, r, d) = (u(Purpose::Accept), u(Purpose::Residual), u(Purpose::Draft));
            assert!(a != r && a != d && r != d, "seed {seed}");
        }
        // The draft drawn is the one its key gives (reproducible), and the key's purpose matters.
        let q = dense(Q0);
        let at = |purpose| {
            (0..2000)
                .map(|seed| {
                    draw_draft(
                        &q,
                        DrawKey {
                            seed,
                            position: 100,
                            purpose,
                        },
                    )
                })
                .collect::<Vec<_>>()
        };
        assert_eq!(at(Purpose::Draft), at(Purpose::Draft));
        assert_ne!(at(Purpose::Draft), at(Purpose::Accept));
    }
}
