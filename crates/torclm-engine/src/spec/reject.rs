//! The speculative rejection sampler (Leviathan et al. 2023, "Fast Inference from Transformers
//! via Speculative Decoding"; Chen et al. 2023, "Accelerating Large Language Model Decoding with
//! Speculative Sampling"): draft `d_j` drawn from the drafter's `q_j` is kept with probability
//! `min(1, p_j(d_j) / q_j(d_j))`; at the first rejection the id comes from the residual
//! `max(0, p_j - q_j)` normalized, and when every draft is kept the next id comes from the row
//! after them. The ids emitted have the target's distribution `p`, whatever `q`.
//!
//! `p_j` is the plain sampler's distribution for the verify row `j`
//! ([`probabilities`](crate::sample::probabilities): penalties, top-k, temperature, top-p, with
//! the reply's counts as they would be after the drafts before it), so a sampled request keeps
//! its settings when it speculates.
//!
//! The randomness is the request's Philox stream keyed by (seed, position, purpose), as the plain
//! sampler's: a seed reproduces whatever the step boundaries or k.
//!
//! - A point-mass draft (the n-gram drafter, [`Draft::OneHot`]): the test keeps `d` with
//!   probability `p(d)` and otherwise draws from `p` without `d`, renormalized. Drawing the plain
//!   sampler's id `x` at that position ([`Probs::draw`]) and keeping `d` exactly when `x == d`,
//!   emitting `x` otherwise, is that pair: `P(x = d) = p(d)`, and given `x != d`, `x` follows the
//!   residual. So a sampled reply with n-gram drafts is the plain reply for the same seed, id for
//!   id, when the verify rows' logits are the decode rows' (the row-invariant decode route).
//! - A full draft distribution (EAGLE-3 on a sampled request, [`Draft::Dist`], 0.8.0 W4): the
//!   drafter's `q` and `d` drawn from it ([`crate::spec::dist`]); the
//!   test draws `u` at [`Purpose::Accept`] and keeps `d` when `u · q(d) <= p(d)`; on a rejection
//!   a second draw at [`Purpose::Residual`] picks from the residual by its cumulative sum, in
//!   `p`'s order. Any `q` gives `p`'s ids, as long as `d` is drawn from the very `q` the test
//!   is given (one value holds both); `q` only sets the acceptance.

use std::collections::HashMap;

use crate::philox::uniform;
use crate::sample::Probs;

/// What a draw of the speculative sampler is for, in the token slot of the Philox counter: past
/// every vocabulary id, so it never shares a draw with the plain sampler's race, nor with each
/// other.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Purpose {
    /// The acceptance draw of a full-distribution draft.
    Accept,
    /// The residual draw after a rejected full-distribution draft.
    Residual,
    /// The drafter's draw of a full-distribution draft from its `q`.
    Draft,
}

impl Purpose {
    /// The token slot of the counter.
    pub const fn slot(self) -> u32 {
        match self {
            Purpose::Accept => u32::MAX,
            Purpose::Residual => u32::MAX - 1,
            Purpose::Draft => u32::MAX - 2,
        }
    }
}

/// The key of one draw: the request's seed, the position of the id it concerns, its purpose.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct DrawKey {
    /// The request's seed.
    pub seed: u64,
    /// The position of the id.
    pub position: u32,
    /// What the draw is for.
    pub purpose: Purpose,
}

impl DrawKey {
    pub(crate) fn uniform(&self) -> f64 {
        uniform(self.seed, self.position, self.purpose.slot())
    }
}

/// A draft and what the drafter knew of it.
#[derive(Debug, Clone, PartialEq)]
pub enum Draft {
    /// A draft the drafter chose without a distribution (the n-gram drafter): `q` is the point
    /// mass on it.
    OneHot(u32),
    /// A draft drawn from the drafter's distribution `q` (after the request's own transforms),
    /// and the id drawn.
    Dist(Probs, u32),
}

impl Draft {
    /// The drafted id.
    pub fn id(&self) -> u32 {
        match self {
            Draft::OneHot(id) | Draft::Dist(_, id) => *id,
        }
    }
}

/// A request's draws: its seed and the position of the id the first verify row gives (the
/// prompt plus the reply so far). Row `j` draws at `position + j`, as the plain sampler would.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct Draws {
    /// The request's seed.
    pub seed: u64,
    /// The position of the first id.
    pub position: u32,
}

impl Draws {
    fn at(&self, j: usize) -> u32 {
        self.position
            .saturating_add(u32::try_from(j).unwrap_or(u32::MAX))
    }
}

/// A planted fault, for the tests that must catch it.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum Fault {
    None,
    /// The acceptance ratio ignores `q` (keeps `d` with probability `p(d)`), and the residual is
    /// `p`.
    #[cfg(test)]
    QIgnored,
    /// The residual's cumulative sum is compared with an unscaled uniform.
    #[cfg(test)]
    ResidualUnnormalized,
}

/// The drafts kept and the next id, for the drafts `q` (k of them) and the target's
/// distributions `p` at the k + 1 verify rows: the ids to emit are the kept drafts then the next
/// id.
///
/// # Panics
///
/// When `p` is not one longer than `q`.
pub fn accept(p: &[Probs], q: &[Draft], rng: &Draws) -> (usize, u32) {
    assert_eq!(p.len(), q.len() + 1, "one distribution more than drafts");
    let lazy: Result<_, ()> = accept_each(q, rng, |j| Ok(p[j].clone()));
    match lazy {
        Ok(out) => out,
        Err(()) => unreachable!("every distribution is given"),
    }
}

/// [`accept`] with the target's distributions computed on demand: `p(j)` is asked only for the
/// rows the test reaches (the rows the plain decoder would compute), in order, and its error is
/// returned as is (the row's logits were not finite).
pub fn accept_each<E>(
    q: &[Draft],
    rng: &Draws,
    p: impl FnMut(usize) -> Result<Probs, E>,
) -> Result<(usize, u32), E> {
    accept_with(q, rng, p, Fault::None)
}

pub(crate) fn accept_with<E>(
    q: &[Draft],
    rng: &Draws,
    mut p: impl FnMut(usize) -> Result<Probs, E>,
    fault: Fault,
) -> Result<(usize, u32), E> {
    for (j, draft) in q.iter().enumerate() {
        let pj = p(j)?;
        let position = rng.at(j);
        match draft {
            Draft::OneHot(d) => {
                let x = pj.draw(rng.seed, position);
                if x != *d {
                    return Ok((j, x));
                }
            }
            Draft::Dist(qj, d) => {
                if let Some(x) = test_dist(&pj, qj, *d, rng.seed, position, fault) {
                    return Ok((j, x));
                }
            }
        }
    }
    let last = p(q.len())?;
    Ok((q.len(), last.draw(rng.seed, rng.at(q.len()))))
}

/// The test of draft `d` drawn from `q`: `None` when kept, else the id from the residual.
fn test_dist(p: &Probs, q: &Probs, d: u32, seed: u64, position: u32, fault: Fault) -> Option<u32> {
    let (pd, qd) = (p.get(d), q.get(d));
    let key = |purpose| DrawKey {
        seed,
        position,
        purpose,
    };
    let u = key(Purpose::Accept).uniform();
    let keep = match fault {
        #[cfg(test)]
        Fault::QIgnored => u <= pd,
        _ => qd > 0.0 && u * qd <= pd,
    };
    if keep {
        return None;
    }
    #[cfg(test)]
    if fault == Fault::QIgnored {
        return Some(p.draw(seed, position));
    }
    let qs: HashMap<u32, f64> = q.ids().iter().copied().zip(q.probs()).collect();
    let residual: Vec<f64> = p
        .ids()
        .iter()
        .zip(p.probs())
        .map(|(id, pt)| (pt - qs.get(id).copied().unwrap_or(0.0)).max(0.0))
        .collect();
    let total: f64 = residual.iter().sum();
    if total <= 0.0 {
        // p <= q everywhere means p = q: the test never rejects but at rounding; draw from p.
        return Some(p.draw(seed, position));
    }
    let v = key(Purpose::Residual).uniform();
    let target = match fault {
        #[cfg(test)]
        Fault::ResidualUnnormalized => v,
        _ => v * total,
    };
    let mut cumulative = 0.0;
    let mut last = None;
    for (&id, &r) in p.ids().iter().zip(&residual) {
        if r <= 0.0 {
            continue;
        }
        cumulative += r;
        last = Some(id);
        if cumulative >= target {
            return Some(id);
        }
    }
    // Rounding left the sum just under `v · total`: the last id with mass.
    last
}

#[cfg(test)]
pub(crate) mod tests {
    use std::collections::HashMap;

    use super::*;
    use crate::sample::{Order, Sampling, probabilities_in};

    /// The statistic's threshold, fixed before any run (V8 brief, step 1): the chi-square
    /// quantile of one-sided level 1e-6 for `df` degrees of freedom, by the Wilson-Hilferty
    /// approximation (z = 4.753). The draws are seeded, so a test gives one value every run; at
    /// this level a correct sampler fails with probability 1e-6 over the seeds chosen.
    pub(crate) fn threshold(df: usize) -> f64 {
        const Z: f64 = 4.753;
        let d = df as f64;
        let a = 2.0 / (9.0 * d);
        d * (1.0 - a + Z * a.sqrt()).powi(3)
    }

    /// Pearson's statistic of `observed` counts against `expected` probabilities (summing to 1),
    /// and its degrees of freedom (cells with positive expectation, less one). A count in a cell
    /// of zero expectation is an outright failure (infinite).
    pub(crate) fn chi_square(observed: &[u64], expected: &[f64]) -> (f64, usize) {
        let n: u64 = observed.iter().sum();
        let mut stat = 0.0;
        let mut cells: usize = 0;
        for (&o, &e) in observed.iter().zip(expected) {
            let e = e * n as f64;
            if e <= 0.0 {
                if o > 0 {
                    return (f64::INFINITY, 1);
                }
                continue;
            }
            cells += 1;
            stat += (o as f64 - e).powi(2) / e;
        }
        (stat, cells.saturating_sub(1).max(1))
    }

    pub(crate) const V: usize = 8;

    pub(crate) fn dense(p: [f64; V]) -> Probs {
        Probs::new((0..V as u32).collect(), p.to_vec()).expect("a distribution")
    }

    pub(crate) fn as_dense(p: &Probs) -> [f64; V] {
        let mut out = [0.0; V];
        for (&id, x) in p.ids().iter().zip(p.probs()) {
            out[id as usize] += x;
        }
        out
    }

    const P0: [f64; V] = [0.30, 0.20, 0.15, 0.10, 0.10, 0.07, 0.05, 0.03];
    const P1: [f64; V] = [0.05, 0.10, 0.25, 0.20, 0.15, 0.10, 0.10, 0.05];
    const P2: [f64; V] = [0.125; V];
    pub(crate) const Q0: [f64; V] = [0.05, 0.10, 0.40, 0.10, 0.05, 0.10, 0.15, 0.05];
    const Q1: [f64; V] = [0.20, 0.05, 0.05, 0.40, 0.10, 0.10, 0.05, 0.05];

    /// The drafts of a trial: point masses on fixed ids, or ids drawn from `q` on a stream of
    /// their own (the drafter's).
    #[derive(Clone, Copy)]
    enum Kind {
        OneHot,
        Full,
    }

    fn drafts(kind: Kind, seed: u64) -> Vec<Draft> {
        match kind {
            Kind::OneHot => vec![Draft::OneHot(2), Draft::OneHot(3)],
            Kind::Full => [Q0, Q1]
                .iter()
                .enumerate()
                .map(|(j, q)| {
                    let q = dense(*q);
                    let d = q.draw(seed ^ 0xD1CE_D1CE_D1CE_D1CE, 100 + j as u32);
                    Draft::Dist(q, d)
                })
                .collect(),
        }
    }

    /// `n` trials of two drafts over `p` (three rows): the first emitted id against `p[0]`, and
    /// the second, over the trials that kept the first draft, against `p[1]`. The summed
    /// statistic and its threshold.
    fn trial(n: u64, p: &[Probs; 3], kind: Kind, fault: Fault) -> (f64, f64) {
        let mut first = [0u64; V];
        let mut second = [0u64; V];
        for seed in 0..n {
            let q = drafts(kind, seed);
            let rng = Draws {
                seed,
                position: 100,
            };
            let out: Result<_, ()> = accept_with(&q, &rng, |j| Ok(p[j].clone()), fault);
            let (kept, next) = out.expect("given");
            let emitted: Vec<u32> = q[..kept].iter().map(Draft::id).chain([next]).collect();
            first[emitted[0] as usize] += 1;
            if kept >= 1 {
                second[emitted[1] as usize] += 1;
            }
        }
        let (a, da) = chi_square(&first, &as_dense(&p[0]));
        let (b, db) = chi_square(&second, &as_dense(&p[1]));
        (a + b, threshold(da + db))
    }

    fn fixed() -> [Probs; 3] {
        [dense(P0), dense(P1), dense(P2)]
    }

    /// The same rows through the sampler's transforms: penalties on ids already generated (the
    /// counts after the drafts kept before each row), top-k 6, temperature 0.7, top-p 0.9.
    fn transformed(order: Order, drafts: &[u32]) -> [Probs; 3] {
        let s = Sampling {
            temperature: 0.7,
            top_k: 6,
            top_p: 0.9,
            presence_penalty: 0.8,
            frequency_penalty: 0.6,
            seed: 0,
        };
        let rows: [[f32; V]; 3] = [
            [2.0, 1.5, 1.4, 1.0, 0.9, 0.2, -0.5, -1.0],
            [0.1, 0.8, 1.9, 1.7, 1.2, 0.6, 0.4, -0.2],
            [0.0, 0.3, 0.6, 0.9, 1.2, 1.5, 1.8, 2.1],
        ];
        let mut counts: HashMap<u32, u32> = HashMap::from([(0, 2), (4, 1)]);
        std::array::from_fn(|j| {
            if j > 0 {
                *counts.entry(drafts[j - 1]).or_insert(0) += 1;
            }
            probabilities_in(&rows[j], &s, &counts, order).expect("finite rows")
        })
    }

    #[test]
    fn rejection_preserves_distribution() {
        const N: u64 = 1_000_000;
        for kind in [Kind::OneHot, Kind::Full] {
            let (stat, max) = trial(N, &fixed(), kind, Fault::None);
            assert!(stat <= max, "fixed p: {stat} > {max}");
        }
        // Through the shared transforms, one-hot drafts 2 then 3 (the counts follow them).
        let p = transformed(Order::Shared, &[2, 3]);
        let (stat, max) = trial(N, &p, Kind::OneHot, Fault::None);
        assert!(stat <= max, "transformed p: {stat} > {max}");
    }

    /// A one-hot draft keeps the plain sampler's draw: the emitted ids are the plain reply's.
    #[test]
    fn a_one_hot_draft_emits_the_plain_draw() {
        let p = fixed();
        for seed in 0..10_000 {
            let rng = Draws {
                seed,
                position: 100,
            };
            let (kept, next) = accept(&p, &drafts(Kind::OneHot, seed), &rng);
            let plain: Vec<u32> = (0..=kept)
                .map(|j| p[j].draw(seed, 100 + j as u32))
                .collect();
            let got: Vec<u32> = [2, 3][..kept].iter().copied().chain([next]).collect();
            assert_eq!(got, plain, "seed {seed}");
        }
    }

    #[test]
    fn rejection_planted_q_ignored() {
        let (stat, max) = trial(200_000, &fixed(), Kind::Full, Fault::QIgnored);
        assert!(stat > max, "q ignored passed: {stat} <= {max}");
    }

    #[test]
    fn rejection_planted_residual_unnormalized() {
        let (stat, max) = trial(200_000, &fixed(), Kind::Full, Fault::ResidualUnnormalized);
        assert!(stat > max, "unnormalized residual passed: {stat} <= {max}");
    }

    /// The verify rows' distributions with the penalties after the temperature, tested against
    /// the plain sampler's (penalties first).
    #[test]
    fn rejection_planted_penalties_after() {
        let planted = transformed(Order::PenaltiesAfter, &[2, 3]);
        let shared = transformed(Order::Shared, &[2, 3]);
        assert_ne!(planted, shared);
        let mut first = [0u64; V];
        let mut second = [0u64; V];
        for seed in 0..200_000 {
            let rng = Draws {
                seed,
                position: 100,
            };
            let (kept, next) = accept(&planted, &drafts(Kind::OneHot, seed), &rng);
            let emitted: Vec<u32> = [2, 3][..kept].iter().copied().chain([next]).collect();
            first[emitted[0] as usize] += 1;
            if kept >= 1 {
                second[emitted[1] as usize] += 1;
            }
        }
        let (a, da) = chi_square(&first, &as_dense(&shared[0]));
        let (b, db) = chi_square(&second, &as_dense(&shared[1]));
        assert!(
            a + b > threshold(da + db),
            "penalties after passed: {}",
            a + b
        );
    }

    #[test]
    fn lazy_rows_stop_at_the_first_rejection() {
        let p = fixed();
        let mut asked = Vec::new();
        // Draft 7 at row 0 (probability 0.03) is rejected for this seed: only row 0 is computed.
        let seed = (0..).find(|&s| p[0].draw(s, 100) != 7).expect("a seed");
        let out: Result<_, ()> = accept_each(
            &[Draft::OneHot(7), Draft::OneHot(3)],
            &Draws {
                seed,
                position: 100,
            },
            |j| {
                asked.push(j);
                Ok(p[j].clone())
            },
        );
        assert_eq!(out.map(|o| o.0), Ok(0));
        assert_eq!(asked, [0]);
        // An error at a row the test reaches is returned.
        let err = accept_each(
            &[Draft::OneHot(0)],
            &Draws {
                seed: 1,
                position: 0,
            },
            |_| Err::<Probs, _>("not finite"),
        );
        assert_eq!(err, Err("not finite"));
    }
}
