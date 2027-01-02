//! Sampling from one row of logits, on the CPU, keyed so a draw depends on nothing but
//! (seed, position, logits): companions in a batch and preemption change nothing.
//!
//! The choice is an exponential race: every kept token `t` with probability `p_t` gets the time
//! `-ln(u_t) / p_t` with `u_t = uniform(seed, position, t)`, and the earliest wins. That draws
//! `t` with probability `p_t`, needs no sequential cumulative scan, and is the shape the M4 GPU
//! sampler computes in parallel (one Philox draw per token, one argmin).

use std::cmp::Ordering;
use std::collections::HashMap;
use std::collections::hash_map::RandomState;
use std::hash::{BuildHasher, Hasher};
use std::sync::OnceLock;
use std::sync::atomic::{AtomicU64, Ordering as AtomicOrdering};

use torclm_model::generation::SamplingDefaults;

use crate::EngineError;
use crate::greedy::{argmax_lowest_id, check_finite};
use crate::philox::uniform;

/// What a request asks for, field by field, before defaults. The types are the ones the HTTP
/// layer parses into (`top_k` signed, so -1 is "off" as some clients send it).
#[derive(Debug, Clone, Copy, Default, PartialEq)]
pub struct SamplingRequest {
    /// Softmax temperature, in `[0, 2]`; 0 is greedy.
    pub temperature: Option<f32>,
    /// Keep the `k` best logits; -1 and 0 mean off.
    pub top_k: Option<i64>,
    /// Nucleus mass in `(0, 1]`.
    pub top_p: Option<f32>,
    /// OpenAI's `presence_penalty`, in `[-2, 2]`.
    pub presence_penalty: Option<f32>,
    /// OpenAI's `frequency_penalty`, in `[-2, 2]`.
    pub frequency_penalty: Option<f32>,
    /// The key of the draws.
    pub seed: Option<u64>,
}

/// Resolved sampling settings for one request.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Sampling {
    /// Softmax temperature; 0 is the oracle's exact greedy path.
    pub temperature: f32,
    /// Keep the `k` best logits; 0 is off.
    pub top_k: usize,
    /// Nucleus mass in `(0, 1]`.
    pub top_p: f32,
    /// Subtracted once from the logit of every id already generated in this reply; 0 is off.
    pub presence_penalty: f32,
    /// Subtracted, per occurrence in this reply, from the logit of an id already generated; 0 is
    /// off.
    pub frequency_penalty: f32,
    /// The key of the draws.
    pub seed: u64,
}

fn refuse(field: &'static str, allowed: &'static str, value: impl ToString) -> EngineError {
    EngineError::Sampling {
        field,
        allowed,
        value: value.to_string(),
    }
}

impl Sampling {
    /// The request's value, else the checkpoint's, else greedy (temperature 0); ranges checked
    /// on the final values. `fallback_seed` keys the draws when the request gives no seed.
    pub fn resolve(
        req: &SamplingRequest,
        defaults: Option<&SamplingDefaults>,
        fallback_seed: u64,
    ) -> Result<Sampling, EngineError> {
        let temperature = req
            .temperature
            .or(defaults.map(|d| d.temperature))
            .unwrap_or(0.0);
        if !(0.0..=2.0).contains(&temperature) {
            return Err(refuse("temperature", "[0, 2]", temperature));
        }
        let top_p = req.top_p.or(defaults.map(|d| d.top_p)).unwrap_or(1.0);
        if !(top_p > 0.0 && top_p <= 1.0) {
            return Err(refuse("top_p", "(0, 1]", top_p));
        }
        let top_k = match req.top_k {
            Some(k) if k < -1 => return Err(refuse("top_k", "-1 or >= 0", k)),
            Some(-1) => 0,
            Some(k) => usize::try_from(k).map_err(|_| refuse("top_k", "-1 or >= 0", k))?,
            None => defaults.map_or(0, |d| d.top_k),
        };
        let penalty = |field: &'static str, asked: Option<f32>, default: Option<f32>| {
            let value = asked.or(default).unwrap_or(0.0);
            if (-2.0..=2.0).contains(&value) {
                Ok(value)
            } else {
                Err(refuse(field, "[-2, 2]", value))
            }
        };
        let presence_penalty = penalty(
            "presence_penalty",
            req.presence_penalty,
            defaults.map(|d| d.presence_penalty),
        )?;
        let frequency_penalty = penalty(
            "frequency_penalty",
            req.frequency_penalty,
            defaults.map(|d| d.frequency_penalty),
        )?;
        Ok(Sampling {
            temperature,
            top_k,
            top_p,
            presence_penalty,
            frequency_penalty,
            seed: req.seed.unwrap_or(fallback_seed),
        })
    }
}

/// A seed for a request that gave none: the next value of a process-wide SplitMix64 whose state
/// starts from the standard library's randomly keyed hasher (no extra dependency).
pub fn fallback_seed() -> u64 {
    static STATE: OnceLock<AtomicU64> = OnceLock::new();
    const GAMMA: u64 = 0x9E37_79B9_7F4A_7C15;
    let state = STATE.get_or_init(|| AtomicU64::new(RandomState::new().build_hasher().finish()));
    let mut z = state
        .fetch_add(GAMMA, AtomicOrdering::Relaxed)
        .wrapping_add(GAMMA);
    z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
    z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
    z ^ (z >> 31)
}

impl Sampling {
    /// Whether either penalty is on (not 0).
    pub fn penalized(&self) -> bool {
        self.presence_penalty != 0.0 || self.frequency_penalty != 0.0
    }
}

/// OpenAI's presence and frequency penalties, applied in place to `logits` before any other
/// step (temperature 0 included): for every id generated in this reply, `counts[id]` times, the
/// logit loses `frequency_penalty x count` and then `presence_penalty` (once). The prompt's ids
/// are not in `counts`; an id past the row is ignored. With both penalties 0, `logits` is left
/// untouched.
pub fn apply_penalties(logits: &mut [f32], s: &Sampling, counts: &HashMap<u32, u32>) {
    if !s.penalized() {
        return;
    }
    for (&id, &count) in counts {
        if let Some(logit) = logits.get_mut(id as usize) {
            *logit -= s.frequency_penalty * count as f32;
            *logit -= s.presence_penalty;
        }
    }
}

/// Highest logit first, ties to the lowest id (the greedy order).
fn by_logit(logits: &[f32]) -> impl Fn(&u32, &u32) -> Ordering + '_ {
    move |&a, &b| {
        // The logits are finite here; -0.0 and +0.0 are equal, as in the greedy choice.
        logits[b as usize]
            .partial_cmp(&logits[a as usize])
            .unwrap_or(Ordering::Equal)
            .then(a.cmp(&b))
    }
}

/// The `k` best ids of `logits` (finite, `0 < k < len`) in the greedy order (highest logit, ties
/// to the lowest id): [`best_k`] up to [`BEST_K_MAX`], a selection over all ids above.
fn top_k_ids(logits: &[f32], k: usize) -> Vec<u32> {
    if k <= BEST_K_MAX {
        return best_k(logits, k);
    }
    let order = by_logit(logits);
    let mut all: Vec<u32> = (0..logits.len() as u32).collect();
    all.select_nth_unstable_by(k - 1, &order);
    all.truncate(k);
    all.sort_unstable_by(&order);
    all
}

/// The largest `k` [`best_k`] takes. Its cost is one comparison per id plus, for each id that
/// enters the list, an insertion that moves up to `k` entries: on a row that rises from start to
/// end every id enters, `len x k` moves, which at a `k` near the vocabulary (an API client may
/// ask for any `top_k`) would hold the engine thread for seconds. Up to 64 that worst case stays
/// below 10 million moves (151,936 x 64), a few milliseconds; a larger `k` takes the selection
/// over all ids, `O(len)` then `O(k log k)` for the order. Checkpoints ship `top_k` 20 to 50.
const BEST_K_MAX: usize = 64;

/// The `k` best ids of `logits` (finite, `0 < k < len`, `k <=` [`BEST_K_MAX`]), best first in the greedy order (highest
/// logit, ties to the lowest id). One pass with a sorted list of the best so far: an id enters only
/// above the list's last logit (ids come in increasing order, so an equal logit ranks below
/// everything already in), which almost every id of a vocabulary is not. The top-k set of a strict
/// total order is unique, so this is the set a selection over all ids picks, about a tenth of the
/// time over a 151,936-token vocabulary (the sampler runs between two decode steps, the GPU
/// waiting on it).
fn best_k(logits: &[f32], k: usize) -> Vec<u32> {
    let mut best: Vec<u32> = Vec::with_capacity(k + 1);
    for (id, &x) in logits.iter().enumerate() {
        if best.len() == k && x <= logits[best[k - 1] as usize] {
            continue;
        }
        // After every id whose logit is at least x: those are better (or equal with a lower id).
        let at = best.partition_point(|&b| logits[b as usize] >= x);
        best.insert(at, id as u32);
        best.truncate(k);
    }
    best
}

/// A request's next-token distribution after the sampler's transforms: the kept ids in the
/// sampler's order (highest logit first when top-k or top-p cut, else the vocabulary's order)
/// with their probabilities, renormalized over the kept ids (the top-p cut keeps a prefix whose
/// softmax sums to less than 1; the sampler's race draws from it renormalized). Never empty, and at least one
/// probability is positive. Temperature 0 is the point mass on the greedy id.
#[derive(Debug, Clone, PartialEq)]
pub struct Probs {
    ids: Vec<u32>,
    /// The race's weights: the softmax over the candidates before the top-p cut, so the race
    /// draws exactly as the sampler before 0.7.0 did (a race is unchanged by a common scale but
    /// for rounding).
    w: Vec<f64>,
    /// `1 / Σ w`: a weight times it is the probability (kept lazy, so the plain sampler pays
    /// nothing for it).
    scale: f64,
}

impl Probs {
    /// The point mass on `id`.
    pub fn point(id: u32) -> Probs {
        Probs {
            ids: vec![id],
            w: vec![1.0],
            scale: 1.0,
        }
    }

    /// `ids` with their weights `w`, normalized; `None` unless both have the same non-zero
    /// length, every weight is finite and not negative, and one is positive.
    pub fn new(ids: Vec<u32>, w: Vec<f64>) -> Option<Probs> {
        let valid = !ids.is_empty()
            && ids.len() == w.len()
            && w.iter().all(|x| x.is_finite() && *x >= 0.0)
            && w.iter().any(|x| *x > 0.0);
        valid.then(|| Probs::weighted(ids, w))
    }

    fn weighted(ids: Vec<u32>, w: Vec<f64>) -> Probs {
        let total: f64 = w.iter().sum();
        Probs {
            ids,
            w,
            scale: 1.0 / total,
        }
    }

    /// The kept ids, in the sampler's order.
    pub fn ids(&self) -> &[u32] {
        &self.ids
    }

    /// Their probabilities (summing to 1 up to rounding), in the order of [`Probs::ids`].
    pub fn probs(&self) -> impl Iterator<Item = f64> + '_ {
        self.w.iter().map(|x| x * self.scale)
    }

    /// The probability of `id` (0 when it was not kept).
    pub fn get(&self, id: u32) -> f64 {
        self.ids
            .iter()
            .position(|&i| i == id)
            .map_or(0.0, |at| self.w[at] * self.scale)
    }

    /// The draw of the plain sampler for the id at `position` under `seed`: the exponential race,
    /// every kept id `t` with probability `p_t > 0` timed `-ln(uniform(seed, position, t)) / p_t`,
    /// the earliest winning (ties to the lower id).
    pub fn draw(&self, seed: u64, position: u32) -> u32 {
        let mut best: Option<(f64, u32)> = None;
        for (&id, &p) in self.ids.iter().zip(&self.w) {
            if p <= 0.0 {
                continue;
            }
            let time = -uniform(seed, position, id).ln() / p;
            let wins = match best {
                None => true,
                Some((t_best, id_best)) => time < t_best || (time == t_best && id < id_best),
            };
            if wins {
                best = Some((time, id));
            }
        }
        // `new` and `probabilities` keep a positive probability, so a winner exists.
        best.map_or(self.ids[0], |(_, id)| id)
    }
}

/// The order of the transforms (a planted fault for the rejection sampler's tests).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum Order {
    /// The plain sampler's: penalties on the logits, then top-k, temperature, top-p.
    Shared,
    /// Planted: the penalties after the temperature (scaled by it).
    #[cfg(test)]
    PenaltiesAfter,
}

/// The distribution the plain sampler draws from for one row of `logits`, given the reply's id
/// `counts`: the penalties (on a copy of the row, when on and `counts` is not empty), then
/// top-k, the temperature softmax in `f64`, and top-p. Temperature 0 is the point mass on the
/// greedy id ([`argmax_lowest_id`]) of the penalized row. Non-finite logits are refused. The
/// speculative rejection sampler ([`crate::spec::reject`]) takes its target distribution from
/// here, so a verify row is transformed exactly as a plain decode row.
pub fn probabilities(
    logits: &[f32],
    s: &Sampling,
    counts: &HashMap<u32, u32>,
) -> Result<Probs, EngineError> {
    probabilities_in(logits, s, counts, Order::Shared)
}

pub(crate) fn probabilities_in(
    logits: &[f32],
    s: &Sampling,
    counts: &HashMap<u32, u32>,
    order: Order,
) -> Result<Probs, EngineError> {
    debug_assert!(
        s.temperature.is_finite() && s.temperature >= 0.0 && s.top_p > 0.0 && s.top_p <= 1.0,
        "unresolved sampling settings: {s:?}"
    );
    let penalized;
    let logits = if s.penalized() && !counts.is_empty() {
        let mut row = logits.to_vec();
        match order {
            Order::Shared => apply_penalties(&mut row, s, counts),
            #[cfg(test)]
            Order::PenaltiesAfter => {
                let scaled = Sampling {
                    presence_penalty: s.presence_penalty * s.temperature,
                    frequency_penalty: s.frequency_penalty * s.temperature,
                    ..*s
                };
                apply_penalties(&mut row, &scaled, counts);
            }
        }
        penalized = row;
        penalized.as_slice()
    } else {
        logits
    };
    if s.temperature == 0.0 {
        return argmax_lowest_id(logits).map(Probs::point);
    }
    if logits.is_empty() {
        return Err(EngineError::Shape("an empty row of logits".to_string()));
    }
    check_finite(logits)?;
    let vocab = u32::try_from(logits.len())
        .map_err(|_| EngineError::Shape(format!("{} logits past u32", logits.len())))?;

    // The nucleus is a prefix of the candidates by probability (logit) descending, ties to the
    // lowest id. Top-k gives them in that order; without top-k, they are sorted only when there
    // is a nucleus cut (top-p 1: the race needs no order).
    let nucleus = s.top_p < 1.0;
    let mut candidates = if s.top_k > 0 && s.top_k < logits.len() {
        top_k_ids(logits, s.top_k)
    } else {
        let mut all: Vec<u32> = (0..vocab).collect();
        if nucleus {
            all.sort_unstable_by(by_logit(logits));
        }
        all
    };

    let t = f64::from(s.temperature);
    let max = candidates
        .iter()
        .map(|&i| f64::from(logits[i as usize]))
        .fold(f64::NEG_INFINITY, f64::max);
    let mut probs: Vec<f64> = candidates
        .iter()
        .map(|&i| ((f64::from(logits[i as usize]) - max) / t).exp())
        .collect();
    let total: f64 = probs.iter().sum();
    let mut cumulative = 0.0;
    let mut kept = probs.len();
    for (n, p) in probs.iter_mut().enumerate() {
        *p /= total;
        if nucleus {
            cumulative += *p;
            if cumulative >= f64::from(s.top_p) {
                kept = n + 1;
                break;
            }
        }
    }
    candidates.truncate(kept);
    probs.truncate(kept);
    // The most probable candidate has a probability that does not underflow (its term is 1).
    Ok(Probs::weighted(candidates, probs))
}

/// Chooses a token from `logits` for the generated `position` (the prompt length plus the index
/// in the reply): the [`Probs::draw`] of [`probabilities`] without counts (a caller applies the
/// penalties first, [`apply_penalties`]). Temperature 0 is [`argmax_lowest_id`]; otherwise top-k,
/// then the temperature softmax in `f64`, then top-p, then the exponential race. Non-finite
/// logits are refused.
pub fn sample(logits: &[f32], s: &Sampling, position: u32) -> Result<u32, EngineError> {
    Ok(probabilities(logits, s, &HashMap::new())?.draw(s.seed, position))
}

/// The most candidates a row sampled on the device may gather before the host takes it: the
/// kernel's capacity until W7's measurement of the host and device costs sets it
/// (`torclm_kernels::sample::select::CAPACITY`).
pub const DEVICE_CANDIDATE_LIMIT: usize = torclm_kernels::sample::select::CAPACITY;

/// Whether the device sampler may decide a row under `s`: not when the row itself is wanted
/// on the host (`needs_row`: log-probabilities, captured logits, a forced id), not with a
/// penalty, not above the candidate limit, and not without top-k or top-p (the race would run
/// over the whole vocabulary: the host's). Temperature 0 always may (the device's argmax). A
/// row the device does decide may still come back to the host ([`torclm_kernels::sample`]'s
/// margins): the answer is then the host's too.
pub(crate) fn takes_device_path(s: &Sampling, needs_row: bool) -> bool {
    if needs_row || s.penalized() {
        return false;
    }
    if s.temperature == 0.0 {
        return true;
    }
    match s.top_k {
        0 => s.top_p < 1.0,
        k => k <= DEVICE_CANDIDATE_LIMIT,
    }
}

/// The device sampler's parameters for a row drawn at `position` under `s` (`host`: the host
/// samples it, [`takes_device_path`] said no).
pub(crate) fn device_params(
    s: &Sampling,
    position: u32,
    host: bool,
) -> torclm_kernels::sample::select::Params {
    torclm_kernels::sample::select::Params {
        seed: s.seed,
        position,
        temperature: s.temperature,
        top_k: u32::try_from(s.top_k).unwrap_or(u32::MAX),
        top_p: s.top_p,
        host,
    }
}

/// The device sampler's choice for one row, computed by its CPU model
/// ([`torclm_kernels::sample::model`]), the host's [`sample`] when it falls back: what a step
/// on the device gives this row (the penalties are the caller's, as for [`sample`]).
#[cfg(test)]
pub(crate) fn device_model_sample(
    logits: &[f32],
    s: &Sampling,
    position: u32,
) -> Result<u32, EngineError> {
    let p = device_params(s, position, !takes_device_path(s, false));
    match torclm_kernels::sample::decode(torclm_kernels::sample::model(
        logits,
        &p,
        DEVICE_CANDIDATE_LIMIT,
    )) {
        Ok(id) => Ok(id),
        Err(_) => sample(logits, s, position),
    }
}

#[cfg(test)]
mod device_tests;

#[cfg(test)]
mod tests {
    use super::*;

    /// The selection the sampler made before `best_k`: every id, `select_nth`, then sorted.
    fn selected(logits: &[f32], k: usize) -> Vec<u32> {
        let order = by_logit(logits);
        let mut all: Vec<u32> = (0..logits.len() as u32).collect();
        all.select_nth_unstable_by(k - 1, &order);
        all.truncate(k);
        all.sort_unstable_by(&order);
        all
    }

    /// BF16-like values (8 significant bits) so ties are frequent.
    fn coarse(seed: u64, n: usize) -> Vec<f32> {
        let mut state = seed;
        (0..n)
            .map(|_| {
                state = state
                    .wrapping_mul(6_364_136_223_846_793_005)
                    .wrapping_add(1_442_695_040_888_963_407);
                let v = (state >> 40) as f32 / 16_777_216.0 * 20.0 - 10.0;
                f32::from_bits(v.to_bits() & 0xffff_0000)
            })
            .collect()
    }

    /// A `top_k` near the vocabulary on a rising row (every id would enter `best_k`'s list):
    /// the selection path, the same ids in the same order, and fast (`best_k` at this `k` would
    /// move 151,936 x 100,000 entries, minutes; a regression shows as a slow test). The bound,
    /// 64, is at most what `best_k` takes.
    #[test]
    fn a_large_top_k_on_a_rising_row_is_the_selection_and_fast() {
        let rising: Vec<f32> = (0..151_936).map(|i| i as f32 / 1000.0).collect();
        let start = std::time::Instant::now();
        let got = top_k_ids(&rising, 100_000);
        let elapsed = start.elapsed();
        assert_eq!(got, selected(&rising, 100_000));
        assert!(elapsed.as_secs() < 5, "{elapsed:?}");
        for k in [BEST_K_MAX, BEST_K_MAX + 1] {
            assert_eq!(top_k_ids(&rising, k), selected(&rising, k), "k {k}");
        }
    }

    #[test]
    fn best_k_is_the_selection_in_the_greedy_order() {
        for (seed, n) in [(1, 151_936), (2, 1000), (3, 33)] {
            let logits = coarse(seed, n);
            for k in [1, 2, 20, 32] {
                assert_eq!(
                    best_k(&logits, k),
                    selected(&logits, k),
                    "seed {seed} k {k}"
                );
            }
        }
        // Rising, falling and flat rows, with signed zeros: every id enters, none does, all tie.
        let rising: Vec<f32> = (0..500).map(|i| i as f32 / 7.0).collect();
        let falling: Vec<f32> = rising.iter().rev().copied().collect();
        let flat = vec![0.5f32; 300];
        let zeros: Vec<f32> = (0..64)
            .map(|i| if i % 3 == 0 { -0.0 } else { 0.0 })
            .collect();
        for row in [&rising, &falling, &flat, &zeros] {
            for k in [1, 5, 20] {
                assert_eq!(best_k(row, k), selected(row, k));
            }
        }
    }
}
