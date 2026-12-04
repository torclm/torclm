//! Sampling from one row of logits, on the CPU, keyed so a draw depends on nothing but
//! (seed, position, logits): companions in a batch and preemption change nothing.
//!
//! The choice is an exponential race: every kept token `t` with probability `p_t` gets the time
//! `-ln(u_t) / p_t` with `u_t = uniform(seed, position, t)`, and the earliest wins. That draws
//! `t` with probability `p_t`, needs no sequential cumulative scan, and is the shape the M4 GPU
//! sampler computes in parallel (one Philox draw per token, one argmin).

use std::cmp::Ordering;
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
        Ok(Sampling {
            temperature,
            top_k,
            top_p,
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

/// Chooses a token from `logits` for the generated `position` (the prompt length plus the index
/// in the reply). Temperature 0 is [`argmax_lowest_id`]; otherwise top-k, then the temperature
/// softmax in `f64`, then top-p, then the exponential race. Non-finite logits are refused.
pub fn sample(logits: &[f32], s: &Sampling, position: u32) -> Result<u32, EngineError> {
    debug_assert!(
        s.temperature.is_finite() && s.temperature >= 0.0 && s.top_p > 0.0 && s.top_p <= 1.0,
        "unresolved sampling settings: {s:?}"
    );
    if s.temperature == 0.0 {
        return argmax_lowest_id(logits);
    }
    if logits.is_empty() {
        return Err(EngineError::Shape("an empty row of logits".to_string()));
    }
    check_finite(logits)?;
    let vocab = u32::try_from(logits.len())
        .map_err(|_| EngineError::Shape(format!("{} logits past u32", logits.len())))?;

    let order = by_logit(logits);
    let mut candidates: Vec<u32> = (0..vocab).collect();
    if s.top_k > 0 && s.top_k < candidates.len() {
        candidates.select_nth_unstable_by(s.top_k - 1, &order);
        candidates.truncate(s.top_k);
    }
    // The nucleus is a prefix of the candidates by probability (logit) descending, ties to the
    // lowest id. Without a nucleus cut (top-p 1) the race needs no order: skip the sort.
    let nucleus = s.top_p < 1.0;
    if nucleus {
        candidates.sort_unstable_by(&order);
    }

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

    // The race over the kept prefix; a token whose probability underflowed to 0 never wins.
    let mut best: Option<(f64, u32)> = None;
    for (&id, &p) in candidates.iter().zip(&probs).take(kept) {
        if p <= 0.0 {
            continue;
        }
        let time = -uniform(s.seed, position, id).ln() / p;
        let wins = match best {
            None => true,
            Some((t_best, id_best)) => time < t_best || (time == t_best && id < id_best),
        };
        if wins {
            best = Some((time, id));
        }
    }
    // The most probable candidate has a probability that does not underflow, so a winner exists.
    best.map(|(_, id)| id)
        .ok_or_else(|| EngineError::Shape("no candidate in the sampling race".to_string()))
}
