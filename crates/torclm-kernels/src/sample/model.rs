//! The kernel's steps on the CPU, the readable reference (the kit's item 1), and its planted
//! faults. Sequential where the kernel is parallel; its sums run in another order, which only
//! the margins see.

use super::Fallback;
use super::draw::{self, Race};
use super::select::{self, BINS, CAPACITY, CUT_MARGIN, MASS_SLACK, Params, RACE_MARGIN};

/// A planted fault of the CPU model, which the model's tests must catch (Review Focus 3).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Fault {
    /// The model as the kernel computes.
    None,
    /// The race's uniform keeps 24 bits (the 0.6.0 spike's FP32 draw).
    Draw24Bit,
    /// The draw is keyed one position late.
    PositionOffByOne,
    /// The nucleus's cut runs over the candidates in id order, not by probability.
    TopPUnsortedMass,
}

/// What the kernel races over for one row: the kept ids, highest first, and their
/// probabilities `e_i / total` (the host's formula), or the greedy id.
#[derive(Debug, Clone, PartialEq)]
pub enum Plan {
    /// Temperature 0: the largest value's id, ties to the lowest.
    Greedy(u32),
    /// The kept candidates and their probabilities.
    Race {
        /// The kept ids, in the greedy order.
        ids: Vec<u32>,
        /// Their probabilities, in that order.
        w: Vec<f64>,
    },
}

/// The kernel's steps on the CPU, the readable reference (the kit's item 1): the word for one
/// row of BF16-exact values under `p`, with at most `limit` candidates. Sequential where the
/// kernel is parallel; its sums are in another order, which only the margins see. An id it
/// gives is the host sampler's (the engine's property test, `device_model_equals_host_sample`).
pub fn model(row: &[f32], p: &Params, limit: usize) -> u32 {
    model_with(row, p, limit, Fault::None)
}

/// [`model`] with a planted fault.
pub fn model_with(row: &[f32], p: &Params, limit: usize, fault: Fault) -> u32 {
    match plan_with(row, p, limit, fault) {
        Err(why) => why.word(),
        Ok(Plan::Greedy(id)) => id,
        Ok(Plan::Race { ids, w }) => race_with(&ids, &w, p.seed, p.position, fault),
    }
}

/// The kernel's passes 1 to 4 up to the race: the plan for one row, or why the host decides.
pub fn plan(row: &[f32], p: &Params, limit: usize) -> Result<Plan, Fallback> {
    plan_with(row, p, limit, Fault::None)
}

fn plan_with(row: &[f32], p: &Params, limit: usize, fault: Fault) -> Result<Plan, Fallback> {
    if p.host {
        return Err(Fallback::Host);
    }
    if row.is_empty() || row.iter().any(|x| !x.is_finite()) {
        return Err(Fallback::NotFinite);
    }
    let (mut max, mut at) = (row[0], 0u32);
    for (i, &v) in row.iter().enumerate().skip(1) {
        if v > max {
            (max, at) = (v, i as u32);
        }
    }
    if p.temperature == 0.0 {
        return Ok(Plan::Greedy(at));
    }
    let vocab = row.len();
    let top_k = (p.top_k > 0 && (p.top_k as usize) < vocab).then_some(p.top_k as usize);
    let nucleus = p.top_p < 1.0;
    if top_k.is_none() && !nucleus {
        return Err(Fallback::Full);
    }
    let limit = limit.min(CAPACITY);
    if top_k.is_some_and(|k| k > limit) {
        return Err(Fallback::Limit);
    }
    let mut hist = vec![0u32; BINS];
    for &v in row {
        hist[select::bin(max, v)] += 1;
    }
    let last_bin = choose_bin(&hist, top_k, p).ok_or(Fallback::Exhausted)?;
    let gathered: u32 = hist[..=last_bin].iter().sum();
    if gathered as usize > limit {
        return Err(Fallback::Limit);
    }
    let bits = |v: f32| (v.to_bits() >> 16) as u16;
    let mut keys: Vec<u64> = Vec::with_capacity(gathered as usize);
    let (mut rest, mut rest_err) = (0f64, 0f64);
    let t32 = p.temperature;
    for (id, &v) in row.iter().enumerate() {
        if select::bin(max, v) <= last_bin {
            keys.push(select::key(bits(v), id as u32));
        } else if top_k.is_none() {
            let x = (v - max) / t32;
            let e = x.exp();
            rest += f64::from(e);
            rest_err += f64::from(e) * select::rest_error(x);
        }
    }
    if fault == Fault::TopPUnsortedMass {
        keys.sort_unstable_by_key(|&k| select::key_id(k));
    } else {
        keys.sort_unstable_by(|a, b| b.cmp(a));
    }
    if let Some(k) = top_k {
        keys.truncate(k);
    }
    let (m, t) = (f64::from(max), f64::from(p.temperature));
    let e: Vec<f64> = keys
        .iter()
        .map(|&k| ((f64::from(select::key_value(k)) - m) / t).exp())
        .collect();
    let total = e.iter().sum::<f64>() + rest;
    let margin = rest_err + CUT_MARGIN * total;
    let kept = if nucleus {
        cut(&e, f64::from(p.top_p) * total, margin, top_k.is_some())?
    } else {
        e.len()
    };
    Ok(Plan::Race {
        ids: keys[..kept].iter().map(|&k| select::key_id(k)).collect(),
        w: e[..kept].iter().map(|&e| e / total).collect(),
    })
}

/// The kernel's race over a plan's kept ids and probabilities: the earliest time
/// `-ln(u) / w`, or [`Fallback::Tie`] when the second is within the margin.
pub fn race(ids: &[u32], w: &[f64], seed: u64, position: u32) -> u32 {
    race_with(ids, w, seed, position, Fault::None)
}

fn race_with(ids: &[u32], w: &[f64], seed: u64, position: u32, fault: Fault) -> u32 {
    let position = match fault {
        Fault::PositionOffByOne => position.wrapping_add(1),
        _ => position,
    };
    let mut r = Race::EMPTY;
    for (&id, &w) in ids.iter().zip(w) {
        if w > 0.0 {
            r = r.meet(-uniform_with(seed, position, id, fault).ln() / w, id);
        }
    }
    resolve(r)
}

/// The race's uniform for `id` at `position` under `seed`, as the model draws it: the host's
/// 53-bit draw ([`draw::uniform`]), or with [`Fault::Draw24Bit`] its top 24 bits.
pub fn uniform_with(seed: u64, position: u32, id: u32, fault: Fault) -> f64 {
    let u = draw::uniform(seed, position, id);
    if fault == Fault::Draw24Bit {
        // The 24 high bits of the 53, as an FP32 draw would keep them: (bits >> 29 + 1) 2^-24.
        let bits = (u * 9_007_199_254_740_992.0) as u64 - 1;
        return ((bits >> 29) + 1) as f64 / 16_777_216.0;
    }
    u
}

/// The last bin of the gathered set: the first whose prefix holds `k` values (top-k), or whose
/// prefix's mass surely reaches `top_p` of the row's (the nucleus alone); `None` when no prefix
/// does.
fn choose_bin(hist: &[u32], top_k: Option<usize>, p: &Params) -> Option<usize> {
    if let Some(k) = top_k {
        let mut count = 0usize;
        return hist.iter().position(|&c| {
            count += c as usize;
            count >= k
        });
    }
    let bounds: Vec<(f32, f32)> = hist
        .iter()
        .enumerate()
        .map(|(b, &c)| select::mass_bounds(b, c, p.temperature))
        .collect();
    let upper: f32 = bounds.iter().map(|b| b.1).sum();
    let target = p.top_p * upper * (1.0 + MASS_SLACK);
    let mut lower = 0f32;
    bounds.iter().position(|b| {
        lower += b.0;
        lower * (1.0 - MASS_SLACK) >= target
    })
}

/// The nucleus's cut over the candidates' terms `e` (highest first): how many are kept (the
/// first prefix whose sum reaches `target`), or why the host decides. With top-k, a cut never
/// reached keeps them all (the host's too).
fn cut(e: &[f64], target: f64, margin: f64, top_k: bool) -> Result<usize, Fallback> {
    let mut sum = 0f64;
    for (n, &x) in e.iter().enumerate() {
        let before = sum;
        sum += x;
        if sum >= target {
            if sum - target <= margin || target - before <= margin {
                return Err(Fallback::Cut);
            }
            return Ok(n + 1);
        }
    }
    if !top_k {
        return Err(Fallback::Exhausted);
    }
    if target - sum <= margin {
        return Err(Fallback::Cut);
    }
    Ok(e.len())
}

/// The race's word: the winner, unless the second time is within the margin.
pub(super) fn resolve(race: Race) -> u32 {
    if race.second - race.best <= RACE_MARGIN * race.best {
        Fallback::Tie.word()
    } else {
        race.id
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::sample::decode;

    fn params(temperature: f32, top_k: u32, top_p: f32) -> Params {
        Params {
            seed: 7,
            position: 3,
            temperature,
            top_k,
            top_p,
            host: false,
        }
    }

    #[test]
    fn the_model_refuses_what_the_host_must_decide() {
        let row = [1.0f32, 2.0, 0.5, 2.0];
        assert_eq!(model(&row, &params(0.0, 0, 1.0), 64), 1);
        assert_eq!(
            decode(model(&row, &params(0.7, 0, 1.0), 64)),
            Err(Fallback::Full)
        );
        assert_eq!(
            decode(model(&row, &params(0.7, 4, 1.0), 64)),
            Err(Fallback::Full)
        );
        assert_eq!(
            decode(model(&row, &params(0.7, 3, 1.0), 2)),
            Err(Fallback::Limit)
        );
        let mut host = params(0.7, 2, 1.0);
        host.host = true;
        assert_eq!(decode(model(&row, &host, 64)), Err(Fallback::Host));
        let bad = [1.0f32, f32::NAN];
        assert_eq!(
            decode(model(&bad, &params(0.0, 0, 1.0), 64)),
            Err(Fallback::NotFinite)
        );
        // Top-k 1 is the argmax, whatever the seed.
        assert_eq!(model(&row, &params(0.7, 1, 1.0), 64), 1);
    }
}
