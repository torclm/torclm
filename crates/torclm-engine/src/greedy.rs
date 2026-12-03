//! The greedy choice and log-probabilities, on the CPU, from one row of logits.
//!
//! Logits arrive as `f32` (BF16 values out of `lm_head`, widened). The choice is the largest
//! logit, ties to the lowest token id, as `torch.argmax` resolves them; log-probabilities are
//! computed in `f64`, so the only rounding left in them is the BF16 of the logits themselves.

use std::cmp::Ordering;

use crate::EngineError;

/// Refuses a row holding a NaN or an infinity, naming the first such index.
pub fn check_finite(logits: &[f32]) -> Result<(), EngineError> {
    match logits.iter().position(|x| !x.is_finite()) {
        Some(index) => Err(EngineError::NonFinite {
            position: None,
            index,
        }),
        None => Ok(()),
    }
}

/// The index of the largest logit; ties go to the lowest index. NaN or infinity anywhere in the
/// row is an error ([`EngineError::NonFinite`]), never a silent choice. An empty row is a
/// [`EngineError::Shape`] error.
pub fn argmax_lowest_id(logits: &[f32]) -> Result<u32, EngineError> {
    if logits.is_empty() {
        return Err(EngineError::Shape("an empty row of logits".to_string()));
    }
    check_finite(logits)?;
    let mut best = 0;
    for (i, &x) in logits.iter().enumerate().skip(1) {
        // Strictly greater: an equal value later in the row never displaces an earlier one.
        if x > logits[best] {
            best = i;
        }
    }
    u32::try_from(best).map_err(|_| EngineError::Shape(format!("token index {best} past u32")))
}

/// The natural-log softmax of `logits`, in `f64`: `x_i − max − ln Σ exp(x_j − max)`. The caller
/// refuses non-finite rows first ([`check_finite`]).
pub fn log_softmax(logits: &[f32]) -> Vec<f64> {
    let max = logits
        .iter()
        .map(|&x| f64::from(x))
        .fold(f64::NEG_INFINITY, f64::max);
    let sum: f64 = logits.iter().map(|&x| (f64::from(x) - max).exp()).sum();
    let log_sum = sum.ln();
    logits
        .iter()
        .map(|&x| f64::from(x) - max - log_sum)
        .collect()
}

/// The `k` best `(id, log-probability)` pairs, highest first, ties to the lower id (the order
/// the greedy choice uses, so the first entry is the greedy token).
pub fn top_k(logprobs: &[f64], k: usize) -> Vec<(u32, f64)> {
    let order =
        |a: &(u32, f64), b: &(u32, f64)| -> Ordering { b.1.total_cmp(&a.1).then(a.0.cmp(&b.0)) };
    let mut all: Vec<(u32, f64)> = logprobs
        .iter()
        .enumerate()
        .map(|(i, &lp)| (i as u32, lp))
        .collect();
    let k = k.min(all.len());
    if k == 0 {
        return Vec::new();
    }
    if k < all.len() {
        all.select_nth_unstable_by(k - 1, order);
        all.truncate(k);
    }
    all.sort_by(order);
    all
}
