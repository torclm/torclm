//! The two judges: a run against its solo run under the oracle rule's free-run clause, and two
//! runs bit for bit.

use torclm_oracle::{FreeRun, OracleFile, free_run};

use super::{Reply, finished};

/// `solo` (the request alone) as an oracle file: its ids as `greedy_ids`, its top pairs as
/// `top_logprobs`, so the oracle rule can judge another run of the same prompt against it.
pub(super) fn as_oracle(reference: &OracleFile, solo: &Reply) -> OracleFile {
    OracleFile {
        id: reference.id.clone(),
        input_ids: reference.input_ids.clone(),
        greedy_ids: solo.ids.clone(),
        top_logprobs: solo.top.clone(),
        teacher_forced: None,
    }
}

/// How a run agreed with its solo run.
#[derive(Debug, Clone, Copy, PartialEq)]
pub(super) struct Agreement {
    /// Where a near tie stopped the comparison.
    pub(super) near_tie_at: Option<usize>,
    /// The largest |Δ| of the chosen id's log-probability over the ids both chose alike.
    pub(super) max_delta: f64,
}

/// E2's rule: `candidate` finished and passes the free-run clause under `delta` against `solo`
/// (both ran with their top pairs).
pub(super) fn against_solo(
    reference: &OracleFile,
    solo: &Reply,
    candidate: &Reply,
    delta: f64,
) -> Result<Agreement, String> {
    finished(candidate)?;
    if solo.top.len() != solo.ids.len() || solo.top.iter().any(|t| t.len() < 2) {
        return Err("the solo run has no top pairs to judge against".to_string());
    }
    let near_tie_at = match free_run(&as_oracle(reference, solo), &candidate.ids, delta) {
        FreeRun::Pass { near_tie_at, .. } => near_tie_at,
        FreeRun::Fail {
            position,
            expected,
            got,
        } => {
            return Err(format!(
                "id {position}: {got}, the solo run's {expected} (solo gap {:.4})",
                solo.top[position][0].1 - solo.top[position][1].1
            ));
        }
        FreeRun::LengthMismatch { expected, got } => {
            return Err(format!("{got} ids, the solo run has {expected}"));
        }
    };
    let alike = near_tie_at.unwrap_or(solo.ids.len());
    let max_delta = solo
        .top
        .iter()
        .zip(&candidate.top)
        .take(alike)
        .filter_map(|(s, c)| Some((s.first()?.1 - c.first()?.1).abs()))
        .fold(0.0, f64::max);
    Ok(Agreement {
        near_tie_at,
        max_delta,
    })
}

/// Whether `a` and `b` chose the same ids from bit-identical rows of logits; the first
/// difference otherwise (with its largest |Δ|).
pub(super) fn bitwise(a: &Reply, b: &Reply) -> Result<(), String> {
    if a.logits.len() != a.ids.len() || b.logits.len() != b.ids.len() {
        return Err("a run did not capture its logits".to_string());
    }
    for (i, (x, y)) in a.logits.iter().zip(&b.logits).enumerate() {
        if x.len() != y.len() {
            return Err(format!("row {i}: {} logits against {}", x.len(), y.len()));
        }
        let differ = x
            .iter()
            .zip(y)
            .filter(|(p, q)| p.to_bits() != q.to_bits())
            .count();
        if differ > 0 {
            let max = x
                .iter()
                .zip(y)
                .map(|(p, q)| f64::from((p - q).abs()))
                .fold(0.0, f64::max);
            return Err(format!(
                "row {i}: {differ} logits differ in their bits (max |Δ| {max:.3e})"
            ));
        }
        if a.ids.get(i) != b.ids.get(i) {
            return Err(format!(
                "id {i}: {:?} against {:?} from identical logits",
                a.ids.get(i),
                b.ids.get(i)
            ));
        }
    }
    if a.ids.len() != b.ids.len() {
        return Err(format!("{} ids against {}", a.ids.len(), b.ids.len()));
    }
    Ok(())
}
