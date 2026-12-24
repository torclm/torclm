//! The greedy choice and log-probabilities on hand examples.

use torclm_engine::EngineError;
use torclm_engine::greedy::{argmax_lowest_id, log_softmax, top_k};

#[test]
fn argmax_breaks_ties_by_lowest_id() {
    assert_eq!(argmax_lowest_id(&[1.0, 3.0, 3.0, 2.0]).unwrap(), 1);
    assert_eq!(argmax_lowest_id(&[-1.0]).unwrap(), 0);
    assert_eq!(argmax_lowest_id(&[0.5, 0.5]).unwrap(), 0);
}

#[test]
fn argmax_refuses_non_finite() {
    let at = |logits: &[f32]| match argmax_lowest_id(logits) {
        Err(EngineError::NonFinite { index, position }) => {
            assert_eq!(
                position, None,
                "the CPU function does not know the position"
            );
            index
        }
        other => panic!("expected NonFinite, got {other:?}"),
    };
    assert_eq!(at(&[0.0, f32::NAN]), 1);
    // An infinity is refused too, even one that would win the argmax.
    assert_eq!(at(&[0.0, 1.0, f32::INFINITY]), 2);
    assert_eq!(at(&[f32::NEG_INFINITY, 1.0]), 0);
    assert!(matches!(argmax_lowest_id(&[]), Err(EngineError::Shape(_))));
}

#[test]
fn log_softmax_hand_example() {
    let ln3 = 3.0_f64.ln();
    let ln4 = 4.0_f64.ln();
    // ln 3 is not exact in f32; the f64 answer is computed from the f32 the function receives.
    let x = ln3 as f32;
    let got = log_softmax(&[0.0, x]);
    let x = f64::from(x);
    let want = [-(1.0 + x.exp()).ln(), x - (1.0 + x.exp()).ln()];
    for (g, w) in got.iter().zip(want) {
        assert!((g - w).abs() < 1e-12, "{g} vs {w}");
    }
    // And within the f32 rounding of ln 3 of the exact −ln 4, ln 3 − ln 4.
    assert!((got[0] + ln4).abs() < 1e-7);
    assert!((got[1] - (ln3 - ln4)).abs() < 1e-7);
}

#[test]
fn log_softmax_is_stable_for_large_logits() {
    let got = log_softmax(&[1000.0, 1000.0]);
    let half = -(2.0_f64.ln());
    assert!(got.iter().all(|g| (g - half).abs() < 1e-12), "{got:?}");
}

#[test]
fn top_k_is_descending_with_ties_to_the_lower_id() {
    let lp = [-3.0, -1.0, -2.0, -1.0, -0.5];
    assert_eq!(
        top_k(&lp, 3),
        vec![(4, -0.5), (1, -1.0), (3, -1.0)],
        "id 1 before id 3 at equal log-probability"
    );
    assert_eq!(top_k(&lp, 10).len(), 5);
    assert!(top_k(&lp, 0).is_empty());
    // The first entry is the greedy choice.
    let logits = [1.0_f32, 3.0, 3.0, 2.0];
    let first = top_k(&log_softmax(&logits), 2)[0].0;
    assert_eq!(first, argmax_lowest_id(&logits).unwrap());
}

/// The device's rule (`torclm_kernels::argmax`, its readable reference and the word it writes)
/// is the host's: the largest logit, ties to the lowest id, a non-finite value refused at its
/// first index. The GPU kit checks the kernel against that reference.
#[test]
fn host_and_device_argmax_tie_rule() {
    use torclm_kernels::argmax::{decode, reference};
    let rows: [&[f32]; 9] = [
        &[1.0, 3.0, 3.0, 2.0],
        &[-1.0],
        &[0.5, 0.5],
        &[0.0, -0.0],
        &[-0.0, 0.0],
        &[f32::MIN, f32::MIN],
        &[-3.0, -2.0, -2.0, f32::MAX, f32::MAX],
        &[0.0, f32::NAN, 5.0],
        &[f32::NEG_INFINITY, 1.0, f32::INFINITY],
    ];
    for row in rows {
        let host = match argmax_lowest_id(row) {
            Ok(id) => Ok(id),
            Err(EngineError::NonFinite { index, .. }) => Err(index as u32),
            Err(other) => panic!("{row:?}: {other}"),
        };
        assert_eq!(decode(reference(row)), host, "{row:?}");
    }
}
