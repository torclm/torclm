//! The reference's own tests: BF16 rounding, the comparator, and hand-worked examples.

use torclm_reference::bf16;
use torclm_reference::compare::{Mismatch, compare};
use torclm_reference::ops;

const P8: f64 = 1.0 / 256.0;

#[test]
fn bf16_round_ties_to_even() {
    assert_eq!(bf16::round(1.0 + P8), 1.0);
    assert_eq!(bf16::round(1.0 + 3.0 * P8), 1.0 + 1.0 / 64.0);
    let z = bf16::round(-0.0);
    assert!(z == 0.0 && z.is_sign_negative());
}

#[test]
fn bf16_round_goes_straight_from_f64() {
    // Just above a tie in f64, invisible in f32: rounding through f32 would land on the tie
    // and go down to 1.0; the right answer is up.
    let x = 1.0 + P8 + 2f64.powi(-40);
    assert_eq!(bf16::round(x), 1.0 + 1.0 / 128.0);
}

#[test]
fn bf16_round_handles_range_edges() {
    assert_eq!(bf16::round(f64::MAX), f64::INFINITY);
    assert_eq!(bf16::round(-3.4e38_f64.powi(2)), f64::NEG_INFINITY);
    assert_eq!(bf16::round(2f64.powi(-134)), 0.0);
    assert_eq!(bf16::round(1.5 * 2f64.powi(-133)), 2.0 * 2f64.powi(-133));
    assert_eq!(bf16::round(f64::INFINITY), f64::INFINITY);
    assert!(bf16::round(f64::NAN).is_nan());
}

#[test]
fn bf16_ulp_values() {
    assert_eq!(bf16::ulp(1.0), 1.0 / 128.0);
    assert_eq!(bf16::ulp(3.0), 1.0 / 64.0);
    assert_eq!(bf16::ulp(-3.0), 1.0 / 64.0);
    assert_eq!(bf16::ulp(0.0), 2f64.powi(-133));
    assert_eq!(bf16::ulp(2f64.powi(-130)), 2f64.powi(-133));
}

#[test]
fn bf16_is_exact_knows_representable_values() {
    assert!(bf16::is_exact(1.5));
    assert!(!bf16::is_exact(1.0 + 1.0 / 256.0));
    assert!(!bf16::is_exact(f64::NAN));
}

#[test]
fn compare_reports_first_violation() {
    let got = [1.0, 2.0, 3.5, 9.0];
    let want = [1.0, 2.0, 3.0, 3.0];
    let err = compare(&got, &want, &|_| 0.25).unwrap_err();
    assert_eq!(
        err,
        Mismatch {
            index: 2,
            got: 3.5,
            want: 3.0,
            bound: 0.25
        }
    );
}

#[test]
fn compare_flags_non_finite() {
    let err = compare(&[f64::NAN], &[0.0], &|_| f64::MAX).unwrap_err();
    assert_eq!(err.index, 0);
    let err = compare(&[f64::INFINITY], &[1.0], &|_| f64::MAX).unwrap_err();
    assert_eq!(err.index, 0);
}

#[test]
fn compare_checks_lengths_and_returns_stats() {
    let err = compare(&[1.0, 2.0], &[1.0], &|_| 1.0).unwrap_err();
    assert_eq!(err.index, 1);
    let stats = compare(&[1.0, 2.5], &[1.0, 2.0], &|_| 1.0).unwrap();
    assert_eq!(stats.max_abs, 0.5);
    assert_eq!(stats.max_ratio, 0.5);
}

#[test]
fn bounds_follow_their_formulas() {
    use torclm_reference::compare::bounds;
    assert_eq!(bounds::ulps(2, 1.0), 2.0 / 128.0);
    assert_eq!(bounds::dot(1024, 8.0), 1024.0 * 2f64.powi(-24) * 8.0);
    assert_eq!(
        bounds::dot_output(1.0, 1024, 8.0),
        1.0 / 128.0 + bounds::dot(1024, 8.0)
    );
    let a = bounds::attention(1.0, 2.0, 3.0, 10);
    let want = 1.0 / 128.0 + 4.0 * (bounds::dot(128, 3.0) + 12.0 * 2f64.powi(-24));
    assert_eq!(a, want);
}

#[test]
fn rms_norm_hand_example() {
    let out = ops::rms_norm(&[3.0, 4.0], 2, &[1.0, 1.0], 0.0);
    assert_eq!(out, [0.84765625, 1.1328125]);
}

#[test]
fn swiglu_hand_example() {
    let out = ops::swiglu(&[0.0, 1.0], &[5.0, 2.0]);
    assert_eq!(out, [0.0, 1.4609375]);
}

#[test]
fn add_rounds_the_sum() {
    assert_eq!(ops::add(&[1.0], &[P8]), [1.0]);
}

#[test]
fn embed_gathers_rows() {
    let table = [1.0, 2.0, 3.0, 4.0, 5.0, 6.0];
    assert_eq!(ops::embed(&table, 2, &[2, 0]), [5.0, 6.0, 1.0, 2.0]);
}

#[test]
fn matmul_t_returns_sums_of_magnitudes() {
    // x 1x3, w 2x3: y = x . w^T
    let (y, sum_abs) = ops::matmul_t(&[1.0, -2.0, 3.0], &[1.0, 1.0, 1.0, 0.5, 0.5, -0.5], 1, 3, 2);
    assert_eq!(y, [2.0, -2.0]);
    assert_eq!(sum_abs, [6.0, 3.0]);
}

#[test]
fn rope_at_position_zero_is_the_identity() {
    let x = [1.0, 2.0, 3.0, 4.0];
    assert_eq!(ops::rope(&x, 1, 4, &[0], 10_000.0), x);
}

#[test]
fn attention_single_key_returns_v() {
    // One head, head_dim 2, context 1: the softmax is 1, so the output is round(v).
    let out = ops::attention(&[1.0, 1.0], &[0.5, 0.25], &[1.0 + P8, 2.0], 1, 1, 2, 0);
    assert_eq!(out, [1.0, 2.0]);
}

#[test]
fn attention_is_causal() {
    let q = [1.0, 0.0, 0.5, 0.5];
    let mut k = [1.0, 0.0, 0.0, 1.0];
    let mut v = [1.0, 2.0, 3.0, 4.0];
    let before = ops::attention(&q, &k, &v, 1, 1, 2, 0);
    k[2] = 2.0;
    k[3] = -1.0;
    v[2] = 100.0;
    v[3] = -100.0;
    let after = ops::attention(&q, &k, &v, 1, 1, 2, 0);
    assert_eq!(before[..2], after[..2], "position 0 must not see key 1");
    assert_ne!(before[2..], after[2..]);
}
