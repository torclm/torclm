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
    let u = 2f64.powi(-24);
    let gamma = |h: f64| h * u / (1.0 - h * u);
    assert_eq!(bounds::gamma(56), gamma(56.0));
    assert_eq!(bounds::dot(56, 8.0), gamma(56.0) * 8.0);
    // One step at the largest value the result can reach, plus the accumulation error.
    let d = bounds::dot(56, 8.0);
    assert_eq!(bounds::dot_output(1.0, 56, 8.0), bf16::ulp(1.0 + d) + d);
    assert_eq!(bounds::exact(), 0.0);
    assert_eq!(bounds::add(1.0), 1.0 / 128.0);
    // 1.0 + 3 steps of 2^-7 stays in [1, 2): three steps of 2^-7.
    assert_eq!(bounds::swiglu(1.0), 3.0 / 128.0);
    assert_eq!(bounds::rms_norm(1.0), 3.0 / 128.0);
    assert_eq!(bounds::rope(), 0.0);
    let a = bounds::attention(1.0, 2.0, 3.0, 10, 10);
    // The score error, the rounded `s - max` (2 u (t + d)), a 2-ulp `expf` (4 u) and the
    // context + 2 = 12 roundings of the sums.
    let d = bounds::dot(10, 3.0);
    let want = 1.0 / 128.0 + 4.0 * (d + 2.0 * u * (3.0 + d) + 4.0 * u + 12.0 * u);
    assert_eq!(a, want);
    // No rescale is the plain bound; each rescale adds one more `s - max` and one more `expf`.
    assert_eq!(bounds::attention_rescaled(1.0, 2.0, 3.0, 10, 10, 0), a);
    let three = bounds::attention_rescaled(1.0, 2.0, 3.0, 10, 10, 3);
    let extra = 4.0 * 3.0 * (2.0 * u * (3.0 + d) + 4.0 * u);
    assert!((three - a - extra).abs() < 1e-15, "{three} {a} {extra}");
}

#[test]
fn gamma_truncating_values() {
    use torclm_reference::compare::bounds;
    let ulp32 = 2f64.powi(-23);
    assert_eq!(bounds::gamma_truncating(1), ulp32 / (1.0 - ulp32));
    // 4096 x 2^-23 = 2^-11: 2^-11 / (1 - 2^-11) = 1 / 2047.
    assert!((bounds::dot_mma(4096, 1.0) - 4.885197850512946e-4).abs() < 1e-18);
    // 12288 x 2^-23 = 3 x 2^-11: 3 / 2045.
    assert!((bounds::dot_mma(12_288, 1.0) - 1.466992665036675e-3).abs() < 1e-18);
    assert_eq!(bounds::dot_mma(64, 3.0), bounds::gamma_truncating(64) * 3.0);
    // The output bound has the shape of `dot_output`, with the tensor-core accumulation error.
    let d = bounds::dot_mma(4096, 8.0);
    assert_eq!(
        bounds::dot_mma_output(1.0, 4096, 8.0),
        bf16::ulp(1.0 + d) + d
    );
    assert_eq!(
        bounds::dot_mma_output(-1.0, 4096, 8.0),
        bounds::dot_mma_output(1.0, 4096, 8.0)
    );
}

#[test]
fn dot_mma_is_looser_than_dot() {
    use torclm_reference::compare::bounds;
    // One full FP32 ulp per operation instead of half of one: a truncating adder is allowed
    // what a rounding one is not.
    for k in [16, 4096] {
        assert!(bounds::dot_mma(k, 1.0) > bounds::dot(k, 1.0), "k = {k}");
    }
}

#[test]
fn dot_output_counts_the_binade_carry() {
    use torclm_reference::compare::bounds;
    // want is just under 2: the accumulation error can carry the result into [2, 4), where a
    // step is twice as large as at `want`.
    let want = 2.0 - 1.0 / 128.0;
    let sum_abs = 64.0;
    assert!(bounds::dot_output(want, 4096, sum_abs) >= bf16::ulp(2.0) + bounds::dot(4096, sum_abs));
}

#[test]
fn dot_bound_with_the_kernels_depth_catches_a_dropped_term() {
    use torclm_reference::compare::bounds;
    // K = 12288 terms of equal size: dropping one changes the sum by sum_abs / K.
    let k = 12_288usize;
    let sum_abs = 1.0;
    let dropped_term = sum_abs / k as f64;
    // Treating the sum as one serial chain of K additions hides the loss...
    assert!(bounds::dot(k, sum_abs) > dropped_term);
    // ...while the depth of a real tree (48 terms a thread, 8 reduction levels, one multiply)
    // does not.
    let depth = 48 + 8 + 1;
    assert!(bounds::dot(depth, sum_abs) < dropped_term / 10.0);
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
    let table = ops::rope_table(4, 10_000.0, &[0]);
    assert_eq!(table, [1.0, 1.0, 0.0, 0.0]);
    assert_eq!(ops::rope(&x, 1, 4, &table), x);
}

#[test]
fn rope_table_hand_values_at_position_one() {
    // head_dim 4, theta 10000: frequencies 1 and 0.01. cos(1) = 0.5403023 -> 0.5390625,
    // sin(1) = 0.8414710 -> 0.83984375, cos(0.01) = 0.99995 -> 1, sin(0.01) = 0.0099998 ->
    // 0.010009765625 (BF16 steps of 2^-8, 2^-8, 2^-8 and 2^-14 there).
    let table = ops::rope_table(4, 10_000.0, &[1]);
    assert_eq!(table, [0.5390625, 1.0, 0.83984375, 0.010009765625]);
}

#[test]
fn rope_pairs_element_i_with_i_plus_half() {
    // head_dim 4, position 1. Element 0 pairs with 2, element 1 with 3.
    let table = ops::rope_table(4, 10_000.0, &[1]);
    let (c0, c1, s0, s1) = (table[0], table[1], table[2], table[3]);
    assert_eq!(
        ops::rope(&[1.0, 0.0, 0.0, 0.0], 1, 4, &table),
        [c0, 0.0, s0, 0.0]
    );
    assert_eq!(
        ops::rope(&[0.0, 1.0, 0.0, 0.0], 1, 4, &table),
        [0.0, c1, 0.0, s1]
    );
    assert_eq!(
        ops::rope(&[0.0, 0.0, 1.0, 0.0], 1, 4, &table),
        [-s0, 0.0, c0, 0.0]
    );
    assert_eq!(
        ops::rope(&[0.0, 0.0, 0.0, 1.0], 1, 4, &table),
        [0.0, -s1, 0.0, c1]
    );
}

#[test]
fn rope_table_is_built_in_fp32_like_the_reference_implementation() {
    // The same table built in float64 differs on some entries at large positions: the order
    // of the roundings is part of the definition.
    let positions: Vec<usize> = (0..4096).collect();
    let table = ops::rope_table(128, 1_000_000.0, &positions);
    let mut differing = 0;
    for (n, &p) in positions.iter().enumerate() {
        for i in 0..64 {
            let angle = p as f64 * 1_000_000f64.powf(-(2.0 * i as f64) / 128.0);
            differing += usize::from(bf16::round(angle.cos()) != table[n * 128 + i]);
            differing += usize::from(bf16::round(angle.sin()) != table[n * 128 + 64 + i]);
        }
    }
    assert!(differing > 0, "the FP32 and float64 tables are identical");
    assert!(
        differing < 4096 * 128 / 10,
        "{differing} entries differ: far more than rounding noise"
    );
}

#[test]
fn attention_single_key_returns_v() {
    // One head, head_dim 2, context 1: the softmax is 1, so the output is round(v).
    let out = ops::attention(
        &[1.0, 1.0],
        &[0.5, 0.25],
        &[1.0 + P8, 2.0],
        1,
        1,
        2,
        0,
        1.0 / 2f64.sqrt(),
    );
    assert_eq!(out.out, [1.0, 2.0]);
    assert_eq!(out.max_abs_v, [2.0]);
    // |1 * 0.5| + |1 * 0.25|, times 1 / sqrt(2).
    assert_eq!(out.max_abs_score_terms, [0.75 / 2f64.sqrt()]);
}

#[test]
fn attention_is_causal() {
    let q = [1.0, 0.0, 0.5, 0.5];
    let mut k = [1.0, 0.0, 0.0, 1.0];
    let mut v = [1.0, 2.0, 3.0, 4.0];
    let before = ops::attention(&q, &k, &v, 1, 1, 2, 0, 1.0 / 2f64.sqrt());
    k[2] = 2.0;
    k[3] = -1.0;
    v[2] = 100.0;
    v[3] = -100.0;
    let after = ops::attention(&q, &k, &v, 1, 1, 2, 0, 1.0 / 2f64.sqrt());
    assert_eq!(
        before.out[..2],
        after.out[..2],
        "position 0 must not see key 1"
    );
    assert_ne!(before.out[2..], after.out[2..]);
}

#[test]
fn attention_maps_heads_to_key_value_heads_and_positions_from_first_position() {
    // 4 query heads over 2 key/value heads (heads 0 and 1 use kv head 0, heads 2 and 3 use
    // kv head 1), head_dim 2, one query token at position 2 (first_position 2): it attends to
    // positions 0..=2. Values are one-hot per (position, kv head), so the output says which
    // key/value row each head read; the keys are zero, so the softmax is uniform over 3.
    let (heads, kv_heads, d, first) = (4, 2, 2, 2);
    let q = vec![1.0; heads * d];
    let k = vec![0.0; 3 * kv_heads * d];
    let mut v = vec![0.0; 3 * kv_heads * d];
    // v[position][kv head][d]: position 0 kv 0 -> [3, 0]; position 1 kv 1 -> [0, 6];
    // position 2 kv 0 -> [3, 0], kv 1 -> [0, 6]
    v[0] = 3.0;
    v[(kv_heads + 1) * d + 1] = 6.0;
    v[2 * kv_heads * d] = 3.0;
    v[2 * kv_heads * d + d + 1] = 6.0;
    let out = ops::attention(&q, &k, &v, heads, kv_heads, d, first, 1.0);
    // kv 0 averages [3,0], [0,0], [3,0] = [2, 0]; kv 1 averages [0,0], [0,6], [0,6] = [0, 4].
    assert_eq!(out.out, [2.0, 0.0, 2.0, 0.0, 0.0, 4.0, 0.0, 4.0]);
    assert_eq!(out.max_abs_v, [3.0, 3.0, 6.0, 6.0]);
}

#[test]
#[should_panic(expected = "do not divide")]
fn attention_refuses_heads_that_do_not_divide() {
    ops::attention(&[0.0; 6], &[0.0; 4], &[0.0; 4], 3, 2, 2, 0, 1.0);
}

#[test]
fn three_step_bounds_count_at_the_largest_reachable_value() {
    use torclm_reference::compare::bounds;
    // Just under 2, three steps up cross into [2, 4) where a step is 2^-6, not 2^-7.
    let want = 2.0 - 1.0 / 128.0;
    assert_eq!(bounds::swiglu(want), 3.0 / 64.0);
    assert_eq!(bounds::rms_norm(want), 3.0 / 64.0);
    assert!(bounds::swiglu(want) > 3.0 * bf16::ulp(want));
    // Symmetric in sign.
    assert_eq!(bounds::swiglu(-want), bounds::swiglu(want));
}

#[test]
fn rope_rounds_each_product_then_the_sum_like_the_model() {
    // head_dim 2, one pair, table entry (c, s). Over a grid of BF16 inputs, the three-rounding
    // result equals `round(round(a c) - round(b s))` everywhere, and differs from a single
    // rounding of `a c - b s` on some inputs: the rule is not a no-op.
    let table = ops::rope_table(4, 10_000.0, &[1]);
    let (c, s) = (table[0], table[2]);
    let mut differing = 0;
    for ia in 1..200 {
        for ib in 1..200 {
            let (a, b) = (
                bf16::round(f64::from(ia) * 0.0371),
                bf16::round(f64::from(ib) * 0.0529),
            );
            let got = ops::rope(&[a, 0.0, b, 0.0], 1, 4, &table);
            let want = bf16::round(bf16::round(a * c) - bf16::round(b * s));
            assert_eq!(got[0], want, "a = {a}, b = {b}");
            let one_rounding = bf16::round(a * c - b * s);
            differing += usize::from(want != one_rounding);
        }
    }
    assert!(differing > 0, "three roundings never differ from one");
}

#[test]
fn rope_at_a_nonzero_position_tells_rotate_half_from_interleaved() {
    // With a non-trivial table, pairing (i, i + half) and pairing (2i, 2i + 1) give different
    // vectors, so a kernel that pairs the wrong elements cannot pass a test at position >= 1.
    let table = ops::rope_table(4, 10_000.0, &[1]);
    let x = [1.0, 2.0, 3.0, 4.0];
    let half = ops::rope(&x, 1, 4, &table);
    let (c, s) = (&table[..2], &table[2..]);
    let interleaved = [
        bf16::round(bf16::round(x[0] * c[0]) - bf16::round(x[1] * s[0])),
        bf16::round(bf16::round(x[1] * c[0]) + bf16::round(x[0] * s[0])),
        bf16::round(bf16::round(x[2] * c[1]) - bf16::round(x[3] * s[1])),
        bf16::round(bf16::round(x[3] * c[1]) + bf16::round(x[2] * s[1])),
    ];
    assert_ne!(half, interleaved);
}

#[test]
fn attention_uses_the_scale_it_is_given() {
    // One head, head_dim 1, two positions: q = 1, keys 0 and 2, values 0 and 8. The score of the
    // second key is 2 * scale; the weight of the second key is e^(2s) / (1 + e^(2s)).
    let q = [1.0];
    let (k, v) = ([0.0, 2.0], [0.0, 8.0]);
    for scale in [0.5, 1.0] {
        let got = ops::attention(&q, &k, &v, 1, 1, 1, 1, scale);
        let w = (2.0 * scale).exp();
        assert_eq!(got.out, [bf16::round(8.0 * w / (1.0 + w))]);
        assert_eq!(got.max_abs_score_terms, [2.0 * scale]);
    }
}

/// The table without YaRN, as it was defined before YaRN existed: FP32 `inv_freq`, FP32 angle,
/// FP32 `cos` and `sin`, then BF16. `rope_table_with(.., None, ..)` must give it value for value.
fn pre_yarn_table(head_dim: usize, theta: f64, positions: &[usize]) -> Vec<f64> {
    let inv_freq: Vec<f32> = (0..head_dim / 2)
        .map(|i| 1.0 / (theta as f32).powf((2 * i) as f32 / head_dim as f32))
        .collect();
    let mut table = Vec::new();
    for &p in positions {
        let angles: Vec<f32> = inv_freq.iter().map(|f| p as f32 * f).collect();
        table.extend(angles.iter().map(|a| bf16::round(f64::from(a.cos()))));
        table.extend(angles.iter().map(|a| bf16::round(f64::from(a.sin()))));
    }
    table
}

#[test]
fn rope_table_without_yarn_is_unchanged() {
    let positions: Vec<usize> = (0..40_960).step_by(7).chain([40_959]).collect();
    let want = pre_yarn_table(128, 1_000_000.0, &positions);
    for got in [
        ops::rope_table(128, 1_000_000.0, &positions),
        ops::rope_table_with(128, 1_000_000.0, None, &positions),
    ] {
        assert_eq!(got.len(), want.len());
        assert!(
            got.iter()
                .zip(&want)
                .all(|(a, b)| a.to_bits() == b.to_bits()),
            "the table without YaRN changed"
        );
    }
}

const YARN4: ops::Yarn = ops::Yarn {
    factor: 4.0,
    original_positions: 32_768,
};

#[test]
fn yarn_correction_range_and_attention_factor() {
    // floor(23.6) and ceil(39.65) for a head of 128, theta 1e6, 32,768 original positions.
    assert_eq!(YARN4.correction_range(128, 1e6), (23.0, 40.0));
    assert_eq!(YARN4.attention_factor(), 0.1 * 4f64.ln() + 1.0);
    assert!((YARN4.attention_factor() - 1.138_629_436_111_989).abs() < 1e-15);
    let two = ops::Yarn {
        factor: 2.0,
        ..YARN4
    };
    assert!((two.attention_factor() - 1.069_314_718_055_994_5).abs() < 1e-15);
}

#[test]
fn yarn_frequencies_keep_the_fast_pairs_and_divide_the_slow_ones() {
    let plain: Vec<f32> = (0..64)
        .map(|i| 1.0 / 1e6f32.powf((2 * i) as f32 / 128.0))
        .collect();
    let yarn = YARN4.inv_freq(128, 1e6);
    for i in 0..23 {
        assert_eq!(
            yarn[i].to_bits(),
            plain[i].to_bits(),
            "pair {i} keeps its frequency"
        );
    }
    for i in 40..64 {
        // 1 / (4 p) is (1 / p) / 4 exactly: a power of two.
        assert_eq!(
            yarn[i].to_bits(),
            (plain[i] / 4.0).to_bits(),
            "pair {i} is divided"
        );
    }
    for i in 24..40 {
        assert!(
            yarn[i] < plain[i] && yarn[i] > plain[i] / 4.0,
            "pair {i} is blended"
        );
    }
}

#[test]
fn yarn_table_is_the_values_times_the_attention_factor_in_bf16() {
    let positions = [0usize, 1, 32_767, 131_071];
    let values = ops::rope_values(128, 1e6, Some(&YARN4), &positions);
    let table = ops::rope_table_with(128, 1e6, Some(&YARN4), &positions);
    let m = YARN4.attention_factor() as f32;
    // Position 0: cos is the attention factor, sin is 0.
    assert_eq!(values[0], m);
    assert_eq!(values[64], 0.0);
    for (v, t) in values.iter().zip(&table) {
        assert_eq!(bf16::round(f64::from(*v)), *t);
    }
    // The angles are the YaRN frequencies times the position, in FP32.
    let inv = YARN4.inv_freq(128, 1e6);
    let p = 131_071usize;
    let row = &values[3 * 128..][..128];
    for i in 0..64 {
        let angle = p as f32 * inv[i];
        assert_eq!(row[i].to_bits(), (angle.cos() * m).to_bits());
        assert_eq!(row[64 + i].to_bits(), (angle.sin() * m).to_bits());
    }
}

#[test]
fn rope_tables_from_given_frequencies() {
    let positions = [0usize, 1, 9_999, 131_071];
    let own = ops::rope_pos_freqs(128, 1e6);
    for yarn in [None, Some(&YARN4)] {
        // Our own frequencies give the table as it is.
        assert_eq!(
            ops::rope_table_from(128, 1e6, yarn, &own, &positions),
            ops::rope_table_with(128, 1e6, yarn, &positions)
        );
        // Another frequency at pair 37 changes that pair only.
        let mut other = own.clone();
        other[37] = f32::from_bits(own[37].to_bits() - 1);
        let a = ops::rope_values_from(128, 1e6, yarn, &own, &positions);
        let b = ops::rope_values_from(128, 1e6, yarn, &other, &positions);
        for (k, (x, y)) in a.iter().zip(&b).enumerate() {
            if k % 64 != 37 {
                assert_eq!(x.to_bits(), y.to_bits(), "value {k}");
            }
        }
        assert_ne!(a, b);
    }
}

#[test]
fn rope_of_norm_adds_the_input_errors_and_the_roundings() {
    use torclm_reference::compare::bounds;
    // Exact inputs (no norm error) and a product and sum inside one binade: a step for the
    // products' roundings and one for the sum's, nothing more.
    let (a, b, c, s) = (1.5, 0.75, 0.5, 0.5);
    let want = ops::rope(&[a, b], 1, 2, &[c, s])[0];
    assert_eq!(want, 0.375);
    let bound = bounds::rope_of_norm(want, (a, 0.0), (b, 0.0), c, s);
    // ulp(0.75) + ulp(0.375) + ulp(0.375 + ulp(0.375)).
    assert_eq!(bound, 2f64.powi(-8) + 2.0 * 2f64.powi(-9));
    // A norm error of 3 steps on `a` moves the product by `c` times it.
    let ea = bounds::rms_norm(a);
    let with = bounds::rope_of_norm(want, (a, ea), (b, 0.0), c, s);
    assert!(with > bound + c * ea - 1e-12);
    // A perturbation of the inputs inside the norm's bound stays inside the derived bound.
    for (da, db) in [
        (ea, 0.0),
        (-ea, bounds::rms_norm(b)),
        (0.0, -bounds::rms_norm(b)),
    ] {
        let (pa, pb) = (bf16::round(a + da), bf16::round(b + db));
        let got = ops::rope(&[pa, pb], 1, 2, &[c, s]);
        let want_pair = ops::rope(&[a, b], 1, 2, &[c, s]);
        for i in 0..2 {
            let (x, y) = if i == 0 { (a, b) } else { (b, a) };
            let (ex, ey) = if i == 0 {
                (bounds::rms_norm(a), bounds::rms_norm(b))
            } else {
                (bounds::rms_norm(b), bounds::rms_norm(a))
            };
            let bound = bounds::rope_of_norm(want_pair[i], (x, ex), (y, ey), c, s);
            assert!(
                (got[i] - want_pair[i]).abs() <= bound,
                "{i}: {got:?} {want_pair:?}"
            );
        }
    }
}
