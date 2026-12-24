//! `linear`'s marks and refusals, on the CPU.

use super::*;

const ROWS: usize = 17;
const K: usize = 256;

fn mark(source: A8Source, rows: usize, k: usize) -> Option<A8Ready> {
    Some(A8Ready {
        source,
        rows,
        k,
        scale: 0,
    })
}

#[test]
fn a_bf16_mark_is_taken_by_its_own_input_only() {
    let x = A8Source::Buffer(0x1000);
    assert!(take_mark(mark(x, ROWS, K), x, ROWS, K).unwrap());
    // Another buffer, row count or width: the product quantizes its input itself.
    assert!(!take_mark(mark(x, ROWS, K), A8Source::Buffer(0x2000), ROWS, K).unwrap());
    assert!(!take_mark(mark(x, ROWS, K), x, ROWS + 1, K).unwrap());
    assert!(!take_mark(mark(x, ROWS, K), x, ROWS, K + 128).unwrap());
    assert!(!take_mark(None, x, ROWS, K).unwrap());
}

#[test]
fn the_product_from_the_codes_refuses_before_launching() {
    // K6b step 0 review M-2: `linear_from_a8`'s refusals, on the CPU, in its order.
    const N: usize = 128;
    let codes = mark(A8Source::CodesOnly, ROWS, K);
    let lens = (N * K, ROWS * N);
    let checks =
        |mark, fp8, takes| from_a8_checks(mark, Projection::Down, (ROWS, N, K), lens, fp8, takes);
    assert!(checks(codes, true, true).unwrap());
    // The mark comes first: missing or of another shape, refused whatever else holds.
    for other in [None, mark(A8Source::CodesOnly, ROWS + 1, K)] {
        let refused = checks(other, false, false).unwrap_err().to_string();
        assert!(refused.contains("no producer wrote"), "{refused}");
    }
    let refused = checks(codes, false, true).unwrap_err().to_string();
    assert!(refused.contains("need FP8 weights"), "{refused}");
    let refused = checks(codes, true, false).unwrap_err().to_string();
    assert!(refused.contains("does not take W8A8 here"), "{refused}");
    // Lengths before the weights' format.
    let short = from_a8_checks(
        codes,
        Projection::Down,
        (ROWS, N, K),
        (N * K - 1, ROWS * N),
        false,
        true,
    );
    assert!(short.unwrap_err().to_string().contains("w has"));
    // No rows: nothing to launch.
    let none = mark(A8Source::CodesOnly, 0, K);
    assert!(!from_a8_checks(none, Projection::Down, (0, N, K), lens, true, true).unwrap());
}

#[test]
fn codes_with_no_bf16_copy_are_read_only_from_the_codes() {
    // K6 review M-1: SwiGLU under W8A8 writes only the codes. A product reading a BF16
    // buffer after it (the unwritten activation, say) is refused, never fed stale values.
    let codes = mark(A8Source::CodesOnly, ROWS, K);
    let refused = take_mark(codes, A8Source::Buffer(0x1000), ROWS, K).unwrap_err();
    assert!(refused.to_string().contains("no BF16 copy"), "{refused}");
    assert!(take_mark(codes, A8Source::CodesOnly, ROWS, K).unwrap());
    // The product from the codes needs codes of its own shape, and a producer's mark.
    for other in [
        mark(A8Source::CodesOnly, ROWS + 1, K),
        mark(A8Source::CodesOnly, ROWS, K + 128),
        mark(A8Source::Buffer(0x1000), ROWS, K),
        None,
    ] {
        let refused = take_mark(other, A8Source::CodesOnly, ROWS, K).unwrap_err();
        assert!(
            refused.to_string().contains("no producer wrote"),
            "{refused}"
        );
    }
}

#[test]
fn a4_marks_name_their_input_scale() {
    // W4A4 codes made with one input scale are never another product's input.
    let x = A8Source::Buffer(0x1000);
    let scale = 0.5f32.to_bits();
    let a4 = Some(A8Ready {
        source: x,
        rows: ROWS,
        k: K,
        scale,
    });
    assert!(take_mark_scaled(a4, x, ROWS, K, scale).unwrap());
    assert!(!take_mark_scaled(a4, x, ROWS, K, 0.25f32.to_bits()).unwrap());
    assert!(!take_mark(a4, x, ROWS, K).unwrap());
    let codes = Some(A8Ready {
        source: A8Source::CodesOnly,
        rows: ROWS,
        k: K,
        scale,
    });
    assert!(take_mark_scaled(codes, A8Source::CodesOnly, ROWS, K, scale).unwrap());
    take_mark_scaled(codes, A8Source::CodesOnly, ROWS, K, 0.25f32.to_bits()).unwrap_err();
    take_mark(codes, A8Source::CodesOnly, ROWS, K).unwrap_err();
}
