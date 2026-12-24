//! The W8A8 launch's sizing and refusals (no GPU).

use super::*;

#[test]
fn a8_launches_are_refused_or_sized() {
    let (rows, width) = (3usize, 256usize);
    let values = rows * width;
    let lens = [values, values, values, values, width];
    let ok = (values, values / 128);
    let at = 1u64 << 20;
    assert_eq!(a8_grid((rows, width, 1e-6), lens, ok, at), Ok(Some(3)));
    assert_eq!(
        a8_grid((0, width, 1e-6), [0, 0, 0, 0, width], (0, 0), at),
        Ok(None)
    );
    let refused = |r: Result<Option<u32>, String>, why: &str| {
        let err = r.unwrap_err();
        assert!(err.contains(why), "{why}: {err}");
    };
    refused(a8_grid((rows, 192, 1e-6), lens, ok, at), "multiple of 128");
    refused(a8_grid((rows, 0, 1e-6), lens, ok, at), "multiple of 128");
    refused(a8_grid((rows, width, -1.0), lens, ok, at), "eps");
    refused(a8_grid((usize::MAX, width, 1e-6), lens, ok, at), "overflow");
    for i in 0..5 {
        let mut short = lens;
        short[i] -= 1;
        refused(a8_grid((rows, width, 1e-6), short, ok, at), "are needed");
    }
    refused(
        a8_grid((rows, width, 1e-6), lens, (ok.0 - 1, ok.1), at),
        "codes holds",
    );
    for scales in [ok.1 - 1, ok.1 + 1] {
        refused(
            a8_grid((rows, width, 1e-6), lens, (ok.0, scales), at),
            "exactly 6",
        );
    }
    refused(a8_grid((rows, width, 1e-6), lens, ok, at + 8), "out starts");
}

#[test]
fn a4_launches_are_refused_or_sized() {
    let (rows, width) = (3usize, 256usize);
    let lens = [
        rows * width,
        rows * width,
        rows * width,
        rows * width,
        width,
    ];
    let ok = (rows * width / 2, rows * width / 16);
    let at = (1u64 << 20, 1u64 << 21);
    let grid = |(r, w, e, s): (usize, usize, f32, f32), l, c, a| a4_grid((r, w, e, s), l, c, a);
    assert_eq!(grid((rows, width, 1e-6, 0.5), lens, ok, at), Ok(Some(3)));
    assert_eq!(
        grid((0, width, 1e-6, 0.5), [0, 0, 0, 0, width], (0, 0), at),
        Ok(None)
    );
    let refused = |r: Result<Option<u32>, String>, why: &str| {
        let err = r.unwrap_err();
        assert!(err.contains(why), "{why}: {err}");
    };
    refused(
        grid((rows, 192, 1e-6, 0.5), lens, ok, at),
        "multiple of 128",
    );
    refused(grid((rows, width, -1.0, 0.5), lens, ok, at), "eps");
    for scale in [0.0, -1.0, f32::NAN, f32::INFINITY] {
        refused(
            grid((rows, width, 1e-6, scale), lens, ok, at),
            "input_scale",
        );
    }
    refused(
        grid((usize::MAX, width, 1e-6, 0.5), lens, ok, at),
        "overflow",
    );
    for i in 0..5 {
        let mut short = lens;
        short[i] -= 1;
        refused(grid((rows, width, 1e-6, 0.5), short, ok, at), "are needed");
    }
    refused(
        grid((rows, width, 1e-6, 0.5), lens, (ok.0 - 1, ok.1), at),
        "codes holds",
    );
    refused(
        grid((rows, width, 1e-6, 0.5), lens, (ok.0, ok.1 - 1), at),
        "scales holds",
    );
    refused(
        grid((rows, width, 1e-6, 0.5), lens, ok, (at.0 + 8, at.1)),
        "out starts",
    );
    refused(
        grid((rows, width, 1e-6, 0.5), lens, ok, (at.0, at.1 + 8)),
        "codes starts",
    );
}
