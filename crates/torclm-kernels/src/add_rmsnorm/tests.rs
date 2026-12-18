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
