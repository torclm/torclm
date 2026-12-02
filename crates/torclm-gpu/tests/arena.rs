//! The arena's bookkeeping: alignment and the refusal when it is full.

use torclm_gpu::{ArenaError, ArenaLayout, Region};

const GIB: u64 = 1 << 30;

#[test]
fn arena_aligns_and_reports_full() {
    let mut layout = ArenaLayout::new(9 * GIB);
    let a = layout.alloc("a", 3).unwrap();
    assert_eq!(
        a,
        Region {
            offset: 0,
            bytes: 3
        }
    );
    let b = layout.alloc("b", 8 * GIB).unwrap();
    assert_eq!(b.offset, 256);
    let err = layout.alloc("c", GIB).unwrap_err();
    assert_eq!(
        err,
        ArenaError::Full {
            name: "c".to_string(),
            requested: GIB,
            remaining: GIB - 256
        }
    );
    let names: Vec<&str> = layout.regions().iter().map(|(n, _)| n.as_str()).collect();
    assert_eq!(names, ["a", "b"], "a refused allocation leaves no trace");
}

#[test]
fn exact_fit_succeeds_and_huge_request_does_not_overflow() {
    let mut layout = ArenaLayout::new(1024);
    layout.alloc("a", 256).unwrap();
    layout.alloc("b", 768).unwrap();
    assert!(layout.alloc("c", 1).is_err());

    let mut layout = ArenaLayout::new(1024);
    layout.alloc("a", 1).unwrap();
    assert!(layout.alloc("huge", u64::MAX).is_err());
}
