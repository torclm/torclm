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

#[test]
fn zero_byte_request_past_the_end_is_refused() {
    // 257 bytes used leaves the next aligned offset (512) beyond a capacity of 300.
    let mut layout = ArenaLayout::new(300);
    layout.alloc("a", 257).unwrap();
    let err = layout.alloc("empty", 0).unwrap_err();
    assert_eq!(
        err,
        ArenaError::Full {
            name: "empty".to_string(),
            requested: 0,
            remaining: 0
        }
    );
    // A zero-byte region exactly at the end is fine.
    let mut layout = ArenaLayout::new(256);
    layout.alloc("a", 256).unwrap();
    assert_eq!(
        layout.alloc("end", 0).unwrap(),
        Region {
            offset: 256,
            bytes: 0
        }
    );
}

#[test]
fn padded_size_rounds_each_size_up_to_the_alignment() {
    use torclm_gpu::padded_size;
    assert_eq!(padded_size([]), Some(0));
    assert_eq!(
        padded_size([0, 1, 255, 256, 257]),
        Some(256 + 256 + 256 + 512)
    );
    assert_eq!(padded_size([u64::MAX]), None);
    assert_eq!(padded_size([u64::MAX - 255, 1]), None);
    // It is exactly what the layout uses: the last region ends at the padded size minus padding.
    let sizes = [3u64, 1, 700, 256];
    let mut layout = ArenaLayout::new(padded_size(sizes).unwrap());
    for (i, bytes) in sizes.into_iter().enumerate() {
        let region = layout.alloc(&i.to_string(), bytes).unwrap();
        assert_eq!(region.offset % 256, 0);
    }
}

#[test]
fn typed_len_refuses_partial_elements() {
    use torclm_gpu::typed_len;
    assert_eq!(
        typed_len(6, 0, 4),
        None,
        "6 bytes are not whole 4-byte elements"
    );
    assert_eq!(typed_len(8, 2, 4), None, "offset 2 is not 4-byte aligned");
    assert_eq!(typed_len(8, 256, 2), Some(4));
    assert_eq!(typed_len(0, 0, 4), Some(0));
    assert_eq!(
        typed_len(8, 0, 0),
        None,
        "a zero-sized element has no length"
    );
}
