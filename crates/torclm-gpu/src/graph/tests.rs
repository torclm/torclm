//! The graph wrapper's pure parts: the address check, a shared keep, the edge types.

use super::*;

#[test]
fn a_moved_address_is_named_and_the_same_list_passes() {
    assert_eq!(moved(&[1, 2, 3], &[1, 2, 3]), None);
    assert_eq!(moved(&[], &().addresses()), None);
    let changed = moved(&[0x100, 64, 0x200, 64], &[0x100, 64, 0x300, 64]).unwrap();
    assert!(
        changed.contains("value 2 was 0x200") && changed.contains("is 0x300"),
        "{changed}"
    );
    assert!(
        moved(&[1, 2], &[1, 2, 3, 4])
            .unwrap()
            .contains("2 address values")
    );
    assert!(moved(&[1, 2], &[UNREADABLE]).unwrap().contains("borrowed"));
}

#[test]
fn a_shared_keep_borrowed_mutably_is_unreadable() {
    let shared = Rc::new(RefCell::new(((), ())));
    assert_eq!(shared.addresses(), Vec::<u64>::new());
    let held = shared.borrow_mut();
    assert_eq!(shared.addresses(), [UNREADABLE]);
    drop(held);
}

#[test]
fn edge_types_follow_the_driver_numbers() {
    assert_eq!(EdgeType::from_driver(0), EdgeType::Full);
    assert_eq!(EdgeType::from_driver(1), EdgeType::Programmatic);
    assert_eq!(EdgeType::from_driver(7), EdgeType::Other(7));
}
