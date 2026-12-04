//! How the memory probe stops, with a fake allocator.

use std::cell::Cell;

use torclm_gpu::GpuError;
use torclm_gpu::probe_alloc::{Attempt, probe_with};

const GIB: u64 = 1 << 30;

/// An allocator that gives up to `limit` bytes, counting what is held now (each value frees its
/// bytes when dropped) and every size asked for.
struct Fake {
    limit: u64,
    held: Cell<u64>,
    asked: std::cell::RefCell<Vec<u64>>,
}

struct Held<'a>(&'a Cell<u64>, u64);

impl Drop for Held<'_> {
    fn drop(&mut self) {
        self.0.set(self.0.get() - self.1);
    }
}

impl Fake {
    fn new(limit: u64) -> Fake {
        Fake {
            limit,
            held: Cell::new(0),
            asked: Default::default(),
        }
    }

    fn alloc(&self, bytes: u64) -> Result<Attempt<Held<'_>>, GpuError> {
        self.asked.borrow_mut().push(bytes);
        if self.held.get() + bytes > self.limit {
            return Ok(Attempt::OutOfMemory);
        }
        self.held.set(self.held.get() + bytes);
        Ok(Attempt::Held(Held(&self.held, bytes)))
    }
}

#[test]
fn stops_at_what_was_wanted_last_chunk_smaller() {
    let fake = Fake::new(100 * GIB);
    let mut seen = 0;
    let got = probe_with(5 * GIB / 2, GIB, |b| fake.alloc(b), |held| seen = held).unwrap();
    assert_eq!(got, 5 * GIB / 2);
    assert_eq!(seen, got, "the bytes are held while the callback runs");
    assert_eq!(*fake.asked.borrow(), vec![GIB, GIB, GIB / 2]);
    assert_eq!(fake.held.get(), 0, "everything is given back");
}

#[test]
fn out_of_memory_ends_the_probe_without_an_error() {
    let fake = Fake::new(3 * GIB);
    let got = probe_with(10 * GIB, GIB, |b| fake.alloc(b), |_| {}).unwrap();
    assert_eq!(got, 3 * GIB);
    assert_eq!(
        fake.asked.borrow().len(),
        4,
        "three chunks, then the refusal"
    );
    assert_eq!(fake.held.get(), 0);
    // Nothing wanted, nothing asked.
    let fake = Fake::new(GIB);
    assert_eq!(probe_with(0, GIB, |b| fake.alloc(b), |_| {}).unwrap(), 0);
    assert!(fake.asked.borrow().is_empty());
}

#[test]
fn another_error_is_an_error_and_frees_what_was_held() {
    let fake = Fake::new(100 * GIB);
    let calls = Cell::new(0);
    let err = probe_with(
        4 * GIB,
        GIB,
        |b| {
            calls.set(calls.get() + 1);
            if calls.get() == 3 {
                return Err(GpuError::MemInfo {
                    detail: "a driver failure".to_string(),
                });
            }
            fake.alloc(b)
        },
        |_| panic!("not reached"),
    )
    .unwrap_err();
    assert!(err.to_string().contains("a driver failure"));
    assert_eq!(fake.held.get(), 0, "the two chunks held were freed");
}

#[test]
fn a_zero_chunk_is_refused() {
    let fake = Fake::new(GIB);
    assert!(matches!(
        probe_with(GIB, 0, |b| fake.alloc(b), |_| {}),
        Err(GpuError::MemoryProbe { .. })
    ));
}
