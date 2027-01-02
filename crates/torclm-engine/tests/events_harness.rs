//! The measurement harness's event readers (a process-wide setting: its own test binary, so no
//! other test sees it).

mod common;

use common::{config, greedy, prompt, run};

/// The harness's readers (`torclm bench --events-readers`): a core made after the call keeps a
/// tap whose readers drain it, and the replies are those of a core without events.
#[test]
fn events_harness_readers_leave_replies_unchanged() {
    let requests: Vec<_> = (0..3)
        .map(|i| (prompt(30, i as u32), greedy(Some(20))))
        .collect();
    let mut plain = common::core(config(4, 64, 16), 256, 64);
    let expected = run(&mut plain, &requests);
    torclm_engine::tap::set_harness_readers(Some(2));
    let mut tapped = common::core(config(4, 64, 16), 256, 64);
    torclm_engine::tap::set_harness_readers(None);
    let later = tapped.subscribe_events().expect("the harness tap");
    assert_eq!(later.snapshot.seq, 0);
    assert_eq!(run(&mut tapped, &requests), expected);
    assert!(
        common::core(config(4, 64, 16), 256, 64)
            .subscribe_events()
            .is_none()
    );
}
