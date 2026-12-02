//! The memory plan: what MemAvailable says, and what the plan accepts or refuses.

use torclm_gpu::{DEFAULT_HOST_RESERVE_BYTES, MemoryRequest, PlanError, parse_mem_available, plan};

const GIB: u64 = 1 << 30;

#[test]
fn parse_mem_available_reads_kib() {
    let text = "MemTotal: 127535724 kB\nMemAvailable: 49283112 kB\n";
    assert_eq!(parse_mem_available(text), Some(49_283_112 * 1024));
    assert_eq!(parse_mem_available("MemTotal: 127535724 kB\n"), None);
}

#[test]
fn plan_refuses_with_numbers() {
    let request = |weights| MemoryRequest {
        weights,
        state: 3 * GIB,
        workspace: GIB,
    };
    let err = plan(40 * GIB, 8 * GIB, request(30 * GIB)).unwrap_err();
    assert_eq!(
        err,
        PlanError::DoesNotFit {
            needed: 34 * GIB,
            usable: 32 * GIB,
            reserve: 8 * GIB
        }
    );
    let message = err.to_string();
    assert!(message.contains("needs 34.0 GiB"), "{message}");
    assert!(message.contains("32.0 GiB usable"), "{message}");
    assert!(message.contains("8.0 GiB kept for the system"), "{message}");

    let ok = plan(40 * GIB, 8 * GIB, request(20 * GIB)).unwrap();
    assert_eq!(ok.usable, 32 * GIB);
    assert_eq!(ok.available, 40 * GIB);
    assert_eq!(ok.reserve, 8 * GIB);
}

#[test]
fn plan_across_machine_sizes() {
    // MemAvailable on machines of 24, 32, 48, 64, 96 and 128 GB, and a 16 GiB request.
    let request = MemoryRequest {
        weights: 12 * GIB,
        state: 3 * GIB,
        workspace: GIB,
    };
    for available_gib in [20u64, 28, 44, 60, 90, 120] {
        let available = available_gib * GIB;
        let result = plan(available, DEFAULT_HOST_RESERVE_BYTES, request);
        let usable = available - DEFAULT_HOST_RESERVE_BYTES;
        if usable < 16 * GIB {
            assert_eq!(
                result.unwrap_err(),
                PlanError::DoesNotFit {
                    needed: 16 * GIB,
                    usable,
                    reserve: DEFAULT_HOST_RESERVE_BYTES
                },
                "{available_gib} GiB available"
            );
        } else {
            assert_eq!(
                result.unwrap().usable,
                usable,
                "{available_gib} GiB available"
            );
        }
    }
}

#[test]
fn available_below_reserve_is_refused_not_wrapped() {
    let request = MemoryRequest {
        weights: GIB,
        state: 0,
        workspace: 0,
    };
    let err = plan(4 * GIB, 8 * GIB, request).unwrap_err();
    assert_eq!(
        err,
        PlanError::DoesNotFit {
            needed: GIB,
            usable: 0,
            reserve: 8 * GIB
        }
    );
}
