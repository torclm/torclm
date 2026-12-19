//! The memory plan: what MemAvailable says, and what the plan accepts or refuses.

use torclm_gpu::{
    DEFAULT_HOST_RESERVE_BYTES, MemoryRequest, PlanError, parse_mem_available, parse_mem_total,
    plan, plan_with_device,
};

const GIB: u64 = 1 << 30;

#[test]
fn parse_mem_available_reads_kib() {
    let text = "MemTotal: 127535724 kB\nMemAvailable: 49283112 kB\n";
    assert_eq!(parse_mem_available(text), Some(49_283_112 * 1024));
    assert_eq!(parse_mem_available("MemTotal: 127535724 kB\n"), None);
    assert_eq!(parse_mem_total(text), Some(127_535_724 * 1024));
    assert_eq!(parse_mem_total("MemAvailable: 1 kB\n"), None);
}

#[test]
fn plan_refuses_with_numbers() {
    let request = |weights| MemoryRequest {
        weights,
        state: 3 * GIB,
        workspace: GIB,
        graphs: 0,
    };
    let err = plan(40 * GIB, 8 * GIB, request(30 * GIB)).unwrap_err();
    assert_eq!(
        err,
        PlanError::DoesNotFit {
            needed: 34 * GIB,
            usable: 32 * GIB,
            reserve: 8 * GIB,
            device: None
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
        graphs: 0,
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
                    reserve: DEFAULT_HOST_RESERVE_BYTES,
                    device: None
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
        graphs: 0,
    };
    let err = plan(4 * GIB, 8 * GIB, request).unwrap_err();
    assert_eq!(
        err,
        PlanError::DoesNotFit {
            needed: GIB,
            usable: 0,
            reserve: 8 * GIB,
            device: None
        }
    );
}

fn need(gib: u64) -> MemoryRequest {
    MemoryRequest {
        weights: gib * GIB - 2 * GIB,
        state: GIB,
        workspace: GIB,
        graphs: 0,
    }
}

#[test]
fn device_figure_limits_the_plan() {
    let err = plan_with_device(100 * GIB, 8 * GIB, 40 * GIB, need(41)).unwrap_err();
    assert_eq!(
        err,
        PlanError::DoesNotFit {
            needed: 41 * GIB,
            usable: 40 * GIB,
            reserve: 8 * GIB,
            device: Some(40 * GIB)
        }
    );
    let message = err.to_string();
    assert!(message.contains("needs 41.0 GiB"), "{message}");
    assert!(message.contains("40.0 GiB usable"), "{message}");
    assert!(message.contains("8.0 GiB kept for the system"), "{message}");
    assert!(message.contains("device reports 40.0 GiB"), "{message}");
}

#[test]
fn smaller_figure_wins() {
    let ok = plan_with_device(100 * GIB, 8 * GIB, 40 * GIB, need(39)).unwrap();
    assert_eq!(ok.device, Some(40 * GIB));
    assert_eq!(ok.usable, 40 * GIB);
    // The host side wins when it is the smaller one, and the device figure is still recorded.
    let host = plan_with_device(30 * GIB, 8 * GIB, 40 * GIB, need(20)).unwrap();
    assert_eq!(host.usable, 22 * GIB);
    assert_eq!(host.device, Some(40 * GIB));
    assert_eq!(plan(100 * GIB, 8 * GIB, need(39)).unwrap().device, None);
}
