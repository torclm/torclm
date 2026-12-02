//! The device requirements, as messages a person can act on.

use torclm_gpu::{GpuError, check_device};

#[test]
fn device_check_messages() {
    let err = check_device((12, 0), 13000).unwrap_err();
    assert!(matches!(
        err,
        GpuError::UnsupportedDevice { found: (12, 0) }
    ));
    let message = err.to_string();
    assert!(message.contains("12.0"), "{message}");
    assert!(message.contains("12.1"), "{message}");

    let err = check_device((12, 1), 12080).unwrap_err();
    assert!(matches!(
        err,
        GpuError::DriverTooOld {
            found: 12080,
            required: 13000
        }
    ));
    let message = err.to_string();
    assert!(message.contains("CUDA 13.0"), "{message}");
    assert!(message.contains("CUDA 12.8"), "{message}");

    assert!(check_device((12, 1), 13000).is_ok());
    assert!(check_device((12, 1), 13050).is_ok());
}

#[test]
fn messages_name_requirements_not_products() {
    for err in [
        check_device((9, 0), 13000).unwrap_err(),
        check_device((12, 1), 12000).unwrap_err(),
    ] {
        let message = err.to_string().to_lowercase();
        for product in ["dgx", "spark", "gb10", "geforce", "rtx"] {
            assert!(!message.contains(product), "{message}");
        }
    }
}
