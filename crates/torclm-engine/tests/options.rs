//! Session options are checked before anything is opened.

use torclm_engine::{EngineError, SessionOptions};

fn options(context: usize, kv_tokens: usize, step_rows: usize) -> SessionOptions {
    SessionOptions {
        context,
        kv_tokens,
        step_rows,
        max_running: 8,
        reserve: 0,
        reproducible: false,
        precision: torclm_model::PrecisionConfig::default(),
        launch: torclm_engine::launch::LaunchOptions::default(),
    }
}

#[test]
fn the_pool_is_whole_blocks_and_holds_a_context() {
    assert!(options(4096, 32_768, 4096).check().is_ok());
    assert!(options(4096, 4096, 1).check().is_ok());
    for (what, bad) in [
        ("not whole blocks", options(4096, 32_760, 4096)),
        ("smaller than the context", options(4096, 4080, 4096)),
        ("a step of no rows", options(4096, 4096, 0)),
        (
            "a step of no requests",
            SessionOptions {
                max_running: 0,
                ..options(4096, 4096, 4096)
            },
        ),
    ] {
        match bad.check() {
            Err(EngineError::Options(message)) => {
                assert!(message.contains("must"), "{what}: {message}");
            }
            other => panic!("{what}: {other:?}"),
        }
    }
}

#[test]
fn single_request_is_m2_s_geometry() {
    // A context that is not whole blocks gets a pool rounded up to whole blocks (M2 accepted
    // `--context 4001`).
    let o = SessionOptions::single_request(4001, 7);
    assert_eq!((o.context, o.kv_tokens, o.step_rows), (4001, 4016, 4001));
    assert_eq!(o.max_running, 1);
    // The step inputs: one table, at the stride of the context cap.
    assert_eq!(
        o.step_geometry(),
        torclm_model::StepGeometry {
            rows: 4001,
            sequences: 1,
            max_model_len: 4001
        }
    );
    assert_eq!(o.reserve, 7);
    assert!(!o.reproducible);
    assert!(o.check().is_ok());
}

#[test]
fn the_lossy_options_pass_the_session_check() {
    // 0.4.0 K7: the FP8 KV cache is served (its kernels are K3's and K4's); the session no longer
    // refuses it. FP8 activations are served from K6 (refused on BF16 weights only, once the
    // session knows the family), and both together.
    use torclm_model::{GemmInput, KvDtype, PrecisionConfig, Projection};
    let with = |precision: PrecisionConfig| SessionOptions {
        precision,
        ..options(4096, 4096, 4096)
    };
    for gemm_a in [
        GemmInput::Bf16,
        GemmInput::Fp8 { keep_bf16: None },
        GemmInput::Fp8 {
            keep_bf16: Some(Projection::Qkv),
        },
    ] {
        for kv in [KvDtype::Bf16, KvDtype::Fp8E4m3] {
            let config = PrecisionConfig {
                kv,
                gemm_a,
                ..PrecisionConfig::default()
            };
            assert!(with(config).check().is_ok(), "{config}");
        }
    }
    assert!(with(PrecisionConfig::EXACT).check().is_ok());
}
