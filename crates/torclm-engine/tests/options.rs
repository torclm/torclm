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

/// Qwen3-8B's shape.
const QWEN3_8B: torclm_model::ModelShape = torclm_model::ModelShape {
    hidden: 4096,
    layers: 36,
    heads: 32,
    kv_heads: 8,
    head_dim: 128,
    intermediate: 12288,
    vocab: 151_936,
    max_positions: 40_960,
};

/// 0.9.0 W2: a session sized for the engine's `model_rows` counts the larger chunk's workspace
/// and W8A8 scratch, and the memory plan grows by exactly those bytes.
#[test]
fn memory_plan_counts_prompt_rows_alone() {
    use torclm_engine::EngineConfig;
    use torclm_model::plan::serve_request;
    use torclm_model::{KvDtype, LayerState, MAX_LOGIT_ROWS, StateSpec, Workspace};
    let spec = StateSpec {
        layers: vec![
            LayerState::FullAttentionKv {
                kv_heads: 8,
                head_dim: 128,
                dtype: KvDtype::Bf16,
            };
            36
        ],
    };
    let session = |alone: usize| {
        let config = EngineConfig {
            prompt_rows_alone: alone,
            ..EngineConfig::default()
        };
        assert!(config.check().is_ok());
        SessionOptions {
            step_rows: config.model_rows(),
            ..options(40_960, 65_536, 0)
        }
    };
    let request = |o: &SessionOptions| {
        serve_request(
            16 << 30,
            &spec,
            &QWEN3_8B,
            o.kv_tokens,
            o.step_geometry(),
            Workspace::a8_bytes(&QWEN3_8B, o.step_rows),
        )
    };
    let (small, large) = (session(2048), session(8192));
    assert_eq!((small.step_rows, large.step_rows), (2048, 8192));
    let (before, after) = (request(&small), request(&large));
    let workspace = Workspace::bytes(&QWEN3_8B, large.step_geometry(), MAX_LOGIT_ROWS)
        - Workspace::bytes(&QWEN3_8B, small.step_geometry(), MAX_LOGIT_ROWS);
    let a8 = Workspace::a8_bytes(&QWEN3_8B, 8192) - Workspace::a8_bytes(&QWEN3_8B, 2048);
    assert!(workspace > 0 && a8 > 0);
    assert_eq!(after.workspace - before.workspace, workspace + a8);
    assert_eq!(after.total() - before.total(), workspace + a8);
    assert_eq!(
        (after.weights, after.state, after.graphs),
        (before.weights, before.state, before.graphs)
    );
}
