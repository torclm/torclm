//! Session options are checked before anything is opened.

use torclm_engine::{EngineError, SessionOptions};

fn options(context: usize, kv_tokens: usize, step_rows: usize) -> SessionOptions {
    SessionOptions {
        context,
        kv_tokens,
        step_rows,
        reserve: 0,
        reproducible: false,
        precision: torclm_model::PrecisionConfig::default(),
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
    assert_eq!(o.reserve, 7);
    assert!(!o.reproducible);
    assert!(o.check().is_ok());
}

#[test]
fn the_fp8_kv_cache_is_refused_until_its_kernels_exist() {
    // Session::open_with and from_weights check the options first: nothing is allocated.
    use torclm_model::{GemmInput, KvDtype, PrecisionConfig};
    let with = |precision: PrecisionConfig| SessionOptions {
        precision,
        ..options(4096, 4096, 4096)
    };
    let fp8_kv = PrecisionConfig {
        kv: KvDtype::Fp8E4m3,
        ..PrecisionConfig::default()
    };
    let fp8_a = PrecisionConfig {
        gemm_a: GemmInput::Fp8 { keep_bf16: None },
        ..PrecisionConfig::default()
    };
    // FP8 activations are served from 0.4.0's K6 (the session refuses them on BF16 weights only,
    // once it knows the family).
    assert!(with(fp8_a).check().is_ok());
    for (config, names) in [(fp8_kv, ["--kv-cache-dtype fp8", "FP8 KV cache kernels"])] {
        match with(config).check() {
            Err(EngineError::Options(message)) => {
                assert!(message.contains("arrive"), "{message}");
                assert!(message.contains("this build has no"), "{message}");
                for name in names {
                    assert!(message.contains(name), "{message}");
                }
            }
            other => panic!("{config}: {other:?}"),
        }
    }
    assert!(with(PrecisionConfig::EXACT).check().is_ok());
}
