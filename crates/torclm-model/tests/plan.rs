//! The memory request counts weights, the KV cache and the workspace, and refuses before any
//! allocation.

use torclm_gpu::{PlanError, plan};
use torclm_model::plan::{check_context, run_request, serve_request};
use torclm_model::rope::rope_table_bytes;
use torclm_model::{
    KvDtype, LayerState, MAX_LOGIT_ROWS, ModelError, ModelShape, StateSpec, Workspace,
};

const SHAPE: ModelShape = ModelShape {
    hidden: 4096,
    layers: 36,
    heads: 32,
    kv_heads: 8,
    head_dim: 128,
    intermediate: 12288,
    vocab: 151_936,
    max_positions: 40_960,
};

fn spec() -> StateSpec {
    StateSpec {
        layers: vec![
            LayerState::FullAttentionKv {
                kv_heads: 8,
                head_dim: 128,
                dtype: KvDtype::Bf16,
            };
            36
        ],
    }
}

#[test]
fn bytes_per_token_by_kv_type() {
    // 36 layers x 8 KV heads x keys and values x (128 values of 2 bytes, or 128 codes and a
    // 4-byte scale).
    assert_eq!(spec().bytes_per_token(), 147_456);
    assert_eq!(spec().bytes_per_token(), 36 * 8 * 2 * 128 * 2);
    let fp8 = spec().with_kv(KvDtype::Fp8E4m3);
    assert_eq!(fp8.bytes_per_token(), 76_032);
    assert_eq!(fp8.bytes_per_token(), 36 * 8 * 2 * (128 + 4));
    assert_eq!(fp8.clone().with_kv(KvDtype::Bf16), spec());
    assert_eq!(
        (
            KvDtype::Bf16.row_bytes(128),
            KvDtype::Fp8E4m3.row_bytes(128)
        ),
        (256, 132)
    );
    assert_eq!(
        (KvDtype::Bf16.as_str(), KvDtype::Fp8E4m3.as_str()),
        ("bf16", "fp8")
    );
    // The plan counts the pool in its type.
    assert_eq!(
        serve_request(0, &fp8, &SHAPE, 4096, 64, 0).state,
        76_032 * 4096
    );
    assert_eq!(
        KvDtype::Fp8E4m3.line(fp8.bytes_per_token()),
        "kv cache fp8 e4m3, an FP32 scale per position and KV head: 76,032 bytes a token"
    );
    assert_eq!(
        KvDtype::Bf16.line(spec().bytes_per_token()),
        "kv cache bf16: 147,456 bytes a token"
    );
    assert_eq!(KvDtype::Bf16.line(256), "kv cache bf16: 256 bytes a token");
    assert_eq!(
        KvDtype::Bf16.line(1_000_000),
        "kv cache bf16: 1,000,000 bytes a token"
    );
}

#[test]
fn run_request_counts_kv_and_workspace() {
    assert_eq!(spec().bytes_per_token(), 147_456);

    let weights = 16_380_000_000;
    let request = run_request(weights, &spec(), &SHAPE, 4096);
    assert_eq!(request.weights, weights);
    assert_eq!(request.state, 603_979_776);
    // The workspace (its BF16 buffers: per row 4 x hidden, 3 x the queries' 4,096, 2 x the
    // keys' 1,024 and 3 x intermediate, plus 64 logit rows of hidden and of vocab, 573,620,224
    // bytes; the logits' pinned copy, 64 x 151,936 x 2 = 19,447,808 bytes; the step's fixed
    // inputs, 4,096 rows x (9 + 2,560 table entries) + 64 = 10,522,688 words, on the device and
    // in two pinned staging areas: 3 x 4 x 10,522,688 = 126,272,256 bytes; the decode
    // attention's scratch, 16 rows x 32 heads x ceil(40,960 / 512) = 80 splits x 130 FP32 values
    // x 4 bytes = 21,299,200 bytes) plus the RoPE table (40,960 positions x 128 x 2 bytes = 10 MiB).
    assert_eq!(
        request.workspace,
        573_620_224 + 19_447_808 + 126_272_256 + 21_299_200 + 10_485_760
    );
    assert_eq!(
        request.workspace,
        Workspace::bytes(&SHAPE, 4096, MAX_LOGIT_ROWS) + rope_table_bytes(128, 40_960)
    );

    let reserve = 8 << 30;
    let needed = request.total();
    assert_eq!(
        needed,
        weights + 603_979_776 + 573_620_224 + 19_447_808 + 126_272_256 + 21_299_200 + 10_485_760
    );
    // Exactly enough fits; one byte short is refused with the three numbers.
    assert!(plan(needed + reserve, reserve, request).is_ok());
    assert_eq!(
        plan(needed + reserve - 1, reserve, request),
        Err(PlanError::DoesNotFit {
            needed,
            usable: needed - 1,
            reserve,
            device: None
        })
    );
}

#[test]
fn a_longer_context_costs_more_state_and_workspace() {
    let short = run_request(0, &spec(), &SHAPE, 1024);
    let long = run_request(0, &spec(), &SHAPE, 2048);
    assert_eq!(long.state, 2 * short.state);
    assert!(long.workspace > short.workspace);
}

#[test]
fn context_is_checked_against_the_model() {
    assert!(check_context(&SHAPE, 40_960).is_ok());
    for bad in [0, 40_961] {
        assert!(matches!(
            check_context(&SHAPE, bad),
            Err(ModelError::Shape {
                block: "context",
                ..
            })
        ));
    }
}

#[test]
fn sizes_that_overflow_are_never_planned() {
    let huge = ModelShape {
        hidden: usize::MAX / 2,
        ..SHAPE
    };
    assert_eq!(Workspace::bytes(&huge, 4096, MAX_LOGIT_ROWS), u64::MAX);
    let request = run_request(0, &spec(), &SHAPE, usize::MAX);
    assert_eq!(request.state, u64::MAX);
    assert!(plan(1 << 40, 0, request).is_err());
}

#[test]
fn serve_request_counts_the_pool() {
    let big = serve_request(0, &spec(), &SHAPE, 131_072, 2_048, 0);
    assert_eq!(big.state, 19_327_352_832);
    assert_eq!(
        big.workspace,
        Workspace::bytes(&SHAPE, 2_048, MAX_LOGIT_ROWS) + rope_table_bytes(128, 40_960)
    );
    assert_eq!(
        serve_request(0, &spec(), &SHAPE, 32_768, 2_048, 0).state,
        4_831_838_208
    );
}

#[test]
fn the_pool_is_counted_in_whole_blocks() {
    // A context of 4001 is allocated as 251 blocks of 16 = 4016 slots; M2's `--context 4001`
    // keeps working and the plan counts what is allocated.
    let odd = serve_request(0, &spec(), &SHAPE, 4001, 4001, 0);
    assert_eq!(odd.state, 4016 * 147_456);
    assert_eq!(odd, run_request(0, &spec(), &SHAPE, 4001));
    assert_eq!(
        serve_request(0, &spec(), &SHAPE, 4016, 1, 0).state,
        odd.state
    );
    assert_eq!(serve_request(0, &spec(), &SHAPE, 0, 1, 0).state, 0);
}
