//! Block shape checks and the RoPE table, on the CPU.

use torclm_kernels::Bf16;
use torclm_kernels::qk_norm_rope::QkvAt;
use torclm_kernels::registry::LinearRoute;
use torclm_model::blocks::{
    LinearKernel, RopeLens, check_add, check_add_rms_norm, check_attention, check_embed,
    check_gather_logit_rows, check_linear, check_lm_head, check_qk_norm_rope_and_store,
    check_rms_norm, check_swiglu, linear_kernel, linear_launch,
};
use torclm_model::rope::rope_table;
use torclm_model::{ModelError, ModelShape};

fn detail(result: Result<(), ModelError>, block: &str) -> String {
    match result {
        Err(ModelError::Shape { block: b, detail }) if b == block => detail,
        other => panic!("expected a Shape error from {block}, got {other:?}"),
    }
}

#[test]
fn linear_shape_is_checked() {
    let message = detail(check_linear(2, 4, 8, 15, 32, 8), "linear");
    assert!(message.contains("x has 15 values, needs 16"), "{message}");
    assert!(check_linear(2, 4, 8, 16, 32, 8).is_ok());
    assert!(detail(check_linear(2, 4, 8, 16, 31, 8), "linear").contains("w has 31"));
    assert!(detail(check_linear(2, 4, 8, 16, 32, 7), "linear").contains("y has 7"));
    assert!(detail(check_linear(2, 4, 12, 24, 48, 8), "linear").contains("multiple of 8"));
}

#[test]
fn linear_routes_fp8_weights_to_fp8_kernels() {
    use LinearRoute::{GemvForSmallBatches, MmaAlways};
    // The route depends on the rows and the mode only; the format picks the kernel of that
    // route: the FP8 one, whose bits are the BF16 one's on the dequantized weights.
    let want = [
        (
            1,
            GemvForSmallBatches,
            "gemv_reference",
            "gemv_fp8_reference",
        ),
        (2, GemvForSmallBatches, "gemv_rows", "gemv_fp8_rows"),
        (16, GemvForSmallBatches, "gemv_rows", "gemv_fp8_rows"),
        (17, GemvForSmallBatches, "gemm_mma", "gemm_mma_fp8"),
        (4096, GemvForSmallBatches, "gemm_mma", "gemm_mma_fp8"),
        (1, MmaAlways, "gemm_mma", "gemm_mma_fp8"),
        (16, MmaAlways, "gemm_mma", "gemm_mma_fp8"),
        (17, MmaAlways, "gemm_mma", "gemm_mma_fp8"),
    ];
    // `linear_launch` is what `linear` dispatches on (one match, one kernel per launch).
    for (rows, route, bf16, fp8) in want {
        let at = format!("{rows} rows, {route:?}");
        assert_eq!(
            linear_launch(rows, route, false).kernel_name(),
            bf16,
            "{at}"
        );
        assert_eq!(linear_launch(rows, route, true).kernel_name(), fp8, "{at}");
    }
}

#[test]
fn linear_routes_decode_batches_to_the_gemv_unless_reproducible() {
    use LinearKernel::{Gemv, GemvRows, Mma};
    use LinearRoute::{GemvForSmallBatches, MmaAlways};
    assert_eq!(LinearRoute::default(), GemvForSmallBatches);
    assert_eq!(linear_kernel(1, GemvForSmallBatches), Gemv);
    for rows in [2, 3, 8, 16] {
        assert_eq!(
            linear_kernel(rows, GemvForSmallBatches),
            GemvRows,
            "{rows} rows"
        );
    }
    for rows in [17, 64, 1143] {
        assert_eq!(linear_kernel(rows, GemvForSmallBatches), Mma, "{rows} rows");
    }
    for rows in [1, 2, 16, 17] {
        assert_eq!(linear_kernel(rows, MmaAlways), Mma, "{rows} rows");
    }
}

#[test]
fn other_blocks_name_the_short_buffer() {
    assert!(detail(check_rms_norm(3, 8, 24, 7, 24), "rms_norm").contains("weight has 7"));
    // add_rms_norm: 3 rows of 8 in each input and output, a weight of 8.
    assert!(check_add_rms_norm(3, 8, (24, 24), 8, (24, 24)).is_ok());
    for (lens, weight, outs, named) in [
        ((23, 24), 8, (24, 24), "a has 23 values, needs 24"),
        ((24, 23), 8, (24, 24), "b has 23"),
        ((24, 24), 7, (24, 24), "weight has 7"),
        ((24, 24), 8, (23, 24), "sum has 23"),
        ((24, 24), 8, (24, 23), "out has 23"),
    ] {
        let message = detail(check_add_rms_norm(3, 8, lens, weight, outs), "add_rms_norm");
        assert!(message.contains(named), "{message}");
    }
    assert!(check_swiglu(3, 4, 24, 12).is_ok());
    assert!(detail(check_swiglu(3, 4, 23, 12), "swiglu").contains("gate_up has 23 values"));
    assert!(detail(check_swiglu(3, 4, 24, 11), "swiglu").contains("out has 11"));
    assert!(detail(check_add(10, 10, 9, 10), "add").contains("b has 9 values, needs 10"));
    assert!(
        detail(
            check_gather_logit_rows(3, 8, &[3], 24, 8),
            "gather_logit_rows"
        )
        .contains("logit row 3")
    );
    assert!(detail(check_lm_head(65, 8, 4, 520, 32, 260), "lm_head").contains("at most 64"));
    assert!(detail(check_lm_head(1, 8, 4, 8, 31, 4), "lm_head").contains("w has 31"));
    assert!(check_gather_logit_rows(3, 8, &[2, 0], 24, 16).is_ok());

    let shape = ModelShape {
        hidden: 16,
        layers: 1,
        heads: 4,
        kv_heads: 2,
        head_dim: 8,
        intermediate: 32,
        vocab: 10,
        max_positions: 64,
    };
    assert!(
        detail(check_attention(&shape, 2, 16, 64, 255, 2, 64), "attention")
            .contains("cache has 255")
    );
    assert!(check_attention(&shape, 2, 16, 64, 256, 2, 64).is_ok());
    // qk_norm_rope_and_store: 2 rows of the fused q/k/v output, 32 + 2 x 16 values a row; the
    // second row's values end at 64 + 48 + 16 = 128.
    const B: &str = "qk_norm_rope_and_store";
    let at = QkvAt::fused(32, 16);
    assert_eq!(
        at,
        QkvAt {
            stride: 64,
            q: 0,
            k: 32,
            v: 48
        }
    );
    let lens = RopeLens {
        qkv: 128,
        norm_weight: 8,
        q_out: 64,
        cache: 256,
        table: 511,
        positions: 2,
    };
    // The table covers the model's 64 positions of 8, whatever the pool's slots.
    assert!(
        detail(check_qk_norm_rope_and_store(&shape, 2, 16, lens, at), B).contains("table has 511")
    );
    let lens = RopeLens { table: 512, ..lens };
    assert!(check_qk_norm_rope_and_store(&shape, 2, 16, lens, at).is_ok());
    for (short, named) in [
        (
            RopeLens { qkv: 127, ..lens },
            "qkv has 127 values, needs 128",
        ),
        (
            RopeLens {
                norm_weight: 7,
                ..lens
            },
            "norm weight has 7",
        ),
        (RopeLens { q_out: 63, ..lens }, "q_out has 63"),
        (RopeLens { cache: 255, ..lens }, "cache has 255"),
    ] {
        let message = detail(check_qk_norm_rope_and_store(&shape, 2, 16, short, at), B);
        assert!(message.contains(named), "{message}");
    }
    // A row narrower than the queries, and values placed one past where they end in the row
    // (they run into the next token's queries), are refused.
    let narrow = QkvAt { stride: 31, ..at };
    assert!(
        detail(check_qk_norm_rope_and_store(&shape, 2, 16, lens, narrow), B)
            .contains("shorter than a row of 32")
    );
    let shifted = QkvAt { v: 49, ..at };
    assert!(
        detail(
            check_qk_norm_rope_and_store(&shape, 2, 16, lens, shifted),
            B
        )
        .contains("runs into the next row")
    );

    // Positions uploaded for another step than the one computed are refused (attention, rope,
    // embed).
    assert!(
        detail(check_attention(&shape, 2, 16, 64, 256, 1, 64), "attention")
            .contains("1 positions on the device for a step of 2 rows")
    );
    let stale = RopeLens {
        positions: 3,
        ..lens
    };
    assert!(
        detail(check_qk_norm_rope_and_store(&shape, 2, 16, stale, at), B).contains("3 positions")
    );
    assert!(detail(check_embed(2, 5, 10, 8, 80, 16), "embed").contains("5 ids"));
    assert!(check_embed(2, 2, 10, 8, 80, 16).is_ok());
}

#[test]
fn rope_table_values() {
    let table = rope_table(1e6, 128, None, 2);
    assert_eq!(table.len(), 2 * 128);
    // Position 0: cos 1, sin 0 for every i.
    for i in 0..64 {
        assert_eq!(table[i], Bf16::from_f32(1.0));
        assert_eq!(table[64 + i], Bf16::from_f32(0.0));
    }
    // Position 1, i = 0: the angle is 1 radian.
    assert_eq!(table[128].to_f32(), 0.5390625);
    assert_eq!(table[128 + 64].to_f32(), 0.83984375);
    // Higher i turn slower: the angle of i = 63 at position 1 is tiny, so cos rounds to 1.
    assert_eq!(table[128 + 63].to_f32(), 1.0);
}

/// The table the kernels read and the float64 reference agree bit for bit (both are BF16
/// values of the same `f32` angles).
#[test]
fn rope_table_equals_the_reference() {
    let ours = rope_table(1e6, 128, None, 40_960);
    let positions = [0usize, 1, 1206, 40_959];
    let want = torclm_reference::ops::rope_table(128, 1e6, &positions);
    for (n, &position) in positions.iter().enumerate() {
        for i in 0..128 {
            let got = f64::from(ours[position * 128 + i].to_f32());
            assert_eq!(
                got.to_bits(),
                want[n * 128 + i].to_bits(),
                "position {position}, index {i}"
            );
        }
    }
}
