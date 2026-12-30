//! Block shape checks and the RoPE table, on the CPU.

use torclm_kernels::Bf16;
use torclm_kernels::qk_norm_rope::QkvAt;
use torclm_kernels::registry::LinearRoute;
use torclm_model::blocks::{
    LinearFormat, LinearKernel, LinearLaunch, RopeLens, check_add, check_add_rms_norm,
    check_attention, check_embed, check_gather_logit_rows, check_linear, check_lm_head,
    check_qk_norm_rope_and_store, check_rms_norm, check_swiglu, linear_kernel, linear_launch,
};
use torclm_model::rope::rope_table;
use torclm_model::{ModelError, ModelShape};

/// A served shape (`o_proj` of Qwen3-8B, `[4096][4096]`), which the tc kernel takes.
const S: (usize, usize) = (4096, 4096);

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
            linear_launch(rows, S, route, LinearFormat::Bf16, false).kernel_name(),
            bf16,
            "{at}"
        );
        assert_eq!(
            linear_launch(rows, S, route, LinearFormat::Fp8, false).kernel_name(),
            fp8,
            "{at}"
        );
    }
}

/// NVFP4 weights (0.6.0 N5, N6) take their own kernel of the same route: the NVFP4 GEMV for one
/// row, the NVFP4 `gemv_rows` for 2 to 16, the NVFP4 GEMM above (and for every row count under
/// the reproducible route). With FP4 activations asked for (W4A4, `gemm_a=fp4`), the GEMM steps
/// take `gemm_w4a4` and the GEMV steps keep BF16 activations (W4A16): a decode step of up to 16
/// rows runs the same kernels in both modes, so its rows get the same bits (review focus 3, the
/// part the route decides).
#[test]
fn linear_launch_nvfp4_follows_the_route() {
    use LinearRoute::{GemvForSmallBatches, MmaAlways};
    for rows in (0..=64).chain([1024, 4096, 65_536]) {
        for route in [GemvForSmallBatches, MmaAlways] {
            let (w4a16, w4a4) = match linear_kernel(rows, route) {
                LinearKernel::Gemv => ("gemv_nvfp4_reference", "gemv_nvfp4_reference"),
                LinearKernel::GemvRows => ("gemv_nvfp4_rows", "gemv_nvfp4_rows"),
                LinearKernel::Mma => ("gemm_mma_nvfp4", "gemm_w4a4"),
                LinearKernel::Tc => unreachable!("not on these routes"),
            };
            let at = format!("{rows} rows, {route:?}");
            let got = linear_launch(rows, S, route, LinearFormat::Nvfp4, false).kernel_name();
            assert_eq!(got, w4a16, "{at}, W4A16");
            let got = linear_launch(rows, S, route, LinearFormat::Nvfp4, true).kernel_name();
            assert_eq!(got, w4a4, "{at}, W4A4");
            if route == GemvForSmallBatches && (1..=16).contains(&rows) {
                assert_eq!(got, w4a16, "{at}: a decode step is W4A16 in both modes");
            }
            // FP4 activations never reach BF16 or FP8 weights' kernels.
            for format in [LinearFormat::Bf16, LinearFormat::Fp8] {
                assert_ne!(
                    linear_launch(rows, S, route, format, true),
                    LinearLaunch::GemmW4a4
                );
            }
        }
    }
}

/// Review Focus 5 (0.4.0 K6): FP8 activations follow the route, never the row count. On FP8
/// weights with W8A8 asked for, every row count the GEMM route takes is W8A8 under both routes
/// (the reproducible mode's single rows included), and no GEMV step is; without the request, or
/// on BF16 weights, nothing is.
#[test]
fn linear_launch_w8a8_follows_the_route() {
    use LinearLaunch::{GemmMmaFp8, GemmW8a8};
    use LinearRoute::{GemvForSmallBatches, MmaAlways};
    let rows = (0..=64).chain([127, 128, 129, 1024, 2048, 4095, 4096, 4097, 65_536]);
    let mut w8a8 = 0;
    for rows in rows {
        for route in [GemvForSmallBatches, MmaAlways] {
            let at = format!("{rows} rows, {route:?}");
            let mma = linear_kernel(rows, route) == LinearKernel::Mma;
            let launch = linear_launch(rows, S, route, LinearFormat::Fp8, true);
            assert_eq!(launch == GemmW8a8, mma, "{at}: {launch:?}");
            if !mma {
                assert!(launch.kernel_name().starts_with("gemv"), "{at}: {launch:?}");
            }
            w8a8 += usize::from(launch == GemmW8a8);
            // Not asked for: W8A16 on the same route.
            let w8a16 = linear_launch(rows, S, route, LinearFormat::Fp8, false);
            assert_ne!(w8a16, GemmW8a8, "{at}");
            assert_eq!(w8a16 == GemmMmaFp8, mma, "{at}");
            // BF16 weights never take it, asked for or not.
            assert_ne!(
                linear_launch(rows, S, route, LinearFormat::Bf16, true),
                GemmW8a8,
                "{at}"
            );
        }
    }
    // Every row count under the reproducible route, rows 0 and 17.. under the default one.
    assert_eq!(w8a8, 74 + 1 + (74 - 17), "W8A8 launches counted");
    assert_eq!(
        linear_launch(1, S, MmaAlways, LinearFormat::Fp8, true),
        GemmW8a8
    );
    assert_eq!(
        linear_launch(16, S, MmaAlways, LinearFormat::Fp8, true),
        GemmW8a8
    );
    assert_eq!(
        linear_launch(17, S, GemvForSmallBatches, LinearFormat::Fp8, true),
        GemmW8a8
    );
    assert_eq!(
        linear_launch(16, S, GemvForSmallBatches, LinearFormat::Fp8, true).kernel_name(),
        "gemv_fp8_rows"
    );
    assert_eq!(
        linear_launch(1, S, GemvForSmallBatches, LinearFormat::Fp8, true).kernel_name(),
        "gemv_fp8_reference"
    );
}

#[test]
fn linear_routes_decode_batches_to_the_gemv_unless_reproducible() {
    use LinearKernel::{Gemv, GemvRows, Mma};
    use LinearRoute::{GemvForSmallBatches, MmaAlways};
    assert_ne!(LinearRoute::default(), GemvForSmallBatches);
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

/// 0.7.0 V4 and V9: the launch table, route × rows × format × shape. The default route sends 1 to
/// 16 rows of an NVFP4 or FP8 projection the tc kernel takes to `gemv_tc_nvfp4` or `gemv_tc_fp8`
/// (W4A16 or W8A16, with or without quantized activations asked for: those stay on the GEMM
/// route), shapes it refuses and BF16 (no tc kernel yet) to 0.6.0's GEMV, more rows to the GEMM; `--exact`'s route (`GemvForSmallBatches`) and the reproducible
/// one launch what 0.6.0 launched, for every format.
#[test]
fn linear_launch_table() {
    use LinearFormat::{Bf16, Fp8, Nvfp4};
    use LinearRoute::{GemvForSmallBatches, MmaAlways};
    use torclm_kernels::registry::TcFormats;
    let tc = LinearRoute::default();
    assert_eq!(
        tc,
        LinearRoute::TcForDecodeRows {
            formats: TcFormats::ALL
        }
    );
    assert!(TcFormats::ALL.contains(TcFormats::NVFP4) && TcFormats::ALL.contains(TcFormats::FP8));
    assert_eq!(tc.as_str(), "tc (nvfp4, fp8)");
    let w4a4 = LinearRoute::TcForDecodeRows {
        formats: TcFormats::NVFP4.union(TcFormats::W4A4),
    };
    assert_eq!(w4a4.as_str(), "tc (nvfp4, w4a4)");
    assert!(!TcFormats::ALL.contains(TcFormats::W4A4));
    // The fused qkv (6,144 × 4,096), o (4,096 × 4,096), fused gate_up (24,576 × 4,096) and down
    // (4,096 × 12,288) of Qwen3-8B, then shapes the tc kernel refuses: `k` under 1,024 or not a
    // multiple of 128, `n` not a multiple of 16.
    let served = [(6144, 4096), (4096, 4096), (24_576, 4096), (4096, 12_288)];
    let refused = [(4096, 896), (4096, 4160), (4104, 4096)];
    let name =
        |rows, shape, route, format, q| linear_launch(rows, shape, route, format, q).kernel_name();
    for q in [false, true] {
        for rows in 1..=16 {
            let gemv_nvfp4 = if rows == 1 {
                "gemv_nvfp4_reference"
            } else {
                "gemv_nvfp4_rows"
            };
            let gemv_bf16 = if rows == 1 {
                "gemv_reference"
            } else {
                "gemv_rows"
            };
            let gemv_fp8 = if rows == 1 {
                "gemv_fp8_reference"
            } else {
                "gemv_fp8_rows"
            };
            for shape in served {
                let at = format!("{rows} rows, {shape:?}, quantized {q}");
                // The default route names NVFP4, not W4A4: quantized NVFP4 decode rows (never
                // asked for there) keep the GEMV; W4A4's route sends both to the tc kernel
                // (0.8.0 W3).
                let default_nvfp4 = if q { gemv_nvfp4 } else { "gemv_tc_nvfp4" };
                assert_eq!(name(rows, shape, tc, Nvfp4, q), default_nvfp4, "{at}");
                assert_eq!(name(rows, shape, w4a4, Nvfp4, q), "gemv_tc_nvfp4", "{at}");
                assert_eq!(name(rows, shape, w4a4, Fp8, q), gemv_fp8, "{at}");
                assert_eq!(name(rows, shape, w4a4, Bf16, q), gemv_bf16, "{at}");
                // `--exact`: 0.6.0's GEMV.
                assert_eq!(
                    name(rows, shape, GemvForSmallBatches, Nvfp4, q),
                    gemv_nvfp4,
                    "{at}"
                );
                assert_eq!(name(rows, shape, tc, Fp8, q), "gemv_tc_fp8", "{at}");
                assert_eq!(
                    name(rows, shape, GemvForSmallBatches, Fp8, q),
                    gemv_fp8,
                    "{at}"
                );
                // No tc kernel for BF16 (`lm_head` included) yet: its GEMV.
                assert_eq!(name(rows, shape, tc, Bf16, q), gemv_bf16, "{at}");
                // A tc route naming no format is the GEMV route; one naming the other format
                // only sends this one to its GEMV.
                let none = LinearRoute::TcForDecodeRows {
                    formats: TcFormats::NONE,
                };
                assert_eq!(name(rows, shape, none, Nvfp4, q), gemv_nvfp4, "{at}");
                assert_eq!(name(rows, shape, none, Fp8, q), gemv_fp8, "{at}");
                let nvfp4_only = LinearRoute::TcForDecodeRows {
                    formats: TcFormats::NVFP4,
                };
                assert_eq!(name(rows, shape, nvfp4_only, Fp8, q), gemv_fp8, "{at}");
                let fp8_only = LinearRoute::TcForDecodeRows {
                    formats: TcFormats::FP8,
                };
                assert_eq!(name(rows, shape, fp8_only, Nvfp4, q), gemv_nvfp4, "{at}");
                // Reproducible: the GEMM.
                let gemm = if q { "gemm_w4a4" } else { "gemm_mma_nvfp4" };
                assert_eq!(name(rows, shape, MmaAlways, Nvfp4, q), gemm, "{at}");
            }
            for shape in refused {
                let at = format!("{rows} rows, {shape:?}");
                assert_eq!(
                    name(rows, shape, tc, Nvfp4, q),
                    gemv_nvfp4,
                    "{at}: falls back"
                );
                assert_eq!(
                    name(rows, shape, w4a4, Nvfp4, q),
                    gemv_nvfp4,
                    "{at}: falls back"
                );
            }
            // FP8 also needs `n` a multiple of 128 (its scale grid): 4,112 rows fall back.
            for shape in [(4096, 896), (4096, 4160), (4112, 4096)] {
                let at = format!("{rows} rows, {shape:?}");
                assert_eq!(name(rows, shape, tc, Fp8, q), gemv_fp8, "{at}: falls back");
            }
            // `lm_head` (151,936 × 4,096, BF16) stays on the BF16 GEMV.
            assert_eq!(name(rows, (151_936, 4096), tc, Bf16, false), gemv_bf16);
        }
        // Prompt rows: the GEMM, on every route.
        for rows in [17, 64, 1143, 4096] {
            for route in [tc, w4a4, GemvForSmallBatches, MmaAlways] {
                let gemm = if q { "gemm_w4a4" } else { "gemm_mma_nvfp4" };
                assert_eq!(
                    name(rows, S, route, Nvfp4, q),
                    gemm,
                    "{rows} rows, {route:?}"
                );
            }
        }
    }
    // The route's kernel and the padding rule: 1 to 16 rows are one kernel class under tc.
    for rows in 1..=16 {
        assert_eq!(linear_kernel(rows, tc), LinearKernel::Tc);
    }
    assert_eq!(linear_kernel(17, tc), LinearKernel::Mma);
    assert_eq!(linear_kernel(0, tc), LinearKernel::Mma);
}

/// 0.7.0 V9 fix round 1 and V12: FP8 decode rows take the tc kernel only in an FP8 checkpoint's
/// own default configuration (what `auto` chooses for its weights), the one whose references
/// were made on that order. Every other configuration sends NVFP4 decode rows to the tc kernel
/// and FP8 ones to the GEMV: FP8's opt-ins and the other FP8 format's default (NVIDIA all-FP8
/// with an FP8 KV cache; Qwen with `qkv` kept, the two combinations V9 parked to V12). BF16
/// projections and `lm_head` stay on the GEMV everywhere (no BF16 tc kernel in 0.7.0).
#[test]
fn configurations_route_their_decode_rows() {
    use WeightFormat::{
        Bf16 as WBf16, Fp8Block128 as Qwen, Fp8PerTensor as Nvidia, Nvfp4 as WNvfp4,
    };
    use torclm_kernels::registry::{AttentionP, GemmInput, Projection, TcFormats};
    use torclm_model::{KvDtype, PrecisionConfig, WeightFormat};
    let shape = (4096, 4096);
    let head = (151_936, 4096);
    let cfg = |kv, gemm_a| PrecisionConfig {
        attention_p: AttentionP::Bf16,
        kv,
        gemm_a,
    };
    let a8 = GemmInput::Fp8 { keep_bf16: None };
    let a8xqkv = GemmInput::Fp8 {
        keep_bf16: Some(Projection::Qkv),
    };
    let (kv8, kv16, b) = (KvDtype::Fp8E4m3, KvDtype::Bf16, GemmInput::Bf16);
    for (name, weights, precision, all_tc) in [
        ("Qwen FP8 auto (kv8a8)", Qwen, cfg(kv8, a8), true),
        (
            "NVIDIA FP8 auto (kv8a8xqkv)",
            Nvidia,
            cfg(kv8, a8xqkv),
            true,
        ),
        ("NVFP4 auto (kv8)", WNvfp4, cfg(kv8, b), true),
        ("BF16 auto (nothing on)", WBf16, cfg(kv16, b), true),
        // V9's parked combinations: the other FP8 format's default.
        ("NVIDIA FP8 kv8a8 (all FP8)", Nvidia, cfg(kv8, a8), false),
        ("Qwen FP8 kv8a8xqkv", Qwen, cfg(kv8, a8xqkv), false),
        ("Qwen FP8 kv8", Qwen, cfg(kv8, b), false),
        ("Qwen FP8 a8", Qwen, cfg(kv16, a8), false),
        ("Qwen FP8 a8xqkv", Qwen, cfg(kv16, a8xqkv), false),
        ("Qwen FP8 nothing on", Qwen, cfg(kv16, b), false),
        ("NVIDIA FP8 kv8", Nvidia, cfg(kv8, b), false),
        ("NVIDIA FP8 nothing on", Nvidia, cfg(kv16, b), false),
        ("BF16 kv8", WBf16, cfg(kv8, b), false),
        ("NVFP4 nothing on", WNvfp4, cfg(kv16, b), false),
    ] {
        let route = precision.route(false, weights);
        let launch = |shape, format| linear_launch(1, shape, route, format, false).kernel_name();
        let fp8 = if all_tc {
            "gemv_tc_fp8"
        } else {
            "gemv_fp8_reference"
        };
        let bf16 = "gemv_reference";
        assert_eq!(precision.is_default_for(weights), all_tc, "{name}");
        assert_eq!(launch(shape, LinearFormat::Fp8), fp8, "{name}");
        assert_eq!(launch(shape, LinearFormat::Bf16), bf16, "{name}");
        assert_eq!(launch(head, LinearFormat::Bf16), bf16, "{name}: lm_head");
        assert_eq!(
            launch(shape, LinearFormat::Nvfp4),
            "gemv_tc_nvfp4",
            "{name}"
        );
        let formats = if all_tc {
            TcFormats::ALL
        } else {
            TcFormats::NVFP4
        };
        assert_eq!(route, LinearRoute::TcForDecodeRows { formats }, "{name}");
        assert_eq!(
            precision.route(true, weights),
            LinearRoute::MmaAlways,
            "{name}"
        );
    }
    // W4A4 (`--gemm-a fp4`, NVFP4 only): decode rows on the tc kernel, BF16 activations, both
    // for quantized projections and any the configuration keeps unquantized; prompt rows on
    // `gemm_w4a4` (0.8.0 W3). Reproducible: the GEMM.
    let a4 = cfg(kv8, GemmInput::Fp4);
    let route = a4.route(false, WNvfp4);
    assert_eq!(
        route,
        LinearRoute::TcForDecodeRows {
            formats: TcFormats::NVFP4.union(TcFormats::W4A4)
        }
    );
    assert_eq!(
        WNvfp4.decode_rows_line(route),
        "decode rows: tc (nvfp4, w4a4)"
    );
    for rows in 1..=16 {
        for q in [true, false] {
            assert_eq!(
                linear_launch(rows, shape, route, LinearFormat::Nvfp4, q).kernel_name(),
                "gemv_tc_nvfp4"
            );
        }
        assert_eq!(
            linear_launch(rows, head, route, LinearFormat::Bf16, false).kernel_name(),
            if rows == 1 {
                "gemv_reference"
            } else {
                "gemv_rows"
            }
        );
    }
    assert_eq!(
        linear_launch(17, shape, route, LinearFormat::Nvfp4, true).kernel_name(),
        "gemm_w4a4"
    );
    assert_eq!(a4.route(true, WNvfp4), LinearRoute::MmaAlways);
    // `--exact`: 0.6.0's GEMV for every format, `lm_head` included, whatever the weights.
    for weights in [WBf16, Qwen, Nvidia, WNvfp4] {
        let route = PrecisionConfig::EXACT.route(false, weights);
        assert_eq!(route, LinearRoute::GemvForSmallBatches);
        assert_eq!(
            linear_launch(1, head, route, LinearFormat::Bf16, false).kernel_name(),
            "gemv_reference"
        );
    }
}
