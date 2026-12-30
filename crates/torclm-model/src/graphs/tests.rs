//! The graph set's pure parts: keys, the kernel choice, the replay's contract checks.

use torclm_kernels::attention_decode::{max_splits, scratch_len};

use super::*;
use crate::{AttentionP, BatchLayout, GemmInput, PADDING_BLOCKS, RequestId};

const BF16: WeightFormat = WeightFormat::Bf16;

/// The served 8B shape's decode scratch at `positions`: its splits a row.
fn splits_8b(positions: usize) -> usize {
    max_splits(32, scratch_len(32, 128, positions).unwrap())
}

#[test]
fn keys_cover_every_bucket() {
    assert_eq!(splits_8b(40_960), 80);
    assert_eq!(splits_8b(131_072), 256);
    assert_eq!(
        DecodeGraphs::split_buckets(80),
        [1, 2, 4, 8, 16, 32, 64, 80]
    );
    assert_eq!(DecodeGraphs::split_buckets(256).len(), 9);
    assert_eq!(DecodeGraphs::split_buckets(1), [1]);
    let keys = DecodeGraphs::keys(8, 2048, 80, BF16);
    // The row buckets 1, 2, 4, 8 and the verify bucket 16 (0.7.0), each with 8 split buckets.
    assert_eq!(keys.len(), 40);
    assert_eq!(DecodeGraphs::keys(8, 2048, 256, BF16).len(), 45);
    assert_eq!(DecodeGraphs::keys(32, 2048, 80, BF16).len(), 48);
    // Every decode step of up to 8 rows at any context up to 40,960 has its key in the set.
    for rows in 1..=8 {
        for end in [1, 511, 512, 513, 1024, 1025, 32_768, 32_769, 40_960] {
            let batch = decode_batch(rows, end - 1);
            let key = DecodeGraphs::key_of(&batch, 8, 2048, 80, BF16).unwrap();
            assert!(keys.contains(&key), "{rows} rows to {end}: {key:?}");
            assert_eq!(key.rows, rows.next_power_of_two());
        }
    }
    // A verify step (0.7.0): 1 to 16 rows of one request at consecutive positions, all logit
    // rows, replays the next power of two, above `max_running` too.
    for rows in 1..=16 {
        let key = DecodeGraphs::key_of(&verify_batch(rows, 100), 8, 2048, 80, BF16).unwrap();
        assert!(keys.contains(&key), "{rows} verify rows: {key:?}");
        assert_eq!(key.rows, rows.next_power_of_two());
    }
    assert_eq!(crate::step_bucket(17, 1, 8, 2048), None);
    // One running request: no room for the padding request's table, so only the exact powers of
    // two of `max_running` replay (here 1), and no verify bucket is captured.
    assert_eq!(DecodeGraphs::keys(1, 2048, 80, BF16).len(), 8);
    assert_eq!(
        DecodeGraphs::key_of(&verify_batch(3, 100), 1, 2048, 80, BF16),
        None
    );
    // Steps of fewer rows than a bucket: the bucket is not captured, the step runs eager.
    assert!(
        DecodeGraphs::keys(8, 12, 80, BF16)
            .iter()
            .all(|k| k.rows <= 8)
    );
    assert_eq!(
        DecodeGraphs::key_of(&verify_batch(12, 100), 8, 12, 80, BF16),
        None
    );
    // Past the top bucket, a prompt row, or a context the scratch cannot hold: eager.
    assert_eq!(
        DecodeGraphs::key_of(&decode_batch(9, 10), 8, 2048, 80, BF16),
        None
    );
    assert_eq!(
        DecodeGraphs::key_of(&decode_batch(2, 40_960), 8, 2048, 80, BF16),
        None
    );
    let mut prompt = decode_batch(2, 10).rows().to_vec();
    prompt[0].kind = RowKind::Prompt;
    let tables = tables_of(&prompt);
    let prompt = StepBatch::with_tables(prompt, vec![1], tables).unwrap();
    assert_eq!(DecodeGraphs::key_of(&prompt, 8, 2048, 80, BF16), None);
    // The grid at the edges of a split: 512 positions take 1 split, 513 take 2.
    let key =
        |end: usize| DecodeGraphs::key_of(&decode_batch(1, end - 1), 8, 2048, 80, BF16).unwrap();
    assert_eq!(
        (key(511).splits, key(512).splits, key(513).splits),
        (1, 1, 2)
    );
    assert_eq!((key(32_768).splits, key(32_769).splits), (64, 80));
}

/// A graph captured over one weight format is never replayed over another: the key names it, the
/// same step under another format has another key, and a set's keys all carry its format.
#[test]
fn graph_key_names_weight_format() {
    let formats = [
        WeightFormat::Bf16,
        WeightFormat::Fp8Block128,
        WeightFormat::Fp8PerTensor,
        WeightFormat::Nvfp4,
    ];
    let batch = decode_batch(3, 700);
    let keys: Vec<GraphKey> = formats
        .iter()
        .map(|&f| DecodeGraphs::key_of(&batch, 8, 2048, 80, f).unwrap())
        .collect();
    for (i, (key, &format)) in keys.iter().zip(&formats).enumerate() {
        assert_eq!(key.weights, format);
        assert_eq!((key.rows, key.splits), (4, 2));
        for other in &keys[i + 1..] {
            assert_ne!(key, other);
        }
        let set = DecodeGraphs::keys(8, 2048, 80, format);
        assert!(set.contains(key) && set.iter().all(|k| k.weights == format));
    }
    assert!(!DecodeGraphs::keys(8, 2048, 80, WeightFormat::Nvfp4).contains(&keys[0]));
}

#[test]
fn graph_key_names_the_kernel_choice() {
    let base = KernelChoice {
        route: LinearRoute::default(),
        precision: PrecisionConfig::default(),
        pdl: true,
    };
    let others = [
        KernelChoice {
            route: LinearRoute::MmaAlways,
            ..base
        },
        KernelChoice { pdl: false, ..base },
        KernelChoice {
            precision: PrecisionConfig {
                kv: KvDtype::Fp8E4m3,
                ..base.precision
            },
            ..base
        },
        KernelChoice {
            precision: PrecisionConfig {
                gemm_a: GemmInput::Fp8 { keep_bf16: None },
                ..base.precision
            },
            ..base
        },
        KernelChoice {
            precision: PrecisionConfig {
                attention_p: AttentionP::F32,
                ..base.precision
            },
            ..base
        },
    ];
    for other in others {
        assert_ne!(other, base, "{other:?} is another set of graphs");
    }
    assert_eq!(base, KernelChoice { ..base });
}

#[test]
fn graph_key_names_route() {
    // 0.7.0 V4: graphs captured with decode rows on the tc kernel never replay under 0.6.0's GEMV
    // route (`--exact`), the reproducible GEMM route, or a tc route over other formats.
    use torclm_kernels::registry::TcFormats;
    let tc = KernelChoice {
        route: LinearRoute::default(),
        precision: PrecisionConfig::default(),
        pdl: true,
    };
    assert_eq!(
        tc.route,
        LinearRoute::TcForDecodeRows {
            formats: TcFormats::ALL
        }
    );
    let routes = [
        LinearRoute::GemvForSmallBatches,
        LinearRoute::MmaAlways,
        LinearRoute::TcForDecodeRows {
            formats: TcFormats::NONE,
        },
        LinearRoute::TcForDecodeRows {
            formats: TcFormats::NVFP4,
        },
        // W4A4's route (0.8.0 W3) never shares graphs with W4A16's.
        LinearRoute::TcForDecodeRows {
            formats: TcFormats::NVFP4.union(TcFormats::W4A4),
        },
    ];
    assert_ne!(routes[3], routes[4]);
    for route in routes {
        assert_ne!(KernelChoice { route, ..tc }, tc, "{route:?}");
    }
    // The session's choice follows the precision: `--exact` is the GEMV route.
    assert_eq!(
        PrecisionConfig::EXACT.route(false, crate::WeightFormat::Bf16),
        LinearRoute::GemvForSmallBatches
    );
    // Nothing on is an FP8 opt-in configuration (0.7.0 V9): its tc route names NVFP4 only; for
    // BF16 weights it is the default, whose route names every tc format (V12).
    assert_eq!(
        PrecisionConfig::default().route(false, crate::WeightFormat::Fp8Block128),
        LinearRoute::TcForDecodeRows {
            formats: TcFormats::NVFP4
        }
    );
    assert_eq!(
        PrecisionConfig::default().route(false, crate::WeightFormat::Bf16),
        LinearRoute::TcForDecodeRows {
            formats: TcFormats::ALL
        }
    );
}

#[test]
fn replay_refuses_a_contract_breaking_batch() {
    let limits = ReplayLimits {
        max_model_len: 4096,
        kernel_capacity: (160 + PADDING_BLOCKS) * 16,
        max_splits: 80,
        vocab: 1000,
        step_rows: 64,
    };
    let key = GraphKey {
        rows: 4,
        splits: 2,
        weights: BF16,
    };
    let batch = decode_batch(4, 600);
    let good = BatchLayout::of(&batch, 160 * 16, 256).unwrap();
    let logits = [0, 1, 2, 3];
    check_replay(&good, &logits, key, &limits).unwrap();
    let refusal = |layout: &BatchLayout, logits: &[usize], key: GraphKey| {
        check_replay(layout, logits, key, &limits)
            .unwrap_err()
            .to_string()
    };
    // A position at the context cap.
    let mut at_cap = good.clone();
    at_cap.positions[1] = 4096;
    assert!(refusal(&at_cap, &logits, key).contains("position 4096"));
    // A slot twice.
    let mut twice = good.clone();
    twice.slots[2] = twice.slots[0];
    assert!(refusal(&twice, &logits, key).contains("also the slot of row 0"));
    // A slot at the kernels' bound.
    let mut outside = good.clone();
    outside.slots[3] = limits.kernel_capacity as u32;
    assert!(refusal(&outside, &logits, key).contains("slot capacity"));
    // A context the key's grid does not cover: 601 positions need 2 splits, not 1.
    assert!(
        refusal(
            &good,
            &logits,
            GraphKey {
                rows: 4,
                splits: 1,
                weights: BF16
            }
        )
        .contains("a grid of 1")
    );
    // Not the key's rows; a logit row outside the batch; a table entry outside the pool.
    assert!(
        refusal(
            &good,
            &logits,
            GraphKey {
                rows: 8,
                splits: 2,
                weights: BF16
            }
        )
        .contains("4 rows")
    );
    assert!(refusal(&good, &[0, 4], key).contains("logit row 4"));
    let mut table = good.clone();
    table.tables[0] = (limits.kernel_capacity / 16) as u32;
    assert!(refusal(&table, &logits, key).contains("not a block"));
}

/// `rows` decode rows of one request each, the last at `position` (the others 3 apart below
/// it), on tables of their own blocks.
fn decode_batch(rows: usize, position: usize) -> StepBatch {
    let all: Vec<Row> = (0..rows)
        .map(|r| Row {
            request: RequestId(r as u64),
            position: position.saturating_sub(3 * r) as u32,
            token: 7,
            kind: RowKind::Decode,
        })
        .collect();
    let tables = tables_of(&all);
    StepBatch::with_tables(all, (0..rows).collect(), tables).unwrap()
}

/// `rows` decode rows of request 0 at positions `first..`, every one a logit row: a verify step.
fn verify_batch(rows: usize, first: usize) -> StepBatch {
    let all: Vec<Row> = (0..rows)
        .map(|r| Row {
            request: RequestId(0),
            position: (first + r) as u32,
            token: 7,
            kind: RowKind::Decode,
        })
        .collect();
    let blocks = ((first + rows).div_ceil(16)) as u32;
    let table = SeqBlocks {
        request: RequestId(0),
        blocks: (0..blocks).collect(),
    };
    StepBatch::with_tables(all, (0..rows).collect(), vec![table]).unwrap()
}

/// A table for each row's request: blocks of its own, numbered after the earlier tables'.
fn tables_of(rows: &[Row]) -> Vec<SeqBlocks> {
    let mut next = 0u32;
    rows.iter()
        .map(|r| {
            let blocks = r.position / 16 + 1;
            let table = SeqBlocks {
                request: r.request,
                blocks: (next..next + blocks).collect(),
            };
            next += blocks;
            table
        })
        .collect()
}
