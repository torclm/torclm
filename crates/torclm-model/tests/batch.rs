//! The step batch refuses what a step must not compute, on the CPU, before any launch.

use torclm_kernels::attention_decode::{check_decode_grid, split_bucket};
use torclm_kernels::registry::LinearRoute;
use torclm_model::blocks::linear_kernel;
use torclm_model::{
    BatchError, BatchLayout, MAX_LOGIT_ROWS, ModelError, PADDING_BLOCKS, PADDING_REQUEST,
    PaddingBlocks, ROW_BUCKETS, RequestId, Row, RowKind, SeqBlocks, StepBatch, StepGeometry,
    StepInputs, Tables, pad_decode_batch, row_bucket, row_buckets,
};

fn row(request: u64, position: u32, token: u32) -> Row {
    Row {
        request: RequestId(request),
        position,
        token,
        kind: RowKind::Prompt,
    }
}

fn prompt(tokens: &[u32]) -> Vec<Row> {
    tokens
        .iter()
        .enumerate()
        .map(|(i, &t)| row(1, i as u32, t))
        .collect()
}

#[test]
fn step_batch_validates() {
    assert_eq!(StepBatch::new(vec![], vec![]), Err(BatchError::Empty));

    assert_eq!(
        StepBatch::new(prompt(&[5, 6, 7]), vec![3]),
        Err(BatchError::LogitRowOutOfRange { row: 3, rows: 3 })
    );

    let many = prompt(&vec![1; 70]);
    assert_eq!(
        StepBatch::new(many.clone(), (0..65).collect()),
        Err(BatchError::TooManyLogitRows { found: 65, max: 64 })
    );
    assert!(StepBatch::new(many, (0..MAX_LOGIT_ROWS).collect()).is_ok());

    assert_eq!(
        StepBatch::new(vec![row(1, 0, 5), row(2, 1, 6)], vec![]),
        Err(BatchError::MixedRequests)
    );

    let gap = vec![row(1, 0, 5), row(1, 1, 6), row(1, 3, 7)];
    assert_eq!(
        StepBatch::new(gap, vec![]),
        Err(BatchError::PositionGap {
            row: 2,
            expected: 2,
            found: 3
        })
    );
    // The same position twice is a gap too: RoPE would write one cache slot from two rows.
    let twice = vec![row(1, 4, 5), row(1, 4, 6)];
    assert!(matches!(
        StepBatch::new(twice, vec![]),
        Err(BatchError::PositionGap { row: 1, .. })
    ));

    // One decode row at a late position is a valid batch of its own.
    let decode = StepBatch::new(vec![row(9, 4095, 42)], vec![0]).unwrap();
    assert_eq!(decode.logit_rows(), &[0]);
    assert_eq!(decode.check_fits(4096), Ok(()));

    let past = StepBatch::new(vec![row(9, 4096, 42)], vec![0]).unwrap();
    assert_eq!(
        past.check_fits(4096),
        Err(BatchError::PastContext {
            position: 4096,
            capacity: 4096
        })
    );

    let damaged = StepBatch::new(prompt(&[151_936]), vec![0]).unwrap();
    assert_eq!(
        damaged.check_tokens(151_936),
        Err(BatchError::TokenOutOfRange {
            row: 0,
            token: 151_936,
            vocab: 151_936
        })
    );
    assert_eq!(
        StepBatch::new(prompt(&[151_935]), vec![0])
            .unwrap()
            .check_tokens(151_936),
        Ok(())
    );
}

#[test]
fn positions_at_the_end_of_the_range_do_not_wrap() {
    let rows = vec![row(1, u32::MAX, 1), row(1, 0, 2)];
    assert_eq!(
        StepBatch::new(rows, vec![]),
        Err(BatchError::PositionGap {
            row: 1,
            expected: u64::from(u32::MAX) + 1,
            found: 0
        })
    );
}

#[test]
fn logit_row_twice_is_refused() {
    assert_eq!(
        StepBatch::new(prompt(&[5, 6, 7]), vec![1, 1]),
        Err(BatchError::DuplicateLogitRow { row: 1 })
    );
    assert_eq!(
        StepBatch::new(prompt(&[5, 6, 7]), vec![2, 0, 2]),
        Err(BatchError::DuplicateLogitRow { row: 2 })
    );
    assert!(StepBatch::new(prompt(&[5, 6, 7]), vec![2, 0, 1]).is_ok());
}

fn kind(request: u64, position: u32, kind: RowKind) -> Row {
    Row {
        kind,
        ..row(request, position, 7)
    }
}

fn table(request: u64, blocks: &[u32]) -> SeqBlocks {
    SeqBlocks {
        request: RequestId(request),
        blocks: blocks.to_vec(),
    }
}

#[test]
fn with_tables_validates() {
    let ok_rows = || vec![row(1, 0, 5), row(1, 1, 6), row(2, 16, 7)];
    let ok_tables = || vec![table(1, &[3]), table(2, &[0, 1])];
    let batch = StepBatch::with_tables(ok_rows(), vec![1, 2], ok_tables()).unwrap();
    assert_eq!(batch.tables(), &Tables::Explicit(ok_tables()));
    assert_eq!(batch.rows().len(), 3);

    // The checks `new` makes: empty, logit rows.
    assert_eq!(
        StepBatch::with_tables(vec![], vec![], vec![]),
        Err(BatchError::Empty)
    );
    assert_eq!(
        StepBatch::with_tables(ok_rows(), vec![3], ok_tables()),
        Err(BatchError::LogitRowOutOfRange { row: 3, rows: 3 })
    );
    assert_eq!(
        StepBatch::with_tables(ok_rows(), vec![2, 2], ok_tables()),
        Err(BatchError::DuplicateLogitRow { row: 2 })
    );
    assert_eq!(
        StepBatch::with_tables(ok_rows(), (0..65).collect(), ok_tables()),
        Err(BatchError::TooManyLogitRows { found: 65, max: 64 })
    );

    // A request's rows must be next to each other.
    let split = vec![row(1, 0, 5), row(2, 0, 6), row(1, 1, 7)];
    assert_eq!(
        StepBatch::with_tables(split, vec![], vec![table(1, &[0]), table(2, &[1])]),
        Err(BatchError::SplitRequest {
            request: RequestId(1)
        })
    );
    // Consecutive positions, per request.
    let gap = vec![row(1, 0, 5), row(1, 2, 6)];
    assert_eq!(
        StepBatch::with_tables(gap, vec![], vec![table(1, &[0])]),
        Err(BatchError::PositionGap {
            row: 1,
            expected: 1,
            found: 2
        })
    );
    // A prompt row after a decode row.
    let backwards = vec![kind(1, 0, RowKind::Decode), kind(1, 1, RowKind::Prompt)];
    assert_eq!(
        StepBatch::with_tables(backwards, vec![], vec![table(1, &[0])]),
        Err(BatchError::PromptAfterDecode { row: 1 })
    );
    // One table per request present.
    assert_eq!(
        StepBatch::with_tables(ok_rows(), vec![], vec![table(1, &[3])]),
        Err(BatchError::MissingTable {
            request: RequestId(2)
        })
    );
    let extra = vec![table(1, &[3]), table(2, &[0, 1]), table(9, &[5])];
    assert_eq!(
        StepBatch::with_tables(ok_rows(), vec![], extra),
        Err(BatchError::ExtraTable {
            request: RequestId(9)
        })
    );
    let twice = vec![table(1, &[3]), table(1, &[4]), table(2, &[0, 1])];
    assert_eq!(
        StepBatch::with_tables(ok_rows(), vec![], twice),
        Err(BatchError::ExtraTable {
            request: RequestId(1)
        })
    );
    // A block written in this step (here by both requests) in two tables.
    assert_eq!(
        StepBatch::with_tables(ok_rows(), vec![], vec![table(1, &[1]), table(2, &[0, 1])]),
        Err(BatchError::SharedBlock { block: 1 })
    );
    // A position the table does not cover.
    assert_eq!(
        StepBatch::with_tables(ok_rows(), vec![], vec![table(1, &[3]), table(2, &[0])]),
        Err(BatchError::PastTable {
            row: 2,
            position: 16,
            table_tokens: 16
        })
    );
}

#[test]
fn a_shared_block_is_read_only() {
    // Requests 1 and 2 share block 4 (positions 0-15, a cached prefix) and write their own
    // blocks after it: accepted.
    let rows = || vec![row(1, 16, 5), row(1, 17, 6), row(2, 20, 7)];
    let shared = vec![table(1, &[4, 8]), table(2, &[4, 9])];
    assert!(StepBatch::with_tables(rows(), vec![1, 2], shared).is_ok());
    // Three requests on one prefix of two blocks, one of them decoding.
    let three = vec![
        row(1, 32, 5),
        kind(2, 40, RowKind::Decode),
        row(3, 33, 6),
        row(3, 34, 7),
    ];
    let tables = vec![
        table(1, &[4, 5, 8]),
        table(2, &[4, 5, 9]),
        table(3, &[4, 5, 10]),
    ];
    assert!(StepBatch::with_tables(three, vec![0, 1, 3], tables).is_ok());
    // A row written into the shared block is refused, whoever writes it.
    let writes_shared = vec![row(1, 16, 5), row(2, 15, 7)];
    assert_eq!(
        StepBatch::with_tables(
            writes_shared,
            vec![],
            vec![table(1, &[4, 8]), table(2, &[4])]
        ),
        Err(BatchError::SharedBlock { block: 4 })
    );
    // One request writing a block another request only reads: refused too.
    let one_writes = vec![row(1, 3, 5), row(2, 20, 7)];
    assert_eq!(
        StepBatch::with_tables(one_writes, vec![], vec![table(1, &[4]), table(2, &[4, 9])]),
        Err(BatchError::SharedBlock { block: 4 })
    );
    // A block twice in one table is refused, written or not.
    assert_eq!(
        StepBatch::with_tables(vec![row(1, 16, 5)], vec![], vec![table(1, &[4, 8, 4])]),
        Err(BatchError::SharedBlock { block: 4 })
    );
}

#[test]
fn resumed_request_is_accepted() {
    let mut rows: Vec<Row> = (0..3).map(|p| kind(1, p, RowKind::Prompt)).collect();
    rows.extend((3..5).map(|p| kind(1, p, RowKind::Decode)));
    assert!(StepBatch::with_tables(rows, vec![4], vec![table(1, &[6])]).is_ok());
}

#[test]
fn identity_batch_unchanged() {
    let batch = StepBatch::new(prompt(&[5, 6, 7]), vec![2]).unwrap();
    assert_eq!(batch.tables(), &Tables::Identity);
    assert_eq!(batch.check_fits(16), Ok(()));
}

#[test]
fn check_fits_refuses_a_block_outside_the_cache() {
    let batch =
        StepBatch::with_tables(vec![row(1, 0, 5)], vec![0], vec![table(1, &[4, 9])]).unwrap();
    assert_eq!(batch.check_fits(160), Ok(()));
    assert_eq!(
        batch.check_fits(144),
        Err(BatchError::BlockOutOfRange {
            block: 9,
            blocks: 9
        })
    );
}

#[test]
fn fixed_inputs_are_sized_for_step_rows() {
    // The 8B shape's longest context, 40,960 positions: tables of 40,960 / 16 = 2,560 entries.
    assert_eq!(StepInputs::table_stride(40_960), 2_560);
    assert_eq!(StepInputs::table_stride(40_961), 2_561);
    // At 2,048 rows: ids, the RoPE positions and slots, the paged positions and sequences, the
    // decode rows and the prompt rows, one word a row each (7 x 2,048 = 14,336); the prompt
    // tiles, two words a tile and at most one tile a row (4,096); one table of 2,560 entries a
    // sequence, at most `max_running` sequences a step (8 x 2,560 = 20,480); 64 logit rows.
    let serve = StepGeometry {
        rows: 2_048,
        sequences: 8,
        max_model_len: 40_960,
    };
    let words = 14_336 + 4_096 + 20_480 + 64;
    assert_eq!(words, 38_976);
    assert_eq!(StepInputs::words(serve), Some(words));
    // The device buffers and two pinned staging areas of the same size, 4 bytes a word:
    // 3 x 38,976 x 4 = 467,712 bytes. (Before 0.5.0 T3b, one table a row: 2,048 x 2,560 table
    // entries, 5,261,376 words and 63,136,512 bytes.)
    assert_eq!(StepInputs::bytes(serve), 467_712);
    let one_table_a_row = StepGeometry {
        sequences: 2_048,
        ..serve
    };
    assert_eq!(StepInputs::bytes(one_table_a_row), 63_136_512);
    // YaRN's 131,072 positions: tables of 8,192 entries; 84,032 words, 1,008,384 bytes (it was
    // 2,048 x 8,192 table entries, 201,548,544 bytes).
    let yarn = StepGeometry {
        max_model_len: 131_072,
        ..serve
    };
    assert_eq!(StepInputs::words(yarn), Some(2_048 * 9 + 8 * 8_192 + 64));
    assert_eq!(StepInputs::bytes(yarn), 1_008_384);
    assert_eq!(
        StepInputs::bytes(StepGeometry {
            sequences: 2_048,
            ..yarn
        }),
        201_548_544
    );
    let huge = StepGeometry {
        rows: usize::MAX,
        ..serve
    };
    assert_eq!(StepInputs::words(huge), None);
    assert_eq!(StepInputs::bytes(huge), u64::MAX);
}

#[test]
fn a_batch_beyond_the_fixed_inputs_is_refused() {
    let refused = |r: Result<(), ModelError>| {
        matches!(
            r,
            Err(ModelError::Shape {
                block: "workspace",
                ..
            })
        )
    };
    // Steps of up to 4 rows of up to 2 sequences, contexts of up to 64 positions: tables of 4
    // entries.
    let inputs = StepGeometry {
        rows: 4,
        sequences: 2,
        max_model_len: 64,
    };
    let at = |stride: usize, rows: Vec<Row>, tables: Vec<SeqBlocks>| {
        let batch = StepBatch::with_tables(rows, vec![0], tables).unwrap();
        BatchLayout::of(&batch, 1024, stride).unwrap()
    };
    let layout = |rows: Vec<Row>, tables: Vec<SeqBlocks>| at(4, rows, tables);
    let fits = layout(prompt(&[1, 2, 3, 4]), vec![table(1, &[7, 8, 9, 10])]);
    assert!(StepInputs::check(inputs, &fits, 1).is_ok());
    // `step_rows + 1` rows.
    let five = layout(prompt(&[1, 2, 3, 4, 5]), vec![table(1, &[7])]);
    assert!(refused(StepInputs::check(inputs, &five, 1)));
    // A table wider than the stride (5 entries; 64 positions hold 4).
    let wide = at(5, prompt(&[1]), vec![table(1, &[7, 8, 9, 10, 11])]);
    assert!(refused(StepInputs::check(inputs, &wide, 1)));
    // A layout at another stride than the set's.
    let other_stride = at(8, prompt(&[1, 2, 3, 4]), vec![table(1, &[7])]);
    assert!(refused(StepInputs::check(inputs, &other_stride, 1)));
    let wider = StepGeometry {
        max_model_len: 65,
        ..inputs
    };
    assert!(StepInputs::check(wider, &wide, 1).is_ok());
    // More sequences than a step holds: three requests of one row each.
    let three_rows = vec![row(1, 0, 1), row(2, 0, 1), row(3, 0, 1)];
    let three = layout(
        three_rows,
        vec![table(1, &[1]), table(2, &[2]), table(3, &[3])],
    );
    assert!(refused(StepInputs::check(inputs, &three, 1)));
    let three_seqs = StepGeometry {
        sequences: 3,
        ..inputs
    };
    assert!(StepInputs::check(three_seqs, &three, 1).is_ok());
    // More logit rows than the head gathers.
    assert!(refused(StepInputs::check(
        inputs,
        &fits,
        MAX_LOGIT_ROWS + 1
    )));
}

#[test]
fn table_stride_is_fixed() {
    // A 20-token table and a 40,000-token one, at the stride of a 40,960-position cap: the
    // layouts carry the same stride (the kernels' table width), and only the entries the rows
    // use are copied (`table_width`).
    let stride = StepInputs::table_stride(40_960);
    let short =
        StepBatch::with_tables(vec![row(1, 19, 5)], vec![0], vec![table(1, &[3, 4])]).unwrap();
    let blocks: Vec<u32> = (0..2_500).collect();
    let long =
        StepBatch::with_tables(vec![row(2, 39_999, 5)], vec![0], vec![table(2, &blocks)]).unwrap();
    let a = BatchLayout::of(&short, 40_960, stride).unwrap();
    let b = BatchLayout::of(&long, 40_960, stride).unwrap();
    assert_eq!((a.table_stride, b.table_stride), (2_560, 2_560));
    assert_eq!((a.table_width, b.table_width), (2, 2_500));
    assert_eq!(a.tables, vec![3, 4]);
    assert_eq!(b.tables.len(), 2_500);
    // The identity table reaches as far as the rows do, not over the whole pool: position 39
    // needs blocks 0 to 2.
    let identity = StepBatch::new(prompt(&[1; 40]), vec![39]).unwrap();
    let c = BatchLayout::of(&identity, 1 << 20, 16).unwrap();
    assert_eq!(
        (c.tables.clone(), c.table_width, c.table_stride),
        (vec![0, 1, 2], 3, 16)
    );
    // A layout whose table is wider than the stride is refused.
    assert!(BatchLayout::of(&long, 40_960, 2_000).is_err());
}

fn decode(request: u64, position: u32) -> Row {
    Row {
        kind: RowKind::Decode,
        ..row(request, position, 9)
    }
}

#[test]
fn route_is_kept_by_padding() {
    // Every limit the engine accepts (1 to 64 running requests) and every row count a bucket
    // holds under it.
    for route in [
        LinearRoute::default(),
        LinearRoute::GemvForSmallBatches,
        LinearRoute::MmaAlways,
    ] {
        for max_running in 1..=MAX_LOGIT_ROWS {
            for r in 1..=max_running {
                let Some(bucket) = row_bucket(r, max_running) else {
                    assert!(r > 32, "{r} rows under {max_running} have no bucket");
                    continue;
                };
                assert!(bucket >= r && bucket <= max_running);
                assert_eq!(
                    linear_kernel(bucket, route),
                    linear_kernel(r, route),
                    "{r} rows padded to {bucket} under {route:?}, max_running {max_running}"
                );
            }
        }
    }
}

#[test]
fn row_buckets_stop_at_max_running() {
    assert_eq!(ROW_BUCKETS, [1, 2, 4, 8, 16, 32]);
    // The powers of two below the limit, then the limit itself (design 0.5.0 §3.1: no bucket
    // above `max_running`), never past 32.
    for (max_running, want) in [
        (1, vec![1]),
        (3, vec![1, 2, 3]),
        (5, vec![1, 2, 4, 5]),
        (6, vec![1, 2, 4, 6]),
        (7, vec![1, 2, 4, 7]),
        (8, vec![1, 2, 4, 8]),
        (12, vec![1, 2, 4, 8, 12]),
        (16, vec![1, 2, 4, 8, 16]),
        (20, vec![1, 2, 4, 8, 16, 20]),
        (32, vec![1, 2, 4, 8, 16, 32]),
        (40, vec![1, 2, 4, 8, 16, 32]),
    ] {
        assert_eq!(row_buckets(max_running), want, "max_running {max_running}");
        // `row_bucket` is the smallest of them at least the rows.
        for r in 0..=MAX_LOGIT_ROWS {
            let smallest = want.iter().copied().find(|&b| b >= r).filter(|_| r > 0);
            assert_eq!(
                row_bucket(r, max_running),
                smallest,
                "{r} rows, {max_running}"
            );
        }
    }
    assert_eq!(row_bucket(9, 8), None);
    assert_eq!(row_bucket(3, 8), Some(4));
    assert_eq!(row_bucket(8, 8), Some(8));
    assert_eq!(row_bucket(1, 8), Some(1));
    assert_eq!(row_bucket(17, 32), Some(32));
    assert_eq!(row_bucket(33, 32), None);
    assert_eq!(row_bucket(0, 8), None);
    // A limit between two powers of two is its own top bucket: 5 to 6 rows under 6 run 6.
    assert_eq!(row_bucket(5, 6), Some(6));
    assert_eq!(row_bucket(7, 6), None);
    // Above 32 running requests, the top bucket stays 32.
    assert_eq!(row_bucket(32, 64), Some(32));
    assert_eq!(row_bucket(33, 64), None);
}

#[test]
fn padded_steps_fit_the_sessions_step_inputs() {
    // A session's step inputs (`SessionOptions::step_geometry`): `step_rows` rows (at least
    // `max_running`, the engine's rule; here the least), `max_running` tables. Every decode step
    // of 1 to `max_running` requests, padded to its bucket, fits them: rows, tables (the real
    // ones and the padding request's) and logit rows.
    let max_model_len = 4096;
    let stride = StepInputs::table_stride(max_model_len);
    let padding = PaddingBlocks { first_block: 1000 };
    for max_running in [1, 3, 5, 6, 7, 8, 12, 16] {
        let geometry = StepGeometry {
            rows: max_running,
            sequences: max_running,
            max_model_len,
        };
        for r in 1..=max_running {
            let rows: Vec<Row> = (0..r as u64).map(|i| decode(i, (i % 16) as u32)).collect();
            let tables: Vec<SeqBlocks> = (0..r as u64).map(|i| table(i, &[i as u32])).collect();
            let batch = StepBatch::with_tables(rows, (0..r).collect(), tables).unwrap();
            let bucket = row_bucket(r, max_running).unwrap();
            let padded = pad_decode_batch(&batch, bucket, padding).unwrap();
            assert_eq!(padded.rows().len(), bucket);
            assert_eq!(padded.check_fits(1000 * 16), Ok(()));
            let layout = BatchLayout::of(&padded, 1000 * 16, stride).unwrap();
            assert!(
                StepInputs::check(geometry, &layout, padded.logit_rows().len()).is_ok(),
                "{r} rows padded to {bucket} under max_running {max_running}"
            );
        }
        assert_eq!(row_bucket(max_running + 1, max_running), None);
    }
}

#[test]
fn split_bucket_caps_at_the_pool_maximum() {
    assert_eq!(split_bucket(1, 80), 1);
    assert_eq!(split_bucket(2, 80), 2);
    assert_eq!(split_bucket(3, 80), 4);
    assert_eq!(split_bucket(5, 80), 8);
    assert_eq!(split_bucket(64, 80), 64);
    assert_eq!(split_bucket(65, 80), 80);
    assert_eq!(split_bucket(79, 80), 80);
    assert_eq!(split_bucket(80, 80), 80);
    assert_eq!(split_bucket(129, 256), 256);
    assert_eq!(split_bucket(256, 256), 256);
    // 8 buckets at 40,960 positions, 9 with YaRN at 131,072.
    let buckets = |max: usize| {
        let mut all: Vec<usize> = (1..=max).map(|n| split_bucket(n, max)).collect();
        all.dedup();
        all
    };
    assert_eq!(buckets(80), vec![1, 2, 4, 8, 16, 32, 64, 80]);
    assert_eq!(buckets(256).len(), 9);
    // Contexts at a split's edges: 511 and 512 positions need 1 split, 513 need 2.
    assert!(check_decode_grid(511, split_bucket(1, 80), 80).is_ok());
    assert!(check_decode_grid(512, 1, 80).is_ok());
    assert!(check_decode_grid(513, 1, 80).is_err());
    assert!(check_decode_grid(513, split_bucket(2, 80), 80).is_ok());
    // The top bucket at the longest context, and never a grid past the scratch.
    assert!(check_decode_grid(40_960, 80, 80).is_ok());
    assert!(check_decode_grid(40_960, 128, 80).is_err());
    assert!(check_decode_grid(1, 0, 80).is_err());
    // Needed above the maximum: the bucket is capped, and the grid refused.
    assert_eq!(split_bucket(81, 80), 80);
    assert!(check_decode_grid(40_961, split_bucket(81, 80), 80).is_err());
}

#[test]
fn pad_decode_batch_appends_padding_rows() {
    let padding = PaddingBlocks { first_block: 100 };
    let rows = vec![decode(1, 40), decode(2, 7), decode(3, 0)];
    let tables = vec![table(1, &[5, 6, 7]), table(2, &[8]), table(3, &[9])];
    let batch = StepBatch::with_tables(rows.clone(), vec![2, 0, 1], tables.clone()).unwrap();
    let padded = pad_decode_batch(&batch, 4, padding).unwrap();
    assert_eq!(&padded.rows()[..3], &rows[..]);
    assert_eq!(
        padded.rows()[3],
        Row {
            request: PADDING_REQUEST,
            position: 0,
            token: 0,
            kind: RowKind::Decode,
        }
    );
    // The real logit rows first, in their order, then the padding row's.
    assert_eq!(padded.logit_rows(), &[2, 0, 1, 3]);
    let Tables::Explicit(padded_tables) = padded.tables() else {
        panic!("explicit tables")
    };
    assert_eq!(&padded_tables[..3], &tables[..]);
    assert_eq!(padded_tables[3], table(PADDING_REQUEST.0, &[100, 101]));
    // The padding row's slot is in the first padding block.
    let layout = BatchLayout::of(&padded, 100 * 16, 8).unwrap();
    assert_eq!(layout.slots[3], 100 * 16);
    assert_eq!(layout.decode_rows, vec![0, 1, 2, 3]);
    // 17 rows to 32: 15 padding rows at positions 0 to 14, slots in the padding blocks only.
    let many: Vec<Row> = (0..17).map(|i| decode(i, 3)).collect();
    let many_tables: Vec<SeqBlocks> = (0..17).map(|i| table(i, &[i as u32])).collect();
    let batch = StepBatch::with_tables(many, (0..17).collect(), many_tables).unwrap();
    let padded = pad_decode_batch(&batch, 32, padding).unwrap();
    assert_eq!(padded.rows().len(), 32);
    let layout = BatchLayout::of(&padded, 100 * 16, 8).unwrap();
    for (i, &slot) in layout.slots[17..].iter().enumerate() {
        assert_eq!(slot, 100 * 16 + i as u32);
        assert!(slot as usize >= 100 * 16 && (slot as usize) < (100 + PADDING_BLOCKS) * 16);
    }
    assert_eq!(padded.check_fits(100 * 16), Ok(()));
    // A full bucket comes back as it is; refusals.
    let full = StepBatch::with_tables(rows.clone(), vec![0], tables.clone()).unwrap();
    assert_eq!(pad_decode_batch(&full, 3, padding).unwrap(), full);
    assert!(pad_decode_batch(&full, 2, padding).is_err());
    let with_prompt = StepBatch::with_tables(
        vec![row(1, 0, 1), decode(1, 1)],
        vec![1],
        vec![table(1, &[5])],
    )
    .unwrap();
    assert!(pad_decode_batch(&with_prompt, 4, padding).is_err());
    let identity = StepBatch::new(vec![decode(1, 0)], vec![0]).unwrap();
    assert!(pad_decode_batch(&identity, 2, padding).is_err());
    let padded_again = pad_decode_batch(&full, 4, padding).unwrap();
    assert!(pad_decode_batch(&padded_again, 8, padding).is_err());
}

#[test]
fn padding_tables_stay_on_the_padding_blocks() {
    // A pool of 10 blocks: the padding blocks are 10 and 11.
    let padding = PaddingBlocks { first_block: 10 };
    let batch = StepBatch::with_tables(vec![decode(1, 3)], vec![0], vec![table(1, &[4])]).unwrap();
    let padded = pad_decode_batch(&batch, 2, padding).unwrap();
    assert_eq!(padded.check_fits(160), Ok(()));
    // A real request may not name a padding block, nor the padding request a pool block.
    let real_on_padding =
        StepBatch::with_tables(vec![decode(1, 3)], vec![0], vec![table(1, &[10])]).unwrap();
    assert!(real_on_padding.check_fits(160).is_err());
    let inside = StepBatch::with_tables(
        vec![decode(1, 3), decode(PADDING_REQUEST.0, 0)],
        vec![0],
        vec![table(1, &[4]), table(PADDING_REQUEST.0, &[9, 10])],
    )
    .unwrap();
    assert!(matches!(
        inside.check_fits(160),
        Err(BatchError::PaddingInsidePool {
            block: 9,
            blocks: 10
        })
    ));
    let past = StepBatch::with_tables(
        vec![decode(1, 3), decode(PADDING_REQUEST.0, 0)],
        vec![0],
        vec![table(1, &[4]), table(PADDING_REQUEST.0, &[12])],
    )
    .unwrap();
    assert!(past.check_fits(160).is_err());
}

/// `n` decode rows of request 7 at positions `first..`, every one a logit row (a verify step:
/// the last token and its drafts).
fn verify_rows(first: u32, n: usize) -> (Vec<Row>, Vec<usize>) {
    let rows = (0..n as u32).map(|i| decode(7, first + i)).collect();
    (rows, (0..n).collect())
}

#[test]
fn batch_accepts_consecutive_rows_of_one_request() {
    for n in 1..=torclm_model::VERIFY_ROWS {
        let (rows, logits) = verify_rows(30, n);
        let blocks: Vec<u32> = (0..(30 + n as u32).div_ceil(16)).collect();
        let batch =
            StepBatch::with_tables(rows.clone(), logits.clone(), vec![table(7, &blocks)]).unwrap();
        assert_eq!(batch.logit_rows().len(), n);
        assert!(!batch.wants_logits());
        assert!(batch.clone().want_logits(true).wants_logits());
        // One request over the whole pool (the identity table) too.
        assert!(StepBatch::new(rows, logits).is_ok());
    }
    // Beside another request's decode row, and padded to a graph bucket: the padding rows are
    // not the request's.
    let (mut rows, mut logits) = verify_rows(30, 12);
    rows.push(decode(8, 5));
    logits.push(12);
    let batch = StepBatch::with_tables(rows, logits, vec![table(7, &[0, 1, 2]), table(8, &[3])])
        .unwrap()
        .want_logits(true);
    let padded = pad_decode_batch(&batch, 16, PaddingBlocks { first_block: 100 }).unwrap();
    assert_eq!(padded.logit_rows().len(), 16);
    assert!(padded.wants_logits());
}

#[test]
fn batch_refuses_gaps_and_over_16() {
    // A gap between two drafts, or a draft at the position before.
    let (mut rows, logits) = verify_rows(30, 4);
    rows[2].position = 33;
    assert!(matches!(
        StepBatch::with_tables(rows, logits.clone(), vec![table(7, &[0, 1, 2])]),
        Err(BatchError::PositionGap { row: 2, .. })
    ));
    let (mut rows, _) = verify_rows(30, 4);
    rows[3].position = 31;
    assert!(matches!(
        StepBatch::new(rows, logits),
        Err(BatchError::PositionGap { row: 3, .. })
    ));
    // 17 logit rows of one request: past a verify step, refused (16 pass, above).
    let (rows, logits) = verify_rows(30, 17);
    assert_eq!(
        StepBatch::with_tables(rows.clone(), logits.clone(), vec![table(7, &[0, 1, 2])]),
        Err(BatchError::TooManyRequestLogitRows {
            request: RequestId(7),
            found: 17,
            max: 16
        })
    );
    assert!(matches!(
        StepBatch::new(rows.clone(), logits),
        Err(BatchError::TooManyRequestLogitRows { found: 17, .. })
    ));
    // 17 rows with 16 logit rows is not a verify step past the cap (a resume step recomputes
    // decode rows whose logits it does not want).
    assert!(StepBatch::new(rows, (1..17).collect()).is_ok());
    // Prompt rows' logits (a teacher-forced check) are not verify rows.
    assert!(StepBatch::new(prompt(&[1; 20]), (0..20).collect()).is_ok());
}

#[test]
fn verify_steps_take_a_bucket_that_keeps_the_route_and_fits() {
    // A verify step of 1 to 16 rows of one request, in sessions of 2 to 16 running requests and
    // steps of at least 16 rows: its bucket keeps the route and, padded, fits the step inputs
    // (the request's table and the padding request's).
    let max_model_len = 4096;
    let stride = StepInputs::table_stride(max_model_len);
    let padding = PaddingBlocks { first_block: 1000 };
    for max_running in 2..=16 {
        let geometry = StepGeometry {
            rows: 16,
            sequences: max_running,
            max_model_len,
        };
        let buckets = torclm_model::step_buckets(max_running, 16);
        assert_eq!(*buckets.last().unwrap(), 16, "max_running {max_running}");
        for n in 1..=16 {
            let (rows, logits) = verify_rows(40, n);
            let batch =
                StepBatch::with_tables(rows, logits, vec![table(7, &[0, 1, 2, 3])]).unwrap();
            let bucket = torclm_model::step_bucket(n, 1, max_running, 16).unwrap();
            assert!(buckets.contains(&bucket) && bucket >= n);
            for route in [
                LinearRoute::default(),
                LinearRoute::GemvForSmallBatches,
                LinearRoute::MmaAlways,
            ] {
                assert_eq!(linear_kernel(bucket, route), linear_kernel(n, route));
            }
            let padded = pad_decode_batch(&batch, bucket, padding).unwrap();
            let layout = BatchLayout::of(&padded, 1000 * 16, stride).unwrap();
            assert!(
                StepInputs::check(geometry, &layout, padded.logit_rows().len()).is_ok(),
                "{n} rows padded to {bucket} under max_running {max_running}"
            );
        }
    }
    // One running request: no room for a padding table, no verify bucket; a step of fewer
    // rows than the smallest verify bucket past 16, or than its padding table allows: eager.
    assert_eq!(torclm_model::step_buckets(1, 4096), vec![1]);
    assert_eq!(torclm_model::step_bucket(4, 1, 1, 4096), None);
    assert_eq!(torclm_model::step_bucket(17, 1, 8, 4096), None);
    assert_eq!(torclm_model::step_bucket(12, 8, 8, 4096), None);
    assert_eq!(torclm_model::step_bucket(16, 8, 8, 4096), Some(16));
    assert_eq!(torclm_model::step_bucket(12, 7, 8, 4096), Some(16));
    assert_eq!(torclm_model::step_bucket(12, 1, 8, 12), None);
    // The plain decode buckets are unchanged.
    assert_eq!(torclm_model::step_bucket(3, 3, 8, 4096), Some(4));
    assert_eq!(torclm_model::step_buckets(8, 4096), vec![1, 2, 4, 8, 16]);
    assert_eq!(torclm_model::step_buckets(6, 4096), vec![1, 2, 4, 6, 8, 16]);
    assert_eq!(
        torclm_model::step_buckets(32, 4096),
        vec![1, 2, 4, 8, 16, 32]
    );
}
