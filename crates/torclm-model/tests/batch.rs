//! The step batch refuses what a step must not compute, on the CPU, before any launch.

use torclm_model::{
    BatchError, BatchLayout, MAX_LOGIT_ROWS, ModelError, RequestId, Row, RowKind, SeqBlocks,
    StepBatch, StepInputs, Tables,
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
    // sequence, at most one sequence a row (2,048 x 2,560 = 5,242,880); 64 logit rows.
    let words = 14_336 + 4_096 + 5_242_880 + 64;
    assert_eq!(words, 5_261_376);
    assert_eq!(StepInputs::words(2_048, 40_960), Some(words));
    // The device buffers and two pinned staging areas of the same size, 4 bytes a word:
    // 3 x 5,261,376 x 4 = 63,136,512 bytes.
    assert_eq!(StepInputs::bytes(2_048, 40_960), 63_136_512);
    // YaRN's 131,072 positions: tables of 8,192 entries.
    assert_eq!(
        StepInputs::words(2_048, 131_072),
        Some(2_048 * 9 + 2_048 * 8_192 + 64)
    );
    assert_eq!(StepInputs::words(usize::MAX, 40_960), None);
    assert_eq!(StepInputs::bytes(usize::MAX, 40_960), u64::MAX);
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
    // Steps of up to 4 rows, contexts of up to 64 positions: tables of 4 entries.
    let layout = |rows: Vec<Row>, tables: Vec<SeqBlocks>| {
        let batch = StepBatch::with_tables(rows, vec![0], tables).unwrap();
        BatchLayout::of(&batch, 1024).unwrap()
    };
    let fits = layout(prompt(&[1, 2, 3, 4]), vec![table(1, &[7, 8, 9, 10])]);
    assert!(StepInputs::check(4, 64, &fits, 1).is_ok());
    // `step_rows + 1` rows.
    let five = layout(prompt(&[1, 2, 3, 4, 5]), vec![table(1, &[7])]);
    assert!(refused(StepInputs::check(4, 64, &five, 1)));
    // A table wider than the stride (5 entries; 64 positions hold 4).
    let wide = layout(prompt(&[1]), vec![table(1, &[7, 8, 9, 10, 11])]);
    assert!(refused(StepInputs::check(4, 64, &wide, 1)));
    assert!(StepInputs::check(4, 65, &wide, 1).is_ok());
    // More logit rows than the head gathers.
    assert!(refused(StepInputs::check(4, 64, &fits, MAX_LOGIT_ROWS + 1)));
}
