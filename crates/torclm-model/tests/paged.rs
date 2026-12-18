//! Paged addressing on the CPU: one block size, the checks of the paged kernel inputs, and where
//! a batch's rows live in the pool.

use torclm_kernels::attention_decode::{self, DECODE_GROUP, SPLIT, scratch_len};
use torclm_kernels::attention_prefill::{self, KEY_TILE, ROW_TILE, plan_tiles};
use torclm_kernels::paged::{BLOCK_SIZE, NO_BLOCK, check_paged_rows, check_row_set};
use torclm_kernels::rope::check_rope_rows;
use torclm_model::{BatchLayout, PromptRun, RequestId, Row, RowKind, SeqBlocks, StepBatch};

#[test]
fn the_kernels_block_size_is_the_cache_s() {
    assert_eq!(BLOCK_SIZE, torclm_cache::BLOCK_SIZE);
}

#[test]
fn paged_rows_are_checked_naming_the_row() {
    // Two tables of width 2: [3, 1] and [0, padding].
    let tables = [3, 1, 0, NO_BLOCK];
    assert!(check_paged_rows(&[31, 0, 15], &[0, 0, 1], &tables, 2, 4).is_ok());
    let refused = |positions: &[u32], seq: &[u32], tables: &[u32], width, pool| {
        check_paged_rows(positions, seq, tables, width, pool).unwrap_err()
    };
    assert!(refused(&[0, 1], &[0], &tables, 2, 4).contains("2 positions for 1 sequence"));
    assert!(refused(&[0], &[0], &tables, 3, 4).contains("not whole tables of 3"));
    assert!(refused(&[0], &[0], &tables, 0, 4).contains("not whole tables of 0"));
    assert!(refused(&[0, 0], &[0, 2], &tables, 2, 4).contains("row 1: sequence 2 has no table"));
    assert!(refused(&[32], &[0], &tables, 2, 4).contains("row 0: position 32 needs entry 2"));
    // Row 1 reads entry 1 of table 1, the padding.
    let message = refused(&[0, 16], &[1, 1], &tables, 2, 4);
    assert!(
        message.contains("row 1: entry 1 of the table of sequence 1"),
        "{message}"
    );
    // Block 3 is not in a pool of 3 blocks; the row that reaches furthest is named.
    let message = refused(&[0, 20], &[0, 0], &tables, 2, 3);
    assert!(
        message.contains("row 1: entry 0") && message.contains("is 3"),
        "{message}"
    );
    // Entries past a row's position are not read, so a short pool is fine for them.
    assert!(check_paged_rows(&[15], &[1], &tables, 2, 1).is_ok());
}

#[test]
fn rope_rows_are_checked_naming_the_row() {
    assert!(check_rope_rows(&[5, 5], &[0, 1], 8, 2).is_ok());
    assert!(
        check_rope_rows(&[5, 5], &[1, 1], 8, 2)
            .unwrap_err()
            .contains("row 1: slot 1 is also the slot of row 0")
    );
    assert!(
        check_rope_rows(&[8], &[0], 8, 2)
            .unwrap_err()
            .contains("row 0: position 8")
    );
    assert!(
        check_rope_rows(&[0], &[2], 8, 2)
            .unwrap_err()
            .contains("row 0: slot 2")
    );
    assert!(
        check_rope_rows(&[0], &[], 8, 2)
            .unwrap_err()
            .contains("1 positions for 0 slots")
    );
}

fn rows(request: u64, positions: std::ops::Range<u32>, kind: RowKind) -> Vec<Row> {
    positions
        .map(|position| Row {
            request: RequestId(request),
            position,
            token: 0,
            kind,
        })
        .collect()
}

#[test]
fn identity_layout_is_the_pool_in_order() {
    let batch = StepBatch::new(rows(9, 30..34, RowKind::Prompt), vec![3]).unwrap();
    let layout = BatchLayout::of(&batch, 64, 4).unwrap();
    assert_eq!(layout.slots, vec![30, 31, 32, 33], "position p is slot p");
    assert_eq!(layout.positions, vec![30, 31, 32, 33]);
    assert_eq!(layout.seq, vec![0; 4]);
    // The pool in order, as far as the rows reach (position 33 is in block 2).
    assert_eq!(layout.tables, vec![0, 1, 2]);
    assert_eq!(layout.table_width, 3);
    assert_eq!(layout.table_stride, 4);
    assert!(layout.decode_rows.is_empty());
    assert_eq!(layout.prompt_rows, vec![0, 1, 2, 3]);
    assert_eq!(
        layout.prompt_runs,
        vec![PromptRun {
            first_row: 0,
            rows: 4,
            seq: 0
        }]
    );
}

#[test]
fn explicit_layout_follows_each_table() {
    // A resumed request (prompt rows then decode rows), a decode row, a prompt chunk.
    let mut all = rows(1, 14..17, RowKind::Prompt);
    all.extend(rows(1, 17..18, RowKind::Decode));
    all.extend(rows(2, 40..41, RowKind::Decode));
    all.extend(rows(3, 0..2, RowKind::Prompt));
    let tables = vec![
        SeqBlocks {
            request: RequestId(1),
            blocks: vec![7, 2],
        },
        SeqBlocks {
            request: RequestId(2),
            blocks: vec![0, 5, 6],
        },
        SeqBlocks {
            request: RequestId(3),
            blocks: vec![1],
        },
    ];
    let batch = StepBatch::with_tables(all, vec![3, 4, 6], tables).unwrap();
    let layout = BatchLayout::of(&batch, 128, 8).unwrap();
    assert_eq!(
        layout.slots,
        vec![
            7 * 16 + 14,
            7 * 16 + 15,
            2 * 16,
            2 * 16 + 1,
            6 * 16 + 8,
            16,
            17
        ]
    );
    assert_eq!(layout.seq, vec![0, 0, 0, 0, 1, 2, 2]);
    assert_eq!(layout.table_width, 3);
    assert_eq!(
        layout.tables,
        vec![7, 2, NO_BLOCK, 0, 5, 6, 1, NO_BLOCK, NO_BLOCK]
    );
    assert_eq!(layout.decode_rows, vec![3, 4]);
    assert_eq!(layout.prompt_rows, vec![0, 1, 2, 5, 6]);
    assert_eq!(
        layout.prompt_runs,
        vec![
            PromptRun {
                first_row: 0,
                rows: 3,
                seq: 0
            },
            PromptRun {
                first_row: 5,
                rows: 2,
                seq: 2
            }
        ]
    );
    // Every slot is distinct, and the checks of the kernels' inputs accept the layout.
    assert!(check_rope_rows(&layout.positions, &layout.slots, 64, 128).is_ok());
    assert!(
        check_paged_rows(
            &layout.positions,
            &layout.seq,
            &layout.tables,
            layout.table_width,
            128 / 16
        )
        .is_ok()
    );
}

#[test]
fn two_requests_of_prompt_rows_are_two_runs() {
    let mut all = rows(1, 0..2, RowKind::Prompt);
    all.extend(rows(2, 0..2, RowKind::Prompt));
    let tables = vec![
        SeqBlocks {
            request: RequestId(1),
            blocks: vec![3],
        },
        SeqBlocks {
            request: RequestId(2),
            blocks: vec![4],
        },
    ];
    let batch = StepBatch::with_tables(all, vec![], tables).unwrap();
    let layout = BatchLayout::of(&batch, 128, 8).unwrap();
    assert_eq!(layout.prompt_runs.len(), 2, "a run never crosses requests");
    assert_eq!(layout.slots, vec![48, 49, 64, 65]);
}

#[test]
fn row_sets_are_distinct_rows_of_the_launch() {
    assert!(check_row_set(&[3, 0, 2], 4).is_ok());
    assert!(check_row_set(&[], 0).is_ok());
    let message = check_row_set(&[1, 4], 4).unwrap_err();
    assert!(
        message.contains("entry 1 of the row set is row 4"),
        "{message}"
    );
    let message = check_row_set(&[2, 0, 2], 4).unwrap_err();
    assert!(
        message.contains("entry 2 of the row set repeats row 2"),
        "{message}"
    );
}

#[test]
fn prefill_tiles_never_cross_requests_and_hold_at_most_64_rows() {
    assert_eq!(ROW_TILE, 64);
    // Launch rows 0..3 are sequence 0, 3..200 sequence 1, 200..203 sequence 0 again.
    let seq: Vec<u32> = (0..203).map(|r| u32::from((3..200).contains(&r))).collect();
    // The prompt rows: 1, 2, then 3..200, then 200 and 202 (a gap inside one sequence).
    let rows: Vec<u32> = [1, 2].into_iter().chain(3..200).chain([200, 202]).collect();
    assert_eq!(
        plan_tiles(&rows, &seq),
        vec![0, 2, 2, 64, 66, 64, 130, 64, 194, 5, 199, 2],
        "197 rows of sequence 1 are 64 + 64 + 64 + 5"
    );
    assert!(plan_tiles(&[], &seq).is_empty());
}

#[test]
fn the_decode_scratch_and_the_rescales() {
    // 16 rows x 32 heads x 80 splits (40,960 / 512) x 130 values x 4 bytes = 21,299,200 bytes.
    assert_eq!(DECODE_GROUP, 16);
    assert_eq!(SPLIT, 512);
    assert_eq!(scratch_len(32, 128, 40_960), Some(16 * 32 * 80 * 130));
    assert_eq!(
        scratch_len(32, 128, 40_960).map(|n| n * 4),
        Some(21_299_200)
    );
    // A context that is not a multiple of 512 still has its last split.
    assert_eq!(scratch_len(4, 128, 513), Some(16 * 4 * 2 * 130));
    assert_eq!(scratch_len(usize::MAX, 128, 40_960), None);
    // Prefill: a weight can be rescaled by every later key tile; decode: once, past one split.
    assert_eq!(KEY_TILE, 64);
    for (context, prefill, decode) in [(1, 0, 0), (64, 0, 0), (65, 1, 0), (512, 7, 0), (513, 8, 1)]
    {
        assert_eq!(attention_prefill::rescales(context), prefill, "{context}");
        assert_eq!(attention_decode::rescales(context), decode, "{context}");
    }
    // The depths: 128 serial FMAs and the scale; 4 products of a lane, 5 butterfly levels, the
    // scale.
    assert_eq!(attention_prefill::SCORE_DEPTH, 129);
    assert_eq!(attention_decode::SCORE_DEPTH, 10);
}
