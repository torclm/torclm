//! The step batch refuses what a step must not compute, on the CPU, before any launch.

use torclm_model::{BatchError, MAX_LOGIT_ROWS, RequestId, Row, RowKind, StepBatch};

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
