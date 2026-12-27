//! What a greedy verify step gives: the drafts kept and the model's next id, and the counts a
//! speculating request keeps.

/// A speculating request's counts, sent with its end ([`Event::Finished`](crate::Event)).
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct SpecStats {
    /// Drafts the verify steps checked.
    pub drafted: usize,
    /// Drafts kept.
    pub accepted: usize,
    /// Decode steps of the request (verify steps and steps without drafts; its first id, chosen
    /// by the prompt's last step, is not one).
    pub steps: usize,
}

impl SpecStats {
    /// The share of the drafts kept (0 to 1); 0 when nothing was drafted.
    pub fn acceptance(&self) -> f64 {
        if self.drafted == 0 {
            0.0
        } else {
            self.accepted as f64 / self.drafted as f64
        }
    }

    /// Ids a decode step gave: each step gives its kept drafts and one id of the model's.
    pub fn tokens_per_step(&self) -> f64 {
        if self.steps == 0 {
            0.0
        } else {
            (self.steps + self.accepted) as f64 / self.steps as f64
        }
    }

    /// `drafted=.. accepted=.. steps=..`, for a log line.
    pub fn fields(&self) -> String {
        format!(
            "spec_drafted={} spec_accepted={} spec_steps={}",
            self.drafted, self.accepted, self.steps
        )
    }
}

/// The greedy verify of `drafts` against `ids`, the model's greedy choices at the rows
/// `[last token, d1..dk]` (`ids[j]` follows the row that fed `drafts[j - 1]`, or the last token
/// for `j = 0`): the drafts kept, the longest prefix with `drafts[j] == ids[j]`, and the model's
/// next id after them, `ids[accepted]`. The ids to emit are `drafts[..accepted]` then `next`
/// (equivalently `ids[..=accepted]`).
///
/// # Panics
///
/// When `ids` is not one longer than `drafts` (a verify step has a row for every draft and one
/// for the last token).
pub fn accept_greedy(drafts: &[u32], ids: &[u32]) -> (usize, u32) {
    assert_eq!(
        ids.len(),
        drafts.len() + 1,
        "a verify step gives one id more than its drafts"
    );
    let accepted = drafts.iter().zip(ids).take_while(|(d, id)| d == id).count();
    (accepted, ids[accepted])
}

/// A verify step's rows as the engine reads them: each row's greedy id, or the index of its
/// first non-finite logit. The ids to emit in order, and the non-finite index that stops the
/// request after them, when the rows the plain decoder would have read reach one: the rows read
/// are `[0, accepted]`; a non-finite row past the first rejected draft is never read, as plain
/// decoding never computes it.
pub(crate) fn verify_rows(
    drafts: &[u32],
    rows: &[Result<u32, usize>],
) -> (Vec<u32>, Option<usize>) {
    debug_assert_eq!(rows.len(), drafts.len() + 1);
    let finite = rows.iter().take_while(|r| r.is_ok()).count();
    let ids: Vec<u32> = rows[..finite].iter().filter_map(|r| r.ok()).collect();
    if finite == rows.len() {
        let (accepted, _) = accept_greedy(drafts, &ids);
        return (ids[..=accepted].to_vec(), None);
    }
    // Rows `[0, finite)` are finite; the plain decoder reads row `finite` only if every row
    // before it was a kept draft.
    let kept = drafts
        .iter()
        .zip(&ids)
        .take_while(|(d, id)| d == id)
        .count();
    if kept < finite {
        (ids[..=kept].to_vec(), None)
    } else {
        let at = match rows[finite] {
            Err(at) => at,
            Ok(_) => unreachable!("row {finite} is the first non-finite one"),
        };
        (ids, Some(at))
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn accept_greedy_table() {
        // (drafts, ids, accepted, next)
        let table: [(&[u32], &[u32], usize, u32); 7] = [
            (&[], &[7], 0, 7),
            (&[5], &[5, 9], 1, 9),
            (&[5], &[6, 9], 0, 6),
            (&[1, 2, 3], &[1, 2, 3, 4], 3, 4),
            (&[1, 2, 3], &[1, 9, 3, 4], 1, 9),
            (&[1, 2, 3], &[0, 2, 3, 4], 0, 0),
            // A later draft that matches its row after a miss is not kept.
            (&[1, 2, 3], &[1, 2, 8, 4], 2, 8),
        ];
        for (drafts, ids, accepted, next) in table {
            assert_eq!(
                accept_greedy(drafts, ids),
                (accepted, next),
                "{drafts:?} {ids:?}"
            );
        }
    }

    #[test]
    #[should_panic(expected = "one id more")]
    fn accept_greedy_refuses_a_row_short() {
        accept_greedy(&[1, 2], &[1, 2]);
    }

    #[test]
    fn verify_rows_read_only_what_plain_decoding_reads() {
        let d = [1, 2, 3];
        assert_eq!(
            verify_rows(&d, &[Ok(1), Ok(2), Ok(9), Ok(4)]),
            (vec![1, 2, 9], None)
        );
        // A non-finite row past the first rejected draft is never read.
        assert_eq!(
            verify_rows(&d, &[Ok(1), Ok(8), Err(5), Ok(4)]),
            (vec![1, 8], None)
        );
        // One the kept drafts reach stops the request after them.
        assert_eq!(
            verify_rows(&d, &[Ok(1), Ok(2), Err(5), Ok(4)]),
            (vec![1, 2], Some(5))
        );
        assert_eq!(
            verify_rows(&d, &[Err(0), Ok(2), Ok(3), Ok(4)]),
            (vec![], Some(0))
        );
    }

    #[test]
    fn stats_read_as_the_bench_prints_them() {
        let s = SpecStats {
            drafted: 10,
            accepted: 6,
            steps: 4,
        };
        assert!((s.acceptance() - 0.6).abs() < 1e-12);
        assert!((s.tokens_per_step() - 2.5).abs() < 1e-12);
        assert_eq!(s.fields(), "spec_drafted=10 spec_accepted=6 spec_steps=4");
        assert_eq!(SpecStats::default().tokens_per_step(), 0.0);
    }
}
