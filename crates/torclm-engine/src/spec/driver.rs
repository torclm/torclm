//! What a greedy verify step gives: the drafts kept and the model's next id, and the counts a
//! speculating request keeps.

use torclm_model::RequestId;

use crate::sample::Sampling;

/// Whether the rejection sampler ([`super::reject`]) covers sampling settings `s`, so a request
/// with them may take drafts. It covers the settings the plain sampler takes once resolved
/// ([`Sampling::resolve`]): temperature in `[0, 2]` (0 greedy), top-k, top-p in `(0, 1]`, both
/// penalties in `[-2, 2]` and the seed, since each verify row's distribution is the plain
/// sampler's ([`crate::sample::probabilities`]). Anything else (a value no request resolves
/// to) runs without drafts. Request options outside the sampling settings that need a row per id
/// (forced ids, log-probabilities, captured logits) also run without drafts (the engine's own
/// test).
pub fn covers(s: &Sampling) -> bool {
    let penalty = |x: f32| (-2.0..=2.0).contains(&x);
    s.temperature.is_finite()
        && (0.0..=2.0).contains(&s.temperature)
        && s.top_p > 0.0
        && s.top_p <= 1.0
        && penalty(s.presence_penalty)
        && penalty(s.frequency_penalty)
}

/// A speculating request's counts, sent with its end ([`Event::Finished`](crate::Event)).
#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub struct SpecStats {
    /// Drafts the verify steps checked.
    pub drafted: usize,
    /// Drafts kept.
    pub accepted: usize,
    /// Decode steps of the request (verify steps and steps without drafts; its first id, chosen
    /// by the prompt's last step, is not one).
    pub steps: usize,
    /// Each decode step's `(drafted, accepted)`, in order (`(0, 0)` for a step without drafts):
    /// what [`kept`](Self::kept) cuts at the ids a reply kept. Four bytes a step.
    pub per_step: Vec<(u16, u16)>,
}

impl SpecStats {
    /// Counts one decode step that checked `drafted` drafts and kept `accepted` of them.
    pub fn record_step(&mut self, drafted: usize, accepted: usize) {
        self.drafted += drafted;
        self.accepted += accepted;
        self.steps += 1;
        let narrow = |n: usize| u16::try_from(n).unwrap_or(u16::MAX);
        self.per_step.push((narrow(drafted), narrow(accepted)));
    }

    /// The counts of the first `kept_tokens` ids of the reply only, for a reply cut short of what
    /// the engine emitted (a stop string the server matched mid-step). The first id is the
    /// prompt's (no step); a step then gives its kept drafts and the model's id, so a step's
    /// `accepted + 1` ids follow in order. A step kept whole keeps its counts (rejected drafts
    /// included); the one step cut after `m` of its ids counts the drafts at
    /// those positions only: `min(drafted, m)` checked, `min(accepted, m)` kept. Steps with no
    /// kept id are dropped. So `accepted <= drafted` and `steps < kept_tokens` (or both 0).
    pub fn kept(&self, kept_tokens: usize) -> SpecStats {
        let mut out = SpecStats::default();
        let mut left = kept_tokens.saturating_sub(1);
        for &(drafted, accepted) in &self.per_step {
            if left == 0 {
                break;
            }
            let (drafted, accepted) = (usize::from(drafted), usize::from(accepted));
            let ids = accepted + 1;
            if left >= ids {
                // Kept whole: its counts as they are, rejected drafts included.
                out.record_step(drafted, accepted);
                left -= ids;
            } else {
                // The step the cut falls in: only the drafts at its first `left` positions.
                out.record_step(drafted.min(left), accepted.min(left));
                left = 0;
            }
        }
        out
    }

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

/// The drafts each speculating request may take in a step of at most `cap` decode rows (16, the
/// row-invariant decode route, less the rows of the decoding requests that do not speculate),
/// `k` asked, for `requests` given with their last verify's acceptance (0 to 1): request `i`
/// gets `budget[i]` drafts, `1 + budget[i]` rows.
///
/// All get `k` when `n · (k + 1) <= cap`. Otherwise every request keeps its own row and the
/// `cap - n` rows left are shared: `(cap - n) / n` drafts each, and the remainder one more each to
/// the requests of highest acceptance (ties to the lower id), so k shrinks first for the lowest
/// recent acceptance. At 8 requests and a cap of 16, k = 1 (two rows each); 0 for every request
/// when the cap is below `n`. Deterministic: the same input gives the same budget, whatever the
/// order of equal entries.
pub fn spec_budget(requests: &[(RequestId, f32)], k: usize, cap: usize) -> Vec<usize> {
    let n = requests.len();
    if n == 0 {
        return Vec::new();
    }
    if n.saturating_mul(k.saturating_add(1)) <= cap {
        return vec![k; n];
    }
    let spare = cap.saturating_sub(n);
    // `spare < n · k` here, so `base < k` and `base + 1 <= k`.
    let (base, extra) = (spare / n, spare % n);
    let mut order: Vec<usize> = (0..n).collect();
    order.sort_by(|&a, &b| {
        let (ia, aa) = requests[a];
        let (ib, ab) = requests[b];
        ab.total_cmp(&aa).then(ia.0.cmp(&ib.0))
    });
    let mut budget = vec![base; n];
    for &i in order.iter().take(extra) {
        budget[i] += 1;
    }
    budget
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
    fn covers_every_resolved_setting_and_nothing_else() {
        let base = Sampling {
            temperature: 0.6,
            top_k: 20,
            top_p: 0.95,
            presence_penalty: 1.5,
            frequency_penalty: -0.5,
            seed: 7,
        };
        assert!(covers(&base));
        for t in [0.0, 2.0] {
            assert!(covers(&Sampling {
                temperature: t,
                ..base
            }));
        }
        let outside = [
            Sampling {
                temperature: f32::NAN,
                ..base
            },
            Sampling {
                temperature: 2.5,
                ..base
            },
            Sampling { top_p: 0.0, ..base },
            Sampling {
                presence_penalty: 3.0,
                ..base
            },
            Sampling {
                frequency_penalty: f32::INFINITY,
                ..base
            },
        ];
        for s in outside {
            assert!(!covers(&s), "{s:?}");
        }
    }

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
            ..SpecStats::default()
        };
        assert!((s.acceptance() - 0.6).abs() < 1e-12);
        assert!((s.tokens_per_step() - 2.5).abs() < 1e-12);
        assert_eq!(s.fields(), "spec_drafted=10 spec_accepted=6 spec_steps=4");
        assert_eq!(SpecStats::default().tokens_per_step(), 0.0);
    }

    #[test]
    fn kept_cuts_the_counts_at_the_ids_kept() {
        let mut s = SpecStats::default();
        for _ in 0..3 {
            s.record_step(3, 2);
        }
        s.record_step(0, 0);
        // 1 + 3 + 3 + 3 + 1 ids in all: kept whole, or past the end, the counts are unchanged.
        assert_eq!(s.kept(11), s);
        assert_eq!(s.kept(50), s);
        // The first id only: no step.
        assert_eq!(s.kept(1), SpecStats::default());
        assert_eq!(s.kept(0), SpecStats::default());
        // Step 2 cut after one id (its first draft, kept): 1 checked, 1 kept there.
        let cut = s.kept(5);
        assert_eq!((cut.drafted, cut.accepted, cut.steps), (4, 3, 2));
        assert_eq!(cut.per_step, vec![(3, 2), (1, 1)]);
        // A step of 3 drafts, 0 kept, gives one id: keeping it keeps the step whole.
        let mut r = SpecStats::default();
        r.record_step(3, 0);
        assert_eq!(r.kept(2), r);
        // Whole steps that rejected drafts keep every draft they checked; then a cut step.
        let mut w = SpecStats::default();
        for (d, a) in [(3, 0), (3, 1), (3, 2), (3, 3)] {
            w.record_step(d, a);
        }
        // 1 + 1 + 2 + 3 + 4 = 11 ids.
        assert_eq!(w.kept(11), w);
        // Cut after 2 of the last step's 4 ids.
        let cut = w.kept(9);
        assert_eq!(cut.per_step, vec![(3, 0), (3, 1), (3, 2), (2, 2)]);
        assert_eq!((cut.drafted, cut.accepted, cut.steps), (11, 5, 4));
        // Cut at the first id of the (3, 1) step: the first draft, kept.
        assert_eq!(w.kept(3).per_step, vec![(3, 0), (1, 1)]);
    }

    fn ids(acceptance: &[f32]) -> Vec<(RequestId, f32)> {
        acceptance
            .iter()
            .enumerate()
            .map(|(i, &a)| (RequestId(i as u64 + 1), a))
            .collect()
    }

    #[test]
    fn spec_budget_table() {
        // (acceptances, k, cap, budget): k 8 asked at 1, 2, 4 and 8 requests under 16 rows.
        let table: [(&[f32], usize, usize, &[usize]); 9] = [
            (&[0.5], 8, 16, &[8]),
            (&[0.5, 0.5], 8, 16, &[7, 7]),
            (&[0.5; 4], 8, 16, &[3, 3, 3, 3]),
            (&[0.5; 8], 8, 16, &[1; 8]),
            // The remainder goes to the highest acceptance: 3 requests share 13 drafts.
            (&[0.2, 0.9, 0.5], 8, 16, &[4, 5, 4]),
            (&[0.2, 0.9, 0.5, 0.7, 0.1], 8, 16, &[2, 3, 2, 2, 2]),
            // Plain decoders took rows: 8 requests under 12 rows, then under 7.
            (
                &[0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8],
                8,
                12,
                &[0, 0, 0, 0, 1, 1, 1, 1],
            ),
            (&[0.5; 8], 8, 7, &[0; 8]),
            // Under the cap, everyone gets k.
            (&[0.0, 1.0], 3, 16, &[3, 3]),
        ];
        for (acc, k, cap, want) in table {
            let got = spec_budget(&ids(acc), k, cap);
            assert_eq!(got, want, "{acc:?} k {k} cap {cap}");
            let rows: usize = got.iter().map(|b| b + 1).sum();
            assert!(rows <= cap.max(acc.len()), "{acc:?}: {rows} rows");
            assert!(got.iter().all(|&b| b <= k));
        }
        assert!(spec_budget(&[], 8, 16).is_empty());
    }

    #[test]
    fn spec_budget_deterministic() {
        // Equal acceptances: the lower id wins, whatever the order given.
        let a = [
            (RequestId(7), 0.5),
            (RequestId(3), 0.5),
            (RequestId(5), 0.5),
        ];
        let b = [
            (RequestId(3), 0.5),
            (RequestId(5), 0.5),
            (RequestId(7), 0.5),
        ];
        let ga = spec_budget(&a, 8, 16);
        let gb = spec_budget(&b, 8, 16);
        // 13 spare drafts: 4 each, one more to request 3.
        assert_eq!(ga, [4, 5, 4]);
        assert_eq!(gb, [5, 4, 4]);
        for _ in 0..3 {
            assert_eq!(spec_budget(&a, 8, 16), ga);
        }
    }
}
