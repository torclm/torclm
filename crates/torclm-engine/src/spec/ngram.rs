//! The n-gram (prompt-lookup) drafter (design §4.3): the context's last n ids, n from
//! `prompt_lookup_max` down to `prompt_lookup_min`, matched at their latest earlier occurrence in
//! the prompt and the reply; the ids that followed that occurrence are the drafts. On the host,
//! no weights.
//!
//! The back-off (Global Constraints): after a step whose drafts were all rejected, no draft until
//! a new match with n ≥ 3, so free text, where a 2-gram match rarely predicts, stops paying for
//! useless verify rows.

/// Proposes a request's next ids.
pub trait Drafter {
    /// Up to `k` ids to follow `ctx` (the prompt and the reply so far); none is a fine answer.
    fn draft(&mut self, ctx: &[u32], k: usize) -> Vec<u32>;

    /// What the last verify step made of the drafts: `accepted` of `drafted` kept.
    fn accepted(&mut self, drafted: usize, accepted: usize);
}

/// The smallest n a match needs while backing off.
pub const BACKOFF_MIN_N: usize = 3;

/// Prompt lookup over the context, with the back-off.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct NgramDrafter {
    min: usize,
    max: usize,
    backing_off: bool,
}

impl NgramDrafter {
    /// A drafter matching n-grams of `max` down to `min` ids (`1 <= min <= max`, as
    /// [`SpecConfig::parse_json`](super::SpecConfig::parse_json) checks).
    pub fn new(min: usize, max: usize) -> NgramDrafter {
        let min = min.max(1);
        NgramDrafter {
            min,
            max: max.max(min),
            backing_off: false,
        }
    }

    /// Whether the last drafts were all rejected and no n ≥ 3 match was found since.
    pub fn backing_off(&self) -> bool {
        self.backing_off
    }
}

/// The start of the latest occurrence of `ctx`'s last `n` ids before that suffix itself, with at
/// least one id after it.
fn latest_match(ctx: &[u32], n: usize) -> Option<usize> {
    let len = ctx.len();
    if n == 0 || len <= n {
        return None;
    }
    let suffix = &ctx[len - n..];
    // Starts from len - n - 1 down to 0: the occurrence ends before the last id, so something
    // follows it.
    (0..len - n).rev().find(|&i| &ctx[i..i + n] == suffix)
}

impl Drafter for NgramDrafter {
    fn draft(&mut self, ctx: &[u32], k: usize) -> Vec<u32> {
        if k == 0 {
            return Vec::new();
        }
        let lowest = if self.backing_off {
            self.min.max(BACKOFF_MIN_N)
        } else {
            self.min
        };
        for n in (lowest..=self.max).rev() {
            if let Some(at) = latest_match(ctx, n) {
                self.backing_off = false;
                let from = at + n;
                let to = (from + k).min(ctx.len());
                return ctx[from..to].to_vec();
            }
        }
        Vec::new()
    }

    fn accepted(&mut self, drafted: usize, accepted: usize) {
        if drafted > 0 && accepted == 0 {
            self.backing_off = true;
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn ngram_latest_occurrence_longest_n() {
        let mut d = NgramDrafter::new(2, 4);
        // `1 2 3` occurs twice before the suffix; the latest one (at 5) wins, its 4-gram
        // `9 1 2 3` too, so the drafts follow it.
        let ctx = [1, 2, 3, 7, 7, 9, 1, 2, 3, 8, 8, 8, 9, 1, 2, 3];
        assert_eq!(d.draft(&ctx, 3), vec![8, 8, 8]);
        // The longest n wins over a later shorter match: the 3-gram `5 6 7` is at 0, the
        // 2-gram `6 7` later at 4.
        let ctx = [5, 6, 7, 1, 6, 7, 2, 5, 6, 7];
        assert_eq!(d.draft(&ctx, 2), vec![1, 6]);
        // Drafts stop at the end of the context.
        let ctx = [4, 5, 6, 4, 5];
        assert_eq!(d.draft(&ctx, 8), vec![6, 4, 5]);
        // No match shorter than min.
        let ctx = [1, 2, 3, 4, 3];
        assert_eq!(d.draft(&ctx, 4), Vec::<u32>::new());
        let mut one = NgramDrafter::new(1, 1);
        assert_eq!(one.draft(&ctx, 4), vec![4, 3]);
        assert_eq!(d.draft(&ctx, 0), Vec::<u32>::new());
        assert_eq!(d.draft(&[], 4), Vec::<u32>::new());
    }

    #[test]
    fn ngram_backoff_needs_n3_after_miss() {
        let mut d = NgramDrafter::new(2, 4);
        let two = [1, 2, 9, 1, 2];
        assert_eq!(d.draft(&two, 4), vec![9, 1, 2]);
        // A step that kept some drafts does not back off.
        d.accepted(3, 1);
        assert!(!d.backing_off());
        assert_eq!(d.draft(&two, 4), vec![9, 1, 2]);
        // All rejected: a 2-gram match no longer drafts...
        d.accepted(3, 0);
        assert!(d.backing_off());
        assert_eq!(d.draft(&two, 4), Vec::<u32>::new());
        assert!(d.backing_off());
        // ...nor does a step without drafts end it...
        d.accepted(0, 0);
        assert!(d.backing_off());
        // ...a 3-gram match does, and ends the back-off.
        let three = [1, 2, 3, 9, 1, 2, 3];
        assert_eq!(d.draft(&three, 2), vec![9, 1]);
        assert!(!d.backing_off());
        assert_eq!(d.draft(&two, 4), vec![9, 1, 2]);
    }
}
