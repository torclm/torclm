//! `--corpus-gap-floor`: the corpus limit is no smaller than twice the references' own corpus gap
//! (the owner's decisions of 10 December 2026, the floor, and 11 December 2026, twice the gap).
//! Twice the standard error assumes the per-prompt differences between two correct references
//! cancel; a consistent bias between them can put their corpus NLL difference above it. A limit
//! equal to that gap would leave a candidate computing as one of the references no margin, while
//! every other limit is twice a spread. ε_nll_corpus is the larger of twice the widest pairwise
//! standard error and twice the widest pairwise |corpus NLL difference| among the references
//! given (two, or three with `--third`).

use serde_json::{Value, json};

/// What the corpus limit is under the flag, written in the file.
pub(super) const CORPUS_LIMIT: &str = "epsilon_nll_corpus is the larger of two terms over the references given (two, or three: first and second, first and third, second and third): twice the widest pairwise standard error of the corpus NLL difference (for each pair sqrt(sum over prompts of S_i^2) / N, S_i the prompt's summed NLL difference on the first reference's greedy ids, N the positions of all prompts), and twice the widest pairwise corpus NLL difference (|sum over prompts of S_i| / N), so the limit is never smaller than twice the gap two correct references show, as every other limit is twice a spread; epsilon_nll_corpus_terms records both terms, their pairs and which set the limit; the engine's numbers play no part (the owner's decisions of 10 and 11 December 2026)";

/// One pair's corpus figures: its name, the corpus NLL difference and its standard error.
pub(super) type Pair<'a> = (&'a str, f64, f64);

/// The two terms and the limit they give.
pub(super) struct Floor {
    /// Twice the widest standard error, and its pair.
    pub(super) twice_se: (f64, String),
    /// Twice the widest corpus difference, and its pair.
    pub(super) twice_gap: (f64, String),
}

impl Floor {
    /// The terms over `pairs` (one or three); on a tie the earlier pair is named.
    pub(super) fn of(pairs: &[Pair<'_>]) -> Floor {
        let widest = |f: fn(&Pair<'_>) -> f64| {
            let mut best = &pairs[0];
            for p in &pairs[1..] {
                if f(p) > f(best) {
                    best = p;
                }
            }
            (f(best), best.0.to_string())
        };
        let (se, gap) = (widest(|p| p.2), widest(|p| p.1));
        Floor {
            twice_se: (2.0 * se.0, se.1),
            twice_gap: (2.0 * gap.0, gap.1),
        }
    }

    /// Whether twice the corpus gap sets the limit (it is larger than twice the standard error;
    /// on a tie the standard error term is named).
    pub(super) fn gap_wins(&self) -> bool {
        self.twice_gap.0 > self.twice_se.0
    }

    /// ε_nll_corpus: the larger term.
    pub(super) fn limit(&self) -> f64 {
        if self.gap_wins() {
            self.twice_gap.0
        } else {
            self.twice_se.0
        }
    }

    /// The printed line.
    pub(super) fn line(&self) -> String {
        format!(
            "corpus limit: twice the widest standard error {} ({}), twice the widest corpus difference {} ({}); set by the {}",
            self.twice_se.0,
            self.twice_se.1,
            self.twice_gap.0,
            self.twice_gap.1,
            if self.gap_wins() {
                "corpus difference"
            } else {
                "standard error"
            }
        )
    }

    /// Writes the terms and the method into the tolerances document.
    /// `first_pair_others`: the other tolerances are twice the first pair's spread (`--third`
    /// without `--widest-pair`, the `--exact` method), which the corpus text then says.
    pub(super) fn record(&self, doc: &mut Value, first_pair_others: bool) {
        doc["corpus_limit"] = json!(if first_pair_others {
            format!("{CORPUS_LIMIT}; the other tolerances are twice the first pair's spread")
        } else {
            CORPUS_LIMIT.to_string()
        });
        if let Some(method) = doc.get("method").and_then(Value::as_str) {
            doc["method"] = json!(format!(
                "{method}; with --corpus-gap-floor, epsilon_nll_corpus is the larger of that and twice the widest pairwise corpus NLL difference (see corpus_limit)"
            ));
        }
        doc["epsilon_nll_corpus_terms"] = json!({
            "twice_standard_error": {"value": self.twice_se.0, "pair": self.twice_se.1},
            "twice_corpus_difference": {"value": self.twice_gap.0, "pair": self.twice_gap.1},
            "set_by": if self.gap_wins() { "twice_corpus_difference" } else { "twice_standard_error" },
        });
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn the_larger_term_sets_the_limit() {
        let f = Floor::of(&[
            ("first and second", 0.0006, 0.0008),
            ("first and third", 0.0011, 0.0010),
            ("second and third", 0.0004, 0.0011),
        ]);
        assert_eq!(f.twice_se, (0.0022, "second and third".to_string()));
        assert_eq!(f.twice_gap, (0.0022, "first and third".to_string()));
        // A tie: the standard error term is named.
        assert!(!f.gap_wins());
        assert_eq!(f.limit(), 0.0022);
        // One pair whose gap is above its standard error: twice the gap.
        let g = Floor::of(&[("first and second", 0.003, 0.001)]);
        assert!(g.gap_wins());
        assert_eq!(g.limit(), 0.006);
    }
}
