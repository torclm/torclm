//! `--widest-pair`: every limit from the widest of the three pairs of three references, for a
//! lossy mode (the owner's rule of 7 December 2026: "the limit comes from the widest gap among
//! them, by the existing method otherwise"; ruling M4b-4 of 10 December 2026).

use serde_json::{Value, json};
use torclm_oracle::{OracleFile, Spread, spread_between};

/// The pairs, in the order the file lists them.
pub(super) const PAIRS: [&str; 3] = ["first and second", "first and third", "second and third"];

/// What the method is, written in the file and printed.
pub(super) const METHOD: &str = "every limit is twice the widest of the three pairs of references (first and second, first and third, second and third), measure by measure: delta from the largest gap shift, epsilon from the largest top-1 difference, epsilon_mean and epsilon_nll from the largest per-prompt mean and NLL differences, epsilon_nll_corpus from the largest pairwise standard error of the corpus NLL difference; the second and third pair is measured on the first reference's positions and ids (its uncertain positions, plausible ids and greedy ids), with the second's log-probabilities in place of the first's; the second and the third must each pass the rule against the first under these limits; the engine's numbers play no part (the owner's rule of 7 December 2026 for lossy modes)";

/// The widest spread of the three pairs, measure by measure, and which pair gave each.
pub(super) struct Widest {
    /// The spread the limits are twice of.
    pub(super) spread: Spread,
    /// The second and third references' own spread.
    pub(super) between: Spread,
    /// For each measure, its name and the index in [`PAIRS`] of the pair that gave it.
    pub(super) from: [(&'static str, usize); 5],
}

/// The widest of `pairs` (first-second, first-third, second-third), measure by measure; on a tie
/// the earlier pair is named.
fn widest_of(pairs: [&Spread; 3]) -> (Spread, [(&'static str, usize); 5]) {
    let pick = |f: fn(&Spread) -> f64| {
        let mut best = 0;
        for i in 1..3 {
            if f(pairs[i]) > f(pairs[best]) {
                best = i;
            }
        }
        (f(pairs[best]), best)
    };
    let gap = pick(|s| s.gap_shift);
    let top1 = pick(|s| s.top1);
    let mean = pick(|s| s.mean_abs);
    let nll = pick(|s| s.nll);
    let se = pick(|s| s.nll_corpus_standard_error);
    let corpus = pairs[se.1].nll_corpus;
    let spread = Spread {
        gap_shift: gap.0,
        top1: top1.0,
        mean_abs: mean.0,
        nll: nll.0,
        nll_corpus: corpus,
        nll_corpus_standard_error: se.0,
    };
    let from = [
        ("gap_shift", gap.1),
        ("top1", top1.1),
        ("mean_abs", mean.1),
        ("nll", nll.1),
        ("nll_corpus_standard_error", se.1),
    ];
    (spread, from)
}

/// Measures the second and third pair and takes the widest of the three.
pub(super) fn measure(
    first: &[OracleFile],
    second: &[OracleFile],
    third: &[OracleFile],
    first_second: &Spread,
    first_third: &Spread,
) -> Result<Widest, String> {
    let between = spread_between(first, second, third).map_err(|e| e.to_string())?;
    let (spread, from) = widest_of([first_second, first_third, &between]);
    Ok(Widest {
        spread,
        between,
        from,
    })
}

impl Widest {
    /// One printed line per measure: its widest value and the pair it came from.
    pub(super) fn lines(&self) -> Vec<String> {
        let b = &self.between;
        let mut lines = vec![format!(
            "spread, second and third: gap_shift {} top1 {} mean_abs {} nll {} nll_corpus {} nll_corpus_standard_error {}",
            b.gap_shift, b.top1, b.mean_abs, b.nll, b.nll_corpus, b.nll_corpus_standard_error
        )];
        for (name, at) in self.from {
            lines.push(format!(
                "widest {name}: {} ({})",
                self.value(name),
                PAIRS[at]
            ));
        }
        lines
    }

    fn value(&self, name: &str) -> f64 {
        let s = &self.spread;
        match name {
            "gap_shift" => s.gap_shift,
            "top1" => s.top1,
            "mean_abs" => s.mean_abs,
            "nll" => s.nll,
            _ => s.nll_corpus_standard_error,
        }
    }

    /// Writes the method and the measures into the tolerances document.
    pub(super) fn record(&self, doc: &mut Value) {
        let b = &self.between;
        doc["limits_method"] = json!("widest_pair");
        doc["method"] = json!(METHOD);
        doc["spread_second_third"] = json!({
            "gap_shift": b.gap_shift, "top1": b.top1, "mean_abs": b.mean_abs, "nll": b.nll,
            "nll_corpus": b.nll_corpus, "nll_corpus_standard_error": b.nll_corpus_standard_error,
        });
        doc["spread_widest"] = Value::Object(
            self.from
                .iter()
                .map(|&(name, at)| {
                    (
                        name.to_string(),
                        json!({"value": self.value(name), "pair": PAIRS[at]}),
                    )
                })
                .collect(),
        );
        doc["corpus_limit"] = json!(
            "epsilon_nll_corpus is twice the widest of the three pairwise standard errors of the corpus NLL difference among the three references (first and second, first and third, second and third): for each pair sqrt(sum over prompts of S_i^2) / N, S_i the prompt's summed NLL difference on the first reference's greedy ids, N the positions of all prompts; the other tolerances are twice the widest pair's spread too (see method); the engine's numbers play no part"
        );
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn s(v: [f64; 5]) -> Spread {
        Spread {
            gap_shift: v[0],
            top1: v[1],
            mean_abs: v[2],
            nll: v[3],
            nll_corpus: v[4] / 2.0,
            nll_corpus_standard_error: v[4],
        }
    }

    #[test]
    fn each_measure_takes_its_own_widest_pair() {
        let a = s([0.5, 0.1, 0.3, 0.01, 0.002]);
        let b = s([0.25, 0.2, 0.1, 0.03, 0.001]);
        let c = s([0.25, 0.15, 0.2, 0.02, 0.004]);
        let (w, from) = widest_of([&a, &b, &c]);
        assert_eq!(
            (
                w.gap_shift,
                w.top1,
                w.mean_abs,
                w.nll,
                w.nll_corpus_standard_error
            ),
            (0.5, 0.2, 0.3, 0.03, 0.004)
        );
        assert_eq!(w.nll_corpus, 0.002); // the corpus value of the pair the SE came from
        let pairs: Vec<usize> = from.iter().map(|f| f.1).collect();
        assert_eq!(pairs, [0, 1, 0, 1, 2]);
    }
}
