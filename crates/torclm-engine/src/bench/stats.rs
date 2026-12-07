//! Repeated runs and what is kept of them: the median and the range.

/// How many runs a measurement makes: untimed warm-ups first, then timed runs.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct Repeats {
    /// Runs made and thrown away first.
    pub warmups: usize,
    /// Runs timed.
    pub runs: usize,
}

/// Runs `one` [`Repeats::warmups`] times, then [`Repeats::runs`] times; the timed runs'
/// results, in order. The first error stops it.
pub fn repeat<T>(
    repeats: Repeats,
    mut one: impl FnMut() -> Result<T, String>,
) -> Result<Vec<T>, String> {
    for _ in 0..repeats.warmups {
        one()?;
    }
    (0..repeats.runs).map(|_| one()).collect()
}

/// The median (the upper middle for an even count); an error, not a panic, when there is no
/// value, so a measurement fails and the others still run.
pub fn median(values: &[f64]) -> Result<f64, String> {
    let mut values = values.to_vec();
    values.sort_by(f64::total_cmp);
    values
        .get(values.len() / 2)
        .copied()
        .ok_or_else(|| "no measurement to take the median of".to_string())
}

/// The values, `digits` after the point, comma separated.
pub fn list(values: &[f64], digits: usize) -> String {
    values
        .iter()
        .map(|v| format!("{v:.digits$}"))
        .collect::<Vec<_>>()
        .join(", ")
}

/// The median and the range of a measurement's timed runs.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Summary {
    /// The median ([`median`]).
    pub median: f64,
    /// The smallest run.
    pub min: f64,
    /// The largest run.
    pub max: f64,
    /// Timed runs.
    pub runs: usize,
}

impl Summary {
    /// The summary of `values`; an error when there is none.
    pub fn of(values: &[f64]) -> Result<Summary, String> {
        Ok(Summary {
            median: median(values)?,
            min: values.iter().copied().fold(f64::INFINITY, f64::min),
            max: values.iter().copied().fold(f64::NEG_INFINITY, f64::max),
            runs: values.len(),
        })
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn the_median_of_nothing_is_an_error_not_a_panic() {
        assert_eq!(median(&[5.0, 1.0, 3.0]), Ok(3.0));
        assert_eq!(median(&[4.0, 1.0]), Ok(4.0));
        assert!(median(&[]).is_err());
    }

    #[test]
    fn a_summary_keeps_the_median_and_the_range() {
        let s = Summary::of(&[14.2, 14.31, 14.25, 14.29, 14.27]).unwrap();
        assert_eq!((s.median, s.min, s.max, s.runs), (14.27, 14.2, 14.31, 5));
        assert!(Summary::of(&[]).is_err());
    }

    #[test]
    fn warmups_are_run_and_dropped() {
        let mut n = 0;
        let kept = repeat(
            Repeats {
                warmups: 1,
                runs: 3,
            },
            || {
                n += 1;
                Ok(n)
            },
        )
        .unwrap();
        assert_eq!(kept, vec![2, 3, 4]);
        assert_eq!(list(&[1.0, 2.26], 1), "1.0, 2.3");
    }
}
