//! The sets of references beside the standard one, and where each mode finds them.

use std::path::PathBuf;

/// A set of references beside the standard one: its check, and the suffixes that name its
/// folder (after `--oracle-dir`) and its tolerances (before the `.json` of `--tolerances`).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct OracleSet {
    /// The check's name.
    pub name: &'static str,
    /// `--oracle-dir <dir>` gives the set's folder `<dir><folder>` (exact mode).
    pub folder: &'static str,
    /// The same in the default mode, whose first references (`torclm_bf16p`) are made without an
    /// SDPA backend: `<dir><folder_bf16p>`.
    pub folder_bf16p: &'static str,
    /// `--tolerances <stem>.json` gives the set's tolerances `<stem><tolerances>.json`.
    pub tolerances: &'static str,
    /// Long prompts: the geometry is sized from them, and the check runs only when `--only`
    /// names it (tens of minutes; the quadratic prefill attention).
    pub long: bool,
    /// In the default mode the set's result is informative, never a failure of the run (the
    /// owner's decision of 7 December 2026 for the long YaRN set: its limit, derived from two
    /// PyTorch references, did not span the tensor cores' truncating accumulation). Under
    /// `--exact` it is blocking as every set.
    pub informative_by_default: bool,
}

/// The sets of references besides the standard one, in the order they run.
pub const SETS: [OracleSet; 3] = [
    OracleSet {
        name: "yarn_oracle_match",
        folder: "-yarn4",
        folder_bf16p: "-yarn4",
        tolerances: "-yarn4",
        long: false,
        informative_by_default: false,
    },
    OracleSet {
        name: "long_oracle_yarn4",
        folder: "-yarn4-long-flash",
        folder_bf16p: "-yarn4-long",
        tolerances: "-yarn4-long",
        long: true,
        informative_by_default: true,
    },
    OracleSet {
        name: "long_oracle_30k",
        folder: "-long30k-flash",
        folder_bf16p: "-long30k",
        tolerances: "-long30k",
        long: true,
        informative_by_default: false,
    },
];

impl OracleSet {
    /// The line the run prints for the set's `result`, and whether it fails the run: `PASS` or
    /// `FAIL` when the set is blocking; in the default mode, for an informative set, an `INFO`
    /// line with the would-be verdict (`PASS`, or `OVER LIMIT` and the clauses), never a failure.
    pub fn outcome(&self, exact: bool, result: &Result<(), String>) -> (String, bool) {
        if self.informative_by_default && !exact {
            let verdict = match result {
                Ok(()) => "PASS".to_string(),
                Err(detail) => format!("OVER LIMIT: {detail}"),
            };
            return (
                format!(
                    "INFO {} (informative in the default mode, owner's decision of 7 December \
                     2026): {verdict}",
                    self.name
                ),
                false,
            );
        }
        match result {
            Ok(()) => (format!("PASS {}", self.name), false),
            Err(detail) => (format!("FAIL {}: {detail}", self.name), true),
        }
    }

    /// The set's folder and tolerances, from the standard ones' paths, for the run's precision
    /// (`exact`: the `--exact` references).
    pub fn paths(&self, oracle_dir: &str, tolerances: &str, exact: bool) -> (PathBuf, PathBuf) {
        let stem = tolerances.strip_suffix(".json").unwrap_or(tolerances);
        let folder = if exact {
            self.folder
        } else {
            self.folder_bf16p
        };
        (
            PathBuf::from(format!("{oracle_dir}{folder}")),
            PathBuf::from(format!("{stem}{}.json", self.tolerances)),
        )
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn each_mode_finds_its_own_sets() {
        let (dir, tol) = ("oracles/q/r-bf16p", "oracles/q/tolerances-r-bf16p.json");
        let long = SETS[1].paths(dir, tol, false);
        assert_eq!(long.0, PathBuf::from("oracles/q/r-bf16p-yarn4-long"));
        assert_eq!(
            long.1,
            PathBuf::from("oracles/q/tolerances-r-bf16p-yarn4-long.json")
        );
        let exact = SETS[1].paths("oracles/q/r", "oracles/q/tolerances-r-v2.json", true);
        assert_eq!(exact.0, PathBuf::from("oracles/q/r-yarn4-long-flash"));
        assert_eq!(
            exact.1,
            PathBuf::from("oracles/q/tolerances-r-v2-yarn4-long.json")
        );
        assert_eq!(
            SETS[0].paths(dir, tol, false).0,
            PathBuf::from("oracles/q/r-bf16p-yarn4")
        );
    }

    #[test]
    fn the_long_yarn_set_is_informative_only_in_the_default_mode() {
        let (long, yarn) = (&SETS[1], &SETS[0]);
        assert_eq!(long.name, "long_oracle_yarn4");
        let over: Result<(), String> = Err("long-1-40k: clause (e)".to_string());
        let (line, fails) = long.outcome(false, &over);
        assert!(!fails);
        assert!(line.starts_with("INFO long_oracle_yarn4 (informative in the default mode"));
        assert!(
            line.ends_with("OVER LIMIT: long-1-40k: clause (e)"),
            "{line}"
        );
        assert_eq!(
            long.outcome(false, &Ok(())).0.split(": ").last(),
            Some("PASS")
        );
        // Under --exact it blocks, as every other set does in both modes.
        assert_eq!(
            long.outcome(true, &over),
            (
                "FAIL long_oracle_yarn4: long-1-40k: clause (e)".to_string(),
                true
            )
        );
        for set in [yarn, &SETS[2]] {
            for exact in [false, true] {
                assert!(set.outcome(exact, &over).1, "{} blocks", set.name);
                assert_eq!(
                    set.outcome(exact, &Ok(())),
                    (format!("PASS {}", set.name), false)
                );
            }
        }
    }
}
