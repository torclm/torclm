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
}

/// The sets of references besides the standard one, in the order they run.
pub const SETS: [OracleSet; 3] = [
    OracleSet {
        name: "yarn_oracle_match",
        folder: "-yarn4",
        folder_bf16p: "-yarn4",
        tolerances: "-yarn4",
        long: false,
    },
    OracleSet {
        name: "long_oracle_yarn4",
        folder: "-yarn4-long-flash",
        folder_bf16p: "-yarn4-long",
        tolerances: "-yarn4-long",
        long: true,
    },
    OracleSet {
        name: "long_oracle_30k",
        folder: "-long30k-flash",
        folder_bf16p: "-long30k",
        tolerances: "-long30k",
        long: true,
    },
];

impl OracleSet {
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
}
