//! The sets of references beside the standard one, and where each mode finds them.

use std::path::{Path, PathBuf};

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

/// The suffix of the `--exact` standard references regenerated with FP32 reductions only (the
/// owner's decision of 9 December 2026): `<revision>-fp32r`. The other sets were not regenerated:
/// a set whose `<revision>-fp32r<set>` folder does not exist keeps its `<revision><set>` one.
pub const FP32_REDUCTIONS: &str = "-fp32r";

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
    /// (`exact`: the `--exact` references). The tolerances are `<stem><set>.json`, `<stem>` the
    /// standard file's name without `.json`. A standard file of a later version than a set's
    /// (`…-v3.json`, from a third reference made for the standard set only) leaves the set on its
    /// own latest file: when `<stem><set>.json` does not exist (`exists`), the same name with each
    /// earlier version (`-v2`, then none) is tried, and the first that exists is the set's. In the
    /// same way, a standard folder `<revision>-fp32r` ([`FP32_REDUCTIONS`]) whose set has no
    /// `<revision>-fp32r<set>` folder leaves the set on `<revision><set>`.
    pub fn paths(
        &self,
        oracle_dir: &str,
        tolerances: &str,
        exact: bool,
        exists: &dyn Fn(&Path) -> bool,
    ) -> (PathBuf, PathBuf) {
        let stem = tolerances.strip_suffix(".json").unwrap_or(tolerances);
        let folder = if exact {
            self.folder
        } else {
            self.folder_bf16p
        };
        let own_folder = PathBuf::from(format!("{oracle_dir}{folder}"));
        let folder = oracle_dir
            .strip_suffix(FP32_REDUCTIONS)
            .map(|earlier| PathBuf::from(format!("{earlier}{folder}")))
            .filter(|earlier| !exists(&own_folder) && exists(earlier))
            .unwrap_or(own_folder);
        let own = PathBuf::from(format!("{stem}{}.json", self.tolerances));
        let tolerances = earlier_versions(stem)
            .map(|earlier| PathBuf::from(format!("{earlier}{}.json", self.tolerances)))
            .find(|p| exists(p))
            .filter(|_| !exists(&own))
            .unwrap_or(own);
        (folder, tolerances)
    }
}

/// The stems of a versioned tolerances file's earlier versions, latest first: `…-v3` gives
/// `…-v2` then `…` (the first file had no suffix); an unversioned stem gives none.
fn earlier_versions(stem: &str) -> impl Iterator<Item = String> + '_ {
    let (base, version) = match stem.rsplit_once("-v") {
        Some((base, v)) => match v.parse::<u32>() {
            Ok(v) if v >= 2 => (base, v),
            _ => (stem, 1),
        },
        None => (stem, 1),
    };
    (1..version).rev().map(move |v| {
        if v == 1 {
            base.to_string()
        } else {
            format!("{base}-v{v}")
        }
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn each_mode_finds_its_own_sets() {
        let (dir, tol) = ("oracles/q/r-bf16p", "oracles/q/tolerances-r-bf16p.json");
        let none = |_: &Path| false;
        let long = SETS[1].paths(dir, tol, false, &none);
        assert_eq!(long.0, PathBuf::from("oracles/q/r-bf16p-yarn4-long"));
        assert_eq!(
            long.1,
            PathBuf::from("oracles/q/tolerances-r-bf16p-yarn4-long.json")
        );
        let exact = SETS[1].paths("oracles/q/r", "oracles/q/tolerances-r-v2.json", true, &none);
        assert_eq!(exact.0, PathBuf::from("oracles/q/r-yarn4-long-flash"));
        assert_eq!(
            exact.1,
            PathBuf::from("oracles/q/tolerances-r-v2-yarn4-long.json")
        );
        assert_eq!(
            SETS[0].paths(dir, tol, false, &none).0,
            PathBuf::from("oracles/q/r-bf16p-yarn4")
        );
    }

    #[test]
    fn the_nvfp4_tc_route_finds_its_tolerances() {
        // 0.7.0 V4: the default mode's NVFP4 run keeps the first references' folder and takes the
        // tc route's tolerances (V3: third reference `-bf16p-kv8-tc`, YaRN `-yarn4-tc`).
        let dir =
            "oracles/nvidia-qwen3-8b-nvfp4/ccd10a893cbca613259517c3efe08e151ddf2b8e-bf16p-kv8";
        let tol = "oracles/nvidia-qwen3-8b-nvfp4/tolerances-ccd10a89-bf16p-kv8-tc.json";
        let (folder, tolerances) = SETS[0].paths(dir, tol, false, &|_: &Path| false);
        assert_eq!(folder, PathBuf::from(format!("{dir}-yarn4")));
        assert_eq!(
            tolerances,
            PathBuf::from(
                "oracles/nvidia-qwen3-8b-nvfp4/tolerances-ccd10a89-bf16p-kv8-tc-yarn4.json"
            )
        );
    }

    #[test]
    fn a_later_standard_file_leaves_a_set_on_its_own_latest() {
        let have = |names: &'static [&'static str]| {
            move |p: &Path| names.iter().any(|n| p == Path::new(n))
        };
        let yarn = &SETS[0];
        // The standard set has a -v3 file, the YaRN set only -v2 and the first: -v2 is taken.
        let files = have(&["o/tolerances-r-v2-yarn4.json", "o/tolerances-r-yarn4.json"]);
        let (_, tol) = yarn.paths("o/r", "o/tolerances-r-v3.json", true, &files);
        assert_eq!(tol, PathBuf::from("o/tolerances-r-v2-yarn4.json"));
        // Its own -v3, when it exists, wins.
        let files = have(&[
            "o/tolerances-r-v3-yarn4.json",
            "o/tolerances-r-v2-yarn4.json",
        ]);
        let (_, tol) = yarn.paths("o/r", "o/tolerances-r-v3.json", true, &files);
        assert_eq!(tol, PathBuf::from("o/tolerances-r-v3-yarn4.json"));
        // Only the first file: taken. None at all: the set's own name (the read then fails).
        let files = have(&["o/tolerances-r-yarn4.json"]);
        let (_, tol) = yarn.paths("o/r", "o/tolerances-r-v3.json", true, &files);
        assert_eq!(tol, PathBuf::from("o/tolerances-r-yarn4.json"));
        let (_, tol) = yarn.paths("o/r", "o/tolerances-r-v3.json", true, &|_: &Path| false);
        assert_eq!(tol, PathBuf::from("o/tolerances-r-v3-yarn4.json"));
        // The default mode's stems carry no version: nothing else is tried.
        let (_, tol) = yarn.paths("o/r-bf16p", "o/tolerances-r-bf16p.json", false, &files);
        assert_eq!(tol, PathBuf::from("o/tolerances-r-bf16p-yarn4.json"));
        assert_eq!(
            earlier_versions("t-r-v3").collect::<Vec<_>>(),
            ["t-r-v2", "t-r"]
        );
        assert_eq!(earlier_versions("t-r-bf16p").count(), 0);
        // A standard folder regenerated with FP32 reductions: a set without its own keeps the
        // revision's; with its own, its own.
        let files = have(&["o/r-yarn4", "o/tolerances-r-v2-yarn4.json"]);
        let (folder, tol) = yarn.paths("o/r-fp32r", "o/tolerances-r-v4.json", true, &files);
        assert_eq!(folder, PathBuf::from("o/r-yarn4"));
        assert_eq!(tol, PathBuf::from("o/tolerances-r-v2-yarn4.json"));
        let files = have(&["o/r-yarn4", "o/r-fp32r-yarn4"]);
        let (folder, _) = yarn.paths("o/r-fp32r", "o/tolerances-r-v4.json", true, &files);
        assert_eq!(folder, PathBuf::from("o/r-fp32r-yarn4"));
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
