//! The SASS gate of the PDL contract: what the machine code of a PDL entry does before its
//! `griddepcontrol.wait`.
//!
//! The contract (0.5.0 design §4.1): in a PDL entry, no global load or store of step data, no
//! `return` and no `launch_dependents` before `griddepcontrol.wait`, and every block executes the
//! wait. The compiler may move a load above the wait (a read-only slice is loaded through the
//! non-coherent path, and the wait carries no memory clobber), so the source is not enough: the
//! gate reads `cuobjdump -sass` of the compiled cubins and fails an entry that, before its first
//! wait, has a global load, a global store or reduction, an `EXIT` or the trigger, whose wait is
//! predicated or jumped over, or that has no wait. An L2 prefetch above the wait is allowed and
//! named on the entry's line ([`PREFETCH_OPCODES`], 0.5.0 T7). Planted kernels must show their
//! breach, which proves the gate can fail. The idea is TensorFold's early-load check (see `CREDITS.md`).
//!
//! On `sm_121a`, `griddepcontrol.wait` is spelled `ACQBULK` and `griddepcontrol.launch_dependents`
//! `PREEXIT` (the spellings are recorded with the first run of the gate; a wrong spelling makes
//! the contract-form reader show [`SassViolation::NoWait`], so the gate fails rather than passes).

use std::path::Path;

/// The SASS opcodes of `griddepcontrol.wait`.
pub const WAIT_OPCODES: &[&str] = &["ACQBULK"];

/// The SASS opcodes of `griddepcontrol.launch_dependents`.
pub const TRIGGER_OPCODES: &[&str] = &["PREEXIT"];

/// Control transfers the gate cannot follow before the wait: calls and returns, indirect jumps
/// and branches, absolute jumps (a direct `BRA` is followed: it must not jump past the wait).
pub const CONTROL_OPCODES: &[&str] = &["CALL", "RET", "BRX", "BRXU", "JMX", "JMXU", "JMP"];

/// Opcodes (before the first `.`) that read global memory: `LDG` with any cache hint, the generic
/// `LD` (which may address global memory), the global-to-shared asynchronous copy and the bulk
/// tensor load.
const LOAD_OPCODES: &[&str] = &["LDG", "LD", "LDGSTS", "UTMALDG", "UBLKCP"];

/// Opcodes that write global memory: stores (`STG`, the generic `ST`), reductions and atomics on
/// global or generic addresses (`ATOMS` and `STS` are shared memory, not listed).
const STORE_OPCODES: &[&str] = &["STG", "ST", "RED", "REDG", "ATOM", "ATOMG", "UTMASTG"];

/// Opcodes (before the first `.`) of the L2 prefetches allowed before the wait (0.5.0 T7): the
/// bulk tensor prefetch (`UTMAPF`, what the GEMVs' twins compile to), the bulk prefetch and the
/// cache-control prefetch. They bring lines into the L2 and return nothing to a register, so the
/// gate's rule stays absolute: any load above the wait still fails it. The gate does not see
/// *what* a prefetch reads; that it is the kernel's own weights is the kernel's to keep
/// (`torclm_kernels::prefetch`).
pub const PREFETCH_OPCODES: &[&str] = &["UTMAPF", "UBLKPF", "CCTL"];

/// What a PDL entry does before its wait that the contract forbids. Each carries the offending
/// SASS instruction.
// The names say what happens before the wait; the plan fixes them for the later tasks.
#[allow(clippy::enum_variant_names)]
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum SassViolation {
    /// A global load before the wait.
    LoadBeforeWait(String),
    /// A global store, reduction or atomic before the wait.
    StoreBeforeWait(String),
    /// An `EXIT` before the wait: that block never waits.
    ExitBeforeWait(String),
    /// `launch_dependents` before the wait.
    TriggerBeforeWait(String),
    /// A call, a return, or an indirect or absolute jump before the wait: code the gate cannot
    /// follow (a subroutine that loads, a jump past the wait) runs before it.
    ControlBeforeWait(String),
    /// The wait is predicated, or a branch before it jumps past it: not every thread waits.
    PredicatedWait(String),
    /// The entry has no wait at all.
    NoWait,
}

impl SassViolation {
    /// The variant's name, as [`PLANTED`] spells it.
    pub fn kind(&self) -> &'static str {
        match self {
            SassViolation::LoadBeforeWait(_) => "LoadBeforeWait",
            SassViolation::StoreBeforeWait(_) => "StoreBeforeWait",
            SassViolation::ExitBeforeWait(_) => "ExitBeforeWait",
            SassViolation::TriggerBeforeWait(_) => "TriggerBeforeWait",
            SassViolation::ControlBeforeWait(_) => "ControlBeforeWait",
            SassViolation::PredicatedWait(_) => "PredicatedWait",
            SassViolation::NoWait => "NoWait",
        }
    }
}

impl std::fmt::Display for SassViolation {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            SassViolation::NoWait => write!(f, "NoWait"),
            SassViolation::LoadBeforeWait(line)
            | SassViolation::StoreBeforeWait(line)
            | SassViolation::ExitBeforeWait(line)
            | SassViolation::TriggerBeforeWait(line)
            | SassViolation::ControlBeforeWait(line)
            | SassViolation::PredicatedWait(line) => write!(f, "{} `{line}`", self.kind()),
        }
    }
}

/// The planted entries and the violation each must show: proof that the gate can fail.
pub const PLANTED: &[(&str, &str)] = &[
    ("pdl_probe_early_read_pdl", "LoadBeforeWait"),
    ("pdl_probe_early_store_pdl", "StoreBeforeWait"),
    ("pdl_probe_exit_before_wait_pdl", "ExitBeforeWait"),
];

/// The contract-form entry the gate must find and pass: without it, a dump that holds no PDL
/// entry (or a wrong wait spelling) could not be told from a clean one.
pub const CONTRACT_FORM: &str = "pdl_probe_reader_pdl";

/// Every function of a `cuobjdump -sass` listing: its name and its body (the lines after its
/// `Function :` line, up to the next one).
pub fn functions(sass: &str) -> Vec<(String, String)> {
    let mut out: Vec<(String, String)> = Vec::new();
    for line in sass.lines() {
        if let Some(name) = line.trim().strip_prefix("Function :") {
            out.push((name.trim().to_string(), String::new()));
        } else if let Some((_, body)) = out.last_mut() {
            body.push_str(line);
            body.push('\n');
        }
    }
    out
}

/// One instruction: its address, its guard predicate (`P0`, `!P0`), its opcode and its text.
#[derive(Debug)]
struct Instruction<'a> {
    address: u64,
    predicate: Option<&'a str>,
    opcode: &'a str,
    text: &'a str,
}

impl Instruction<'_> {
    /// The opcode before its first `.` modifier (`LDG` of `LDG.E.CONSTANT`).
    fn base(&self) -> &str {
        self.opcode.split('.').next().unwrap_or(self.opcode)
    }

    /// False for an instruction guarded by `!PT` (never executed).
    fn may_run(&self) -> bool {
        self.predicate != Some("!PT")
    }

    /// True when a predicate other than `PT` guards it: some threads may skip it.
    fn conditional(&self) -> bool {
        matches!(self.predicate, Some(p) if p != "PT")
    }
}

/// The instructions of a function body, and the address of each label (`.L_x_0:` names the next
/// instruction).
fn instructions(body: &str) -> (Vec<Instruction<'_>>, Vec<(&str, u64)>) {
    let mut out = Vec::new();
    let mut pending_labels: Vec<&str> = Vec::new();
    let mut labels = Vec::new();
    for line in body.lines() {
        let line = line.trim();
        if let Some(label) = line.strip_suffix(':')
            && label.starts_with('.')
        {
            pending_labels.push(label);
            continue;
        }
        let Some(rest) = line.strip_prefix("/*") else {
            continue;
        };
        let Some((address, rest)) = rest.split_once("*/") else {
            continue;
        };
        let Ok(address) = u64::from_str_radix(address.trim(), 16) else {
            continue; // An encoding word (`/* 0x000fe2... */`), not an address.
        };
        let text = rest.split(';').next().unwrap_or("").trim();
        if text.is_empty() {
            continue;
        }
        let mut words = text.split_whitespace();
        let first = words.next().unwrap_or("");
        let (predicate, opcode) = match first.strip_prefix('@') {
            Some(p) => (Some(p), words.next().unwrap_or("")),
            None => (None, first),
        };
        labels.extend(pending_labels.drain(..).map(|l| (l, address)));
        out.push(Instruction {
            address,
            predicate,
            opcode,
            text,
        });
    }
    (out, labels)
}

/// The target address of a branch (`BRA 0x40`, ``BRA `(.L_x_1)``), if it names one.
fn branch_target(instruction: &Instruction<'_>, labels: &[(&str, u64)]) -> Option<u64> {
    let operand = instruction
        .text
        .split_once(instruction.opcode)
        .map(|(_, rest)| rest.trim())?;
    if let Some(hex) = operand.strip_prefix("0x") {
        return u64::from_str_radix(hex.trim(), 16).ok();
    }
    let label = operand.trim_start_matches("`(").trim_end_matches(')');
    labels.iter().find(|(l, _)| *l == label).map(|(_, a)| *a)
}

/// What a PDL entry's body does before its first wait that the contract forbids (empty when it
/// keeps the contract).
pub fn pdl_violations(body: &str) -> Vec<SassViolation> {
    let (code, labels) = instructions(body);
    let Some(wait) = code
        .iter()
        .position(|i| i.may_run() && WAIT_OPCODES.contains(&i.base()))
    else {
        return vec![SassViolation::NoWait];
    };
    let wait_at = code[wait].address;
    let mut found = Vec::new();
    if code[wait].conditional() {
        found.push(SassViolation::PredicatedWait(code[wait].text.to_string()));
    }
    for i in code[..wait].iter().filter(|i| i.may_run()) {
        let line = i.text.to_string();
        let base = i.base();
        if LOAD_OPCODES.contains(&base) {
            found.push(SassViolation::LoadBeforeWait(line));
        } else if STORE_OPCODES.contains(&base) {
            found.push(SassViolation::StoreBeforeWait(line));
        } else if base == "EXIT" {
            found.push(SassViolation::ExitBeforeWait(line));
        } else if TRIGGER_OPCODES.contains(&base) {
            found.push(SassViolation::TriggerBeforeWait(line));
        } else if CONTROL_OPCODES.contains(&base) {
            found.push(SassViolation::ControlBeforeWait(line));
        } else if base == "BRA" && branch_target(i, &labels).is_none_or(|to| to > wait_at) {
            // A jump past the wait (or to where the gate cannot tell) skips it for some threads.
            found.push(SassViolation::PredicatedWait(line));
        }
    }
    found
}

/// The prefetches ([`PREFETCH_OPCODES`]) a PDL entry's body issues before its first wait, as
/// written in the listing (empty when it has none, or no wait).
pub fn prefetches_before_wait(body: &str) -> Vec<String> {
    let (code, _) = instructions(body);
    let Some(wait) = code
        .iter()
        .position(|i| i.may_run() && WAIT_OPCODES.contains(&i.base()))
    else {
        return Vec::new();
    };
    code[..wait]
        .iter()
        .filter(|i| i.may_run() && PREFETCH_OPCODES.contains(&i.base()))
        .map(|i| i.text.to_string())
        .collect()
}

/// True for an entry the gate checks: a `*_pdl` entry or one of `extra` (the PDL kernels of the
/// serving path, from 0.5.0 T4).
fn checked(name: &str, extra: &[&str]) -> bool {
    name.ends_with("_pdl") || extra.contains(&name)
}

/// The gate over every function of `sass`: each [`PLANTED`] entry shows its violation, the
/// [`CONTRACT_FORM`] entry is found, and every other checked entry (`*_pdl` and `extra`) shows
/// none. Returns the problems (empty when the gate passes) and one line per checked entry.
pub fn gate(sass: &str, extra: &[&str]) -> (Vec<String>, Vec<String>) {
    let all = functions(sass);
    let mut problems = Vec::new();
    let mut lines = Vec::new();
    for (name, body) in all.iter().filter(|(name, _)| checked(name, extra)) {
        let violations = pdl_violations(body);
        let shown: Vec<String> = violations.iter().map(ToString::to_string).collect();
        let prefetches = prefetches_before_wait(body);
        lines.push(format!(
            "{name}: {}{}",
            if shown.is_empty() {
                "keeps the contract".to_string()
            } else {
                shown.join("; ")
            },
            if prefetches.is_empty() {
                String::new()
            } else {
                format!(" (prefetch before the wait: {})", prefetches.join("; "))
            }
        ));
        match PLANTED.iter().find(|(entry, _)| entry == name) {
            Some((_, must)) if !violations.iter().any(|v| v.kind() == *must) => problems.push(
                format!("planted {name} does not show {must} (shows: {shown:?})"),
            ),
            Some(_) => {}
            None if !violations.is_empty() => {
                problems.push(format!("{name}: {}", shown.join("; ")))
            }
            None => {}
        }
    }
    for name in PLANTED
        .iter()
        .map(|(n, _)| *n)
        .chain([CONTRACT_FORM])
        .chain(extra.iter().copied())
    {
        if !all.iter().any(|(f, _)| f == name) {
            problems.push(format!("{name} is not in the SASS"));
        }
    }
    (problems, lines)
}

/// Every `*.sass` file of `dir`, in name order, concatenated.
pub fn read_dir(dir: &Path) -> Result<String, String> {
    let mut paths: Vec<_> = std::fs::read_dir(dir)
        .map_err(|e| format!("{}: {e} (the `sass` stage writes it)", dir.display()))?
        .filter_map(|e| e.ok().map(|e| e.path()))
        .filter(|p| p.extension().is_some_and(|e| e == "sass"))
        .collect();
    paths.sort();
    if paths.is_empty() {
        return Err(format!(
            "no .sass file in {} (the `sass` stage writes them)",
            dir.display()
        ));
    }
    let mut text = String::new();
    for path in paths {
        text += &std::fs::read_to_string(&path).map_err(|e| format!("{}: {e}", path.display()))?;
    }
    Ok(text)
}

/// Writes the cubin of every kernel module embedded in this program into `dir` (created if
/// missing), one `<module>.cubin` each, for `cuobjdump -sass`. Returns how many were written; a
/// module without a cubin (PTX only: not built with `--materialize-cubin`) is an error.
pub fn dump_cubins(dir: &Path) -> Result<usize, String> {
    use cuda_core::embedded::{ArtifactPayloadKind, embedded_modules_from_current_exe};
    std::fs::create_dir_all(dir).map_err(|e| format!("{}: {e}", dir.display()))?;
    let modules = embedded_modules_from_current_exe().map_err(|e| e.to_string())?;
    for (i, module) in modules.iter().enumerate() {
        let cubin = module
            .payload(ArtifactPayloadKind::Cubin)
            .ok_or_else(|| format!("module {} has no cubin", module.name()))?;
        let stem: String = module
            .name()
            .chars()
            .map(|c| if c.is_ascii_alphanumeric() { c } else { '_' })
            .collect();
        let path = dir.join(format!("{i:03}-{stem}.cubin"));
        std::fs::write(&path, cubin).map_err(|e| format!("{}: {e}", path.display()))?;
    }
    Ok(modules.len())
}

#[cfg(test)]
mod tests {
    use super::*;

    const CLEAN: &str = include_str!("sass/fixtures/clean.sass");
    const VIOLATIONS: &str = include_str!("sass/fixtures/violations.sass");
    /// `gemv_rows_pdl`'s listing up to just past its wait (0.5.0 T7's build), and the same with a
    /// planted load beside the prefetch.
    const PREFETCH: &str = include_str!("sass/fixtures/prefetch.sass");

    fn body(sass: &str, name: &str) -> String {
        functions(sass)
            .into_iter()
            .find(|(n, _)| n == name)
            .unwrap_or_else(|| panic!("{name} in the fixture"))
            .1
    }

    #[test]
    fn sass_finds_every_function() {
        let names: Vec<String> = functions(CLEAN).into_iter().map(|(n, _)| n).collect();
        assert_eq!(names, ["pdl_probe_reader_pdl", "pdl_probe_looping_pdl"]);
        let names: Vec<String> = functions(VIOLATIONS).into_iter().map(|(n, _)| n).collect();
        assert_eq!(
            names,
            [
                "planted_load_pdl",
                "planted_store_pdl",
                "planted_exit_pdl",
                "planted_trigger_pdl",
                "planted_predicated_pdl",
                "planted_branch_over_pdl",
                "planted_no_wait_pdl",
                "planted_call_pdl",
                "planted_indirect_branch_pdl",
                "planted_indirect_jump_pdl",
                "planted_jump_pdl",
                "planted_return_pdl",
            ]
        );
        // A body holds its own instructions only.
        let first = body(CLEAN, "pdl_probe_reader_pdl");
        assert!(first.contains("PREEXIT") && !first.contains("ATOMS"));
    }

    #[test]
    fn sass_passes_a_clean_entry() {
        assert_eq!(pdl_violations(&body(CLEAN, "pdl_probe_reader_pdl")), []);
        // Shared-memory loads and atomics and a backward loop before the wait are allowed.
        assert_eq!(pdl_violations(&body(CLEAN, "pdl_probe_looping_pdl")), []);
    }

    #[test]
    fn sass_flags_each_violation() {
        let cases = [
            (
                "planted_load_pdl",
                SassViolation::LoadBeforeWait("@!P0 LDG.E.CONSTANT R7, desc[UR4][R2.64]".into()),
            ),
            (
                "planted_store_pdl",
                SassViolation::StoreBeforeWait("@!P0 STG.E desc[UR4][R2.64], R5".into()),
            ),
            (
                "planted_exit_pdl",
                SassViolation::ExitBeforeWait("@!P0 EXIT".into()),
            ),
            (
                "planted_trigger_pdl",
                SassViolation::TriggerBeforeWait("PREEXIT".into()),
            ),
            (
                "planted_predicated_pdl",
                SassViolation::PredicatedWait("@P0 ACQBULK".into()),
            ),
            (
                "planted_branch_over_pdl",
                SassViolation::PredicatedWait("@P0 BRA 0x40".into()),
            ),
            ("planted_no_wait_pdl", SassViolation::NoWait),
            (
                "planted_call_pdl",
                SassViolation::ControlBeforeWait("CALL.REL.NOINC 0x80".into()),
            ),
            (
                "planted_indirect_branch_pdl",
                SassViolation::ControlBeforeWait("BRX R2 -0x20".into()),
            ),
            (
                "planted_indirect_jump_pdl",
                SassViolation::ControlBeforeWait("JMX R2".into()),
            ),
            (
                "planted_jump_pdl",
                SassViolation::ControlBeforeWait("JMP 0x80".into()),
            ),
            (
                "planted_return_pdl",
                SassViolation::ControlBeforeWait("RET.REL.NODEC R20 0x0".into()),
            ),
        ];
        for (name, want) in cases {
            assert_eq!(pdl_violations(&body(VIOLATIONS, name)), [want], "{name}");
        }
    }

    #[test]
    fn sass_allows_prefetch_only() {
        // The bulk tensor prefetch of the block's weight rows, predicated on thread 0, above the
        // wait: the contract holds, and the prefetch is named.
        let clean = body(PREFETCH, "gemv_rows_pdl");
        assert_eq!(pdl_violations(&clean), []);
        assert_eq!(
            prefetches_before_wait(&clean),
            ["@!UP0 UTMAPF.L2.2D [UR4], [UR6]"]
        );
        // A load beside it is still a violation.
        assert_eq!(
            pdl_violations(&body(PREFETCH, "planted_prefetch_and_load_pdl")),
            [SassViolation::LoadBeforeWait(
                "LDG.E.CONSTANT R7, desc[UR4][R2.64]".into()
            )]
        );
        // No prefetch opcode is a load or a store opcode.
        for opcode in PREFETCH_OPCODES {
            assert!(!LOAD_OPCODES.contains(opcode) && !STORE_OPCODES.contains(opcode));
        }
        // The gate names the prefetch on the entry's line.
        let (_, lines) = gate(PREFETCH, &[]);
        assert!(
            lines.contains(
                &"gemv_rows_pdl: keeps the contract (prefetch before the wait: \
              @!UP0 UTMAPF.L2.2D [UR4], [UR6])"
                    .to_string()
            )
        );
    }

    #[test]
    fn the_gate_needs_the_planted_entries_and_the_contract_form() {
        // The fixtures hold neither the probe's planted entries nor all checked entries clean.
        let (problems, lines) = gate(&format!("{CLEAN}{VIOLATIONS}"), &[]);
        assert_eq!(lines.len(), 14, "{lines:?}");
        for (name, _) in PLANTED {
            assert!(
                problems
                    .iter()
                    .any(|p| p == &format!("{name} is not in the SASS")),
                "{problems:?}"
            );
        }
        assert!(
            problems
                .iter()
                .any(|p| p.starts_with("planted_load_pdl: LoadBeforeWait"))
        );
        // The probe's own names, with the right breaches: only the clean reader is left.
        let renamed = VIOLATIONS
            .replace("planted_load_pdl", "pdl_probe_early_read_pdl")
            .replace("planted_store_pdl", "pdl_probe_early_store_pdl")
            .replace("planted_exit_pdl", "pdl_probe_exit_before_wait_pdl");
        let only_planted: String = functions(&renamed)
            .into_iter()
            .filter(|(n, _)| n.starts_with("pdl_probe_"))
            .map(|(n, b)| format!("\t\tFunction : {n}\n{b}"))
            .collect();
        let (problems, _) = gate(&format!("{CLEAN}{only_planted}"), &[]);
        assert_eq!(problems, Vec::<String>::new());
        // A planted entry that keeps the contract fails the gate.
        let swapped = only_planted.replace(
            "Function : pdl_probe_early_read_pdl",
            "Function : pdl_probe_early_read_pdl_x",
        );
        let clean_planted = format!(
            "\t\tFunction : pdl_probe_early_read_pdl\n{}",
            body(CLEAN, "pdl_probe_reader_pdl")
        );
        let (problems, _) = gate(&format!("{CLEAN}{swapped}{clean_planted}"), &[]);
        assert!(
            problems
                .iter()
                .any(|p| p.starts_with("planted pdl_probe_early_read_pdl does not show")),
            "{problems:?}"
        );
        // An entry named by `extra` is checked even without the suffix, and must be present.
        let (problems, _) = gate(CLEAN, &["some_kernel"]);
        assert!(
            problems
                .iter()
                .any(|p| p == "some_kernel is not in the SASS")
        );
    }
}
