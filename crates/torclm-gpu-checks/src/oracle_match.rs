//! `oracle_match`: the engine against the transformers references, under the rule and the
//! tolerances fixed before the engine's first forward pass (`torclm-oracle`, `docs/checks.md`).
//!
//! For each oracle file: the free run (the engine decodes on its own from the prompt's ids, as
//! many ids as the references did, stopping at the manifest's EOS ids) judged by
//! [`free_run`]; the teacher-forced run (the prompt prefilled, then the reference's greedy ids
//! fed one at a time, the references' own shape) judged by [`teacher_forced`]; then clause (f)
//! over the whole corpus by [`corpus_nll`]. It passes only if every prompt passes both and the
//! corpus passes. Generic: the family comes from the registry, nothing here names a model.
//!
//! The references made with `--hf-overrides` (YaRN) record them in their manifest, and the
//! engine runs with the same. Besides the standard set (`--oracle-dir`), the sets of [`SETS`]
//! sit beside it under fixed suffixes, each a check of its own: the standard prompts with YaRN,
//! and the long prompts (with YaRN to 118,473 tokens, and one of 29,888 without), whose
//! geometry is sized from their prompts ([`Geometry::long`]).

use std::path::{Path, PathBuf};
use std::time::{Duration, Instant};

use torclm_engine::{
    EngineError, GenerateOptions, Generated, Session, SessionOptions, generate, score,
};
use torclm_gpu::{DEFAULT_HOST_RESERVE_BYTES, Gpu};
use torclm_model::{Family, HfOverrides};
use torclm_oracle::{
    FreeRun, Manifest, OracleFile, PositionScores, RopeDump, Tolerances, corpus_nll, free_run,
    read_dir, read_tolerances_for, teacher_forced,
};
use torclm_reference::rope_match::{OtherTable, reference_pos_freqs};

/// The context cap of a request (the engine's M2 default).
const CONTEXT: usize = 4096;

/// The KV pool the checks load the model with: 32,768 token slots (2,048 blocks, 4.83 GB).
const KV_TOKENS: usize = 32_768;

/// The rows of a prefill step of the long prompts: `torclm serve`'s default
/// (`--max-num-batched-tokens`). A whole 118,473-token prompt in one step would need a workspace
/// of tens of GB; the prompt is prefilled in chunks of this many rows instead.
const LONG_STEP_ROWS: usize = 2048;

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

/// The engine's geometry for a set of references.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct Geometry {
    /// The context cap of a request.
    pub context: usize,
    /// Token slots of the KV pool.
    pub kv_tokens: usize,
    /// The most rows of a step.
    pub step_rows: usize,
}

impl Geometry {
    /// M2's: a context of 4,096, the whole prompt in one step, a pool of 32,768 slots.
    pub const STANDARD: Geometry = Geometry {
        context: CONTEXT,
        kv_tokens: KV_TOKENS,
        step_rows: CONTEXT,
    };

    /// For long prompts: a context of the longest prompt and its `new_tokens`, rounded up to
    /// whole blocks of 16, a pool of exactly that, and steps of [`LONG_STEP_ROWS`] rows.
    pub fn long(manifest: &Manifest, references: &[OracleFile]) -> Geometry {
        let longest = references
            .iter()
            .map(|r| r.input_ids.len())
            .max()
            .unwrap_or(0);
        let context = (longest + manifest.new_tokens).div_ceil(16) * 16;
        Geometry {
            context,
            kv_tokens: context,
            step_rows: LONG_STEP_ROWS.min(context),
        }
    }
}

/// Refuses references made for the other precision: the default mode (`attention_p=bf16`) is held
/// to references made with `torclm_bf16p` (its rounding), `--exact` to the others.
pub fn references_match_precision(manifest: &Manifest, folder: &Path) -> Result<(), String> {
    let precision = crate::precision();
    let bf16p = manifest.attention == "torclm_bf16p";
    if bf16p == precision.is_exact() {
        return Err(format!(
            "{} holds references made with `{}` attention, which are not the references of              `{}`: give the {} references",
            folder.display(),
            manifest.attention,
            precision.line(),
            if precision.is_exact() {
                "--exact (eager, sdpa)"
            } else {
                "default mode's (torclm_bf16p)"
            }
        ));
    }
    Ok(())
}

/// The overrides the references were made with (none for the model as configured).
fn overrides_of(manifest: &Manifest) -> Result<HfOverrides, String> {
    match &manifest.hf_overrides {
        None => Ok(HfOverrides::default()),
        Some(value) => HfOverrides::parse(&value.to_string())
            .map_err(|e| format!("the references' hf_overrides {value}: {e}")),
    }
}

fn text(e: impl std::fmt::Display) -> String {
    e.to_string()
}

/// Runs the comparison of the standard set (`oracle_match`, M2's geometry); `Err` lists every
/// prompt and clause that failed.
pub fn check(
    gpu: &Gpu,
    model_dir: &Path,
    oracle_dir: &Path,
    tolerances: &Path,
) -> Result<(), String> {
    check_set(
        gpu,
        "oracle_match",
        model_dir,
        oracle_dir,
        tolerances,
        false,
        None,
    )
}

/// Runs the comparison of the references in `oracle_dir` as the check `name`, with the
/// references' own `--hf-overrides`, in M2's geometry or, for `long` prompts,
/// [`Geometry::long`].
pub fn check_set(
    gpu: &Gpu,
    name: &str,
    model_dir: &Path,
    oracle_dir: &Path,
    tolerances: &Path,
    long: bool,
    rope_reference: Option<&Path>,
) -> Result<(), String> {
    let (manifest, references) = read_dir(oracle_dir).map_err(text)?;
    references_match_precision(&manifest, oracle_dir)?;
    let tol = read_tolerances_for(tolerances, oracle_dir, &manifest, &references).map_err(text)?;
    let overrides = overrides_of(&manifest)?;
    let geometry = if long {
        Geometry::long(&manifest, &references)
    } else {
        Geometry::STANDARD
    };
    if let Some(yarn) = overrides.yarn {
        println!(
            "INFO {name}: with the references' --hf-overrides: YaRN factor {}, {} original \
             positions",
            yarn.factor, yarn.original_positions
        );
    }
    println!(
        "INFO {name}: {} prompts, tolerances δ {}, ε {}, ε̄_mean {}, ε̄_nll {}, ε_nll_corpus {}",
        references.len(),
        tol.delta,
        tol.epsilon,
        tol.epsilon_mean,
        tol.epsilon_nll,
        tol.epsilon_nll_corpus
    );
    let base = || torclm_families::open_with(model_dir, &overrides).map_err(text);
    let failures = match (long, overrides.yarn) {
        (true, Some(_)) => {
            // The owner's decision of 6 December ("RoPE frequencies stay correctly rounded"):
            // the verdict compares on equal inputs, the engine built from the reference's own
            // RoPE frequencies; the run with the engine's own table is reported alongside.
            let Some(reference) = rope_reference else {
                return Err(
                    "a long set with YaRN is judged on the reference's own RoPE \
                            frequencies: needs --rope-reference"
                        .to_string(),
                );
            };
            let family = base()?;
            let shape = *family.shape();
            let theta = family
                .rope_theta()
                .ok_or("the family does not say its RoPE base")?;
            let dump = RopeDump::open(reference)?;
            if model_dir.file_name().and_then(|n| n.to_str()) != Some(dump.revision()) {
                return Err(format!(
                    "the RoPE dump was made for revision {}, not for the model folder given",
                    dump.revision()
                ));
            }
            // The references' own table must be in the dump; the frequencies are found over
            // every table of it together, as the table check finds them.
            let overrides_json = manifest.hf_overrides.clone().unwrap_or_default();
            if !dump
                .entries()
                .iter()
                .any(|e| e["hf_overrides"] == overrides_json)
            {
                return Err(format!(
                    "the RoPE dump has no table made with {overrides_json}"
                ));
            }
            let mut tables = Vec::new();
            for entry in dump.entries() {
                let o = HfOverrides::parse(&entry["hf_overrides"].to_string())?;
                let y = o.yarn.ok_or("a dump table without YaRN")?;
                tables.push((y, dump.read(entry, shape.head_dim)?));
            }
            let others: Vec<OtherTable<'_>> = tables
                .iter()
                .map(|(y, t)| OtherTable {
                    yarn: Some(y),
                    cos: &t.cos,
                    sin: &t.sin,
                    positions: t.positions,
                })
                .collect();
            let matches = reference_pos_freqs(shape.head_dim, theta, &others, 3);
            for m in matches.iter().filter(|m| m.steps != 0) {
                println!(
                    "INFO {name}: the reference's RoPE frequency at pair {} is {:+} FP32 step(s) \
                     from ours ({:#010x} against {:#010x}; {} values differ with ours, {} with \
                     it, over the dump's {} tables)",
                    m.pair,
                    m.steps,
                    m.reference.to_bits(),
                    m.ours.to_bits(),
                    m.differ_with_ours,
                    m.differ_with_reference,
                    tables.len()
                );
            }
            // The table check's rule: one FP32 step at most, or the inputs are not the ones it
            // accepts.
            if let Some(m) = matches.iter().find(|m| m.steps.abs() > 1) {
                return Err(format!(
                    "the reference's RoPE frequency at pair {} is {} FP32 steps from ours; the \
                     table check accepts one at most",
                    m.pair, m.steps
                ));
            }
            let freqs: Vec<f32> = matches.iter().map(|m| m.reference).collect();
            let equal = || base()?.with_rope_pos_freqs(&freqs).map_err(text);
            println!("INFO {name}: the verdict, on the reference's RoPE frequencies");
            let failures = compare(
                gpu,
                name,
                model_dir,
                &equal,
                geometry,
                &manifest,
                &references,
                &tol,
            )?;
            println!("INFO {name}: for information, the same with the engine's own RoPE table");
            let own = compare(
                gpu,
                name,
                model_dir,
                &base,
                geometry,
                &manifest,
                &references,
                &tol,
            );
            // Information only: it cannot change the verdict, even when it cannot run.
            let said = match own {
                Ok(own) if own.is_empty() => "passes".to_string(),
                Ok(own) => format!("would fail: {}", own.join("; ")),
                Err(e) => format!("could not run: {e}"),
            };
            println!("INFO {name} with the engine's own table: {said}");
            failures
        }
        _ => compare(
            gpu,
            name,
            model_dir,
            &base,
            geometry,
            &manifest,
            &references,
            &tol,
        )?,
    };
    if failures.is_empty() {
        Ok(())
    } else {
        Err(failures.join("; "))
    }
}

/// How long a load waits for the memory of a session just dropped to come back (cuda-core frees
/// with `cuMemFreeAsync`).
const MEMORY_WAIT: Duration = Duration::from_secs(120);

/// Opens a session over the family `make_family` gives, after synchronizing the device; a plan
/// refused for memory is retried, re-reading `/proc/meminfo`, for up to [`MEMORY_WAIT`].
fn open_session<'g>(
    gpu: &'g Gpu,
    model_dir: &Path,
    make_family: &dyn Fn() -> Result<Box<dyn Family>, String>,
    options: &SessionOptions,
) -> Result<Session<'g>, String> {
    gpu.context().synchronize().map_err(text)?;
    gpu.stream().synchronize().map_err(text)?;
    let started = Instant::now();
    loop {
        match Session::open(gpu, model_dir, make_family()?, options) {
            Ok(session) => return Ok(session),
            Err(EngineError::Plan(e)) if started.elapsed() < MEMORY_WAIT => {
                println!("INFO oracle: waiting for freed memory ({e})");
                std::thread::sleep(Duration::from_secs(5));
            }
            Err(e) => return Err(text(e)),
        }
    }
}

/// The comparison itself, over a session of the family `make_family` gives; returns every
/// prompt and clause that failed.
#[allow(clippy::too_many_arguments)]
fn compare(
    gpu: &Gpu,
    name: &str,
    model_dir: &Path,
    make_family: &dyn Fn() -> Result<Box<dyn Family>, String>,
    geometry: Geometry,
    manifest: &Manifest,
    references: &[OracleFile],
    tol: &Tolerances,
) -> Result<Vec<String>, String> {
    // Standard: one step holds a whole prompt (step rows = the context cap), as in M2, so the
    // steps have the references' shape; the pool is the checks' 32,768 slots, each request at
    // the identity table. Long: the prompt in chunks (see `LONG_STEP_ROWS`).
    let Geometry {
        context,
        kv_tokens,
        step_rows,
    } = geometry;
    let options = SessionOptions {
        context,
        kv_tokens,
        step_rows,
        reserve: DEFAULT_HOST_RESERVE_BYTES,
        reproducible: false,
        precision: crate::precision(),
    };
    let mut session = open_session(gpu, model_dir, make_family, &options)?;
    let weight_bytes = session.load_stats().bytes;
    let (kv_tokens, step_rows) = session.geometry();
    println!(
        "INFO {name}: loaded {:.2} GB in {:.1} s; context {context}, KV pool {kv_tokens} \
         tokens, step rows {step_rows}; planned {:.2} GB; the host gives {:.2} GB usable \
         (MemAvailable {:.2} GB less {:.2} GB kept); the device probe gave {} (it asks for the \
         plan's request only, so it is at most that)",
        weight_bytes as f64 / 1e9,
        session.load_stats().seconds,
        session.plan().request.total() as f64 / 1e9,
        session
            .plan()
            .available
            .saturating_sub(session.plan().reserve) as f64
            / 1e9,
        session.plan().available as f64 / 1e9,
        session.plan().reserve as f64 / 1e9,
        session
            .plan()
            .device
            .map_or("no figure".to_string(), |d| format!(
                "{:.2} GB",
                d as f64 / 1e9
            )),
    );

    let mut failures = Vec::new();
    let mut all_scores: Vec<Vec<PositionScores>> = Vec::new();
    for reference in references {
        let free = generate(
            &mut session,
            &reference.input_ids,
            &GenerateOptions {
                max_tokens: Some(manifest.new_tokens),
                eos: manifest.eos_token_ids.clone(),
                top_logprobs: 0,
            },
            &mut |_| {},
        )
        .map_err(|e| format!("{}: free run: {e}", reference.id))?;
        let free_verdict = free_run(reference, &free.ids, tol.delta);
        let free_line = describe_free_run(reference, &free, &free_verdict);
        if !matches!(free_verdict, FreeRun::Pass { .. }) {
            failures.push(format!("{}: free run: {free_line}", reference.id));
        }

        let reference_top: Vec<Vec<u32>> = reference
            .top_logprobs
            .iter()
            .map(|top| top.iter().map(|&(id, _)| id).collect())
            .collect();
        let scores = score(
            &mut session,
            &reference.input_ids,
            &reference.greedy_ids,
            &reference_top,
        )
        .map_err(|e| format!("{}: teacher-forced run: {e}", reference.id))?;
        let forced_line = match teacher_forced(reference, &scores, tol) {
            Ok(r) => format!(
                "max |Δtop1| {:.4} (ε {:.4}), mean {:.4} (ε̄_mean {:.4}), NLL diff {:.5} \
                 (ε̄_nll {:.5}), near ties at {:?}",
                r.max_top1,
                tol.epsilon,
                r.mean_abs,
                tol.epsilon_mean,
                r.nll_diff,
                tol.epsilon_nll,
                r.near_ties
            ),
            Err(e) => {
                failures.push(format!("{}: teacher-forced: {e}", reference.id));
                format!("FAILED {e}; {}", measured(reference, &scores))
            }
        };
        all_scores.push(scores);

        let decode_steps = free.ids.len().saturating_sub(1);
        let speed = if decode_steps > 0 && free.decode_seconds > 0.0 {
            let per_token = free.decode_seconds / decode_steps as f64;
            format!(
                "decode {:.2} tokens/s ({:.1} ms/token, {:.1} GB/s if every weight byte is read once per token)",
                1.0 / per_token,
                per_token * 1e3,
                weight_bytes as f64 / per_token / 1e9
            )
        } else {
            "no decode step".to_string()
        };
        println!(
            "INFO oracle {} ({} prompt tokens): free run {free_line}; teacher-forced {forced_line}; \
             prefill {:.2} s, {speed}",
            reference.id,
            reference.input_ids.len(),
            free.prefill_seconds,
        );
    }
    let slices: Vec<&[PositionScores]> = all_scores.iter().map(Vec::as_slice).collect();
    match corpus_nll(references, &slices, tol) {
        Ok(value) => println!(
            "INFO oracle corpus: NLL diff {value:.6} (ε_nll_corpus {:.6}) over {} positions",
            tol.epsilon_nll_corpus,
            slices.iter().map(|s| s.len()).sum::<usize>()
        ),
        Err(e) => {
            println!("INFO oracle corpus: FAILED {e}");
            failures.push(format!("corpus: {e}"));
        }
    }
    Ok(failures)
}

/// The free run in words: what was compared and where it stopped.
fn describe_free_run(reference: &OracleFile, free: &Generated, verdict: &FreeRun) -> String {
    let n = reference.greedy_ids.len();
    match *verdict {
        FreeRun::Pass {
            compared,
            near_tie_at: None,
        } => format!("{compared} of {n} ids equal ({:?})", free.stop),
        FreeRun::Pass {
            compared,
            near_tie_at: Some(i),
        } => format!(
            "{compared} of {n} ids equal, then a near tie at {i}: engine {}, reference {} \
             (gap {:.4}), comparison stopped",
            free.ids[i],
            reference.greedy_ids[i],
            torclm_oracle::gap(reference, i)
        ),
        FreeRun::Fail {
            position,
            expected,
            got,
        } => format!(
            "FAILED at {position} of {n}: engine {got}, reference {expected} (reference gap {:.4})",
            torclm_oracle::gap(reference, position)
        ),
        FreeRun::LengthMismatch { expected, got } => format!(
            "FAILED: {got} ids ({:?}), the reference has {expected}, all compared ids equal",
            free.stop
        ),
    }
}

/// The teacher-forced measurements when a clause failed, for localising it: the largest top-1
/// difference and where, computed the way clause (c) does.
fn measured(reference: &OracleFile, scores: &[PositionScores]) -> String {
    let worst = reference
        .top_logprobs
        .iter()
        .zip(scores)
        .enumerate()
        .filter_map(|(i, (top, s))| {
            s.of_reference_top.first().map(|lp| {
                (
                    i,
                    (top[0].1 - lp).abs(),
                    top[0].0,
                    s.top.first().map(|t| t.0),
                )
            })
        })
        .max_by(|a, b| a.1.total_cmp(&b.1));
    match worst {
        Some((i, diff, ref_id, own)) => format!(
            "largest |Δtop1| {diff:.4} at position {i} (reference top-1 {ref_id}, engine top-1 {own:?})"
        ),
        None => "no position scored".to_string(),
    }
}

/// Why the check is skipped: the flags it needs that were not given (`None`: it runs).
pub fn missing_inputs(
    model_dir: Option<&str>,
    oracle_dir: Option<&str>,
    tolerances: Option<&str>,
) -> Option<String> {
    let missing: Vec<&str> = [
        ("--model-dir", model_dir),
        ("--oracle-dir", oracle_dir),
        ("--tolerances", tolerances),
    ]
    .iter()
    .filter(|(_, v)| v.is_none())
    .map(|(flag, _)| *flag)
    .collect();
    (!missing.is_empty()).then(|| format!("needs {}", missing.join(", ")))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn skipped_unless_every_input_is_given() {
        assert_eq!(missing_inputs(Some("m"), Some("o"), Some("t")), None);
        assert_eq!(
            missing_inputs(Some("m"), None, None).as_deref(),
            Some("needs --oracle-dir, --tolerances")
        );
    }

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
