//! A launch mechanism on and off on the whole model (0.5.0): `pdl_tokens_on_and_off`
//! (programmatic dependent launch against the plain launches) and `graphs_tokens_on_and_off`
//! (decode steps replaying CUDA graphs against `--enforce-eager`). Every reference prompt, the
//! standard set and the YaRN set (each on its own session, the YaRN one with the references'
//! `--hf-overrides`), runs alone and greedy, once with the mechanism and once without, on one
//! load; the generated ids and every logit the steps return (the prompt's last row, then each
//! decode row) must be the same, bit for bit. The mechanism must have been in use (PDL on; for
//! graphs, decode steps replayed), and a folder with no prompt fails: neither check can pass
//! by comparing nothing.

use std::path::Path;

use torclm_engine::{
    EngineError, GenerateOptions, Session, SessionOptions, Step, StepPhases, generate,
};
use torclm_gpu::{DEFAULT_HOST_RESERVE_BYTES, Gpu};
use torclm_model::StepBatch;
use torclm_oracle::read_dir;

use crate::oracle_match::{Geometry, SETS, open_session, overrides_of};

/// The PDL check's name.
pub const NAME: &str = "pdl_tokens_on_and_off";

/// The graphs check's name.
pub const GRAPHS: &str = "graphs_tokens_on_and_off";

/// Both checks.
pub const NAMES: [&str; 2] = [NAME, GRAPHS];

/// Turns the mechanism of the check `name` on or off on `session`; whether it is in use after.
fn switch(session: &mut Session<'_>, name: &str, on: bool) -> bool {
    if name == GRAPHS {
        session.set_graphs(on);
        session.launch_mode().graphs
    } else {
        session.set_pdl(on);
        session.launch_mode().pdl
    }
}

/// A session that keeps every logit row its steps return.
struct Recording<'s, 'g> {
    session: &'s mut Session<'g>,
    logits: Vec<Vec<f32>>,
}

impl Step for Recording<'_, '_> {
    fn step(&mut self, batch: &StepBatch) -> Result<Vec<Vec<f32>>, EngineError> {
        let rows = self.session.step(batch)?;
        self.logits.extend(rows.iter().cloned());
        Ok(rows)
    }
    fn capacity(&self) -> usize {
        self.session.capacity()
    }
    fn max_rows(&self) -> usize {
        self.session.max_rows()
    }
    fn max_sequences(&self) -> usize {
        self.session.max_sequences()
    }
    fn pool_blocks(&self) -> usize {
        self.session.pool_blocks()
    }
    fn vocab(&self) -> usize {
        self.session.vocab()
    }
    fn set_phase_timing(&mut self, on: bool) {
        self.session.set_phase_timing(on);
    }
    fn last_phases(&self) -> Option<StepPhases> {
        self.session.last_phases()
    }
}

/// One prompt's run: its ids and its logit rows.
type Run = (Vec<u32>, Vec<Vec<f32>>);

fn run(
    session: &mut Session<'_>,
    prompt: &[u32],
    options: &GenerateOptions,
) -> Result<Run, String> {
    let mut recording = Recording {
        session,
        logits: Vec::new(),
    };
    let generated =
        generate(&mut recording, prompt, options, &mut |_| {}).map_err(|e| e.to_string())?;
    Ok((generated.ids, recording.logits))
}

/// The first difference between two runs, if any.
fn differ(on: &Run, off: &Run) -> Option<String> {
    let (on_name, off_name) = ("on", "off");
    if on.0 != off.0 {
        let i =
            on.0.iter()
                .zip(&off.0)
                .position(|(a, b)| a != b)
                .unwrap_or(on.0.len().min(off.0.len()));
        return Some(format!(
            "ids differ at {i} ({} ids {on_name}, {} {off_name})",
            on.0.len(),
            off.0.len()
        ));
    }
    if on.1.len() != off.1.len() {
        return Some(format!(
            "{} logit rows {on_name}, {} {off_name}",
            on.1.len(),
            off.1.len()
        ));
    }
    for (r, (a, b)) in on.1.iter().zip(&off.1).enumerate() {
        if let Some(j) = a
            .iter()
            .zip(b)
            .position(|(x, y)| x.to_bits() != y.to_bits())
        {
            return Some(format!(
                "logit row {r}, id {j}: {:e} {on_name}, {:e} {off_name}",
                a[j], b[j]
            ));
        }
    }
    None
}

/// The set in `folder` on a session of the family `model_dir` opens with the references'
/// overrides: every prompt with the mechanism of the check `name`, then every prompt without.
/// Returns the failures, the prompts and the rows compared.
fn set(
    gpu: &Gpu,
    (name, label): (&str, &str),
    model_dir: &Path,
    folder: &Path,
) -> Result<(Vec<String>, usize, usize), String> {
    let (manifest, references) = read_dir(folder).map_err(|e| format!("{label}: {e}"))?;
    if references.is_empty() {
        return Err(format!("{label}: {} holds no prompt", folder.display()));
    }
    let overrides = overrides_of(&manifest)?;
    let Geometry {
        context,
        kv_tokens,
        step_rows,
    } = Geometry::STANDARD;
    let options = SessionOptions {
        context,
        kv_tokens,
        step_rows,
        max_running: 1,
        reserve: DEFAULT_HOST_RESERVE_BYTES,
        reproducible: false,
        precision: crate::precision(),
        launch: crate::launch_options(),
    };
    let family = || torclm_families::open_with(model_dir, &overrides).map_err(|e| e.to_string());
    let mut session = open_session(gpu, model_dir, &family, &options)?;
    let generate_options = GenerateOptions {
        max_tokens: Some(manifest.new_tokens),
        eos: manifest.eos_token_ids.clone(),
        top_logprobs: 0,
    };
    let was = if name == GRAPHS {
        session.launch_mode().graphs
    } else {
        session.launch_mode().pdl
    };
    let mut runs = [Vec::new(), Vec::new()];
    for (pass, on) in [(0, true), (1, false)] {
        if switch(&mut session, name, on) != on {
            return Err(format!(
                "{label}: the mechanism could not be turned {}: {}",
                if on { "on" } else { "off" },
                session.launch_line()
            ));
        }
        let replays = session.replays();
        for reference in &references {
            runs[pass].push(run(&mut session, &reference.input_ids, &generate_options));
        }
        if name == GRAPHS && on && session.replays() == replays {
            return Err(format!("{label}: no decode step replayed a graph"));
        }
    }
    switch(&mut session, name, was);
    let [with, without] = runs;
    let mut failures = Vec::new();
    let mut rows = 0;
    for ((reference, on), off) in references.iter().zip(with).zip(without) {
        match (on, off) {
            (Ok(on), Ok(off)) => match differ(&on, &off) {
                None => rows += on.1.len(),
                Some(d) => failures.push(format!("{label} {}: {d}", reference.id)),
            },
            (Err(e), _) | (_, Err(e)) => failures.push(format!("{label} {}: {e}", reference.id)),
        }
    }
    Ok((failures, references.len(), rows))
}

/// The check `name` over the standard references in `oracle_dir` and the YaRN set beside them.
pub fn check(
    gpu: &Gpu,
    name: &str,
    model_dir: &Path,
    oracle_dir: &Path,
    tolerances: &Path,
) -> Result<(), String> {
    let (yarn, _) = SETS[0].paths(
        &oracle_dir.to_string_lossy(),
        &tolerances.to_string_lossy(),
        crate::precision().is_exact(),
        &|p: &Path| p.exists(),
    );
    let mut failures = Vec::new();
    for (label, folder) in [("standard", oracle_dir.to_path_buf()), ("yarn", yarn)] {
        let (f, prompts, rows) = set(gpu, (name, label), model_dir, &folder)?;
        println!(
            "INFO {name} {label} ({}): {prompts} prompts alone, on then off: {} of {prompts} \
             bit-identical ({rows} rows of logits)",
            folder.display(),
            prompts - f.len()
        );
        failures.extend(f);
    }
    if failures.is_empty() {
        Ok(())
    } else {
        Err(failures.join("; "))
    }
}
