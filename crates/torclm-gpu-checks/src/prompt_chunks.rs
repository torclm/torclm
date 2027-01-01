//! `prompt_chunk_sizes_equal_bits` (0.9.0 W2, Review Focus 1): a request alone computes the same
//! bits whatever the prompt chunk it gets. One session whose step holds
//! [`MAX_PROMPT_ROWS_ALONE`] rows, in the run's mode; one greedy request of a 32,000-token prompt
//! alone on an [`EngineCore`] whose `prompt_rows_alone` is 2,048 (0.8.0's chunks), 4,096 and
//! 8,192 (`step_rows` 2,048 each time), [`IDS`] ids each, every row of logits captured. Every
//! logit of every position must have the bits of the 2,048-row run (bound zero), and the ids
//! with them. The GEMM tile grid and the deep-K choice depend on a step's rows; prompt attention
//! must not depend on how the prompt was cut. Runs only when `--only` names it (a 32K prompt
//! three times, about a minute and a half).

use std::path::Path;
use std::time::Instant;

use tokio::sync::mpsc::unbounded_channel;
use torclm_engine::bench::Borrowed;
use torclm_engine::{
    EngineConfig, EngineCore, Event, MAX_PROMPT_ROWS_ALONE, RequestOptions, Session, SessionOptions,
};
use torclm_gpu::{DEFAULT_HOST_RESERVE_BYTES, Gpu};
use torclm_model::RequestId;

use crate::kit::splitmix;

/// The check's name.
pub const NAME: &str = "prompt_chunk_sizes_equal_bits";

/// The chunk sizes compared; the first is the reference (0.8.0's steps).
const SIZES: [usize; 3] = [2048, 4096, 8192];

/// The prompt's tokens: not a multiple of any size, so every run ends on a partial chunk.
const PROMPT: usize = 32_000;

/// Ids generated after the prompt (the first from the prompt's last chunk, the others decode
/// rows reading every position's K and V).
const IDS: usize = 8;

/// The ids of the prompt: pseudo-random below the vocabulary's first 150,000 ids, the same every
/// run.
fn prompt() -> Vec<u32> {
    let mut state = 0x5732_0090;
    (0..PROMPT)
        .map(|_| (splitmix(&mut state) % 150_000) as u32)
        .collect()
}

fn text(e: impl std::fmt::Display) -> String {
    e.to_string()
}

/// One run: the ids and each id's row of logits.
struct Run {
    ids: Vec<u32>,
    logits: Vec<Vec<f32>>,
    steps: usize,
}

/// `prompt` alone, greedy, on a core whose request alone gets `alone` rows.
fn run_alone(session: &mut Session<'_>, prompt: &[u32], alone: usize) -> Result<Run, String> {
    let config = EngineConfig {
        max_running: 1,
        prompt_rows_alone: alone,
        ..EngineConfig::default()
    };
    config.check().map_err(text)?;
    // The core checks its `model_rows` against the session's step: a session of
    // `MAX_PROMPT_ROWS_ALONE` rows serves each size through a core of that many rows, with the
    // request's chunk capped by `alone` ([`Limited`]).
    let mut core = EngineCore::new(Limited(Borrowed::new(session), alone), config).map_err(text)?;
    let (tx, mut rx) = unbounded_channel();
    let options = RequestOptions {
        max_tokens: Some(IDS),
        capture_logits: true,
        ..RequestOptions::default()
    };
    core.submit(RequestId(1), prompt.to_vec(), options, tx)
        .map_err(text)?;
    let mut out = Run {
        ids: Vec::new(),
        logits: Vec::new(),
        steps: 0,
    };
    while !core.is_idle() {
        if out.steps == 1000 {
            return Err("still busy after 1,000 steps".to_string());
        }
        core.step().map_err(text)?;
        out.steps += 1;
        while let Ok(event) = rx.try_recv() {
            match event {
                Event::Token { id, logits, .. } => {
                    out.ids.push(id);
                    out.logits
                        .push(logits.ok_or("a token came without its logits")?);
                }
                Event::Finished { .. } => {}
                Event::Error(e) => return Err(e.to_string()),
            }
        }
    }
    if out.ids.len() != IDS {
        return Err(format!("{} ids, {IDS} asked", out.ids.len()));
    }
    Ok(out)
}

/// A session lent to a core as a model whose step holds `rows` rows: the core's budget for a
/// request alone, so one session serves every size. The session's workspace holds more; a step
/// uses the rows it is given.
struct Limited<'s, 'g>(Borrowed<'s, 'g>, usize);

impl torclm_engine::Step for Limited<'_, '_> {
    fn step(
        &mut self,
        batch: &torclm_model::StepBatch,
    ) -> Result<Vec<Vec<f32>>, torclm_engine::EngineError> {
        self.0.step(batch)
    }

    fn step_choices(
        &mut self,
        batch: &torclm_model::StepBatch,
    ) -> Result<torclm_engine::StepChoices, torclm_engine::EngineError> {
        self.0.step_choices(batch)
    }

    fn capacity(&self) -> usize {
        self.0.capacity()
    }

    fn max_rows(&self) -> usize {
        self.1
    }

    fn max_sequences(&self) -> usize {
        self.0.max_sequences()
    }

    fn pool_blocks(&self) -> usize {
        self.0.pool_blocks()
    }

    fn vocab(&self) -> usize {
        self.0.vocab()
    }
}

/// Runs the check when `--only` names it (`selected`), on `--model-dir`'s checkpoint (refused
/// without one): prints its `PASS` or `FAIL` line, and whether it failed.
pub fn run(gpu: &Gpu, model_dir: Option<&str>, selected: &dyn Fn(&str) -> bool) -> bool {
    if !selected(NAME) {
        return false;
    }
    let result = match model_dir {
        Some(model) => check(gpu, Path::new(model)),
        None => Err("needs --model-dir".to_string()),
    };
    match result {
        Ok(()) => {
            println!("PASS {NAME}");
            false
        }
        Err(detail) => {
            println!("FAIL {NAME}: {detail}");
            true
        }
    }
}

/// Runs the check on the checkpoint in `model_dir`.
pub fn check(gpu: &Gpu, model_dir: &Path) -> Result<(), String> {
    let options = SessionOptions {
        context: PROMPT + 64,
        kv_tokens: PROMPT + 64,
        step_rows: MAX_PROMPT_ROWS_ALONE,
        max_running: 1,
        reserve: DEFAULT_HOST_RESERVE_BYTES,
        reproducible: false,
        precision: crate::precision(),
        launch: crate::launch_options(),
    };
    let family = torclm_families::open(model_dir).map_err(text)?;
    let mut session = Session::open(gpu, model_dir, family, &options).map_err(text)?;
    let prompt = prompt();
    let mut lines = Vec::new();
    let mut reference: Option<Run> = None;
    for alone in SIZES {
        let started = Instant::now();
        let got = run_alone(&mut session, &prompt, alone)?;
        let seconds = started.elapsed().as_secs_f64();
        if let Some(r) = &reference {
            for (i, (x, y)) in r.logits.iter().zip(&got.logits).enumerate() {
                let differing = x
                    .iter()
                    .zip(y)
                    .filter(|(p, q)| p.to_bits() != q.to_bits())
                    .count();
                if differing > 0 || x.len() != y.len() {
                    return Err(format!(
                        "chunks of {alone} rows: id {i}'s logits differ from 2,048-row chunks' \
                         in {differing} of {} values",
                        x.len()
                    ));
                }
            }
            if r.ids != got.ids {
                return Err(format!("chunks of {alone} rows: other ids"));
            }
        }
        lines.push(format!("{alone} rows: {} steps, {seconds:.2} s", got.steps));
        if reference.is_none() {
            reference = Some(got);
        }
    }
    println!(
        "INFO {NAME}: {}, {PROMPT}-token prompt alone, {IDS} ids, every logit equal bit for bit \
         ({})",
        session.precision().line(),
        lines.join("; ")
    );
    Ok(())
}
