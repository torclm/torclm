//! `prompt_chunk_sizes_equal_bits` (0.9.0 W2, Review Focus 1): a request alone computes the same
//! bits whatever the prompt chunk it gets. One session whose step holds
//! [`MAX_PROMPT_ROWS_ALONE`] rows, in the run's precision (`--exact` included); one greedy
//! request of a 32,000-token prompt alone on an [`EngineCore`] whose `prompt_rows_alone` is
//! 2,048 (0.8.0's chunks), 4,096 and 8,192 (`step_rows` 2,048 each time). Compared with the
//! 2,048-row run, bound zero: the ids; the rows of logits of every id (the prompt's last
//! position and [`IDS`] - 1 decode rows); and the target's whole KV pool, every layer, bit for
//! bit, which holds the K and V of every prompt position (each run is a new core over the same
//! pool, so the same blocks; the pool is filled with a sentinel before each run, so a slot one
//! run leaves unwritten differs). Each size runs in the default mode, then with
//! the session reproducible. With `--drafter-dir`, the request also speculates with EAGLE-3
//! (the drafter's prefill runs at the chunk size), [`SPEC_IDS`] ids: ids, the target's pool and
//! the speculation counts (drafts proposed and accepted, which follow the drafter's bits)
//! compared; logits not captured (a captured row is chosen on the host, which does not
//! speculate). The GEMM tile grid and the
//! deep-K choice depend on a step's rows; nothing the request computes may. Runs only when
//! `--only` names it.

use std::path::Path;
use std::time::Instant;

use tokio::sync::mpsc::unbounded_channel;
use torclm_engine::bench::Borrowed;
use torclm_engine::{
    EngineConfig, EngineCore, Event, MAX_PROMPT_ROWS_ALONE, RequestOptions, Session,
    SessionOptions, SpecConfig,
};
use torclm_gpu::{DEFAULT_HOST_RESERVE_BYTES, Gpu};
use torclm_model::KvHost;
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
    /// A digest of each KV layer's pool after the run.
    kv: Vec<u64>,
    /// The speculation counts, when the request speculated (drafts and acceptances follow the
    /// drafter's bits: its prefill at the chunk size is compared through them).
    spec: Option<String>,
}

/// FNV-1a over `bytes`, from `h`.
fn fnv(h: u64, bytes: &[u8]) -> u64 {
    bytes.iter().fold(h, |h, &b| {
        (h ^ u64::from(b)).wrapping_mul(0x0000_0100_0000_01b3)
    })
}

/// A digest of every KV layer of the target's pool.
fn kv_digests(session: &Session<'_>) -> Result<Vec<u64>, String> {
    let layers =
        session.shape().layers + usize::from(torclm_engine::Step::draft_head(session).is_some());
    (0..layers)
        .map(|i| {
            let h = 0xcbf2_9ce4_8422_2325;
            Ok(match session.kv_layer_to_host(i).map_err(text)? {
                KvHost::Bf16 { k, v } => {
                    let h = k.iter().fold(h, |h, x| fnv(h, &x.to_le_bytes()));
                    v.iter().fold(h, |h, x| fnv(h, &x.to_le_bytes()))
                }
                KvHost::Fp8 {
                    k,
                    k_scales,
                    v,
                    v_scales,
                } => {
                    let h = fnv(fnv(h, &k), &v);
                    k_scales
                        .iter()
                        .chain(&v_scales)
                        .fold(h, |h, x| fnv(h, &x.to_bits().to_le_bytes()))
                }
            })
        })
        .collect()
}

/// `prompt` alone, greedy, on a core whose request alone gets `alone` rows.
fn run_alone(
    session: &mut Session<'_>,
    prompt: &[u32],
    alone: usize,
    spec: Option<&SpecConfig>,
) -> Result<Run, String> {
    let config = EngineConfig {
        max_running: 1,
        prompt_rows_alone: alone,
        spec: spec.cloned(),
        ..EngineConfig::default()
    };
    config.check().map_err(text)?;
    // A sentinel in every slot first: a slot this run does not write keeps it, and the pool's
    // digest then differs from a run that wrote it.
    session.kv_fill_for_checks(SENTINEL).map_err(text)?;
    // The core checks its `model_rows` against the session's step: a session of
    // `MAX_PROMPT_ROWS_ALONE` rows serves each size through a core of that many rows, with the
    // request's chunk capped by `alone` ([`Limited`]).
    let mut core = EngineCore::new(Limited(Borrowed::new(session), alone), config).map_err(text)?;
    let (tx, mut rx) = unbounded_channel();
    let options = RequestOptions {
        max_tokens: Some(if spec.is_some() { SPEC_IDS } else { IDS }),
        capture_logits: spec.is_none(),
        ..RequestOptions::default()
    };
    core.submit(RequestId(1), prompt.to_vec(), options, tx)
        .map_err(text)?;
    let mut out = Run {
        ids: Vec::new(),
        logits: Vec::new(),
        steps: 0,
        kv: Vec::new(),
        spec: None,
    };
    let ids = if spec.is_some() { SPEC_IDS } else { IDS };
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
                    if spec.is_none() {
                        out.logits
                            .push(logits.ok_or("a token came without its logits")?);
                    }
                }
                Event::Finished { spec: stats, .. } => out.spec = stats.map(|s| format!("{s:?}")),
                Event::Error(e) => return Err(e.to_string()),
            }
        }
    }
    if out.ids.len() != ids {
        return Err(format!("{} ids, {ids} asked", out.ids.len()));
    }
    drop(core);
    out.kv = kv_digests(session)?;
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

    fn draft_head(&self) -> Option<torclm_engine::spec::DraftLimits> {
        self.0.draft_head()
    }

    fn draft(
        &mut self,
        pass: &torclm_engine::spec::DraftPass,
    ) -> Result<Vec<Option<u32>>, torclm_engine::EngineError> {
        self.0.draft(pass)
    }

    fn draft_chain(
        &mut self,
        rows: &[torclm_model::draft::ChainRow],
    ) -> Result<Option<Vec<Vec<Option<u32>>>>, torclm_engine::EngineError> {
        self.0.draft_chain(rows)
    }

    fn draft_chain_on(&self) -> bool {
        self.0.draft_chain_on()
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

/// Ids of a speculating request: enough verify steps for the acceptances to tell drafters apart.
const SPEC_IDS: usize = 64;

/// The byte every KV slot holds before a run (BF16 0xA5A5, FP8 code 0xA5, scale 0xA5A5A5A5).
const SENTINEL: u8 = 0xA5;

/// The drafter's `k` when the request speculates.
const K: usize = 3;

/// Runs the check on the checkpoint in `model_dir`, with the EAGLE-3 drafter of `--drafter-dir`
/// when given.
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
    let drafter_dir = crate::args::arg_value("--drafter-dir");
    let drafter = match &drafter_dir {
        Some(d) => Some(crate::eagle3::drafter(model_dir, Path::new(d), true)?),
        None => None,
    };
    let spec = drafter_dir.as_ref().map(|d| SpecConfig::Eagle3 {
        model: d.clone(),
        k: K,
        draft_weights: crate::args::draft_weights(),
    });
    let family = torclm_families::open(model_dir).map_err(text)?;
    let mut session = Session::open_with_drafter(
        gpu,
        model_dir,
        family,
        &options,
        drafter.as_ref(),
        &mut |_| {},
    )
    .map_err(text)?;
    let prompt = prompt();
    let mut lines = Vec::new();
    for reproducible in [false, true] {
        session.set_reproducible(reproducible);
        let mode = if reproducible {
            "reproducible"
        } else {
            "default"
        };
        let mut reference: Option<Run> = None;
        for alone in SIZES {
            let started = Instant::now();
            let got = run_alone(&mut session, &prompt, alone, spec.as_ref())?;
            let seconds = started.elapsed().as_secs_f64();
            if let Some(r) = &reference {
                compare(r, &got).map_err(|e| format!("{mode}, chunks of {alone} rows: {e}"))?;
            }
            lines.push(format!(
                "{mode} {alone} rows: {} steps, {seconds:.2} s",
                got.steps
            ));
            if reference.is_none() {
                reference = Some(got);
            }
        }
    }
    println!(
        "INFO {NAME}: {}{}, {PROMPT}-token prompt alone, {} ids; equal bit for bit to 2,048-row \
         chunks: ids, {}every KV layer's whole pool{} ({})",
        session.precision().line(),
        if spec.is_some() {
            format!(", EAGLE-3 k {K}")
        } else {
            String::new()
        },
        if spec.is_some() { SPEC_IDS } else { IDS },
        if spec.is_some() {
            ""
        } else {
            "every id's row of logits, "
        },
        if spec.is_some() {
            ", speculation counts"
        } else {
            ""
        },
        lines.join("; ")
    );
    Ok(())
}

/// `got` against the 2,048-row `reference`: ids, logits rows, KV layers.
fn compare(reference: &Run, got: &Run) -> Result<(), String> {
    if reference.ids != got.ids {
        return Err("other ids".to_string());
    }
    for (i, (x, y)) in reference.logits.iter().zip(&got.logits).enumerate() {
        let differing = x
            .iter()
            .zip(y)
            .filter(|(p, q)| p.to_bits() != q.to_bits())
            .count();
        if differing > 0 || x.len() != y.len() {
            return Err(format!(
                "id {i}'s logits differ in {differing} of {} values",
                x.len()
            ));
        }
    }
    if let Some(layer) = (0..reference.kv.len()).find(|&l| reference.kv.get(l) != got.kv.get(l)) {
        return Err(format!("KV layer {layer}'s pool differs"));
    }
    if reference.spec != got.spec {
        return Err(format!(
            "other speculation counts: {:?} against {:?}",
            got.spec, reference.spec
        ));
    }
    if reference.kv.len() != got.kv.len() {
        return Err("another number of KV layers".to_string());
    }
    Ok(())
}
