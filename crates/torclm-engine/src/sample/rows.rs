//! The rows of one step, chosen in parallel on the host.
//!
//! A row's draw depends on nothing but its own logits, settings, position and (with a penalty)
//! the ids already generated, so the rows of a step may be chosen in any order, on any number of
//! threads: the result is the one the serial loop gives. The threads are scoped
//! (`std::thread::scope`), started for one step and joined before it returns.

use std::collections::HashMap;

use crate::EngineError;
use crate::greedy::{check_finite, log_softmax, top_k};
use crate::sample::{Sampling, apply_penalties, sample};

/// The fewest rows of a step worth the cost of starting threads.
pub const PARALLEL_MIN_ROWS: usize = 4;

/// Most threads a step uses.
pub const MAX_THREADS: usize = 4;

/// What one row needs besides its logits.
#[derive(Debug, Clone, Copy)]
pub struct SampleInput<'a> {
    /// The id the request forces at this index of its reply, if any (then only checked finite).
    pub forced: Option<u32>,
    /// The request's settings.
    pub sampling: Sampling,
    /// The id's position (the prompt length plus its index in the reply).
    pub position: u32,
    /// The ids generated so far with their counts, when a penalty is on and any exist; the
    /// penalties apply to a copy, the log-probabilities and captured logits stay raw.
    pub penalty_counts: Option<&'a HashMap<u32, u32>>,
    /// How many best `(id, log-probability)` pairs to return (0: none).
    pub top_logprobs: usize,
}

/// What one row gives back.
#[derive(Debug)]
pub struct SampleOutput {
    /// The chosen id, or why none could be.
    pub chosen: Result<u32, EngineError>,
    /// The best `top_logprobs` pairs, highest first (empty when none asked, or on an error).
    pub top_logprobs: Vec<(u32, f64)>,
    /// The row of logits, handed back untouched.
    pub row: Vec<f32>,
}

/// Chooses one row.
fn sample_row(row: Vec<f32>, input: &SampleInput<'_>) -> SampleOutput {
    let chosen = match input.forced {
        Some(id) => check_finite(&row).map(|()| id),
        None => match input.penalty_counts {
            Some(counts) => {
                let mut penalized = row.clone();
                apply_penalties(&mut penalized, &input.sampling, counts);
                sample(&penalized, &input.sampling, input.position)
            }
            None => sample(&row, &input.sampling, input.position),
        },
    };
    let top_logprobs = if chosen.is_ok() && input.top_logprobs > 0 {
        top_k(&log_softmax(&row), input.top_logprobs)
    } else {
        Vec::new()
    };
    SampleOutput {
        chosen,
        top_logprobs,
        row,
    }
}

/// The threads a step of `rows` rows uses: 1 below [`PARALLEL_MIN_ROWS`], else the rows, the
/// machine's parallelism and [`MAX_THREADS`], whichever is least.
pub fn threads_for(rows: usize) -> usize {
    if rows < PARALLEL_MIN_ROWS {
        return 1;
    }
    let cores = std::thread::available_parallelism().map_or(1, |n| n.get());
    rows.min(cores).min(MAX_THREADS)
}

/// Chooses every row, in order, on up to `threads` threads (rows split in contiguous runs). Each
/// row's draw is keyed by its own (seed, position, token), so the output is the same for any
/// `threads`.
pub fn sample_rows(rows: Vec<(Vec<f32>, SampleInput<'_>)>, threads: usize) -> Vec<SampleOutput> {
    let threads = threads.clamp(1, rows.len().max(1));
    if threads == 1 {
        return rows
            .into_iter()
            .map(|(row, input)| sample_row(row, &input))
            .collect();
    }
    let per = rows.len().div_ceil(threads);
    let mut slots: Vec<Option<(Vec<f32>, SampleInput<'_>)>> = rows.into_iter().map(Some).collect();
    let mut out: Vec<Option<SampleOutput>> = slots.iter().map(|_| None).collect();
    std::thread::scope(|scope| {
        for (jobs, done) in slots.chunks_mut(per).zip(out.chunks_mut(per)) {
            scope.spawn(move || {
                for (job, slot) in jobs.iter_mut().zip(done.iter_mut()) {
                    if let Some((row, input)) = job.take() {
                        *slot = Some(sample_row(row, &input));
                    }
                }
            });
        }
    });
    out.into_iter()
        .map(|o| o.expect("every row was chosen by its thread"))
        .collect()
}
