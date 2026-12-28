//! A workload's result: its line of text and its CSV row.

use super::stats::Summary;
use super::workloads::Workload;
use super::yardstick::{Yardstick, memory_share, peak_share};
use crate::{PhaseTimes, SpecStats};

/// What a workload measured.
#[derive(Debug, Clone, Copy, PartialEq)]
pub enum Measured {
    /// A decode workload.
    Decode {
        /// Ids per second, all requests together.
        tokens_per_s: Summary,
        /// Milliseconds a step.
        ms_per_step: Summary,
        /// Bytes a step reads on average (`Costs::decode_bytes_per_step`).
        bytes_per_step: f64,
        /// Kernel launches a step, the mean over the runs' steps.
        launches_per_step: f64,
        /// The share of the steps that replayed a captured graph (0 to 1).
        replays_per_step: f64,
        /// The host's time by phase, the mean a step ([`PhaseTimes::per_step`]).
        phases: PhaseTimes,
    },
    /// A time to first token.
    Ttft {
        /// Seconds, submit to the first id.
        seconds: Summary,
        /// Prompt tokens the prefix cache gave (0 when cold).
        cached: usize,
        /// FLOP of the rows computed (`Costs::prompt_flop`).
        flop: f64,
    },
    /// A greedy (or seeded sampled) reply alone, to its end.
    Reply {
        /// Its ids after the first, per second.
        tokens_per_s: Summary,
        /// Its ids (the same every run).
        ids: usize,
        /// [`ids_digest`](super::run::ids_digest) of its ids, to compare replies across runs.
        digest: u64,
        /// Its speculation counts (`None`: speculation off).
        spec: Option<SpecStats>,
        /// `--speculative-config`'s method (`None`: off).
        method: Option<&'static str>,
        /// `num_speculative_tokens` (0: off).
        k: usize,
        /// Sampled with the checkpoint's defaults and one seed, not greedy.
        sampled: bool,
    },
}

/// One workload's result.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Line {
    /// The workload.
    pub workload: Workload,
    /// Its prompt's tokens.
    pub prompt_tokens: usize,
    /// What it measured.
    pub measured: Measured,
}

/// What names a run in each of its CSV rows, so rows of several runs appended to one file stay
/// apart: when, which build, which checkpoint, and how the model was served.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct RunInfo {
    /// When the run started, UTC, RFC 3339 (`2026-12-07T09:36:01Z`).
    pub date: String,
    /// The build: `torclm --version`'s release and commit.
    pub commit: String,
    /// The checkpoint's revision (the hub commit), or its `config.json` SHA-256 when the folder
    /// is not a cache snapshot.
    pub revision: String,
    /// `default` or `reproducible`.
    pub mode: String,
    /// The YaRN factor, or `none`.
    pub yarn: String,
    /// The context one request may use (`--max-model-len`).
    pub max_model_len: usize,
    /// The precision configuration (`attention_p=bf16 kv=bf16 gemm_a=bf16`, or `attention_p=f32
    /// kv=bf16 gemm_a=bf16` with `--exact`): a late column, so the columns before it keep their
    /// places in older files.
    pub precision: String,
    /// How the checkpoint stores its projections (`WeightFormat::name`: `bf16`,
    /// `fp8-e4m3-block128`, `fp8-e4m3-per-tensor`, `nvfp4`): the last column.
    pub weights: String,
    /// How the session launched its steps (`LaunchMode`'s text: `eager`, `graphs+pdl`, ...).
    pub launch: String,
}

/// The GPU's temperature and SM clock when a workload started, recorded beside its figures (a
/// compute-bound prompt runs about 3 % slower on a GPU a long decode left at 80 C). Each is
/// `None` when it could not be read.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub struct GpuState {
    /// Degrees Celsius.
    pub temperature_c: Option<u32>,
    /// The SM clock, MHz.
    pub sm_clock_mhz: Option<u32>,
}

impl GpuState {
    /// Parses one line of `nvidia-smi --query-gpu=temperature.gpu,clocks.sm
    /// --format=csv,noheader,nounits` (`64, 2405`); a field that is not a number (`[N/A]`) is
    /// `None`.
    pub fn from_nvidia_smi(line: &str) -> Self {
        let mut fields = line.trim().split(',').map(|f| f.trim().parse::<u32>().ok());
        Self {
            temperature_c: fields.next().flatten(),
            sm_clock_mhz: fields.next().flatten(),
        }
    }

    /// `GPU at start 64 C, 2405 MHz`, `n/a` for a field not read.
    pub fn text(&self) -> String {
        let field = |v: Option<u32>, unit: &str| {
            v.map_or_else(|| "n/a".to_string(), |v| format!("{v} {unit}"))
        };
        format!(
            "GPU at start {}, {}",
            field(self.temperature_c, "C"),
            field(self.sm_clock_mhz, "MHz")
        )
    }
}

/// The CSV file's first line; [`Line::csv_row`] gives the others. The launch and host-phase
/// columns of 0.5.0 sit after `launches_per_step`, which they belong with; they move the three
/// columns after them (the GPU's state and the weights).
pub const CSV_HEADER: &str = "date,commit,checkpoint_revision,mode,yarn,max_model_len,workload,\
batch,prompt_tokens,cached_tokens,runs,unit,median,min,max,ms_per_step,work,work_unit,yardstick,\
yardstick_unit,share_pct,precision,launches_per_step,launch,replays_per_step,host_sampling_ms,\
host_schedule_ms,host_stage_ms,host_launch_ms,host_wait_ms,gpu_temperature_c,sm_clock_mhz,weights,\
spec,k,accept,tokens_per_step";

/// The four speculation columns of a reply row (`spec,k,accept,tokens_per_step`): the method or
/// `off`, k, the share of drafts kept and the ids a decode step gave; empty for other rows.
fn spec_columns(measured: &Measured) -> String {
    match *measured {
        Measured::Reply {
            spec: Some(s),
            method: Some(method),
            k,
            ..
        } => format!(
            "{method},{k},{:.3},{:.3}",
            s.acceptance(),
            s.tokens_per_step()
        ),
        Measured::Reply { .. } => "off,,,".to_string(),
        _ => ",,,".to_string(),
    }
}

/// A count of launches a step: a whole number as one (`365`), a mean that is not one with a
/// decimal (`365.5`).
fn launches(per_step: f64) -> String {
    if per_step.fract() == 0.0 {
        format!("{per_step:.0}")
    } else {
        format!("{per_step:.1}")
    }
}

/// The six CSV fields after `launch` for a decode row: the share of steps that replayed a graph,
/// and the host's time by phase in milliseconds a step.
fn host_columns(replays_per_step: f64, p: &PhaseTimes) -> String {
    let ms = |d: std::time::Duration| format!("{:.3}", d.as_secs_f64() * 1e3);
    format!(
        "{replays_per_step:.3},{},{},{},{},{}",
        ms(p.sampling),
        ms(p.schedule),
        ms(p.stage),
        ms(p.launch),
        ms(p.wait)
    )
}

/// `text` as one CSV field: quoted, with its quotes doubled, when it holds a comma, a quote or a
/// line break.
pub fn csv_field(text: &str) -> String {
    if text.contains([',', '"', '\n', '\r']) {
        format!("\"{}\"", text.replace('"', "\"\""))
    } else {
        text.to_string()
    }
}

impl Line {
    /// The share of its yardstick (0 to 1): of the memory ceiling for decode, at the median
    /// step time; of the tensor-core peak for a prompt, at the median time to first token; 0 for
    /// a reply (no yardstick: its CSV field is empty).
    pub fn share(&self, yardstick: &Yardstick) -> f64 {
        match self.measured {
            Measured::Decode {
                ms_per_step,
                bytes_per_step,
                ..
            } => memory_share(
                bytes_per_step,
                ms_per_step.median / 1e3,
                yardstick.ceiling_gb_s,
            ),
            Measured::Ttft { seconds, flop, .. } => {
                peak_share(flop, seconds.median, yardstick.peak_tflop_s)
            }
            Measured::Reply { .. } => 0.0,
        }
    }

    /// The line `torclm bench` prints.
    pub fn text(&self, yardstick: &Yardstick, run: &RunInfo) -> String {
        let name = self.workload.name();
        let share = self.share(yardstick) * 100.0;
        match self.measured {
            Measured::Decode {
                tokens_per_s: t,
                ms_per_step,
                bytes_per_step,
                launches_per_step,
                ..
            } => format!(
                "{name}: {} x {} tokens: {:.2} tokens/s (median of {}, {:.2} to {:.2}), {:.1} ms a \
                 step, {:.2} GB read a step, {share:.1}% of the memory ceiling, {} launches a step, launch {}",
                self.workload.batch(),
                self.prompt_tokens,
                t.median,
                t.runs,
                t.min,
                t.max,
                ms_per_step.median,
                bytes_per_step / 1e9,
                launches(launches_per_step),
                run.launch
            ),
            Measured::Ttft {
                seconds: s,
                cached,
                flop,
            } => {
                let cached = if cached > 0 {
                    format!(" ({cached} from the prefix cache)")
                } else {
                    String::new()
                };
                format!(
                    "{name}: {} tokens{cached}: {:.3} s (median of {}, {:.3} to {:.3}), {:.2} \
                     TFLOP, {:.1} TFLOP/s, {share:.1}% of the tensor-core peak, launch {}",
                    self.prompt_tokens,
                    s.median,
                    s.runs,
                    s.min,
                    s.max,
                    flop / 1e12,
                    flop / s.median / 1e12,
                    run.launch
                )
            }
            Measured::Reply {
                tokens_per_s: t,
                ids,
                digest,
                spec,
                method,
                k,
                sampled,
            } => {
                let kind = if sampled { "sampled" } else { "greedy" };
                let speculation = match (method, spec) {
                    (Some(method), Some(s)) => format!(
                        "speculative {method} k={k}: {} of {} drafts kept ({:.1}%), {:.2} tokens \
                         a step",
                        s.accepted,
                        s.drafted,
                        s.acceptance() * 100.0,
                        s.tokens_per_step()
                    ),
                    _ => "speculative off".to_string(),
                };
                format!(
                    "{name}: {} tokens, {kind} reply of {ids} ids (digest {digest:016x}): {:.2} \
                     tokens/s (median of {}, {:.2} to {:.2}), {speculation}, launch {}",
                    self.prompt_tokens, t.median, t.runs, t.min, t.max, run.launch
                )
            }
        }
    }

    /// Its CSV row under [`CSV_HEADER`], named by `run`, with the GPU's state at its start.
    pub fn csv_row(&self, run: &RunInfo, yardstick: &Yardstick, gpu: GpuState) -> String {
        let (cached, unit, s, step, work, work_unit, stick, stick_unit, launched, host) =
            match self.measured {
                Measured::Decode {
                    tokens_per_s,
                    ms_per_step,
                    bytes_per_step,
                    launches_per_step,
                    replays_per_step,
                    phases,
                } => (
                    0,
                    "tokens/s",
                    tokens_per_s,
                    format!("{:.2}", ms_per_step.median),
                    bytes_per_step,
                    "bytes",
                    yardstick.ceiling_gb_s,
                    "GB/s",
                    launches(launches_per_step),
                    host_columns(replays_per_step, &phases),
                ),
                Measured::Ttft {
                    seconds,
                    cached,
                    flop,
                } => (
                    cached,
                    "s",
                    seconds,
                    String::new(),
                    flop,
                    "FLOP",
                    yardstick.peak_tflop_s,
                    "TFLOP/s",
                    String::new(),
                    ",,,,,".to_string(),
                ),
                Measured::Reply { tokens_per_s, .. } => (
                    0,
                    "tokens/s",
                    tokens_per_s,
                    String::new(),
                    0.0,
                    "",
                    0.0,
                    "",
                    String::new(),
                    ",,,,,".to_string(),
                ),
            };
        let reply = matches!(self.measured, Measured::Reply { .. });
        let work = if reply {
            String::new()
        } else {
            format!("{work:.0}")
        };
        let stick = if reply {
            String::new()
        } else {
            format!("{stick:.1}")
        };
        let share = if reply {
            String::new()
        } else {
            format!("{:.1}", self.share(yardstick) * 100.0)
        };
        format!(
            "{},{},{},{},{},{},{},{},{},{cached},{},{unit},{:.4},{:.4},{:.4},{step},{work},\
             {work_unit},{stick},{stick_unit},{share},{},{launched},{},{host},{},{},{},{}",
            csv_field(&run.date),
            csv_field(&run.commit),
            csv_field(&run.revision),
            csv_field(&run.mode),
            csv_field(&run.yarn),
            run.max_model_len,
            self.workload.name(),
            self.workload.batch(),
            self.prompt_tokens,
            s.runs,
            s.median,
            s.min,
            s.max,
            csv_field(&run.precision),
            csv_field(&run.launch),
            gpu.temperature_c
                .map_or_else(String::new, |v| v.to_string()),
            gpu.sm_clock_mhz.map_or_else(String::new, |v| v.to_string()),
            csv_field(&run.weights),
            spec_columns(&self.measured)
        )
    }
}

#[cfg(test)]
mod tests;
