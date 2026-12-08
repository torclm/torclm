//! A workload's result: its line of text and its CSV row.

use super::stats::Summary;
use super::workloads::Workload;
use super::yardstick::{Yardstick, memory_share, peak_share};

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
    /// The precision configuration (`attention_p=bf16`, or `attention_p=f32` with `--exact`):
    /// a late column, so the columns before it keep their places in older files.
    pub precision: String,
}

/// The CSV file's first line; [`Line::csv_row`] gives the others.
pub const CSV_HEADER: &str = "date,commit,checkpoint_revision,mode,yarn,max_model_len,workload,\
batch,prompt_tokens,cached_tokens,runs,unit,median,min,max,ms_per_step,work,work_unit,yardstick,\
yardstick_unit,share_pct,precision,launches_per_step";

/// A count of launches a step: a whole number as one (`365`), a mean that is not one with a
/// decimal (`365.5`).
fn launches(per_step: f64) -> String {
    if per_step.fract() == 0.0 {
        format!("{per_step:.0}")
    } else {
        format!("{per_step:.1}")
    }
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
    /// step time; of the tensor-core peak for a prompt, at the median time to first token.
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
        }
    }

    /// The line `torclm bench` prints.
    pub fn text(&self, yardstick: &Yardstick) -> String {
        let name = self.workload.name();
        let share = self.share(yardstick) * 100.0;
        match self.measured {
            Measured::Decode {
                tokens_per_s: t,
                ms_per_step,
                bytes_per_step,
                launches_per_step,
            } => format!(
                "{name}: {} x {} tokens: {:.2} tokens/s (median of {}, {:.2} to {:.2}), {:.1} ms a \
                 step, {:.2} GB read a step, {share:.1}% of the memory ceiling, {} launches a step",
                self.workload.batch(),
                self.prompt_tokens,
                t.median,
                t.runs,
                t.min,
                t.max,
                ms_per_step.median,
                bytes_per_step / 1e9,
                launches(launches_per_step)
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
                     TFLOP, {:.1} TFLOP/s, {share:.1}% of the tensor-core peak",
                    self.prompt_tokens,
                    s.median,
                    s.runs,
                    s.min,
                    s.max,
                    flop / 1e12,
                    flop / s.median / 1e12
                )
            }
        }
    }

    /// Its CSV row under [`CSV_HEADER`], named by `run`.
    pub fn csv_row(&self, run: &RunInfo, yardstick: &Yardstick) -> String {
        let (cached, unit, s, step, work, work_unit, stick, stick_unit, launched) =
            match self.measured {
                Measured::Decode {
                    tokens_per_s,
                    ms_per_step,
                    bytes_per_step,
                    launches_per_step,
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
                ),
            };
        format!(
            "{},{},{},{},{},{},{},{},{},{cached},{},{unit},{:.4},{:.4},{:.4},{step},{work:.0},\
             {work_unit},{stick:.1},{stick_unit},{:.1},{},{launched}",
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
            self.share(yardstick) * 100.0,
            csv_field(&run.precision)
        )
    }
}

#[cfg(test)]
mod tests {
    use super::super::workloads::PromptSize;
    use super::*;

    const DAY: Yardstick = Yardstick {
        ceiling_gb_s: 251.8,
        ceiling_kernel: "gemv_reference",
        large_gb_s: 238.4,
        peak_tflop_s: 116.2,
    };

    fn run(mode: &str) -> RunInfo {
        RunInfo {
            date: "2026-12-07T09:36:01Z".to_string(),
            commit: "0.1.0 (commit abc1234)".to_string(),
            revision: "b968826d".to_string(),
            mode: mode.to_string(),
            yarn: "none".to_string(),
            max_model_len: 40_960,
            precision: "attention_p=bf16".to_string(),
        }
    }

    fn summary(median: f64, min: f64, max: f64) -> Summary {
        Summary {
            median,
            min,
            max,
            runs: 5,
        }
    }

    fn decode() -> Line {
        Line {
            workload: Workload::Decode {
                batch: 1,
                prompt: PromptSize::Short,
            },
            prompt_tokens: 19,
            measured: Measured::Decode {
                tokens_per_s: summary(14.14, 14.1, 14.2),
                ms_per_step: summary(70.7, 70.4, 70.9),
                bytes_per_step: 15.14e9,
                launches_per_step: 365.0,
            },
        }
    }

    #[test]
    fn a_decode_line_is_held_against_the_memory_ceiling() {
        let line = decode();
        assert_eq!(format!("{:.1}", line.share(&DAY) * 100.0), "85.0");
        assert_eq!(
            line.text(&DAY),
            "decode-b1-short: 1 x 19 tokens: 14.14 tokens/s (median of 5, 14.10 to 14.20), 70.7 \
             ms a step, 15.14 GB read a step, 85.0% of the memory ceiling, 365 launches a step"
        );
        assert_eq!(launches(365.5), "365.5");
    }

    #[test]
    fn a_prompt_line_is_held_against_the_tensor_core_peak() {
        let line = Line {
            workload: Workload::Ttft {
                prompt: PromptSize::K4,
                warm: true,
            },
            prompt_tokens: 4012,
            measured: Measured::Ttft {
                seconds: summary(1.5, 1.49, 1.6),
                cached: 4000,
                flop: 58.1e12,
            },
        };
        assert_eq!(
            line.text(&DAY),
            "ttft-4k-warm: 4012 tokens (4000 from the prefix cache): 1.500 s (median of 5, 1.490 \
             to 1.600), 58.10 TFLOP, 38.7 TFLOP/s, 33.3% of the tensor-core peak"
        );
        assert_eq!(
            line.csv_row(&run("default"), &DAY),
            "2026-12-07T09:36:01Z,0.1.0 (commit abc1234),b968826d,default,none,40960,\
             ttft-4k-warm,1,4012,4000,5,s,1.5000,1.4900,1.6000,,58100000000000,FLOP,116.2,\
             TFLOP/s,33.3,attention_p=bf16,"
        );
    }

    #[test]
    fn the_csv_header_and_a_decode_row() {
        let columns: Vec<&str> = CSV_HEADER.split(',').collect();
        assert_eq!(columns.len(), 23);
        assert_eq!(columns[21], "precision");
        assert_eq!(columns[22], "launches_per_step");
        assert_eq!(
            columns[..6],
            [
                "date",
                "commit",
                "checkpoint_revision",
                "mode",
                "yarn",
                "max_model_len"
            ]
        );
        let row = decode().csv_row(&run("default"), &DAY);
        assert_eq!(
            row,
            "2026-12-07T09:36:01Z,0.1.0 (commit abc1234),b968826d,default,none,40960,\
             decode-b1-short,1,19,0,5,tokens/s,14.1400,14.1000,14.2000,70.70,15140000000,bytes,\
             251.8,GB/s,85.0,attention_p=bf16,365"
        );
        assert_eq!(row.split(',').count(), 23);
        assert_eq!(csv_field("a,\"b\""), "\"a,\"\"b\"\"\"");
    }

    #[test]
    fn a_default_and_a_reproducible_row_differ_in_the_mode_column() {
        let default = decode().csv_row(&run("default"), &DAY);
        let reproducible = decode().csv_row(&run("reproducible"), &DAY);
        let differ: Vec<usize> = default
            .split(',')
            .zip(reproducible.split(','))
            .enumerate()
            .filter(|(_, (a, b))| a != b)
            .map(|(i, _)| i)
            .collect();
        assert_eq!(differ, [3], "only the mode column differs");
        assert_eq!(reproducible.split(',').nth(3), Some("reproducible"));
    }

    #[test]
    fn an_exact_row_differs_in_the_precision_column_only() {
        let default = decode().csv_row(&run("default"), &DAY);
        let exact_run = RunInfo {
            precision: "attention_p=f32".to_string(),
            ..run("default")
        };
        let exact = decode().csv_row(&exact_run, &DAY);
        let differ: Vec<usize> = default
            .split(',')
            .zip(exact.split(','))
            .enumerate()
            .filter(|(_, (a, b))| a != b)
            .map(|(i, _)| i)
            .collect();
        assert_eq!(differ, [21], "only the precision column differs");
        assert_eq!(exact.split(',').nth(21), Some("attention_p=f32"));
    }
}
