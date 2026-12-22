//! A workload's result: its line of text and its CSV row.

use super::stats::Summary;
use super::workloads::Workload;
use super::yardstick::{Yardstick, memory_share, peak_share};
use crate::PhaseTimes;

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
host_schedule_ms,host_stage_ms,host_launch_ms,host_wait_ms,gpu_temperature_c,sm_clock_mhz,weights";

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
            };
        format!(
            "{},{},{},{},{},{},{},{},{},{cached},{},{unit},{:.4},{:.4},{:.4},{step},{work:.0},\
             {work_unit},{stick:.1},{stick_unit},{:.1},{},{launched},{},{host},{},{},{}",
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
            csv_field(&run.precision),
            csv_field(&run.launch),
            gpu.temperature_c
                .map_or_else(String::new, |v| v.to_string()),
            gpu.sm_clock_mhz.map_or_else(String::new, |v| v.to_string()),
            csv_field(&run.weights)
        )
    }
}

#[cfg(test)]
mod tests {
    use std::time::Duration;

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
            weights: "bf16".to_string(),
            launch: "eager".to_string(),
        }
    }

    const WARM_GPU: GpuState = GpuState {
        temperature_c: Some(64),
        sm_clock_mhz: Some(2405),
    };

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
                replays_per_step: 0.0,
                phases: PhaseTimes {
                    sampling: Duration::from_micros(130),
                    schedule: Duration::from_micros(40),
                    stage: Duration::from_micros(350),
                    launch: Duration::from_micros(2_900),
                    wait: Duration::from_micros(67_000),
                    steps: 128,
                    replays: 0,
                },
            },
        }
    }

    #[test]
    fn a_decode_line_is_held_against_the_memory_ceiling() {
        let line = decode();
        assert_eq!(format!("{:.1}", line.share(&DAY) * 100.0), "85.0");
        assert_eq!(
            line.text(&DAY, &run("default")),
            "decode-b1-short: 1 x 19 tokens: 14.14 tokens/s (median of 5, 14.10 to 14.20), 70.7 \
             ms a step, 15.14 GB read a step, 85.0% of the memory ceiling, 365 launches a step, \
             launch eager"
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
            line.text(&DAY, &run("default")),
            "ttft-4k-warm: 4012 tokens (4000 from the prefix cache): 1.500 s (median of 5, 1.490 \
             to 1.600), 58.10 TFLOP, 38.7 TFLOP/s, 33.3% of the tensor-core peak, launch eager"
        );
        assert_eq!(
            line.csv_row(&run("default"), &DAY, GpuState::default()),
            "2026-12-07T09:36:01Z,0.1.0 (commit abc1234),b968826d,default,none,40960,\
             ttft-4k-warm,1,4012,4000,5,s,1.5000,1.4900,1.6000,,58100000000000,FLOP,116.2,\
             TFLOP/s,33.3,attention_p=bf16,,eager,,,,,,,,,bf16"
        );
    }

    #[test]
    fn the_csv_header_and_a_decode_row() {
        let columns: Vec<&str> = CSV_HEADER.split(',').collect();
        assert_eq!(columns.len(), 33);
        assert_eq!(columns[21], "precision");
        assert_eq!(columns[22], "launches_per_step");
        assert_eq!(
            columns[23..30],
            [
                "launch",
                "replays_per_step",
                "host_sampling_ms",
                "host_schedule_ms",
                "host_stage_ms",
                "host_launch_ms",
                "host_wait_ms"
            ]
        );
        assert_eq!(
            columns[30..],
            ["gpu_temperature_c", "sm_clock_mhz", "weights"]
        );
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
        let row = decode().csv_row(&run("default"), &DAY, WARM_GPU);
        assert_eq!(
            row,
            "2026-12-07T09:36:01Z,0.1.0 (commit abc1234),b968826d,default,none,40960,\
             decode-b1-short,1,19,0,5,tokens/s,14.1400,14.1000,14.2000,70.70,15140000000,bytes,\
             251.8,GB/s,85.0,attention_p=bf16,365,eager,0.000,0.130,0.040,0.350,2.900,67.000,\
             64,2405,bf16"
        );
        assert_eq!(row.split(',').count(), 33);
        assert_eq!(csv_field("a,\"b\""), "\"a,\"\"b\"\"\"");
    }

    #[test]
    fn csv_has_launch_and_phase_columns() {
        let header: Vec<&str> = CSV_HEADER.split(',').collect();
        let row = decode().csv_row(&run("default"), &DAY, WARM_GPU);
        let fields: Vec<&str> = row.split(',').collect();
        assert_eq!(fields.len(), header.len());
        let at = |name: &str| fields[header.iter().position(|c| *c == name).unwrap()];
        assert_eq!(at("launch"), "eager");
        assert_eq!(at("host_wait_ms"), "67.000");
        assert_eq!(at("host_launch_ms"), "2.900");
        // A prompt row has the same columns, the decode-only ones empty.
        let ttft = Line {
            workload: Workload::Ttft {
                prompt: PromptSize::K4,
                warm: false,
            },
            prompt_tokens: 4012,
            measured: Measured::Ttft {
                seconds: summary(1.5, 1.49, 1.6),
                cached: 0,
                flop: 58.1e12,
            },
        };
        let row = ttft.csv_row(&run("default"), &DAY, WARM_GPU);
        let fields: Vec<&str> = row.split(',').collect();
        assert_eq!(fields.len(), header.len());
        assert_eq!(
            fields[header.iter().position(|c| *c == "launch").unwrap()],
            "eager"
        );
        assert_eq!(
            fields[header.iter().position(|c| *c == "host_wait_ms").unwrap()],
            ""
        );
    }

    #[test]
    fn line_text_names_the_launch_mode() {
        let graphs = RunInfo {
            launch: "graphs+pdl".to_string(),
            ..run("default")
        };
        assert!(
            decode()
                .text(&DAY, &run("default"))
                .ends_with(", launch eager")
        );
        assert!(
            decode()
                .text(&DAY, &graphs)
                .ends_with(", launch graphs+pdl")
        );
    }

    #[test]
    fn a_default_and_a_reproducible_row_differ_in_the_mode_column() {
        let default = decode().csv_row(&run("default"), &DAY, WARM_GPU);
        let reproducible = decode().csv_row(&run("reproducible"), &DAY, WARM_GPU);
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
        let default = decode().csv_row(&run("default"), &DAY, WARM_GPU);
        let exact_run = RunInfo {
            precision: "attention_p=f32".to_string(),
            ..run("default")
        };
        let exact = decode().csv_row(&exact_run, &DAY, WARM_GPU);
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

    #[test]
    fn an_fp8_kv_row_differs_in_the_precision_column_only() {
        let precision = |kv| torclm_model::PrecisionConfig {
            kv,
            ..torclm_model::PrecisionConfig::default()
        };
        let with = |kv| RunInfo {
            precision: precision(kv).to_string(),
            ..run("default")
        };
        let bf16 = decode().csv_row(&with(torclm_model::KvDtype::Bf16), &DAY, WARM_GPU);
        let fp8 = decode().csv_row(&with(torclm_model::KvDtype::Fp8E4m3), &DAY, WARM_GPU);
        let differ: Vec<usize> = bf16
            .split(',')
            .zip(fp8.split(','))
            .enumerate()
            .filter(|(_, (a, b))| a != b)
            .map(|(i, _)| i)
            .collect();
        assert_eq!(differ, [21], "only the precision column differs");
        assert_eq!(
            fp8.split(',').nth(21),
            Some("attention_p=bf16 kv=fp8 gemm_a=bf16")
        );
    }

    #[test]
    fn an_fp8_row_differs_in_the_weights_column_only() {
        let bf16 = decode().csv_row(&run("default"), &DAY, WARM_GPU);
        let fp8_run = RunInfo {
            weights: "fp8-e4m3-block128".to_string(),
            ..run("default")
        };
        let fp8 = decode().csv_row(&fp8_run, &DAY, WARM_GPU);
        let differ: Vec<usize> = bf16
            .split(',')
            .zip(fp8.split(','))
            .enumerate()
            .filter(|(_, (a, b))| a != b)
            .map(|(i, _)| i)
            .collect();
        assert_eq!(differ, [32], "only the weights column differs");
    }

    #[test]
    fn the_gpu_state_is_read_from_nvidia_smi_and_may_be_missing() {
        assert_eq!(GpuState::from_nvidia_smi("64, 2405\n"), WARM_GPU);
        assert_eq!(WARM_GPU.text(), "GPU at start 64 C, 2405 MHz");
        let partial = GpuState::from_nvidia_smi("71, [N/A]");
        assert_eq!(partial.temperature_c, Some(71));
        assert_eq!(partial.sm_clock_mhz, None);
        assert_eq!(GpuState::from_nvidia_smi(""), GpuState::default());
        assert_eq!(GpuState::default().text(), "GPU at start n/a, n/a");
        let row = decode().csv_row(&run("default"), &DAY, partial);
        assert!(row.ends_with(",71,,bf16"), "{row}");
    }
}
