//! The report's lines and CSV rows.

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
         TFLOP/s,33.3,attention_p=bf16,,eager,,,,,,,,,bf16,,,,"
    );
}

#[test]
fn the_csv_header_and_a_decode_row() {
    let columns: Vec<&str> = CSV_HEADER.split(',').collect();
    assert_eq!(columns.len(), 37);
    assert_eq!(columns[33..], ["spec", "k", "accept", "tokens_per_step"]);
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
        columns[30..33],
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
         64,2405,bf16,,,,"
    );
    assert_eq!(row.split(',').count(), 37);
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
    assert!(row.ends_with(",71,,bf16,,,,"), "{row}");
}

fn reply(spec: Option<SpecStats>, k: usize) -> Line {
    Line {
        workload: Workload::Reply {
            batch: 1,
            prompt: PromptSize::CodeEdit,
            sampled: false,
        },
        prompt_tokens: 512,
        measured: Measured::Reply {
            tokens_per_s: summary(109.4, 108.0, 110.0),
            ids: 389,
            digest: 0xabc,
            method: spec.as_ref().map(|_| "ngram"),
            spec,
            k,
            sampled: false,
        },
    }
}

#[test]
fn a_reply_row_carries_the_speculation_columns() {
    let s = SpecStats {
        drafted: 400,
        accepted: 252,
        steps: 136,
        ..SpecStats::default()
    };
    let on = reply(Some(s), 8);
    assert_eq!(
        on.text(&DAY, &run("default")),
        "code-edit: 512 tokens, greedy reply of 389 ids (digest 0000000000000abc): 109.40 \
         tokens/s (median of 5, 108.00 to 110.00), speculative ngram k=8: 252 of 400 drafts \
         kept (63.0%), 2.85 tokens a step, launch eager"
    );
    let row = on.csv_row(&run("default"), &DAY, GpuState::default());
    assert!(
        row.contains(",code-edit,1,512,0,5,tokens/s,109.4000,108.0000,110.0000,,,,,,,"),
        "{row}"
    );
    assert!(row.ends_with(",bf16,ngram,8,0.630,2.853"), "{row}");
    assert_eq!(
        row.split(',').count(),
        CSV_HEADER.split(',').count(),
        "{row}"
    );
    let off = reply(None, 0);
    assert!(off.text(&DAY, &run("default")).contains("speculative off"));
    let row = off.csv_row(&run("default"), &DAY, GpuState::default());
    assert!(row.ends_with(",bf16,off,,,"), "{row}");
}
