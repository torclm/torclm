//! Checks of the probe kernels: the result against the CPU, a planted fault, the resource pins,
//! and (information only) the bandwidth each kernel reaches.

use std::collections::BTreeMap;
use std::path::Path;

use cuda_core::{CudaStream, DeviceBuffer};
use cuda_device::vector::U32x4;
use serde::Deserialize;
use torclm_gpu::{Gpu, GpuError, KernelResources};
use torclm_kernels::probe::{BLOCK_THREADS, KERNEL_NAMES, ProbeKernels, ProbeLaunch};

use crate::checks::Check;

/// Every probe check, in the order they run.
pub fn all() -> Vec<Check> {
    vec![
        ("probe_matches_cpu", probe_matches_cpu),
        ("probe_planted_fault_fails", probe_planted_fault_fails),
        ("resources_match_pins", resources_match_pins),
        ("probe_bandwidth", probe_bandwidth),
    ]
}

/// A probe launcher: the two kernels have the same signature.
type Launch = fn(
    &ProbeKernels,
    &CudaStream,
    &DeviceBuffer<U32x4>,
    &mut DeviceBuffer<u32>,
) -> Result<(), GpuError>;

/// The kernels under test, by name.
const KERNELS: [(&str, Launch); 2] = [
    ("probe_read_all", ProbeKernels::read_all),
    ("probe_read_unrolled", ProbeKernels::read_unrolled),
];

/// Prepares a probe for a thread count.
type Prepare = fn(&ProbeKernels, usize) -> Result<ProbeLaunch, GpuError>;

/// The same kernels, prepared once for a thread count (for timing).
const PREPARE: [(&str, Prepare); 2] = [
    ("probe_read_all", ProbeKernels::prepare_read_all),
    ("probe_read_unrolled", ProbeKernels::prepare_read_unrolled),
];

const MIB: usize = 1 << 20;

/// Word `i` of the test data: well mixed, so a wrong or missing word changes the fold.
fn word(i: u64) -> u32 {
    let x = (i + 1).wrapping_mul(0x9E37_79B9_7F4A_7C15);
    ((x ^ (x >> 29)).wrapping_mul(0xBF58_476D_1CE4_E5B9) >> 32) as u32
}

fn words(vectors: usize) -> Vec<u32> {
    (0..vectors as u64 * 4).map(word).collect()
}

/// What each of `threads` threads must write: slot `t` is the XOR of every word of the vectors
/// `t`, `t + threads`, ... (a thread past the end of the data writes zero).
fn cpu_slots(words: &[u32], threads: usize) -> Vec<u32> {
    let mut slots = vec![0u32; threads];
    for (v, vector) in words.as_chunks::<4>().0.iter().enumerate() {
        slots[v % threads] ^= vector.iter().fold(0, |a, w| a ^ w);
    }
    slots
}

/// Uploads `words` and waits (GB10 copy rule: synchronize before the data is used).
fn upload(gpu: &Gpu, words: &[u32]) -> Result<DeviceBuffer<u32>, String> {
    let buffer = DeviceBuffer::from_host(gpu.stream(), words).map_err(|e| e.to_string())?;
    gpu.stream().synchronize().map_err(|e| e.to_string())?;
    Ok(buffer)
}

/// Runs `launch` over `data` with `threads` threads and returns the slots it wrote.
fn run(
    gpu: &Gpu,
    kernels: &ProbeKernels,
    launch: Launch,
    data: DeviceBuffer<u32>,
    threads: usize,
) -> Result<Vec<u32>, String> {
    let src = data
        .cast_chunks::<U32x4>()
        .map_err(|_| "the buffer does not divide into 16-byte vectors".to_string())?;
    let stream = gpu.stream();
    let mut out = DeviceBuffer::<u32>::zeroed(stream, threads).map_err(|e| e.to_string())?;
    launch(kernels, stream, &src, &mut out).map_err(|e| e.to_string())?;
    let slots = out.to_host_vec(stream).map_err(|e| e.to_string())?;
    stream.synchronize().map_err(|e| e.to_string())?;
    Ok(slots)
}

/// The first slot where the two differ, as a message.
fn first_difference(got: &[u32], want: &[u32]) -> Option<String> {
    got.iter().zip(want).position(|(g, w)| g != w).map(|t| {
        format!(
            "slot {t} is {:#010x}, the CPU says {:#010x}",
            got[t], want[t]
        )
    })
}

fn probe_matches_cpu(gpu: &Gpu, _scratch: &Path) -> Result<(), String> {
    let kernels = ProbeKernels::load(gpu.context()).map_err(|e| e.to_string())?;
    // (16-byte vectors, threads). The unrolled kernel takes four vectors a round, then the rest
    // (its tail, of 0 to 3 vectors a thread, in its last loop): 65,536 over 512 threads leaves
    // no tail; 65,536 over 768 leaves tails of 2 (threads below 256) and 1 (the others);
    // 40,003 over 1,024 leaves tails of 0 (threads below 67) and 3 (the others); 100 over 512
    // leaves 1 vector for 100 threads and none for the rest.
    let shapes = [
        (MIB / 16, 2 * BLOCK_THREADS as usize),
        (MIB / 16, 3 * BLOCK_THREADS as usize),
        (40_003, 4 * BLOCK_THREADS as usize),
        (100, 2 * BLOCK_THREADS as usize),
    ];
    for (name, launch) in KERNELS {
        for (vectors, threads) in shapes {
            let host = words(vectors);
            let want = cpu_slots(&host, threads);
            let got = run(gpu, &kernels, launch, upload(gpu, &host)?, threads)?;
            if let Some(diff) = first_difference(&got, &want) {
                return Err(format!(
                    "{name}, {vectors} vectors, {threads} threads: {diff}"
                ));
            }
        }
    }
    Ok(())
}

fn probe_planted_fault_fails(gpu: &Gpu, _scratch: &Path) -> Result<(), String> {
    let kernels = ProbeKernels::load(gpu.context()).map_err(|e| e.to_string())?;
    let threads = 2 * BLOCK_THREADS as usize;
    let host = words(MIB / 16);
    let want = cpu_slots(&host, threads);
    // The word that is flipped on the device, after the CPU reference was made.
    const FLIPPED: usize = 12_345;
    let fault_slot = (FLIPPED / 4) % threads;
    for (name, launch) in KERNELS {
        let mut data = upload(gpu, &host)?;
        let mut corrupted = host.clone();
        corrupted[FLIPPED] ^= 1 << 17;
        data.copy_from_host(gpu.stream(), &corrupted)
            .map_err(|e| e.to_string())?;
        gpu.stream().synchronize().map_err(|e| e.to_string())?;
        let got = run(gpu, &kernels, launch, data, threads)?;
        if first_difference(&got, &want).is_none() {
            return Err(format!("{name}: the comparison missed a flipped bit"));
        }
        let differing: Vec<usize> = (0..threads).filter(|&t| got[t] != want[t]).collect();
        if differing != [fault_slot] {
            return Err(format!(
                "{name}: one flipped bit should change slot {fault_slot} only, changed {differing:?}"
            ));
        }
    }
    Ok(())
}

/// The pinned resources, from `resources.toml`: one table per kernel.
#[derive(Debug, Deserialize)]
#[serde(deny_unknown_fields)]
struct Pin {
    registers: u32,
    local_bytes: u32,
    shared_bytes: u32,
}

const PINS: &str = include_str!("../../torclm-kernels/resources.toml");

/// What differs between the pinned and the measured resources of one kernel, one phrase each.
fn differences(pin: &Pin, now: &KernelResources) -> Vec<String> {
    [
        ("registers", pin.registers, now.registers),
        ("local_bytes", pin.local_bytes, now.local_bytes),
        ("shared_bytes", pin.shared_bytes, now.shared_bytes),
    ]
    .into_iter()
    .filter(|(_, pinned, measured)| pinned != measured)
    .map(|(what, pinned, measured)| format!("{what} pinned {pinned}, now {measured}"))
    .collect()
}

fn resources_match_pins(gpu: &Gpu, _scratch: &Path) -> Result<(), String> {
    let pins: BTreeMap<String, Pin> =
        toml::from_str(PINS).map_err(|e| format!("resources.toml: {e}"))?;
    let kernels = ProbeKernels::load(gpu.context()).map_err(|e| e.to_string())?;
    let mut problems = Vec::new();
    for (name, now) in kernels.resources().map_err(|e| e.to_string())? {
        println!(
            "INFO resources {name}: registers {}, local_bytes {}, shared_bytes {}",
            now.registers, now.local_bytes, now.shared_bytes
        );
        match pins.get(name) {
            Some(pin) => {
                let changed = differences(pin, &now);
                if !changed.is_empty() {
                    problems.push(format!("{name}: {}", changed.join(", ")));
                }
            }
            None => problems.push(format!("{name}: not pinned in resources.toml")),
        }
    }
    for name in pins.keys().filter(|n| !KERNEL_NAMES.contains(&n.as_str())) {
        problems.push(format!("{name}: pinned in resources.toml but not a kernel"));
    }
    if problems.is_empty() {
        Ok(())
    } else {
        Err(problems.join("; "))
    }
}

/// Information, not a verdict: the read bandwidth of each kernel over 1 GiB, for a few grid
/// sizes. It fails only if a kernel gives a wrong result or does not launch.
fn probe_bandwidth(gpu: &Gpu, _scratch: &Path) -> Result<(), String> {
    const BYTES: usize = 1 << 30;
    const WARMUP: usize = 5;
    const RUNS: usize = 20;
    let kernels = ProbeKernels::load(gpu.context()).map_err(|e| e.to_string())?;
    let stream = gpu.stream();
    let host = words(BYTES / 16);
    let want = host.iter().fold(0, |a, w| a ^ w);
    let src = upload(gpu, &host)?
        .cast_chunks::<U32x4>()
        .map_err(|_| "cast".to_string())?;
    drop(host);
    let start = gpu.context().new_event().map_err(|e| e.to_string())?;
    let stop = gpu.context().new_event().map_err(|e| e.to_string())?;
    for (name, prepare) in PREPARE {
        for blocks_per_sm in [8, 16, 32] {
            let threads = (gpu.info().sm_count * blocks_per_sm * BLOCK_THREADS) as usize;
            let mut out =
                DeviceBuffer::<u32>::zeroed(stream, threads).map_err(|e| e.to_string())?;
            // Prepared once, so the timed window holds the kernel and little else.
            let launch = prepare(&kernels, threads).map_err(|e| e.to_string())?;
            let mut times = Vec::with_capacity(RUNS);
            for run in 0..WARMUP + RUNS {
                start.record(stream).map_err(|e| e.to_string())?;
                launch
                    .launch(stream, &src, &mut out)
                    .map_err(|e| e.to_string())?;
                stop.record(stream).map_err(|e| e.to_string())?;
                if run >= WARMUP {
                    times.push(start.elapsed_ms(&stop).map_err(|e| e.to_string())?);
                }
            }
            times.sort_by(f32::total_cmp);
            let median_ms = f64::from(times[RUNS / 2]);
            let got = out
                .to_host_vec(stream)
                .map_err(|e| e.to_string())?
                .iter()
                .fold(0, |a, w| a ^ w);
            if got != want {
                return Err(format!(
                    "{name}: the fold of 1 GiB is {got:#010x}, expected {want:#010x}"
                ));
            }
            println!(
                "INFO {name}: {:.1} GB/s over 1 GiB ({blocks_per_sm} blocks a SM, median of {RUNS} runs, {median_ms:.3} ms)",
                BYTES as f64 / (median_ms * 1e6),
            );
        }
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn every_kernel_is_pinned_and_every_pin_is_a_kernel() {
        let pins: BTreeMap<String, Pin> = toml::from_str(PINS).expect("resources.toml parses");
        let mut pinned: Vec<&str> = pins.keys().map(String::as_str).collect();
        let mut kernels = KERNEL_NAMES.to_vec();
        pinned.sort_unstable();
        kernels.sort_unstable();
        assert_eq!(pinned, kernels);
    }

    /// The `#[kernel]` functions of the probe module, from its source.
    fn kernel_functions(source: &str) -> Vec<String> {
        let mut names = Vec::new();
        let mut lines = source.lines();
        while let Some(line) = lines.next() {
            if line.trim() == "#[kernel]" {
                // Skip the other attributes; the next line starting with `pub fn` names it.
                let signature = lines
                    .by_ref()
                    .find(|l| l.trim_start().starts_with("pub fn "));
                if let Some(name) = signature.and_then(|l| {
                    l.trim_start()["pub fn ".len()..]
                        .split('(')
                        .next()
                        .map(str::to_string)
                }) {
                    names.push(name);
                }
            }
        }
        names
    }

    #[test]
    fn kernel_names_lists_every_kernel_function() {
        let source = include_str!("../../torclm-kernels/src/probe.rs");
        assert_eq!(kernel_functions(source), KERNEL_NAMES);
    }

    #[test]
    fn a_changed_resource_is_reported_with_its_old_and_new_value() {
        let pin = Pin {
            registers: 18,
            local_bytes: 0,
            shared_bytes: 0,
        };
        let now = KernelResources {
            registers: 20,
            local_bytes: 8,
            shared_bytes: 0,
        };
        assert_eq!(
            differences(&pin, &now),
            ["registers pinned 18, now 20", "local_bytes pinned 0, now 8"]
        );
        assert!(
            differences(
                &pin,
                &KernelResources {
                    registers: 18,
                    local_bytes: 0,
                    shared_bytes: 0
                }
            )
            .is_empty()
        );
    }

    #[test]
    fn cpu_slots_fold_each_threads_vectors() {
        // Two threads, three vectors: thread 0 folds vectors 0 and 2, thread 1 folds vector 1.
        let words = [1, 2, 4, 8, 16, 32, 64, 128, 256, 512, 1024, 2048];
        assert_eq!(cpu_slots(&words, 2), [15 ^ 3840, 240]);
        // A thread past the end of the data folds nothing.
        assert_eq!(cpu_slots(&words[..4], 2), [15, 0]);
    }
}
