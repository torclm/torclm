//! Checks of the probe kernels: the result against the CPU, a planted fault, the resource pins,
//! and (information only) the bandwidth each kernel reaches.

use std::path::Path;

use cuda_core::DeviceBuffer;
use cuda_device::vector::U32x4;
use torclm_gpu::Gpu;
use torclm_kernels::bandwidth::{StreamingConfig, measure_streaming};
use torclm_kernels::probe::{BLOCK_THREADS, Prepare, ProbeKernels, STREAMING_KERNELS};

use crate::checks::Check;

/// Every probe check, in the order they run.
pub fn all() -> Vec<Check> {
    vec![
        ("probe_matches_cpu", probe_matches_cpu),
        ("probe_planted_fault_fails", probe_planted_fault_fails),
        ("probe_bandwidth", probe_bandwidth),
    ]
}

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

/// Prepares and runs a kernel over `data` with `threads` threads and returns the slots it wrote.
fn run(
    gpu: &Gpu,
    kernels: &ProbeKernels,
    prepare: Prepare,
    data: DeviceBuffer<u32>,
    threads: usize,
) -> Result<Vec<u32>, String> {
    let src = data
        .cast_chunks::<U32x4>()
        .map_err(|_| "the buffer does not divide into 16-byte vectors".to_string())?;
    let stream = gpu.stream();
    let mut out = DeviceBuffer::<u32>::zeroed(stream, threads).map_err(|e| e.to_string())?;
    prepare(kernels, threads)
        .and_then(|launch| launch.launch(stream, &src, &mut out))
        .map_err(|e| e.to_string())?;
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
    for (name, prepare) in STREAMING_KERNELS {
        for (vectors, threads) in shapes {
            let host = words(vectors);
            let want = cpu_slots(&host, threads);
            let got = run(gpu, &kernels, prepare, upload(gpu, &host)?, threads)?;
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
    for (name, prepare) in STREAMING_KERNELS {
        let mut data = upload(gpu, &host)?;
        let mut corrupted = host.clone();
        corrupted[FLIPPED] ^= 1 << 17;
        data.copy_from_host(gpu.stream(), &corrupted)
            .map_err(|e| e.to_string())?;
        gpu.stream().synchronize().map_err(|e| e.to_string())?;
        let got = run(gpu, &kernels, prepare, data, threads)?;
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

/// Information, not a verdict: the median read bandwidth of each kernel over 1 GiB, for a few
/// grid sizes (the size of `LARGE_BUFFER_METHOD`, with more runs and a median; the ceiling itself
/// is measured over 256 MiB, `CEILING_METHOD`). It fails only if a kernel gives a wrong result or
/// does not launch.
fn probe_bandwidth(gpu: &Gpu, _scratch: &Path) -> Result<(), String> {
    const RUNS: usize = 20;
    let config = StreamingConfig {
        bytes: 1 << 30,
        warmup: 5,
        runs: RUNS,
    };
    for run in measure_streaming(gpu, config).map_err(|e| e.to_string())? {
        let median_ms = run.median_ms().ok_or("no timed run")?;
        println!(
            "INFO {}: {:.1} GB/s over 1 GiB ({}, median of {RUNS} runs, {median_ms:.3} ms)",
            run.kernel,
            run.gb_per_s(median_ms),
            run.blocks_per_sm.map_or_else(
                || "its own grid".to_string(),
                |b| format!("{b} blocks a SM")
            ),
        );
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn cpu_slots_fold_each_threads_vectors() {
        // Two threads, three vectors: thread 0 folds vectors 0 and 2, thread 1 folds vector 1.
        let words = [1, 2, 4, 8, 16, 32, 64, 128, 256, 512, 1024, 2048];
        assert_eq!(cpu_slots(&words, 2), [15 ^ 3840, 240]);
        // A thread past the end of the data folds nothing.
        assert_eq!(cpu_slots(&words[..4], 2), [15, 0]);
    }
}
