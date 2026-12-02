//! `torclm check`: does this machine run TorcLM, and how fast can it stream memory.

use torclm_gpu::{Gpu, mem_available_bytes};
#[cfg(feature = "kernels")]
use torclm_kernels::bandwidth::{StreamingConfig, ceiling, measure_streaming};

use crate::error::CliError;
use crate::fmt::{cuda_version, gib};

/// Bytes each streaming run reads.
#[cfg(feature = "kernels")]
const BYTES: usize = 1 << 30;
#[cfg(feature = "kernels")]
const WARMUP: usize = 2;
#[cfg(feature = "kernels")]
const RUNS: usize = 10;

/// Runs the command.
pub fn run() -> Result<(), CliError> {
    let gpu = Gpu::open(0)?;
    let info = gpu.info();
    println!("device: {}", info.name);
    println!(
        "compute capability: {}.{} (needs 12.1)",
        info.compute_capability.0, info.compute_capability.1
    );
    println!(
        "driver: CUDA {} (needs 13.0 or newer)",
        cuda_version(info.driver_cuda_version)
    );
    println!("multiprocessors: {}", info.sm_count);
    println!("L2 cache: {} MiB", info.l2_bytes >> 20);
    println!(
        "MemAvailable: {} (the figure memory is planned from)",
        gib(mem_available_bytes()?)
    );
    let (free, total) = gpu.memory_info()?;
    println!(
        "cudaMemGetInfo: {} free of {} (unreliable on GB10, not used for planning)",
        gib(free),
        gib(total)
    );

    streaming_ceiling(&gpu)
}

/// Measures every streaming kernel and prints each result and the ceiling, the best of them.
#[cfg(feature = "kernels")]
fn streaming_ceiling(gpu: &Gpu) -> Result<(), CliError> {
    let config = StreamingConfig {
        bytes: BYTES,
        warmup: WARMUP,
        runs: RUNS,
    };
    let results = measure_streaming(gpu, config)?;
    for r in &results {
        println!(
            "streaming {}: {:.1} GB/s ({} blocks a multiprocessor)",
            r.kernel, r.gb_per_s, r.blocks_per_sm
        );
    }
    let best = ceiling(&results).ok_or_else(|| CliError::failed("no streaming kernel ran"))?;
    println!(
        "streaming ceiling: {:.1} GB/s, from {} (best of {RUNS} runs over {}, after {WARMUP} warm-ups)",
        best.gb_per_s,
        best.kernel,
        gib(BYTES as u64)
    );
    Ok(())
}

/// A build without the kernels cannot measure.
#[cfg(not(feature = "kernels"))]
fn streaming_ceiling(_gpu: &Gpu) -> Result<(), CliError> {
    Err(CliError::failed(
        "this build has no GPU kernels, so the streaming ceiling cannot be measured; \
         build with `cargo oxide build --arch sm_121a --materialize-cubin -- --release \
         -p torclm-cli --features kernels`",
    ))
}
