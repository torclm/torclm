//! `torclm check`: does this machine run TorcLM, and how fast can it stream memory.

use torclm_gpu::{Gpu, cuda_version, mem_available_bytes};
#[cfg(feature = "kernels")]
use torclm_kernels::bandwidth::{
    BLOCKS_PER_SM, CEILING_METHOD, LARGE_BUFFER_METHOD, best_per_kernel, ceiling, measure_streaming,
};

use crate::error::CliError;
use crate::fmt::gib;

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

/// Measures every streaming kernel and prints each one's best figure and the ceiling, the best
/// of them, by [`CEILING_METHOD`] (the GPU checks' benchmarks use the same): each probe kernel
/// at each of 3 grid sizes, and the decode GEMV at its own grid over the same bytes; a kernel's
/// figure is its fastest timed run over its grid sizes. The ceiling can come from the GEMV
/// itself. Then the same over 1 GiB ([`LARGE_BUFFER_METHOD`]), printed as information.
#[cfg(feature = "kernels")]
fn streaming_ceiling(gpu: &Gpu) -> Result<(), CliError> {
    let method = CEILING_METHOD;
    let runs = measure_streaming(gpu, method)?;
    println!(
        "streaming method: {} timed runs after {} warm-ups; probes at {} grid sizes, and the decode GEMV at its own grid, over {} MiB a run",
        method.runs,
        method.warmup,
        BLOCKS_PER_SM.len(),
        method.bytes >> 20
    );
    for r in best_per_kernel(&runs) {
        let best = r.best_gb_per_s().unwrap_or(0.0);
        let grid = r.blocks_per_sm.map_or_else(
            || "its own grid".to_string(),
            |b| format!("{b} blocks a multiprocessor"),
        );
        println!(
            "streaming {}: {best:.1} GB/s (fastest run, {grid})",
            r.kernel
        );
    }
    let top = ceiling(&runs).ok_or_else(|| CliError::failed("no streaming kernel ran"))?;
    println!(
        "streaming ceiling: {:.1} GB/s, from {}",
        top.best_gb_per_s().unwrap_or(0.0),
        top.kernel
    );
    let large = measure_streaming(gpu, LARGE_BUFFER_METHOD)?;
    let large_top = ceiling(&large).ok_or_else(|| CliError::failed("no streaming kernel ran"))?;
    println!(
        "streaming over {} MiB a run (information, not the ceiling): {:.1} GB/s, from {}",
        LARGE_BUFFER_METHOD.bytes >> 20,
        large_top.best_gb_per_s().unwrap_or(0.0),
        large_top.kernel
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
