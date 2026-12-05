//! `torclm load <model-dir>`: plan, allocate, load the weights, and check three of them against
//! the files.

use std::path::Path;

use torclm_gpu::{Arena, Gpu, gb_per_s, mem_available_bytes, plan};
use torclm_model::{Checkpoint, load_with_progress, verify_tensor};
use tracing::info;

use crate::config::Config;
use crate::error::CliError;
use crate::fmt::size;
use crate::logging::{Tenths, log_plan, progress_line};

/// Runs the command.
pub fn run(dir: &Path, config: &Config) -> Result<(), CliError> {
    info!(folder = %dir.display(), "opening model");
    let ckpt = Checkpoint::open(dir)?;
    println!(
        "checkpoint: {} tensors, {}",
        ckpt.tensors.len(),
        size(ckpt.total_bytes())
    );
    let available = mem_available_bytes()?;
    let memory_plan = plan(available, config.host_reserve_bytes, ckpt.memory_request())?;
    log_plan(&memory_plan);
    println!("MemAvailable: {}", size(memory_plan.available));
    println!("kept for the system: {}", size(memory_plan.reserve));
    println!(
        "device memory planned: {}",
        size(memory_plan.request.total())
    );

    let gpu = Gpu::open(0)?;
    let mut arena = Arena::new(&gpu, memory_plan.request.total())?;
    let mut tenths = Tenths::default();
    let (weights, stats) = load_with_progress(&ckpt, &gpu, &mut arena, &mut |done, total| {
        if let Some(percent) = tenths.advance(done, total) {
            info!("{}", progress_line(percent, done, total));
        }
    })?;
    info!(
        "weights loaded in {:.1} s ({:.1} GB/s)",
        stats.seconds,
        gb_per_s(stats.bytes, stats.seconds)
    );
    println!("loaded: {}", size(stats.bytes));
    println!("load time: {:.2} s", stats.seconds);
    println!(
        "load speed: {:.2} GB/s",
        gb_per_s(stats.bytes, stats.seconds)
    );
    println!(
        "reading files: {:.2} s ({:.2} GB/s)",
        stats.read_seconds,
        gb_per_s(stats.bytes, stats.read_seconds)
    );
    println!(
        "copying to the device: {:.2} s ({:.2} GB/s)",
        stats.copy_seconds,
        gb_per_s(stats.bytes, stats.copy_seconds)
    );

    let names = weights.sample_names();
    if names.is_empty() {
        return Err(CliError::failed("the checkpoint has no tensors"));
    }
    for name in names {
        let bytes = verify_tensor(&gpu, &arena, &weights, name)?;
        println!("verified `{name}`: {bytes} bytes identical to the file");
    }
    Ok(())
}
