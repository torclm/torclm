//! `torclm load <model-dir>`: plan, allocate, load the weights, and check three of them against
//! the files.

use std::path::Path;

use torclm_gpu::{Arena, Gpu, mem_available_bytes, plan};
use torclm_model::{Checkpoint, load, verify_tensor};

use crate::config::Config;
use crate::error::CliError;
use crate::fmt::{gb_per_s, size};
use crate::inspect::memory_request;

/// Runs the command.
pub fn run(dir: &Path, config: &Config) -> Result<(), CliError> {
    let ckpt = Checkpoint::open(dir)?;
    println!(
        "checkpoint: {} tensors, {}",
        ckpt.tensors.len(),
        size(ckpt.total_bytes())
    );
    let available = mem_available_bytes()?;
    let memory_plan = plan(available, config.host_reserve_bytes, memory_request(&ckpt))?;
    println!("MemAvailable: {}", size(memory_plan.available));
    println!("kept for the system: {}", size(memory_plan.reserve));
    println!(
        "device memory planned: {}",
        size(memory_plan.request.total())
    );

    let gpu = Gpu::open(0)?;
    let mut arena = Arena::new(&gpu, memory_plan.request.total())?;
    let (weights, stats) = load(&ckpt, &gpu, &mut arena)?;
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
