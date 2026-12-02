//! `load_checkpoint_round_trip`: load a real checkpoint into device memory, then read three
//! tensors back and compare them with the bytes in the files.
//!
//! The checkpoint comes from `--model-dir <folder>`; without it the check is skipped.

use std::fs::File;
use std::os::unix::fs::FileExt;
use std::path::Path;

use torclm_gpu::{
    Arena, DEFAULT_HOST_RESERVE_BYTES, Gpu, MemoryRequest, copy_to_host, mem_available_bytes, plan,
};
use torclm_model::{Checkpoint, load};

const GIB: u64 = 1 << 30;

pub fn load_checkpoint_round_trip(gpu: &Gpu, dir: &Path) -> Result<(), String> {
    let ckpt = Checkpoint::open(dir).map_err(|e| e.to_string())?;
    if ckpt.tensors.is_empty() {
        return Err("the checkpoint has no tensors".to_string());
    }
    let total = ckpt.total_bytes();
    let available = mem_available_bytes().map_err(|e| e.to_string())?;
    let request = MemoryRequest {
        weights: ckpt.device_bytes(),
        state: 0,
        workspace: GIB,
    };
    let memory_plan =
        plan(available, DEFAULT_HOST_RESERVE_BYTES, request).map_err(|e| e.to_string())?;
    println!(
        "INFO checkpoint: {} tensors, {:.2} GB; MemAvailable {:.1} GiB, plan needs {:.1} GiB",
        ckpt.tensors.len(),
        total as f64 / 1e9,
        available as f64 / GIB as f64,
        memory_plan.request.total() as f64 / GIB as f64,
    );

    // `device_bytes` already counts each tensor's 256-byte alignment padding, so the arena holds
    // every weight and the full workspace share stays free.
    let mut arena = Arena::new(gpu, memory_plan.request.total()).map_err(|e| e.to_string())?;
    let (weights, stats) = load(&ckpt, gpu, &mut arena).map_err(|e| e.to_string())?;
    println!(
        "INFO load: {:.2} GB in {:.2} s, {:.2} GB/s overall; reading files {:.2} s ({:.2} GB/s), \
         copying to the device {:.2} s ({:.2} GB/s)",
        stats.bytes as f64 / 1e9,
        stats.seconds,
        gb_per_s(stats.bytes, stats.seconds),
        stats.read_seconds,
        gb_per_s(stats.bytes, stats.read_seconds),
        stats.copy_seconds,
        gb_per_s(stats.bytes, stats.copy_seconds),
    );

    // First, middle and last tensor by name.
    let names: Vec<&String> = weights.entries.keys().collect();
    let picks = [names[0], names[names.len() / 2], names[names.len() - 1]];
    for name in picks {
        let (region, info) = &weights.entries[name];
        let on_device = copy_to_host(gpu, &arena, region).map_err(|e| format!("{name}: {e}"))?;
        let file = File::open(&info.file).map_err(|e| format!("{}: {e}", info.file.display()))?;
        let mut in_file = vec![0u8; on_device.len()];
        file.read_exact_at(&mut in_file, info.offset)
            .map_err(|e| format!("{}: {e}", info.file.display()))?;
        if let Some(at) = on_device.iter().zip(&in_file).position(|(a, b)| a != b) {
            return Err(format!(
                "tensor `{name}` differs from the file at byte {at} of {}",
                on_device.len()
            ));
        }
        println!(
            "INFO compared `{name}`: {} bytes identical",
            on_device.len()
        );
    }
    Ok(())
}

fn gb_per_s(bytes: u64, seconds: f64) -> f64 {
    if seconds > 0.0 {
        bytes as f64 / 1e9 / seconds
    } else {
        0.0
    }
}
