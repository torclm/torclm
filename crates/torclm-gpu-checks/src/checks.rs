//! The checks. Each takes the open GPU and returns `Err(detail)` on failure.

use std::fs::File;
use std::io::Write;
use std::path::{Path, PathBuf};

use torclm_gpu::{Arena, Gpu, GpuError, copy_file_to_device, copy_to_host};

/// A check: its name and the function that runs it.
pub type Check = (&'static str, fn(&Gpu, &Path) -> Result<(), String>);

/// Every check, in the order they run.
pub fn all() -> Vec<Check> {
    vec![
        ("copy_round_trip", copy_round_trip),
        ("arena_too_big_is_refused", arena_too_big_is_refused),
    ]
}

const MIB: u64 = 1 << 20;
const FILE_BYTES: u64 = 600 * MIB;

/// The byte at position `i` of the test pattern: not periodic at chunk or page boundaries.
fn pattern(i: u64) -> u8 {
    (i.wrapping_mul(0x9E37_79B9_7F4A_7C15) >> 56) as u8
}

/// A temporary file that is deleted when dropped.
struct TempFile(PathBuf);

impl Drop for TempFile {
    fn drop(&mut self) {
        let _ = std::fs::remove_file(&self.0);
    }
}

fn copy_round_trip(gpu: &Gpu, scratch: &Path) -> Result<(), String> {
    let path = TempFile(scratch.join(format!("torclm-gpu-check-{}.bin", std::process::id())));
    {
        let mut out = File::create(&path.0).map_err(|e| format!("create file: {e}"))?;
        // `pattern` depends on the absolute position, so each MiB block is built from its own range.
        for m in 0..FILE_BYTES / MIB {
            let block: Vec<u8> = (m * MIB..(m + 1) * MIB).map(pattern).collect();
            out.write_all(&block)
                .map_err(|e| format!("write file: {e}"))?;
        }
    }
    let file = File::open(&path.0).map_err(|e| format!("open file: {e}"))?;

    let mut arena = Arena::new(gpu, FILE_BYTES + MIB).map_err(|e| e.to_string())?;
    let region = arena.alloc("test", FILE_BYTES).map_err(|e| e.to_string())?;
    let stats = copy_file_to_device(gpu, &arena, &region, &file, 0).map_err(|e| e.to_string())?;
    if stats.bytes != FILE_BYTES {
        return Err(format!(
            "copied {} bytes, expected {FILE_BYTES}",
            stats.bytes
        ));
    }
    println!(
        "INFO copy_file_to_device: {} MiB in {:.2} s, {:.2} GB/s, including reading the file",
        stats.bytes / MIB,
        stats.seconds,
        stats.bytes as f64 / stats.seconds / 1e9,
    );

    let back = copy_to_host(gpu, &arena, &region).map_err(|e| e.to_string())?;
    if back.len() as u64 != FILE_BYTES {
        return Err(format!("read back {} bytes", back.len()));
    }
    match back
        .iter()
        .enumerate()
        .find(|&(i, &b)| b != pattern(i as u64))
    {
        None => Ok(()),
        Some((i, &b)) => Err(format!(
            "byte {i} is {b:#04x}, expected {:#04x}",
            pattern(i as u64)
        )),
    }
}

fn arena_too_big_is_refused(gpu: &Gpu, _scratch: &Path) -> Result<(), String> {
    match Arena::new(gpu, 4 << 40) {
        Err(GpuError::ArenaAllocation { bytes, .. }) if bytes == 4 << 40 => {}
        Err(other) => return Err(format!("wrong error: {other}")),
        Ok(_) => return Err("a 4 TiB arena was allocated".to_string()),
    }
    // The process is still healthy: a small arena works afterwards.
    Arena::new(gpu, MIB)
        .map(drop)
        .map_err(|e| format!("small arena after the refusal: {e}"))
}
