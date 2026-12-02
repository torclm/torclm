//! The checks. Each takes the open GPU and a scratch directory, and returns `Err(detail)` on
//! failure.

use std::fs::{DirBuilder, File, OpenOptions};
use std::io::Write;
use std::os::unix::fs::DirBuilderExt;
use std::path::{Path, PathBuf};
use std::time::{SystemTime, UNIX_EPOCH};

use torclm_gpu::{Arena, Gpu, GpuError, copy_file_to_device, copy_to_host};
use torclm_model::{Checkpoint, load};

/// A check: its name and the function that runs it.
pub type Check = (&'static str, fn(&Gpu, &Path) -> Result<(), String>);

/// Every check, in the order they run.
pub fn all() -> Vec<Check> {
    let mut checks: Vec<Check> = vec![
        ("copy_round_trip", copy_round_trip),
        (
            "copy_of_a_short_file_is_refused",
            copy_of_a_short_file_is_refused,
        ),
        (
            "copy_range_overflow_is_refused",
            copy_range_overflow_is_refused,
        ),
        ("arena_too_big_is_refused", arena_too_big_is_refused),
        ("load_odd_sizes_round_trip", load_odd_sizes_round_trip),
    ];
    checks.extend(crate::probe::all());
    checks
}

const MIB: u64 = 1 << 20;
const FILE_BYTES: u64 = 600 * MIB;
/// Where in the file the copied range starts: not a multiple of anything useful.
const FILE_OFFSET: u64 = 4099;

/// The byte at position `i` of the test pattern: not periodic at chunk or page boundaries.
fn pattern(i: u64) -> u8 {
    (i.wrapping_mul(0x9E37_79B9_7F4A_7C15) >> 56) as u8
}

/// A private directory under the scratch directory, removed with its contents when dropped.
/// Its name is made from the process id and the clock, and it is created with `create_dir`
/// (which fails on anything already there, a symbolic link included) with mode 0700.
struct PrivateDir(PathBuf);

impl PrivateDir {
    fn new(scratch: &Path) -> Result<Self, String> {
        let nanos = SystemTime::now()
            .duration_since(UNIX_EPOCH)
            .map_or(0, |d| d.as_nanos());
        let path = scratch.join(format!("gpu-check-{}-{nanos:x}", std::process::id()));
        DirBuilder::new()
            .mode(0o700)
            .create(&path)
            .map_err(|e| format!("create scratch directory: {e}"))?;
        Ok(Self(path))
    }

    /// Creates a new file `name` in the directory, failing if it exists.
    fn create(&self, name: &str) -> Result<File, String> {
        OpenOptions::new()
            .write(true)
            .create_new(true)
            .open(self.0.join(name))
            .map_err(|e| format!("create {name}: {e}"))
    }

    fn open(&self, name: &str) -> Result<File, String> {
        File::open(self.0.join(name)).map_err(|e| format!("open {name}: {e}"))
    }
}

impl Drop for PrivateDir {
    fn drop(&mut self) {
        let _ = std::fs::remove_dir_all(&self.0);
    }
}

/// Writes `len` bytes of the pattern, as it would be at positions `0..len` of the file.
fn write_pattern(mut out: File, len: u64) -> Result<(), String> {
    // `pattern` depends on the absolute position, so each MiB block is built from its own range.
    let mut start = 0;
    while start < len {
        let end = (start + MIB).min(len);
        let block: Vec<u8> = (start..end).map(pattern).collect();
        out.write_all(&block)
            .map_err(|e| format!("write file: {e}"))?;
        start = end;
    }
    Ok(())
}

fn copy_round_trip(gpu: &Gpu, scratch: &Path) -> Result<(), String> {
    let dir = PrivateDir::new(scratch)?;
    write_pattern(dir.create("weights.bin")?, FILE_OFFSET + FILE_BYTES)?;
    let file = dir.open("weights.bin")?;

    // A small leading region pushes the tested region to arena offset 256, and the copy starts
    // at an unaligned file offset: offset bugs on either side change the bytes read back.
    let mut arena = Arena::new(gpu, FILE_BYTES + MIB).map_err(|e| e.to_string())?;
    arena.alloc("lead", 1).map_err(|e| e.to_string())?;
    let region = arena.alloc("test", FILE_BYTES).map_err(|e| e.to_string())?;
    if region.offset != 256 {
        return Err(format!("region starts at {}, expected 256", region.offset));
    }
    let stats =
        copy_file_to_device(gpu, &arena, &region, &file, FILE_OFFSET).map_err(|e| e.to_string())?;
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
    let wrong = back
        .iter()
        .enumerate()
        .find(|&(i, &b)| b != pattern(i as u64 + FILE_OFFSET));
    match wrong {
        None => Ok(()),
        Some((i, &b)) => Err(format!(
            "byte {i} is {b:#04x}, expected {:#04x}",
            pattern(i as u64 + FILE_OFFSET)
        )),
    }
}

fn copy_of_a_short_file_is_refused(gpu: &Gpu, scratch: &Path) -> Result<(), String> {
    let dir = PrivateDir::new(scratch)?;
    write_pattern(dir.create("short.bin")?, MIB)?;
    let file = dir.open("short.bin")?;
    let mut arena = Arena::new(gpu, 4 * MIB).map_err(|e| e.to_string())?;
    let region = arena.alloc("test", 2 * MIB).map_err(|e| e.to_string())?;
    match copy_file_to_device(gpu, &arena, &region, &file, 0) {
        Err(GpuError::FileTooShort {
            offset: 0,
            requested,
            file_len,
        }) if requested == 2 * MIB && file_len == MIB => Ok(()),
        Err(other) => Err(format!("wrong error: {other}")),
        Ok(_) => Err("a 1 MiB file filled a 2 MiB region".to_string()),
    }
}

fn copy_range_overflow_is_refused(gpu: &Gpu, scratch: &Path) -> Result<(), String> {
    let dir = PrivateDir::new(scratch)?;
    write_pattern(dir.create("any.bin")?, MIB)?;
    let file = dir.open("any.bin")?;
    let mut arena = Arena::new(gpu, MIB).map_err(|e| e.to_string())?;
    let region = arena.alloc("test", 4096).map_err(|e| e.to_string())?;
    match copy_file_to_device(gpu, &arena, &region, &file, u64::MAX - 10) {
        Err(GpuError::FileRangeOverflow { .. }) => Ok(()),
        Err(other) => Err(format!("wrong error: {other}")),
        Ok(_) => Err("an overflowing file range was accepted".to_string()),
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

/// Tensors of odd byte sizes, one straddling the 256 MiB chunk boundary, written as a safetensors
/// file, loaded, and read back: each must sit at a 256-byte aligned device offset and hold exactly
/// its bytes (a neighbour's byte in the wrong place would show).
fn load_odd_sizes_round_trip(gpu: &Gpu, scratch: &Path) -> Result<(), String> {
    // Name, byte count; the first is 2 bytes short of one chunk so "b" crosses the boundary.
    let tensors: [(&str, u64); 6] = [
        ("a", 256 * MIB - 2),
        ("b", 5),
        ("c", 1),
        ("d", 3),
        ("e", 100_003),
        ("f", 1),
    ];
    let mut header = String::from("{");
    let mut begin = 0u64;
    for (i, (name, bytes)) in tensors.iter().enumerate() {
        let sep = if i == 0 { "" } else { "," };
        header += &format!(
            "{sep}\"{name}\":{{\"dtype\":\"U8\",\"shape\":[{bytes}],\"data_offsets\":[{begin},{}]}}",
            begin + bytes
        );
        begin += bytes;
    }
    header += "}";
    let dir = PrivateDir::new(scratch)?;
    let mut file = dir.create("model.safetensors")?;
    let io = |e: std::io::Error| format!("write the model file: {e}");
    file.write_all(&(header.len() as u64).to_le_bytes())
        .map_err(io)?;
    file.write_all(header.as_bytes()).map_err(io)?;
    let data: Vec<u8> = (0..begin).map(pattern).collect();
    file.write_all(&data).map_err(io)?;
    drop(file);

    let ckpt = Checkpoint::open(&dir.0).map_err(|e| e.to_string())?;
    let mut arena = Arena::new(gpu, ckpt.device_bytes()).map_err(|e| e.to_string())?;
    let (weights, _) = load(&ckpt, gpu, &mut arena).map_err(|e| e.to_string())?;
    let mut at = 0usize;
    for (name, bytes) in tensors {
        let (region, _) = &weights.entries[name];
        if region.offset % 256 != 0 {
            return Err(format!(
                "tensor `{name}` sits at device offset {}",
                region.offset
            ));
        }
        let on_device = copy_to_host(gpu, &arena, region).map_err(|e| e.to_string())?;
        if on_device != data[at..at + bytes as usize] {
            return Err(format!(
                "tensor `{name}` ({bytes} bytes) differs from the file"
            ));
        }
        at += bytes as usize;
    }
    Ok(())
}
