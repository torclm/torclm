//! The checks. Each takes the open GPU and a scratch directory, and returns `Err(detail)` on
//! failure.

use std::fs::{DirBuilder, File, OpenOptions};
use std::io::Write;
use std::os::unix::fs::DirBuilderExt;
use std::path::{Path, PathBuf};
use std::sync::Arc;
use std::time::{SystemTime, UNIX_EPOCH};

use cuda_core::DeviceBuffer;
use torclm_gpu::{
    Arena, Gpu, GpuError, Region, Segment, Stager, UploadBuffer, copy_file_to_device, copy_to_host,
};
use torclm_kernels::Bf16;
use torclm_kernels::view::ViewKernels;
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
        (
            "stager_from_another_gpu_is_refused",
            stager_from_another_gpu_is_refused,
        ),
        (
            "arena_from_another_gpu_is_refused",
            arena_from_another_gpu_is_refused,
        ),
        ("arena_view_round_trip", arena_view_round_trip),
        (
            "arena_view_refuses_untyped_regions",
            arena_view_refuses_untyped_regions,
        ),
        ("arena_views_are_released", arena_views_are_released),
        (
            "upload_buffer_reuses_and_keeps_live_uploads",
            upload_buffer_reuses_and_keeps_live_uploads,
        ),
    ];
    checks.push(("resources_match_pins", crate::gate::resources_match_pins));
    checks.extend(crate::kit::all());
    checks.extend(crate::probe::all());
    checks.extend(crate::kernels_rows::all());
    checks.extend(crate::kernels_argmax::all());
    checks.extend(crate::sampler::all());
    checks.extend(crate::kernels_attention::all());
    checks.extend(crate::kernels_attention_fast::all());
    checks.extend(crate::kernels_gemm::all());
    checks.extend(crate::kernels_gemv::all());
    checks.extend(crate::kernels_gemv_rows::all());
    checks.extend(crate::kernels_gemv_fp8::all());
    checks.extend(crate::kernels_gemv_nvfp4::all());
    checks.extend(crate::kernels_gemv_tc::all());
    checks.extend(crate::kernels_mma::all());
    checks.extend(crate::kernels_fp4mma::all());
    checks.extend(crate::kernels_gemm_mma::all());
    checks.extend(crate::kernels_gemm_mma_swiglu::all());
    checks.extend(crate::kernels_gemm_mma_fp8::all());
    checks.extend(crate::kernels_gemm_mma_nvfp4::all());
    checks.extend(crate::kernels_gemm_w8a8::all());
    checks.extend(crate::kernels_gemm_w4a4::all());
    checks.extend(crate::kernels_fused::all());
    checks.extend(crate::kernels_fused_rows::all());
    checks.extend(crate::kernels_fused_a8::all());
    checks.extend(crate::kernels_fused_a4::all());
    checks.extend(crate::kernels_kv_fp8::all());
    checks.extend(crate::model_state::all());
    checks.extend(crate::padding::all());
    checks.extend(crate::proofs::all());
    checks.extend(crate::pdl_order::all());
    checks.extend(crate::staging::all());
    checks.extend(crate::graphs::tiny_checks());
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
pub(crate) struct PrivateDir(PathBuf);

impl PrivateDir {
    pub(crate) fn new(scratch: &Path) -> Result<Self, String> {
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
    pub(crate) fn create(&self, name: &str) -> Result<File, String> {
        OpenOptions::new()
            .write(true)
            .create_new(true)
            .open(self.0.join(name))
            .map_err(|e| format!("create {name}: {e}"))
    }

    pub(crate) fn open(&self, name: &str) -> Result<File, String> {
        File::open(self.0.join(name)).map_err(|e| format!("open {name}: {e}"))
    }

    /// The directory's path.
    pub(crate) fn path(&self) -> &Path {
        &self.0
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

/// A second handle on device 0, or `None` (with a message printed) when it shares the first
/// handle's context: a context-bound object then cannot be told apart from a foreign one.
fn second_gpu(gpu: &Gpu, check: &str) -> Result<Option<Gpu>, String> {
    let second = Gpu::open(0).map_err(|e| e.to_string())?;
    if Arc::ptr_eq(gpu.context(), second.context()) {
        println!(
            "INFO {check}: two handles on device 0 share one context, so there is no foreign \
             context to refuse; nothing to check"
        );
        return Ok(None);
    }
    Ok(Some(second))
}

fn stager_from_another_gpu_is_refused(gpu: &Gpu, scratch: &Path) -> Result<(), String> {
    let Some(second) = second_gpu(gpu, "stager_from_another_gpu_is_refused")? else {
        return Ok(());
    };
    let dir = PrivateDir::new(scratch)?;
    write_pattern(dir.create("any.bin")?, MIB)?;
    let file = dir.open("any.bin")?;
    let mut arena = Arena::new(gpu, MIB).map_err(|e| e.to_string())?;
    let region = arena.alloc("test", 4096).map_err(|e| e.to_string())?;
    let segments = [Segment {
        file_offset: 0,
        region,
    }];
    // A stager made for the second handle, used with the first handle and its arena.
    let mut stager = Stager::new(&second, MIB).map_err(|e| e.to_string())?;
    match stager.copy_segments(gpu, &arena, &file, &segments) {
        Err(GpuError::StagerFromAnotherGpu) => {}
        Err(other) => return Err(format!("wrong error: {other}")),
        Ok(_) => return Err("a stager from another context was used".to_string()),
    }
    // The same stager with its own handle (and an arena of that handle) works.
    let mut own_arena = Arena::new(&second, MIB).map_err(|e| e.to_string())?;
    let own = own_arena.alloc("test", 4096).map_err(|e| e.to_string())?;
    stager
        .copy_segments(
            &second,
            &own_arena,
            &file,
            &[Segment {
                file_offset: 0,
                region: own,
            }],
        )
        .map(drop)
        .map_err(|e| format!("a stager with its own handle: {e}"))
}

fn arena_from_another_gpu_is_refused(gpu: &Gpu, _scratch: &Path) -> Result<(), String> {
    let Some(second) = second_gpu(gpu, "arena_from_another_gpu_is_refused")? else {
        return Ok(());
    };
    let mut arena = Arena::new(&second, MIB).map_err(|e| e.to_string())?;
    let region: Region = arena.alloc("test", 4096).map_err(|e| e.to_string())?;
    match copy_to_host(gpu, &arena, &region) {
        Err(GpuError::ArenaFromAnotherGpu) => {}
        Err(other) => return Err(format!("wrong error: {other}")),
        Ok(_) => return Err("an arena from another context was read".to_string()),
    }
    copy_to_host(&second, &arena, &region)
        .map(drop)
        .map_err(|e| format!("an arena with its own handle: {e}"))
}

/// Bytes written into an arena region, viewed as words and as BF16, read by a kernel through the
/// view, and read back through the view itself, are the bytes written.
fn arena_view_round_trip(gpu: &Gpu, scratch: &Path) -> Result<(), String> {
    const WORDS: usize = 1024;
    let mut arena = Arena::new(gpu, 4 * MIB).map_err(|e| e.to_string())?;
    // A leading region moves the tested one off offset zero.
    arena.alloc("lead", 1).map_err(|e| e.to_string())?;
    let region = arena
        .alloc("test", 4 * WORDS as u64)
        .map_err(|e| e.to_string())?;
    let bytes: Vec<u8> = (0..4 * WORDS as u64).map(pattern).collect();
    let dir = PrivateDir::new(scratch)?;
    dir.create("view.bin")?
        .write_all(&bytes)
        .map_err(|e| format!("write the file: {e}"))?;
    let file = dir.open("view.bin")?;
    copy_file_to_device(gpu, &arena, &region, &file, 0).map_err(|e| e.to_string())?;

    let words: Vec<u32> = bytes
        .as_chunks::<4>()
        .0
        .iter()
        .map(|c| u32::from_le_bytes(*c))
        .collect();
    let stream = gpu.stream();
    let view = arena
        .view_as::<u32>(gpu, &region)
        .map_err(|e| e.to_string())?;
    if view.len() != WORDS {
        return Err(format!(
            "the view has {} words, expected {WORDS}",
            view.len()
        ));
    }
    // Read by a kernel: the launcher takes the view's buffer.
    let kernels = ViewKernels::load(gpu.context()).map_err(|e| e.to_string())?;
    let mut out = DeviceBuffer::<u32>::zeroed(stream, WORDS).map_err(|e| e.to_string())?;
    kernels
        .copy_words(stream, view.buffer(), &mut out)
        .map_err(|e| e.to_string())?;
    let copied = out.to_host_vec(stream).map_err(|e| e.to_string())?;
    stream.synchronize().map_err(|e| e.to_string())?;
    if copied != words {
        let at = copied.iter().zip(&words).position(|(a, b)| a != b);
        return Err(format!(
            "the kernel read other words than were written (first at {at:?})"
        ));
    }
    // Read through the view itself.
    let direct = view.to_host_vec(stream).map_err(|e| e.to_string())?;
    stream.synchronize().map_err(|e| e.to_string())?;
    if direct != words {
        return Err("the view's own read differs from the bytes written".to_string());
    }
    // The same region as BF16: twice as many elements, the same bits.
    let bf = arena
        .view_as::<Bf16>(gpu, &region)
        .map_err(|e| e.to_string())?;
    if bf.len() != 2 * WORDS {
        return Err(format!("the BF16 view has {} elements", bf.len()));
    }
    let halves = bf.to_host_vec(stream).map_err(|e| e.to_string())?;
    stream.synchronize().map_err(|e| e.to_string())?;
    let want: Vec<u16> = bytes
        .as_chunks::<2>()
        .0
        .iter()
        .map(|c| u16::from_le_bytes(*c))
        .collect();
    if halves.iter().map(|h| h.to_bits()).ne(want.iter().copied()) {
        return Err("the BF16 view differs from the bytes written".to_string());
    }
    Ok(())
}

fn arena_view_refuses_untyped_regions(gpu: &Gpu, _scratch: &Path) -> Result<(), String> {
    let mut arena = Arena::new(gpu, MIB).map_err(|e| e.to_string())?;
    let odd = arena.alloc("odd", 6).map_err(|e| e.to_string())?;
    match arena.view_as::<u32>(gpu, &odd) {
        Err(GpuError::RegionNotTyped {
            bytes: 6, elem: 4, ..
        }) => {}
        Err(other) => return Err(format!("wrong error: {other}")),
        Ok(_) => return Err("6 bytes were viewed as whole words".to_string()),
    }
    // Six bytes are three BF16 values, though.
    let view = arena
        .view_as::<Bf16>(gpu, &odd)
        .map_err(|e| e.to_string())?;
    if view.len() != 3 {
        return Err(format!("{} BF16 values in 6 bytes", view.len()));
    }
    // A region that is not inside the arena (made up) is refused, not viewed.
    let outside = Region {
        offset: MIB,
        bytes: 4,
    };
    match arena.view_as::<u32>(gpu, &outside) {
        Err(GpuError::RegionOutsideArena { .. }) => Ok(()),
        Err(other) => Err(format!("wrong error: {other}")),
        Ok(_) => Err("a region outside the arena was viewed".to_string()),
    }
}

/// Views are cheap handles on the arena's one allocation: making and dropping thousands of them
/// leaves the allocation shared by nobody but the arena, and the arena frees it once. A leaked
/// handle would keep `has_outstanding_views` true; a double free would be a driver error on the
/// next call (cuda-core records errors of its deferred frees on the context).
fn arena_views_are_released(gpu: &Gpu, _scratch: &Path) -> Result<(), String> {
    for round in 0..4 {
        let mut arena = Arena::new(gpu, 64 * MIB).map_err(|e| e.to_string())?;
        let region = arena.alloc("test", MIB).map_err(|e| e.to_string())?;
        for _ in 0..10_000 {
            let words = arena
                .view_as::<u32>(gpu, &region)
                .map_err(|e| e.to_string())?;
            let halves = arena
                .view_as::<Bf16>(gpu, &region)
                .map_err(|e| e.to_string())?;
            if words.len() != MIB as usize / 4 || halves.len() != MIB as usize / 2 {
                return Err("a view has the wrong length".to_string());
            }
        }
        if arena.has_outstanding_views() {
            return Err(format!(
                "round {round}: views are still counted after being dropped"
            ));
        }
        let held = arena
            .view_as::<u32>(gpu, &region)
            .map_err(|e| e.to_string())?;
        if !arena.has_outstanding_views() {
            return Err("a live view is not counted".to_string());
        }
        drop(held);
        if arena.has_outstanding_views() {
            return Err("a dropped view is still counted".to_string());
        }
        drop(arena);
        gpu.stream()
            .synchronize()
            .map_err(|e| format!("after freeing the arena: {e}"))?;
    }
    // The memory is usable and the context healthy after all those frees.
    let arena = Arena::new(gpu, 64 * MIB).map_err(|e| e.to_string())?;
    gpu.context()
        .bind_to_thread()
        .map_err(|e| format!("context after the frees: {e}"))?;
    drop(arena);
    Ok(())
}

/// `UploadBuffer`: each upload holds exactly its values; an upload while an earlier one is alive
/// goes to a new allocation and leaves the earlier one's values alone; once the earlier ones are
/// dropped, the allocation is reused (the same device address); an upload past the capacity
/// grows it; an empty upload is empty.
fn upload_buffer_reuses_and_keeps_live_uploads(gpu: &Gpu, _scratch: &Path) -> Result<(), String> {
    let s = gpu.stream();
    let read = |b: &DeviceBuffer<u32>| b.to_host_vec(s).map_err(|e| e.to_string());
    let mut buffer = UploadBuffer::<u32>::new();
    let first = buffer.upload(s, &[1, 2, 3]).map_err(|e| e.to_string())?;
    let second = buffer.upload(s, &[4, 5]).map_err(|e| e.to_string())?;
    if read(&first)? != [1, 2, 3] || read(&second)? != [4, 5] {
        return Err("a live upload was overwritten, or an upload holds the wrong values".into());
    }
    if first.cu_deviceptr() == second.cu_deviceptr() {
        return Err("an upload reused the allocation of a live one".into());
    }
    let reused_at = second.cu_deviceptr();
    drop((first, second));
    if !buffer.reusable() {
        return Err("the buffer is not reusable once its uploads are dropped".into());
    }
    let third = buffer.upload(s, &[6, 7, 8]).map_err(|e| e.to_string())?;
    if third.cu_deviceptr() != reused_at || read(&third)? != [6, 7, 8] {
        return Err(
            "an upload did not reuse the free allocation, or holds the wrong values".into(),
        );
    }
    if buffer.reusable() {
        return Err("the buffer is reusable while an upload is alive".into());
    }
    drop(third);
    let wide: Vec<u32> = (0..1000).collect();
    let fourth = buffer.upload(s, &wide).map_err(|e| e.to_string())?;
    if read(&fourth)? != wide || buffer.capacity() < 1000 {
        return Err("an upload past the capacity did not grow the buffer".into());
    }
    drop(fourth);
    let empty = buffer.upload(s, &[]).map_err(|e| e.to_string())?;
    if !empty.is_empty() {
        return Err("an empty upload is not empty".into());
    }
    Ok(())
}

/// `PASS name` or `FAIL name: detail`, and whether it fails the run.
pub(crate) fn plain(name: &str, result: &Result<(), String>) -> (String, bool) {
    match result {
        Ok(()) => (format!("PASS {name}"), false),
        Err(detail) => (format!("FAIL {name}: {detail}"), true),
    }
}
