//! The FP8 checks on a real checkpoint (`--model-dir` an FP8 one; skipped for a BF16 one), one
//! load for all three:
//!
//! - `fp8_checkpoint_has_no_nan_bytes`: no `0x7f` or `0xff` (e4m3's two NaN codes) in any FP8
//!   tensor of the files, read on the CPU; a planted NaN byte must be found.
//! - `fp8_dequantized_hashes`: every projection dequantized on the GPU (`fp8_dequantize`, the
//!   rule the FP8 kernels follow) has the SHA-256 the oracle script recorded for its own
//!   dequantization (`<revision>-dequantized-sha256.json` beside the `--oracle-dir` folder): the
//!   GPU's BF16 copy is the references' weights, bound zero.
//! - `fp8_model_equals_dequantized_copy`: that copy, bound as a BF16 model in the same process,
//!   gives the logits of the FP8 model bit for bit ([`compare`]). The FP8 kernels give the bits
//!   of the BF16 kernels on the dequantized weights (the kernel checks); this check is the whole
//!   model's claim: the FP8 checkpoint served is exactly its dequantized BF16 copy.
//!
//! The copy is built here from the checkpoint's own scale tensors, one projection at a time
//! ([`dequantized_copy`]), not from the grids the forward pass uploads (which stack the fused
//! members' grids): a grid stacked or bound wrongly shows as a difference.

pub(crate) mod compare;

use std::collections::BTreeMap;
use std::path::Path;

use cuda_core::DeviceBuffer;
use sha2::{Digest, Sha256};
use torclm_families::CheckOutcome;
use torclm_gpu::{
    Arena, DEFAULT_HOST_RESERVE_BYTES, Gpu, MemoryRequest, Region, copy_buffer_to_region,
    copy_to_host, mem_available_bytes, padded_size, plan,
};
use torclm_kernels::Bf16;
use torclm_kernels::fp8::KERNEL_ROUTE;
use torclm_kernels::registry::Kernels;
use torclm_model::fp8::scale_grid;
use torclm_model::{
    Checkpoint, Dtype, Family, GemmInput, TensorInfo, WeightFormat, WeightMap, load,
};

/// How `main` runs a set of identity checks (this module's [`run`], `nvfp4_identity::run`).
pub type IdentityRun = fn(
    &Gpu,
    &Path,
    Option<&Path>,
    &dyn Fn(&str) -> bool,
    &mut dyn FnMut(&str, Result<CheckOutcome, String>),
);

/// The FP8 checks' names (for `--only`), in the order they run.
pub const NAMES: [&str; 3] = [NAN_BYTES, HASHES, IDENTITY];

const NAN_BYTES: &str = "fp8_checkpoint_has_no_nan_bytes";
const HASHES: &str = "fp8_dequantized_hashes";
const IDENTITY: &str = "fp8_model_equals_dequantized_copy";

fn text(e: impl std::fmt::Display) -> String {
    e.to_string()
}

/// Runs the FP8 checks `selected` keeps on the checkpoint in `model_dir`, handing each result to
/// `report` as it ends: skipped for a BF16 checkpoint; the hashes and the identity skipped
/// without `--oracle-dir` (the hashes file sits beside its folder, the prompts are its files).
/// A load that fails fails every selected check that needs it.
pub fn run(
    gpu: &Gpu,
    model_dir: &Path,
    oracle_dir: Option<&Path>,
    selected: &dyn Fn(&str) -> bool,
    report: &mut dyn FnMut(&str, Result<CheckOutcome, String>),
) {
    let wanted: Vec<&str> = NAMES.into_iter().filter(|n| selected(n)).collect();
    if wanted.is_empty() {
        return;
    }
    let family = match torclm_families::open(model_dir) {
        Ok(family) => family,
        Err(e) => {
            for name in wanted {
                report(name, Err(format!("opening the model: {e}")));
            }
            return;
        }
    };
    let format = family.weight_format();
    if !format.is_fp8() {
        for name in wanted {
            report(
                name,
                Ok(CheckOutcome::Skip(format!(
                    "the checkpoint is not FP8 ({})",
                    format.line()
                ))),
            );
        }
        return;
    }
    if selected(NAN_BYTES) {
        report(NAN_BYTES, no_nan_bytes(model_dir));
    }
    let mut on_device: Vec<&str> = wanted.into_iter().filter(|n| *n != NAN_BYTES).collect();
    // The identity is W8A16's (0.3.0's): with FP8 activations the model multiplies other
    // operands, and is held to its own references (the oracle verdict) instead.
    if on_device.contains(&IDENTITY) && crate::precision().gemm_a != GemmInput::Bf16 {
        report(
            IDENTITY,
            Ok(CheckOutcome::Skip(format!(
                "gemm_a={}: FP8 activations are held to their own references, not to the \
                 dequantized copy (which is the model with BF16 activations)",
                crate::precision().gemm_a.as_str()
            ))),
        );
        on_device.retain(|n| *n != IDENTITY);
    }
    if on_device.is_empty() {
        return;
    }
    let Some(oracle_dir) = oracle_dir else {
        for name in on_device {
            report(
                name,
                Ok(CheckOutcome::Skip("needs --oracle-dir".to_string())),
            );
        }
        return;
    };
    let loaded = load_both(gpu, model_dir, family.as_ref(), format);
    let (arena, weights, copy, copy_weights) = match loaded {
        Ok(loaded) => loaded,
        Err(e) => {
            for name in on_device {
                report(name, Err(format!("loading the model and its copy: {e}")));
            }
            return;
        }
    };
    if on_device.contains(&HASHES) {
        report(
            HASHES,
            hashes_match(gpu, model_dir, oracle_dir, &copy, &copy_weights),
        );
    }
    if on_device.contains(&IDENTITY) {
        let parts = compare::Parts {
            family,
            arena,
            weights,
            copy,
            copy_weights,
            decode_steps: compare::FP8_DECODE_STEPS,
        };
        report(IDENTITY, compare::model_equals_copy(gpu, oracle_dir, parts));
    }
}

/// The FP8 checkpoint loaded (its arena and map) and its dequantized copy built (another arena
/// and map), after a memory plan for both.
fn load_both(
    gpu: &Gpu,
    model_dir: &Path,
    family: &dyn Family,
    format: WeightFormat,
) -> Result<(Arena, WeightMap, Arena, WeightMap), String> {
    let ckpt = Checkpoint::open(model_dir).map_err(text)?;
    let ckpt = family.loadable(&ckpt).map_err(text)?;
    let fp8 = family.planned_weight_bytes(&ckpt);
    let copy = copy_bytes(
        ckpt.tensors
            .values()
            .filter(|t| !ckpt.host.contains(&t.name)),
    );
    let request = MemoryRequest {
        weights: fp8.saturating_add(copy),
        state: 0,
        workspace: compare::sessions_bytes(family),
        graphs: 0,
    };
    let available = mem_available_bytes().map_err(text)?;
    plan(available, DEFAULT_HOST_RESERVE_BYTES, request).map_err(text)?;
    println!(
        "INFO fp8 identity: FP8 weights {:.2} GB, dequantized copy {:.2} GB; MemAvailable {:.1} GiB",
        fp8 as f64 / 1e9,
        copy as f64 / 1e9,
        available as f64 / f64::from(1u32 << 30)
    );
    let mut arena = Arena::new(gpu, ckpt.device_bytes()).map_err(text)?;
    let (weights, _) = load(&ckpt, gpu, &mut arena).map_err(text)?;
    let kernels = Kernels::load(gpu.context()).map_err(text)?;
    let (copy, copy_weights) = dequantized_copy(gpu, &kernels, &arena, &weights, format)?;
    Ok((arena, weights, copy, copy_weights))
}

/// What a tensor takes in the copy: an FP8 tensor twice its bytes (BF16), any other its own.
fn copy_size(info: &TensorInfo) -> u64 {
    if info.dtype == Dtype::F8E4M3 {
        info.bytes.saturating_mul(2)
    } else {
        info.bytes
    }
}

/// An upper bound of the copy's arena: every tensor at [`copy_size`], padded.
fn copy_bytes<'a>(tensors: impl Iterator<Item = &'a TensorInfo>) -> u64 {
    padded_size(tensors.map(copy_size)).unwrap_or(u64::MAX)
}

/// A second arena holding `weights` with every FP8 projection dequantized to BF16 on the GPU
/// (`fp8_dequantize`, with the grid built from the projection's own scale tensor, read from the
/// file), every other tensor copied as it is; and its map, laid out as the loader lays out a BF16
/// checkpoint: a fused weight's members back to back in one region, in their order, each other
/// tensor in its own. The map's FP8 entries say BF16, twice the bytes; it has no host tensors.
pub fn dequantized_copy(
    gpu: &Gpu,
    kernels: &Kernels,
    arena: &Arena,
    weights: &WeightMap,
    format: WeightFormat,
) -> Result<(Arena, WeightMap), String> {
    // Each fused weight's members, in the order they lie in its region.
    let inside =
        |r: &Region, f: &Region| r.offset >= f.offset && r.offset + r.bytes <= f.offset + f.bytes;
    let mut members: BTreeMap<&str, Vec<(&str, &Region, &TensorInfo)>> = BTreeMap::new();
    let mut lone = Vec::new();
    for (name, (region, info)) in &weights.entries {
        match weights.fused.iter().find(|(_, f)| inside(region, f)) {
            Some((fused, _)) => members
                .entry(fused.as_str())
                .or_default()
                .push((name, region, info)),
            None => lone.push((name.as_str(), region, info)),
        }
    }
    for list in members.values_mut() {
        list.sort_by_key(|(_, r, _)| r.offset);
    }
    let units = members
        .values()
        .map(|list| list.iter().map(|(_, _, i)| copy_size(i)).sum::<u64>())
        .chain(lone.iter().map(|(_, _, i)| copy_size(i)));
    let capacity = padded_size(units).ok_or("the copy's size overflows")?;
    let mut copy = Arena::new(gpu, capacity).map_err(text)?;
    let mut entries = BTreeMap::new();
    let mut fused = BTreeMap::new();
    let mut place = |name: &str, region: Region, info: &TensorInfo| {
        let mut info = info.clone();
        if info.dtype == Dtype::F8E4M3 {
            info.dtype = Dtype::BF16;
            info.bytes = region.bytes;
        }
        entries.insert(name.to_string(), (region, info));
    };
    let mut jobs: Vec<(Region, &Region, &TensorInfo)> = Vec::new();
    for (name, list) in &members {
        let bytes = list.iter().map(|(_, _, i)| copy_size(i)).sum();
        let base = copy.alloc(name, bytes).map_err(text)?;
        fused.insert(name.to_string(), base);
        let mut at = base.offset;
        for (member, region, info) in list {
            let new = Region {
                offset: at,
                bytes: copy_size(info),
            };
            at += new.bytes;
            place(member, new, info);
            jobs.push((new, region, info));
        }
    }
    for (name, region, info) in &lone {
        let new = copy.alloc(name, copy_size(info)).map_err(text)?;
        place(name, new, info);
        jobs.push((new, region, info));
    }
    for (new, old, info) in jobs {
        fill(
            gpu,
            kernels,
            (arena, old),
            (&copy, &new),
            info,
            weights,
            format,
        )
        .map_err(|e| format!("`{}`: {e}", info.name))?;
    }
    let map = WeightMap {
        entries,
        fused,
        host: BTreeMap::new(),
    };
    Ok((copy, map))
}

/// Writes the copy of one tensor: an FP8 projection dequantized with its grid, any other tensor
/// its bytes.
fn fill(
    gpu: &Gpu,
    kernels: &Kernels,
    (arena, old): (&Arena, &Region),
    (copy, new): (&Arena, &Region),
    info: &TensorInfo,
    weights: &WeightMap,
    format: WeightFormat,
) -> Result<(), String> {
    let src = arena.view_as::<u8>(gpu, old).map_err(text)?;
    if info.dtype != Dtype::F8E4M3 {
        return copy_buffer_to_region(gpu, copy, new, &src).map_err(text);
    }
    let [n, k] = info.shape[..] else {
        return Err(format!("an FP8 tensor of shape {:?}", info.shape));
    };
    let (n, k) = (n as usize, k as usize);
    let suffix = format.scale_suffix().ok_or("a BF16 format has no scales")?;
    let scale = format!("{}{suffix}", info.name.trim_end_matches("weight"));
    let scale_info = weights
        .host
        .get(&scale)
        .ok_or_else(|| format!("no scale tensor `{scale}`"))?;
    let bytes = scale_info.read_bytes().map_err(text)?;
    let grid = scale_grid(scale_info, &bytes, format, n, k).map_err(text)?;
    let grid = DeviceBuffer::from_host(gpu.stream(), &grid).map_err(text)?;
    let mut out = DeviceBuffer::<Bf16>::zeroed(gpu.stream(), n * k).map_err(text)?;
    kernels
        .fp8
        .dequantize(gpu.stream(), &src, &grid, n, k, KERNEL_ROUTE, &mut out)
        .map_err(text)?;
    copy_buffer_to_region(gpu, copy, new, &out).map_err(text)
}

/// No NaN byte in any FP8 tensor of the checkpoint's files; a planted one must be found.
fn no_nan_bytes(model_dir: &Path) -> Result<CheckOutcome, String> {
    let ckpt = Checkpoint::open(model_dir).map_err(text)?;
    let (mut tensors, mut bytes) = (0usize, 0u64);
    let mut first: Option<Vec<u8>> = None;
    for info in ckpt.tensors.values().filter(|t| t.dtype == Dtype::F8E4M3) {
        let data = info.read_bytes().map_err(text)?;
        if let Some(at) = torclm_reference::fp8::find_nan(&data) {
            let k = info.shape.last().copied().unwrap_or(1).max(1) as usize;
            return Err(format!(
                "`{}` has the NaN byte {:#04x} at row {}, column {}",
                info.name,
                data[at],
                at / k,
                at % k
            ));
        }
        tensors += 1;
        bytes += data.len() as u64;
        if first.is_none() {
            first = Some(data);
        }
    }
    let mut planted = first.ok_or("the checkpoint has no FP8 tensor")?;
    let at = planted.len() / 2;
    planted[at] = 0x7f;
    if torclm_reference::fp8::find_nan(&planted) != Some(at) {
        return Err("a planted NaN byte (0x7f) was not found".to_string());
    }
    Ok(CheckOutcome::PassWith(format!(
        "{tensors} FP8 tensors, {bytes} bytes, no NaN byte; a planted 0x7f found"
    )))
}

/// Every dequantized projection of the copy has the SHA-256 the oracle script recorded, and the
/// file lists exactly those projections.
fn hashes_match(
    gpu: &Gpu,
    model_dir: &Path,
    oracle_dir: &Path,
    copy: &Arena,
    copy_weights: &WeightMap,
) -> Result<CheckOutcome, String> {
    // The projections the copy dequantized: FP8 in the checkpoint's own headers.
    let is_projection = |t: &TensorInfo| t.dtype == Dtype::F8E4M3;
    hashes_equal(
        gpu,
        model_dir,
        oracle_dir,
        (copy, copy_weights),
        &is_projection,
    )
}

/// Every projection of the checkpoint (`is_projection` on its headers), as the copy holds it, has
/// the SHA-256 the oracle script recorded (`<revision>-dequantized-sha256.json` beside the
/// `--oracle-dir` folder), and the file lists exactly those projections.
pub(crate) fn hashes_equal(
    gpu: &Gpu,
    model_dir: &Path,
    oracle_dir: &Path,
    (copy, copy_weights): (&Arena, &WeightMap),
    is_projection: &dyn Fn(&TensorInfo) -> bool,
) -> Result<CheckOutcome, String> {
    let (_, revision) = crate::oracle_match::snapshot_of(model_dir)
        .ok_or("--model-dir is not a Hugging Face cache snapshot folder: no revision to name")?;
    let folder = oracle_dir
        .parent()
        .ok_or("--oracle-dir has no parent folder")?;
    let path = folder.join(format!("{revision}-dequantized-sha256.json"));
    let json = std::fs::read_to_string(&path).map_err(|e| format!("{}: {e}", path.display()))?;
    let want: BTreeMap<String, String> =
        serde_json::from_str(&json).map_err(|e| format!("{}: {e}", path.display()))?;
    let ckpt = Checkpoint::open(model_dir).map_err(text)?;
    let projections: Vec<&String> = ckpt
        .tensors
        .values()
        .filter(|t| is_projection(t))
        .map(|t| &t.name)
        .collect();
    if let Some(extra) = want.keys().find(|n| !projections.contains(n)) {
        return Err(format!(
            "{} names `{extra}`, which is not a quantized projection here",
            path.display()
        ));
    }
    for name in &projections {
        let expected = want
            .get(*name)
            .ok_or_else(|| format!("{} has no hash for `{name}`", path.display()))?;
        let (region, _) = copy_weights
            .entries
            .get(*name)
            .ok_or_else(|| format!("the copy has no `{name}`"))?;
        let bytes = copy_to_host(gpu, copy, region).map_err(text)?;
        let got = hex(&Sha256::digest(&bytes));
        if &got != expected {
            return Err(format!(
                "`{name}` dequantized on the GPU has SHA-256 {got}; the references' {expected}"
            ));
        }
    }
    Ok(CheckOutcome::PassWith(format!(
        "{} projections, every SHA-256 equal to {}",
        projections.len(),
        path.display()
    )))
}

/// Lower-case hexadecimal.
fn hex(bytes: &[u8]) -> String {
    bytes.iter().map(|b| format!("{b:02x}")).collect()
}
