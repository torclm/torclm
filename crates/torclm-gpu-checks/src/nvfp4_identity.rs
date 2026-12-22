//! The NVFP4 checks on a real checkpoint (`--model-dir` an NVFP4 one; skipped for any other), one
//! load for both:
//!
//! - `dequant_equals_script`: every projection dequantized on the GPU, by the NVFP4 prompt
//!   kernel itself, has the SHA-256 the oracle script recorded for ModelOpt's dequantization
//!   (`<revision>-dequantized-sha256.json` beside the `--oracle-dir` folder): the GPU's BF16 copy
//!   is the references' weights, bound zero. Planted first, on the first projection: the global
//!   scale inverted (Red Hat's convention read as ModelOpt's) and the nibbles of every byte
//!   swapped must each give another hash.
//! - `nvfp4_model_equals_dequantized_copy`: that copy, bound as a BF16 model in the same
//!   process, gives the logits of the NVFP4 model bit for bit (the FP8 check's comparison,
//!   `fp8_identity::compare`, with 64 decode steps), in the default route and the reproducible
//!   one, the eight oracle prompts batched and each alone (a short prompt and a 1,143-token one
//!   among them). It is W4A16's claim: the NVFP4 checkpoint served is exactly its dequantized
//!   BF16 copy.
//!
//! **How the GPU dequantizes.** No kernel writes a dequantized matrix: the NVFP4 kernels
//! dequantize in registers. The copy is made by `gemm_mma_nvfp4` itself, on rows of the identity:
//! `I · wᵀ` is `wᵀ`, since each output sums one product `1 · w` (exact) and zeros, from an
//! accumulator that starts at `+0`, and rounds a BF16 value to BF16 (exact). So each value of the
//! copy is the BF16 value the prompt kernel feeds its tensor cores (but the sign of zero: a `-0`
//! weight comes out `+0`, which is what ModelOpt's table writes for code 8 and cannot change a
//! product's output, `gemv_nvfp4`'s module documentation), the rule both NVFP4 kernels
//! follow (their kits hold the GEMV to the same values). The transpose is put back on the host.
//! The copy is built from each projection's own block scales and global scale (`weight_scale_2`,
//! read from the file), one projection at a time, not from the fused regions the forward pass
//! binds: a region stacked or bound wrongly shows as a difference.

use std::collections::BTreeMap;
use std::path::Path;

use sha2::{Digest, Sha256};
use torclm_families::CheckOutcome;
use torclm_gpu::{
    Arena, DEFAULT_HOST_RESERVE_BYTES, Gpu, MemoryRequest, Region, copy_buffer_to_region,
    mem_available_bytes, padded_size, plan,
};
use torclm_kernels::Bf16;
use torclm_kernels::gemv_nvfp4::Nvfp4Weight;
use torclm_kernels::registry::Kernels;
use torclm_model::{Checkpoint, Dtype, Family, GemmInput, TensorInfo, WeightMap, load};

use crate::fp8_identity::{compare, hashes_equal};

/// The NVFP4 checks' names (for `--only`), in the order they run.
pub const NAMES: [&str; 2] = [HASHES, IDENTITY];

const HASHES: &str = "dequant_equals_script";
const IDENTITY: &str = "nvfp4_model_equals_dequantized_copy";

/// Identity rows a dequantization launch multiplies (the copy is made this many columns of `w`
/// at a time).
const CHUNK_ROWS: usize = 512;

fn text(e: impl std::fmt::Display) -> String {
    e.to_string()
}

/// Runs the NVFP4 checks `selected` keeps on the checkpoint in `model_dir`, handing each result
/// to `report` as it ends: skipped for a checkpoint that is not NVFP4, and without
/// `--oracle-dir` (the hashes file sits beside its folder, the prompts are its files). A load
/// that fails fails every selected check.
pub fn run(
    gpu: &Gpu,
    model_dir: &Path,
    oracle_dir: Option<&Path>,
    selected: &dyn Fn(&str) -> bool,
    report: &mut dyn FnMut(&str, Result<CheckOutcome, String>),
) {
    let mut wanted: Vec<&str> = NAMES.into_iter().filter(|n| selected(n)).collect();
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
    if !format.is_nvfp4() {
        for name in wanted {
            let why = format!("the checkpoint is not NVFP4 ({})", format.line());
            report(name, Ok(CheckOutcome::Skip(why)));
        }
        return;
    }
    // The identity is W4A16's: with FP4 activations the model multiplies other operands, and is
    // held to its own references (the oracle verdict) instead.
    if wanted.contains(&IDENTITY) && crate::precision().gemm_a != GemmInput::Bf16 {
        report(
            IDENTITY,
            Ok(CheckOutcome::Skip(format!(
                "gemm_a={}: the dequantized copy is the model with BF16 activations (W4A16)",
                crate::precision().gemm_a.as_str()
            ))),
        );
        wanted.retain(|n| *n != IDENTITY);
    }
    if wanted.is_empty() {
        return;
    }
    let Some(oracle_dir) = oracle_dir else {
        for name in wanted {
            report(
                name,
                Ok(CheckOutcome::Skip("needs --oracle-dir".to_string())),
            );
        }
        return;
    };
    let (arena, weights, copy, copy_weights, planted) = match load_both(gpu, model_dir, &*family) {
        Ok(loaded) => loaded,
        Err(e) => {
            for name in wanted {
                report(name, Err(format!("loading the model and its copy: {e}")));
            }
            return;
        }
    };
    if wanted.contains(&HASHES) {
        let is_projection = |t: &TensorInfo| t.dtype == Dtype::U8 && t.name.ends_with(".weight");
        let result = hashes_equal(
            gpu,
            model_dir,
            oracle_dir,
            (&copy, &copy_weights),
            &is_projection,
        )
        .and_then(|outcome| match (outcome, &planted) {
            (CheckOutcome::PassWith(line), Ok(planted)) => {
                Ok(CheckOutcome::PassWith(format!("{line}; {planted}")))
            }
            (_, Err(e)) => Err(e.clone()),
            (outcome, Ok(_)) => Ok(outcome),
        });
        report(HASHES, result);
    }
    if wanted.contains(&IDENTITY) {
        let parts = compare::Parts {
            family,
            arena,
            weights,
            copy,
            copy_weights,
            decode_steps: compare::NVFP4_DECODE_STEPS,
        };
        report(IDENTITY, compare::model_equals_copy(gpu, oracle_dir, parts));
    }
}

/// The NVFP4 checkpoint loaded (its arena and map), its dequantized copy built (another arena
/// and map) after a memory plan for both, and the planted faults' line (or why they were not
/// caught).
#[allow(clippy::type_complexity)]
fn load_both(
    gpu: &Gpu,
    model_dir: &Path,
    family: &dyn Family,
) -> Result<(Arena, WeightMap, Arena, WeightMap, Result<String, String>), String> {
    let ckpt = Checkpoint::open(model_dir).map_err(text)?;
    let ckpt = family.loadable(&ckpt).map_err(text)?;
    let nvfp4 = family.planned_weight_bytes(&ckpt);
    let copy = padded_size(
        ckpt.tensors
            .values()
            .filter(|t| !ckpt.host.contains(&t.name) && !is_block_scale(t))
            .map(copy_size),
    )
    .unwrap_or(u64::MAX);
    let request = MemoryRequest {
        weights: nvfp4.saturating_add(copy),
        state: 0,
        workspace: compare::sessions_bytes(family),
        graphs: 0,
    };
    let available = mem_available_bytes().map_err(text)?;
    plan(available, DEFAULT_HOST_RESERVE_BYTES, request).map_err(text)?;
    println!(
        "INFO nvfp4 identity: NVFP4 weights {:.2} GB, dequantized copy {:.2} GB; MemAvailable \
         {:.1} GiB",
        nvfp4 as f64 / 1e9,
        copy as f64 / 1e9,
        available as f64 / f64::from(1u32 << 30)
    );
    let mut arena = Arena::new(gpu, ckpt.device_bytes()).map_err(text)?;
    let (weights, _) = load(&ckpt, gpu, &mut arena).map_err(text)?;
    let kernels = Kernels::load(gpu.context()).map_err(text)?;
    let (copy, copy_weights) = dequantized_copy(gpu, &kernels, &arena, &weights)?;
    let planted = planted_faults(gpu, &kernels, &arena, &weights, (&copy, &copy_weights));
    Ok((arena, weights, copy, copy_weights, planted))
}

/// True for an NVFP4 block-scale tensor (`….weight_scale`, E4M3): read by the kernels, absent
/// from the copy.
fn is_block_scale(info: &TensorInfo) -> bool {
    info.dtype == Dtype::F8E4M3 && info.name.ends_with(".weight_scale")
}

/// True for an NVFP4 projection's packed values (`….weight`, U8 `[n][k / 2]`).
fn is_packed(info: &TensorInfo) -> bool {
    info.dtype == Dtype::U8 && info.name.ends_with(".weight")
}

/// What a tensor takes in the copy: packed values four times their bytes (two values a byte,
/// two bytes a BF16 value), any other its own.
fn copy_size(info: &TensorInfo) -> u64 {
    if is_packed(info) {
        info.bytes.saturating_mul(4)
    } else {
        info.bytes
    }
}

/// A projection's NVFP4 operands in the arena: its packed values, its block scales and its
/// global scale (read from its own `weight_scale_2`), with `[n, k]`.
struct Operands<'a> {
    packed: torclm_gpu::RegionView<'a, u8>,
    scales: torclm_gpu::RegionView<'a, u8>,
    global: f32,
    n: usize,
    k: usize,
}

fn operands<'a>(
    gpu: &Gpu,
    arena: &'a Arena,
    weights: &WeightMap,
    (region, info): (&Region, &TensorInfo),
) -> Result<Operands<'a>, String> {
    let [n, half_k] = info.shape[..] else {
        return Err(format!("packed values of shape {:?}", info.shape));
    };
    let base = info.name.trim_end_matches("weight");
    let scale_name = format!("{base}weight_scale");
    let (scale_region, _) = weights
        .entries
        .get(&scale_name)
        .ok_or_else(|| format!("no block scales `{scale_name}`"))?;
    let global_name = format!("{base}weight_scale_2");
    let global_info = weights
        .host
        .get(&global_name)
        .ok_or_else(|| format!("no global scale `{global_name}`"))?;
    let bytes = global_info.read_bytes().map_err(text)?;
    let global = torclm_model::nvfp4::f32_scalar(&global_name, &bytes).map_err(text)?;
    Ok(Operands {
        packed: arena.view_as::<u8>(gpu, region).map_err(text)?,
        scales: arena.view_as::<u8>(gpu, scale_region).map_err(text)?,
        global,
        n: n as usize,
        k: 2 * half_k as usize,
    })
}

/// The `[n][k]` BF16 matrix `gemm_mma_nvfp4` dequantizes `w` into, on the host: `I · wᵀ` for
/// [`CHUNK_ROWS`] rows of the identity at a time, transposed back.
fn dequantize_on_gpu(
    gpu: &Gpu,
    kernels: &Kernels,
    w: Nvfp4Weight<'_>,
    n: usize,
    k: usize,
) -> Result<Vec<Bf16>, String> {
    let s = gpu.stream();
    let one = Bf16::from_f32(1.0);
    let mut out = vec![Bf16::from_bits(0); n * k];
    let mut y = torclm_gpu::alloc::zeroed::<Bf16>(s, CHUNK_ROWS * n).map_err(text)?;
    for start in (0..k).step_by(CHUNK_ROWS) {
        let m = CHUNK_ROWS.min(k - start);
        let mut identity = vec![Bf16::from_bits(0); m * k];
        for r in 0..m {
            identity[r * k + start + r] = one;
        }
        let x = torclm_gpu::alloc::from_host(s, &identity).map_err(text)?;
        kernels
            .gemm_mma_nvfp4
            .matmul_t(s, &x, w, m, n, k, &mut y)
            .map_err(text)?;
        let host = y.to_host_vec(s).map_err(text)?;
        for r in 0..m {
            let row = &host[r * n..(r + 1) * n];
            for (j, v) in row.iter().enumerate() {
                out[j * k + start + r] = *v;
            }
        }
    }
    Ok(out)
}

/// A second arena holding `weights` with every NVFP4 projection dequantized to BF16 on the GPU
/// ([`dequantize_on_gpu`]), the block scales left out, every other tensor copied as it is; and
/// its map, laid out as the loader lays out a BF16 checkpoint: a fused weight's members back to
/// back in one region, in their order, each other tensor in its own. The map's projections say
/// BF16 `[n, k]`; it has no host tensors.
fn dequantized_copy(
    gpu: &Gpu,
    kernels: &Kernels,
    arena: &Arena,
    weights: &WeightMap,
) -> Result<(Arena, WeightMap), String> {
    let inside =
        |r: &Region, f: &Region| r.offset >= f.offset && r.offset + r.bytes <= f.offset + f.bytes;
    let mut members: BTreeMap<&str, Vec<(&str, &Region, &TensorInfo)>> = BTreeMap::new();
    let mut lone = Vec::new();
    for (name, (region, info)) in &weights.entries {
        if is_block_scale(info) {
            continue;
        }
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
    let mut jobs: Vec<(Region, &Region, &TensorInfo)> = Vec::new();
    let mut place = |name: &str, region: Region, info: &TensorInfo| {
        let mut info = info.clone();
        if is_packed(&info) {
            info.dtype = Dtype::BF16;
            info.shape[1] *= 2;
            info.bytes = region.bytes;
        }
        entries.insert(name.to_string(), (region, info));
    };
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
        fill(gpu, kernels, (arena, old), (&copy, &new), info, weights)
            .map_err(|e| format!("`{}`: {e}", info.name))?;
    }
    let map = WeightMap {
        entries,
        fused,
        host: BTreeMap::new(),
    };
    Ok((copy, map))
}

/// Writes the copy of one tensor: an NVFP4 projection dequantized on the GPU, any other tensor
/// its bytes.
fn fill(
    gpu: &Gpu,
    kernels: &Kernels,
    (arena, old): (&Arena, &Region),
    (copy, new): (&Arena, &Region),
    info: &TensorInfo,
    weights: &WeightMap,
) -> Result<(), String> {
    if !is_packed(info) {
        let src = arena.view_as::<u8>(gpu, old).map_err(text)?;
        return copy_buffer_to_region(gpu, copy, new, &src).map_err(text);
    }
    let o = operands(gpu, arena, weights, (old, info))?;
    let w = Nvfp4Weight {
        packed: &o.packed,
        scales: &o.scales,
        global: o.global,
    };
    let values = dequantize_on_gpu(gpu, kernels, w, o.n, o.k)?;
    let out = torclm_gpu::alloc::from_host(gpu.stream(), &values).map_err(text)?;
    copy_buffer_to_region(gpu, copy, new, &out).map_err(text)
}

/// The planted faults of the dequantization, on the first projection (in name order): its global
/// scale inverted, and the two nibbles of every byte swapped, must each give values other than
/// the copy's. Returns the line, or which fault went unseen.
fn planted_faults(
    gpu: &Gpu,
    kernels: &Kernels,
    arena: &Arena,
    weights: &WeightMap,
    (copy, copy_weights): (&Arena, &WeightMap),
) -> Result<String, String> {
    let (name, (region, info)) = weights
        .entries
        .iter()
        .find(|(_, (_, info))| is_packed(info))
        .ok_or("the checkpoint has no NVFP4 projection")?;
    let o = operands(gpu, arena, weights, (region, info))?;
    let (copy_region, _) = copy_weights
        .entries
        .get(name)
        .ok_or_else(|| format!("the copy has no `{name}`"))?;
    let want = Sha256::digest(torclm_gpu::copy_to_host(gpu, copy, copy_region).map_err(text)?);
    let hash = |values: &[Bf16]| {
        let bytes: Vec<u8> = values
            .iter()
            .flat_map(|v| v.to_bits().to_le_bytes())
            .collect();
        Sha256::digest(bytes)
    };
    // The global scale inverted.
    let inverted = Nvfp4Weight {
        packed: &o.packed,
        scales: &o.scales,
        global: 1.0 / o.global,
    };
    if hash(&dequantize_on_gpu(gpu, kernels, inverted, o.n, o.k)?) == want {
        return Err(format!(
            "`{name}` with its global scale inverted gave the copy's hash"
        ));
    }
    // The nibbles swapped.
    let swapped: Vec<u8> = o
        .packed
        .to_host_vec(gpu.stream())
        .map_err(text)?
        .into_iter()
        .map(|b| b.rotate_left(4))
        .collect();
    let swapped = torclm_gpu::alloc::from_host(gpu.stream(), &swapped).map_err(text)?;
    let planted = Nvfp4Weight {
        packed: &swapped,
        scales: &o.scales,
        global: o.global,
    };
    if hash(&dequantize_on_gpu(gpu, kernels, planted, o.n, o.k)?) == want {
        return Err(format!(
            "`{name}` with its nibbles swapped gave the copy's hash"
        ));
    }
    Ok(format!(
        "planted on `{name}`: the global scale inverted and the nibbles swapped each give \
         another hash"
    ))
}
