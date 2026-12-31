//! `torclm load <model-dir>`: plan, allocate, load the weights, and check three of them against
//! the files. With an EAGLE-3 drafter (`--speculative-config '{"method": "eagle3", ...}'`), the
//! drafter is checked against the target, planned beside it (its embedding table shared when the
//! target's is BF16 of the same shape) and loaded too; the command then reports how far
//! `MemAvailable` fell against the bytes planned (0.7.0 loads the drafter only: a later task
//! runs it).

use std::path::Path;

use torclm_gpu::{Arena, Gpu, gb_per_s, mem_available_bytes, plan};
use torclm_model::eagle3::{DraftWeights, Eagle3Checkpoint, Eagle3Weights, Embedding};
use torclm_model::{Checkpoint, load_with_progress, verify_tensor};
use tracing::info;

use crate::config::Config;
use crate::error::CliError;
use crate::fmt::size;
use crate::hub;
use crate::logging::{Tenths, log_plan, progress_line};

/// The `model` of an `eagle3` `--speculative-config`, and `--offline`.
#[derive(Debug, Clone, Copy)]
pub struct DrafterArg<'a> {
    /// A folder or a hub id.
    pub value: &'a str,
    /// The cache only, never download.
    pub offline: bool,
    /// `draft_weights`.
    pub weights: DraftWeights,
}

/// Runs the command.
pub fn run(dir: &Path, drafter: Option<DrafterArg<'_>>, config: &Config) -> Result<(), CliError> {
    info!(folder = %dir.display(), "opening model");
    let ckpt = Checkpoint::open(dir)?;
    println!(
        "checkpoint: {} tensors, {}",
        ckpt.tensors.len(),
        size(ckpt.total_bytes())
    );
    let drafter = match drafter {
        Some(d) => Some(open_drafter(dir, &ckpt, d, config)?),
        None => None,
    };
    let mut request = ckpt.memory_request();
    if let Some(d) = &drafter {
        request.weights = request.weights.saturating_add(d.device_bytes());
    }
    let available = mem_available_bytes()?;
    let memory_plan = plan(available, config.host_reserve_bytes, request)?;
    log_plan(&memory_plan);
    println!("MemAvailable: {}", size(memory_plan.available));
    println!("kept for the system: {}", size(memory_plan.reserve));
    println!(
        "device memory planned: {}",
        size(memory_plan.request.total())
    );

    let gpu = Gpu::open(0)?;
    // After the context exists: what the loads below take, and nothing else.
    let before = mem_available_bytes()?;
    let mut arena = Arena::new(&gpu, ckpt.device_bytes())?;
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

    if let Some(d) = &drafter {
        // The drafter alone: the target's staging and page cache are settled by now, so this
        // fall is the drafter's arena against its own planned bytes (0.7.0 V11's diagnosis of
        // V10's whole-load figure, which mixed in the target's staging).
        let before_drafter = mem_available_bytes()?;
        let loaded = Eagle3Weights::load(&gpu, d)?;
        let drafter_fell = before_drafter.saturating_sub(mem_available_bytes()?);
        println!(
            "MemAvailable fell by {} for the drafter's {} planned ({:+.2} %)",
            size(drafter_fell),
            size(d.device_bytes()),
            (drafter_fell as f64 - d.device_bytes() as f64) / d.device_bytes() as f64 * 100.0
        );
        println!("drafter_fell_bytes: {drafter_fell}");
        println!("drafter_planned_bytes: {}", d.device_bytes());
        println!(
            "drafter loaded: {} in {:.2} s",
            size(loaded.stats.bytes),
            loaded.stats.seconds
        );
        if d.weights == DraftWeights::Fp8 {
            println!(
                "drafter projections quantized to fp8: {} in {:.2} s",
                loaded.fp8.len(),
                loaded.quantize_seconds
            );
            println!("drafter_quantize_seconds: {:.3}", loaded.quantize_seconds);
        }
        let verified: &[&str] = match d.weights {
            DraftWeights::Bf16 => &["fc.weight", "d2t", "lm_head.weight"],
            // The projections are codes now, not the file's bytes.
            DraftWeights::Fp8 => &["d2t", "norm.weight"],
        };
        for &name in verified {
            let bytes = verify_tensor(&gpu, &loaded.arena, &loaded.weights, name)?;
            println!("verified drafter `{name}`: {bytes} bytes identical to the file");
        }
        let after = mem_available_bytes()?;
        let fell = before.saturating_sub(after);
        let planned = memory_plan.request.total();
        println!(
            "MemAvailable fell by {} for {} planned ({:+.2} %)",
            size(fell),
            size(planned),
            (fell as f64 - planned as f64) / planned as f64 * 100.0
        );
        println!("memavailable_fell_bytes: {fell}");
        println!("planned_bytes: {planned}");
    }
    Ok(())
}

/// Makes the drafter a folder (a hub id only when the target's family pins it), opens and checks
/// it against the target in `dir` (its shape and embedding table's name from its family, the
/// table from its checkpoint) and prints what it is.
/// The EAGLE-3 drafter `spec` names for the model in `dir` (`None` for any other method or none),
/// resolved and checked against the model ([`Eagle3Checkpoint::open`]) before anything loads:
/// what `serve`, `chat` and `bench` open beside the model.
pub fn drafter_for(
    spec: Option<&torclm_engine::SpecConfig>,
    dir: &Path,
    offline: bool,
    config: &Config,
) -> Result<Option<Eagle3Checkpoint>, CliError> {
    let Some(torclm_engine::SpecConfig::Eagle3 {
        model,
        draft_weights,
        ..
    }) = spec
    else {
        return Ok(None);
    };
    let ckpt = Checkpoint::open(dir)?;
    let arg = DrafterArg {
        value: model,
        offline,
        weights: *draft_weights,
    };
    Ok(Some(open_drafter(dir, &ckpt, arg, config)?))
}

fn open_drafter(
    dir: &Path,
    ckpt: &Checkpoint,
    arg: DrafterArg<'_>,
    config: &Config,
) -> Result<Eagle3Checkpoint, CliError> {
    let family = torclm_families::open(dir)?;
    let drafter =
        hub::resolve_drafter(arg.value, family.eagle3_drafter(), arg.offline, &config.hub)?;
    info!(folder = %drafter.dir.display(), "opening the eagle3 drafter");
    let d = Eagle3Checkpoint::open(
        &drafter.dir,
        family.shape(),
        family
            .embedding_tensor()
            .and_then(|name| ckpt.tensors.get(name)),
        drafter.pin,
    )?
    .with_weights(arg.weights);
    info!(sha256 = %d.sha256, pin = ?drafter.pin, "eagle3 drafter model.safetensors");
    println!("drafter: model.safetensors sha256 {}", d.sha256);
    let l = &d.layout;
    println!(
        "drafter layout: fc {:?}, q/k/v {:?}, o {:?}, head {:?}, d2t [{}], aux layers {:?}",
        l.fc, l.qkv, l.o, l.head, l.d2t, l.aux_layers
    );
    println!(
        "drafter embedding: {}",
        match d.embedding {
            Embedding::Shared => "shared with the target (BF16, same shape)",
            Embedding::Own => "its own copy",
        }
    );
    println!("drafter weights: {}", d.weights.name());
    println!("drafter device memory planned: {}", size(d.device_bytes()));
    Ok(d)
}
