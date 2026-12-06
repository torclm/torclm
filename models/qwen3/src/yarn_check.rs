//! The YaRN RoPE table against the reference implementation's own (design note of 5 December,
//! §3.2; the owner's rule of 6 December, §10.2.3).
//!
//! `oracle/rope_table.py` dumps the `cos` and `sin` that `transformers`' Qwen3 computes and uses
//! with YaRN (BF16, positions 0 to 131,071, factors 2 and 4). The files are too large for the
//! repository, which keeps their manifest and SHA-256 in `oracles/<model>/rope-yarn-<rev>/`;
//! the check reads them from the folder given (`--rope-reference`), refuses a manifest that is
//! not one of the committed ones and a file whose SHA-256 is not the manifest's, then compares
//! every value of the engine's table with the dump.
//!
//! The rule: no value differs, except at an exact BF16 halfway tie: an FP32 value exactly
//! between two BF16 values, where the last bit of the FP32 `cos` or `sin` decides the rounding
//! (the reference implementation's own CPU and GPU tables differ there). Each tie is listed with
//! its FP32 value. Any other difference fails the check, listed with how many FP32 steps our
//! value lies from the BF16 halfway point and counted by frequency pair.

use std::collections::BTreeMap;
use std::path::{Path, PathBuf};

use serde_json::Value;
use sha2::{Digest, Sha256};
use torclm_gpu::Gpu;
use torclm_kernels::Bf16;
use torclm_model::rope::{rope_table, upload_rope_table};
use torclm_model::{HfOverrides, read_config};
use torclm_reference::ops::rope_values;

use crate::Qwen3Config;

fn text(e: impl std::fmt::Display) -> String {
    e.to_string()
}

/// How many differences other than ties are listed one by one (all are counted).
const LISTED: usize = 20;

/// The committed manifest under `oracles/` (the working folder is the repository) that is
/// byte for byte the dump folder's: the dump is one the repository names.
fn committed_manifest(manifest: &[u8]) -> Result<PathBuf, String> {
    let models = std::fs::read_dir("oracles").map_err(|e| format!("oracles/: {e}"))?;
    for model in models.flatten() {
        let Ok(folders) = std::fs::read_dir(model.path()) else {
            continue;
        };
        for folder in folders.flatten() {
            let path = folder.path().join("manifest.json");
            let is_rope = folder
                .file_name()
                .to_str()
                .is_some_and(|n| n.starts_with("rope-yarn-"));
            if is_rope && std::fs::read(&path).is_ok_and(|bytes| bytes == manifest) {
                return Ok(path);
            }
        }
    }
    Err("its manifest.json is not one committed in oracles/*/rope-yarn-*/".to_string())
}

/// A tensor of the dump: `[positions, head_dim]` BF16, as raw bits.
fn bf16_tensor(
    tensors: &safetensors::SafeTensors<'_>,
    name: &str,
    positions: usize,
    head_dim: usize,
) -> Result<Vec<u16>, String> {
    let t = tensors.tensor(name).map_err(text)?;
    if t.dtype() != safetensors::Dtype::BF16 || t.shape() != [positions, head_dim] {
        return Err(format!(
            "{name}: {:?} {:?}, not BF16 [{positions}, {head_dim}]",
            t.dtype(),
            t.shape()
        ));
    }
    let (pairs, _) = t.data().as_chunks::<2>();
    Ok(pairs.iter().map(|b| u16::from_le_bytes(*b)).collect())
}

/// The BF16 bits of a BF16-exact float64 value.
fn bits_of(value: f64) -> u16 {
    Bf16::from_f32(value as f32).to_bits()
}

/// The comparison of one factor's table with its dump.
#[derive(Default)]
struct Tally {
    ties: Vec<String>,
    others: Vec<String>,
    others_by_pair: BTreeMap<usize, usize>,
}

impl Tally {
    /// Compares the value of `part` (`cos` or `sin`) at `position` and pair `pair`.
    fn value(&mut self, part: &str, position: usize, pair: usize, ours: f32, theirs: u16) {
        let ours_bf16 = bits_of(torclm_reference::bf16::round(f64::from(ours)));
        if ours_bf16 == theirs {
            return;
        }
        let low = ours.to_bits() & 0xffff;
        let from_halfway = i64::from(low) - 0x8000;
        let theirs_f32 = f32::from_bits(u32::from(theirs) << 16);
        let one_step = ours_bf16.abs_diff(theirs) == 1;
        let line = format!(
            "{part} position {position} pair {pair}: ours {:e} (BF16 {ours_bf16:#06x}), \
             transformers {theirs_f32:e} ({theirs:#06x}); our FP32 {:e} ({:#010x})",
            f32::from_bits(u32::from(ours_bf16) << 16),
            ours,
            ours.to_bits()
        );
        if from_halfway == 0 && one_step {
            self.ties.push(format!(
                "{line} is exactly halfway between them: rounded to even here, the other way there"
            ));
        } else {
            self.others.push(format!(
                "{line}, {} FP32 steps from the halfway point",
                from_halfway.abs()
            ));
            *self.others_by_pair.entry(pair).or_default() += 1;
        }
    }
}

/// The engine's YaRN RoPE table against the dump in `reference` (a folder holding a committed
/// `manifest.json` and the files it names), for the checkpoint in `model_dir`. Prints the counts
/// and every tie; `Err` when any other value differs.
pub fn yarn_table_matches_transformers(
    gpu: &Gpu,
    model_dir: &Path,
    reference: &Path,
) -> Result<(), String> {
    let manifest_bytes =
        std::fs::read(reference.join("manifest.json")).map_err(|e| format!("manifest: {e}"))?;
    let committed = committed_manifest(&manifest_bytes)?;
    let manifest: Value = serde_json::from_slice(&manifest_bytes).map_err(text)?;
    let revision = manifest["revision"].as_str().unwrap_or_default();
    if model_dir.file_name().and_then(|n| n.to_str()) != Some(revision) {
        return Err(format!(
            "the dump was made for revision {revision}, not for the model folder given"
        ));
    }
    let positions = manifest["positions"]
        .as_u64()
        .and_then(|n| usize::try_from(n).ok())
        .ok_or("manifest: no positions")?;
    let tables = manifest["tables"]
        .as_array()
        .filter(|t| !t.is_empty())
        .ok_or("manifest: no tables")?;
    println!(
        "INFO yarn rope table: the dump's manifest is {}; {} tables of {positions} positions",
        committed.display(),
        tables.len()
    );
    let json = read_config(model_dir).map_err(text)?;
    let mut failures = Vec::new();
    for table in tables {
        let file = table["file"]
            .as_str()
            .ok_or("manifest: a table without file")?;
        let overrides = HfOverrides::parse(&table["hf_overrides"].to_string())?;
        let c = Qwen3Config::parse_with(&json, &overrides).map_err(text)?;
        let yarn = c.yarn().ok_or("the table's overrides give no YaRN")?;
        let bytes = std::fs::read(reference.join(file)).map_err(|e| format!("{file}: {e}"))?;
        let digest: String = Sha256::digest(&bytes)
            .iter()
            .map(|b| format!("{b:02x}"))
            .collect();
        if Some(digest.as_str()) != table["sha256"].as_str() {
            return Err(format!("{file}: SHA-256 {digest}, not the manifest's"));
        }
        let tensors = safetensors::SafeTensors::deserialize(&bytes).map_err(text)?;
        let hd = c.head_dim;
        let (cos, sin) = (
            bf16_tensor(&tensors, "cos", positions, hd)?,
            bf16_tensor(&tensors, "sin", positions, hd)?,
        );

        // The device copy the engine reads is the host definition, bit for bit, over the
        // positions it serves.
        let served = c.positions();
        let device = upload_rope_table(gpu, c.rope_theta, hd, Some(&yarn), served)
            .map_err(text)?
            .to_host_vec(gpu.stream())
            .map_err(text)?;
        let host = rope_table(c.rope_theta, hd, Some(&yarn), served);
        if device
            .iter()
            .zip(&host)
            .any(|(d, h)| d.to_bits() != h.to_bits())
            || device.len() != host.len()
        {
            return Err(format!(
                "factor {}: the device table differs from the host's",
                yarn.factor
            ));
        }

        // Every position of the dump against the definition, before and after the rounding.
        let all: Vec<usize> = (0..positions).collect();
        let values = rope_values(hd, c.rope_theta, Some(&yarn), &all);
        let half = hd / 2;
        let mut tally = Tally::default();
        for p in 0..positions {
            let row = &values[p * hd..][..hd];
            for i in 0..half {
                // transformers repeats the frequencies (`cat(freqs, freqs)`): both halves agree.
                let (c0, s0) = (cos[p * hd + i], sin[p * hd + i]);
                if cos[p * hd + half + i] != c0 || sin[p * hd + half + i] != s0 {
                    return Err(format!("{file}: position {p} pair {i}: the halves differ"));
                }
                tally.value("cos", p, i, row[i], c0);
                tally.value("sin", p, i, row[half + i], s0);
            }
        }
        println!(
            "INFO yarn rope table factor {}: {served} positions served (the device copy is the host table); against transformers over {positions} positions x {half} pairs x cos, \
             sin: {} values differ, {} at exact BF16 halfway ties, {} otherwise",
            yarn.factor,
            tally.ties.len() + tally.others.len(),
            tally.ties.len(),
            tally.others.len()
        );
        for line in &tally.ties {
            println!("INFO yarn rope table factor {} tie: {line}", yarn.factor);
        }
        if !tally.others.is_empty() {
            for line in tally.others.iter().take(LISTED) {
                println!(
                    "INFO yarn rope table factor {} differs: {line}",
                    yarn.factor
                );
            }
            failures.push(format!(
                "factor {}: {} values differ other than at exact ties (by pair: {:?})",
                yarn.factor,
                tally.others.len(),
                tally.others_by_pair
            ));
        }
    }
    if failures.is_empty() {
        Ok(())
    } else {
        Err(failures.join("; "))
    }
}
