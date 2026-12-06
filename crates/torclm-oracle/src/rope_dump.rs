//! The RoPE tables dumped from the reference implementation (`oracle/rope_table.py`): a folder
//! outside the repository holding `manifest.json` and one safetensors file per table (`cos` and
//! `sin`, `[positions, head_dim]`, BF16). The repository commits the manifest under
//! `oracles/<model>/rope-yarn-<rev>/`; a folder is read only when its manifest is byte for byte
//! one committed there, and a file only when its SHA-256 is the manifest's.

use std::path::{Path, PathBuf};

use serde_json::Value;
use sha2::{Digest, Sha256};

/// An opened dump folder.
#[derive(Debug, Clone)]
pub struct RopeDump {
    /// The folder.
    pub folder: PathBuf,
    /// The committed manifest it matches (under `oracles/`, relative to the working folder).
    pub committed: PathBuf,
    /// Its manifest.
    pub manifest: Value,
    /// Rows of every table.
    pub positions: usize,
}

/// One table of a dump, as BF16 bits.
#[derive(Debug, Clone)]
pub struct RopeDumpTable {
    /// The `--hf-overrides` it was made with, as the manifest records them.
    pub hf_overrides: Value,
    /// Its file name.
    pub file: String,
    /// `cos`, `positions x head_dim`.
    pub cos: Vec<u16>,
    /// `sin`, `positions x head_dim`.
    pub sin: Vec<u16>,
    /// Rows.
    pub positions: usize,
    /// Columns.
    pub head_dim: usize,
}

/// The committed manifest under `oracles/` (the working folder is the repository) that is
/// byte for byte `manifest`.
fn committed_manifest(manifest: &[u8]) -> Result<PathBuf, String> {
    let models = std::fs::read_dir("oracles").map_err(|e| format!("oracles/: {e}"))?;
    for model in models.flatten() {
        let Ok(folders) = std::fs::read_dir(model.path()) else {
            continue;
        };
        for folder in folders.flatten() {
            let is_rope = folder
                .file_name()
                .to_str()
                .is_some_and(|n| n.starts_with("rope-yarn-"));
            let path = folder.path().join("manifest.json");
            if is_rope && std::fs::read(&path).is_ok_and(|bytes| bytes == manifest) {
                return Ok(path);
            }
        }
    }
    Err("its manifest.json is not one committed in oracles/*/rope-yarn-*/".to_string())
}

impl RopeDump {
    /// Opens `folder`, refusing a manifest that is not a committed one.
    pub fn open(folder: &Path) -> Result<RopeDump, String> {
        let bytes = std::fs::read(folder.join("manifest.json"))
            .map_err(|e| format!("{}: manifest.json: {e}", folder.display()))?;
        let committed = committed_manifest(&bytes)?;
        let manifest: Value = serde_json::from_slice(&bytes).map_err(|e| e.to_string())?;
        let positions = manifest["positions"]
            .as_u64()
            .and_then(|n| usize::try_from(n).ok())
            .ok_or("manifest: no positions")?;
        Ok(RopeDump {
            folder: folder.to_path_buf(),
            committed,
            manifest,
            positions,
        })
    }

    /// The model revision the dump was made for.
    pub fn revision(&self) -> &str {
        self.manifest["revision"].as_str().unwrap_or_default()
    }

    /// The manifest's table entries.
    pub fn entries(&self) -> &[Value] {
        self.manifest["tables"]
            .as_array()
            .map_or(&[], Vec::as_slice)
    }

    /// The table whose `hf_overrides` are `overrides` (as JSON values), checked and read.
    pub fn find(&self, overrides: &Value, head_dim: usize) -> Result<RopeDumpTable, String> {
        let entry = self
            .entries()
            .iter()
            .find(|e| &e["hf_overrides"] == overrides)
            .ok_or_else(|| format!("the dump has no table made with {overrides}"))?;
        self.read(entry, head_dim)
    }

    /// Reads the table of `entry` (one of [`RopeDump::entries`]), refusing a file whose SHA-256
    /// is not the manifest's or whose tensors are not BF16 `[positions, head_dim]`.
    pub fn read(&self, entry: &Value, head_dim: usize) -> Result<RopeDumpTable, String> {
        let file = entry["file"]
            .as_str()
            .ok_or("manifest: a table without file")?;
        let bytes = std::fs::read(self.folder.join(file)).map_err(|e| format!("{file}: {e}"))?;
        let digest: String = Sha256::digest(&bytes)
            .iter()
            .map(|b| format!("{b:02x}"))
            .collect();
        if Some(digest.as_str()) != entry["sha256"].as_str() {
            return Err(format!("{file}: SHA-256 {digest}, not the manifest's"));
        }
        let tensors = safetensors::SafeTensors::deserialize(&bytes).map_err(|e| e.to_string())?;
        let tensor = |name: &str| -> Result<Vec<u16>, String> {
            let t = tensors.tensor(name).map_err(|e| e.to_string())?;
            if t.dtype() != safetensors::Dtype::BF16 || t.shape() != [self.positions, head_dim] {
                return Err(format!(
                    "{file} {name}: {:?} {:?}, not BF16 [{}, {head_dim}]",
                    t.dtype(),
                    t.shape(),
                    self.positions
                ));
            }
            let (pairs, _) = t.data().as_chunks::<2>();
            Ok(pairs.iter().map(|b| u16::from_le_bytes(*b)).collect())
        };
        Ok(RopeDumpTable {
            hf_overrides: entry["hf_overrides"].clone(),
            file: file.to_string(),
            cos: tensor("cos")?,
            sin: tensor("sin")?,
            positions: self.positions,
            head_dim,
        })
    }
}
