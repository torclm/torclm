//! The oracle folder as data: `manifest.json` and one `<prompt id>.json` per prompt.

use std::path::{Path, PathBuf};

use serde::Deserialize;

/// What can go wrong reading oracles or deriving tolerances.
#[derive(Debug, thiserror::Error)]
pub enum OracleError {
    /// A file or folder could not be read.
    #[error("{}: {source}", path.display())]
    Io {
        /// The file or folder.
        path: PathBuf,
        /// The cause.
        source: std::io::Error,
    },
    /// A file is not the JSON this crate expects.
    #[error("{}: {source}", path.display())]
    Parse {
        /// The file.
        path: PathBuf,
        /// The cause.
        source: serde_json::Error,
    },
    /// The folder holds no `manifest.json`.
    #[error("{}: no manifest.json", .0.display())]
    NoManifest(PathBuf),
    /// The data is well-formed JSON but inconsistent (named in the message).
    #[error("{0}")]
    Inconsistent(String),
    /// A measured spread is exactly zero, so twice it is no tolerance at all.
    #[error("the spread of `{metric}` is zero: the two references cannot set a tolerance for it")]
    ZeroSpread {
        /// Which spread: `gap_shift`, `top1`, `mean_abs` or `nll`.
        metric: &'static str,
    },
}

/// The parts of `manifest.json` this crate uses; the file records more (versions, hashes).
#[derive(Debug, Clone, Deserialize)]
pub struct Manifest {
    /// Model name.
    pub model: String,
    /// Model revision (40 hex digits).
    pub revision: String,
    /// Token ids that end a generation.
    pub eos_token_ids: Vec<u32>,
    /// The most ids a free run generated (it stops earlier at an EOS id).
    pub new_tokens: usize,
    /// Attention implementation of the run (`eager`, `sdpa`, or `torclm_bf16p`: the reference of
    /// the engine's default precision, the prompt rows' weights rounded to BF16).
    #[serde(rename = "attention_implementation")]
    pub attention: String,
    /// The `--hf-overrides` the references were made with (YaRN), absent for the model as
    /// configured: the engine must run with the same to be compared with them.
    #[serde(default)]
    pub hf_overrides: Option<serde_json::Value>,
    /// The weights the references were computed with: `bf16`, `fp8 e4m3 dequantized to bf16`
    /// (an FP8 checkpoint dequantized by `oracle/fp8_dequantize.py`) or `nvfp4 e2m1 dequantized
    /// to bf16` (`oracle/nvfp4_dequantize.py`); absent in the manifests
    /// made before FP8 checkpoints, which are all BF16.
    #[serde(default)]
    pub weights: Option<String>,
    /// The sensitivity run's nudge (`rope inv_freq[0] + 1 FP32 ulp`, or the route nudge `route:
    /// decode rows on the GEMV order`), absent for a reference.
    #[serde(default)]
    pub nudge: Option<String>,
    /// The KV cache's type the references reproduce (`fp8`: `oracle/generate.py
    /// --kv-cache-dtype fp8`); absent for a BF16 cache, as in every manifest made before 0.4.0.
    #[serde(default)]
    pub kv_cache_dtype: Option<String>,
    /// The GEMM route's activations the references reproduce, in the engine's spelling (`fp8`,
    /// `fp8-except-<projection>`, `fp4`: `oracle/generate.py --gemm-a`); absent for BF16.
    #[serde(default)]
    pub gemm_a: Option<String>,
}

/// The `weights` of references computed from an FP8 checkpoint's dequantized BF16 copy.
pub const WEIGHTS_FP8_DEQUANTIZED: &str = "fp8 e4m3 dequantized to bf16";

/// The `weights` of references computed from an NVFP4 checkpoint's dequantized BF16 copy
/// (`oracle/generate.py --dequantize-nvfp4`, ModelOpt's rule).
pub const WEIGHTS_NVFP4_DEQUANTIZED: &str = "nvfp4 e2m1 dequantized to bf16";

impl Manifest {
    /// The weights the references were computed with; a manifest without the field is BF16.
    pub fn weights(&self) -> &str {
        self.weights.as_deref().unwrap_or("bf16")
    }

    /// The KV cache's type the references reproduce: `bf16` without the field.
    pub fn kv_cache_dtype(&self) -> &str {
        self.kv_cache_dtype.as_deref().unwrap_or("bf16")
    }

    /// The GEMM route's activations the references reproduce: `bf16` without the field.
    pub fn gemm_a(&self) -> &str {
        self.gemm_a.as_deref().unwrap_or("bf16")
    }
}

/// What a candidate gives at one generated position of a teacher-forced run.
#[derive(Debug, Clone, PartialEq)]
pub struct PositionScores {
    /// The candidate's own top-20 `(id, log-probability)`, best first.
    pub top: Vec<(u32, f64)>,
    /// The candidate's log-probability of each id of the reference's top-20, in the reference's
    /// order.
    pub of_reference_top: Vec<f64>,
}

/// A teacher-forced run recorded in an oracle file: the prompt prefilled, then the reference's
/// greedy ids fed one at a time with the KV cache (the shape of a free run).
#[derive(Debug, Clone, PartialEq)]
pub struct TeacherForced {
    /// The ids fed after the prompt (the reference's `greedy_ids`, not this run's own).
    pub ids: Vec<u32>,
    /// At each position, the ids of the reference's top-20 whose log-probabilities
    /// [`PositionScores::of_reference_top`] holds, in order.
    pub reference_top_ids: Vec<Vec<u32>>,
    /// Scores at each generated position.
    pub scores: Vec<PositionScores>,
}

/// One prompt's reference output.
#[derive(Debug, Clone, PartialEq)]
pub struct OracleFile {
    /// Prompt id, for example `01-one-line`.
    pub id: String,
    /// The prompt's token ids.
    pub input_ids: Vec<u32>,
    /// The greedily decoded ids.
    pub greedy_ids: Vec<u32>,
    /// At each generated position, the top-20 `(id, log-probability)`, best first.
    pub top_logprobs: Vec<Vec<(u32, f64)>>,
    /// The teacher-forced run, in files made with `--teacher-forced-from`. In such a file
    /// `greedy_ids` and `top_logprobs` are the run's own free decoding.
    pub teacher_forced: Option<TeacherForced>,
}

#[derive(Deserialize)]
struct RawFile {
    id: String,
    input_ids: Vec<u32>,
    greedy_ids: Vec<u32>,
    top_logprobs: Vec<Vec<(u32, f64)>>,
    teacher_forced: Option<RawTeacherForced>,
}

#[derive(Deserialize)]
struct RawTeacherForced {
    ids: Vec<u32>,
    top_logprobs: Vec<Vec<(u32, f64)>>,
    reference_top_logprobs: Vec<Vec<(u32, f64)>>,
}

impl RawFile {
    fn into_file(self, path: &Path) -> Result<OracleFile, OracleError> {
        let bad = |what: String| OracleError::Inconsistent(format!("{}: {what}", path.display()));
        let n = self.greedy_ids.len();
        if self.top_logprobs.len() != n {
            return Err(bad(format!(
                "{n} greedy ids but {} top-k rows",
                self.top_logprobs.len()
            )));
        }
        if let Some(row) = self.top_logprobs.iter().find(|r| r.len() < 2) {
            return Err(bad(format!(
                "a top-k row has {} entries, needs at least 2",
                row.len()
            )));
        }
        let teacher_forced = match self.teacher_forced {
            None => None,
            Some(t) => {
                let m = t.ids.len();
                if t.top_logprobs.len() != m || t.reference_top_logprobs.len() != m {
                    return Err(bad("teacher_forced lists differ in length".into()));
                }
                let reference_top_ids = t
                    .reference_top_logprobs
                    .iter()
                    .map(|r| r.iter().map(|e| e.0).collect())
                    .collect();
                let scores = t
                    .top_logprobs
                    .into_iter()
                    .zip(t.reference_top_logprobs)
                    .map(|(top, of_ref)| PositionScores {
                        top,
                        of_reference_top: of_ref.into_iter().map(|(_, lp)| lp).collect(),
                    })
                    .collect();
                Some(TeacherForced {
                    ids: t.ids,
                    reference_top_ids,
                    scores,
                })
            }
        };
        Ok(OracleFile {
            id: self.id,
            input_ids: self.input_ids,
            greedy_ids: self.greedy_ids,
            top_logprobs: self.top_logprobs,
            teacher_forced,
        })
    }
}

fn read_json<T: for<'de> Deserialize<'de>>(path: &Path) -> Result<T, OracleError> {
    let bytes = std::fs::read(path).map_err(|source| OracleError::Io {
        path: path.into(),
        source,
    })?;
    serde_json::from_slice(&bytes).map_err(|source| OracleError::Parse {
        path: path.into(),
        source,
    })
}

/// Reads an oracle folder: its manifest and every other `*.json` file, in name order.
pub fn read_dir(dir: &Path) -> Result<(Manifest, Vec<OracleFile>), OracleError> {
    let manifest_path = dir.join("manifest.json");
    if !manifest_path.is_file() {
        return Err(OracleError::NoManifest(dir.into()));
    }
    let manifest: Manifest = read_json(&manifest_path)?;
    let io = |source| OracleError::Io {
        path: dir.into(),
        source,
    };
    let mut paths = Vec::new();
    for entry in std::fs::read_dir(dir).map_err(io)? {
        let path = entry.map_err(io)?.path();
        let is_json = path.extension().is_some_and(|e| e == "json");
        if is_json && path.file_name().is_some_and(|n| n != "manifest.json") {
            paths.push(path);
        }
    }
    paths.sort();
    let files = paths
        .iter()
        .map(|p| read_json::<RawFile>(p)?.into_file(p))
        .collect::<Result<Vec<_>, _>>()?;
    if files.is_empty() {
        return Err(OracleError::Inconsistent(format!(
            "{}: no oracle files",
            dir.display()
        )));
    }
    Ok((manifest, files))
}
