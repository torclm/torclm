//! The family's GPU self-checks, run by `torclm-gpu-checks` through the family registry.
//!
//! - [`tiny_forward_matches_cpu`]: a random model with the real structure, small enough to
//!   compute in float64 in a moment, written as a real checkpoint and loaded the way a real one
//!   is; seven prompt rows, then two decode steps (so both the GEMM and the GEMV paths run);
//!   the logits against [`logits_f64`].
//! - [`tiny_forward_tied_matches_cpu`]: the same with tied embeddings (`tie_word_embeddings`
//!   true, no `lm_head.weight`): the head reads the embedding table, loaded once.
//! - [`layer_matches_cpu`]: the real weights, the 19 tokens of the oracle prompt `01-one-line`;
//!   layers 0 and 35 on the GPU against [`layer_f64`] from the same inputs.
//!
//! The bounds come from the precision rules, not from a run. `2^-5` of the row's RMS (the
//! reference row's) is four BF16 steps of a value as large as the RMS: room for the roundings
//! the GPU and the reference place identically but resolve differently when FP32 and float64
//! sums straddle a rounding boundary, and far less than any wrong operation.
//!
//! A layer has two residual adds: `h = round(x + o)` (`o` the attention's `o_proj` output) and
//! `out = round(h + a)` (`a` the feed-forward output). The input `x` is the same on both sides
//! (the check feeds the GPU's input to the reference). Each of `o`, `h`, `a` and `out` is one
//! BF16 rounding that FP32 and float64 may resolve differently, by one BF16 step of its own
//! value, and a step in `o` carries through `h` into `out`. Those steps are not bounded by the
//! RMS: Qwen3's residual stream has outlier columns 10 to 36 times the row's RMS, and an addend
//! can be larger than the sum. So, per value:
//!
//! - hidden states (the layer check):
//!   `2^-5 · rms(row) + step(out) + step(h) + step(a) + step(o)`, all from the reference;
//! - logits (the tiny model): `2^-5 · rms(row) + step(out)`.
//!
//! How the layer bound was reached (owner's decisions, 2 and 3 December 2026). `2^-5 · rms(row)`
//! alone failed on 5 values of layer 0 and 6 of layer 35, each one step of an outlier value (worst
//! 1.67 and 4.83 times that bound). `max(2^-5 · rms(row), step(out))` still failed on one value of
//! layer 35 (row 18, column 1443: −31 against −31.5, 1.015 times the bound). Recording the
//! addends showed why: `h` was 54 on both sides, `a` was −85 on the GPU and −85.5 in the
//! reference (one step of `a`), and that step moved the sum by four steps of the sum. The bound
//! then counted every rounding of the layer's two residual adds.
//!
//! Planted faults, run through the same comparison, must fail it: the reference with every
//! position moved by one (the check sees positions), and, in the layer check, the reference
//! with two query heads of different key/value groups swapped (the check sees each head).
//!
//! What these checks cannot see: the GPU forward pass and the reference share tensor names and
//! operation conventions, so a swap of two tensors of the same shape, or a convention both get
//! wrong, passes them. The comparison with the transformers oracles (the engine's oracle check)
//! is what covers that.

use std::path::Path;

use safetensors::tensor::TensorView;
use serde_json::json;
use torclm_gpu::{Arena, DEFAULT_HOST_RESERVE_BYTES, Gpu, mem_available_bytes, plan};
use torclm_kernels::registry::Kernels;
use torclm_model::plan::run_request;
use torclm_model::{
    Checkpoint, Family, Forward, HfOverrides, KvCache, RequestId, Row, RowKind, Run, StepBatch,
    Workspace, load, read_config,
};
use torclm_reference::bf16;
use torclm_reference::compare::{Mismatch, compare};

use crate::checks_fp8::{
    dequantized_tiny_copy, read_layer_f64, read_model_f64, same_bits, with_block_fp8,
    write_tiny_fp8_model,
};
use crate::reference::{LayerParts, LayerWeightsF64, ModelWeightsF64, layer_f64_parts, logits_f64};
use crate::{EMBED, LM_HEAD, Qwen3, Qwen3Config, expected_tensors};

/// The bound's share of a row's RMS.
const ROW_RMS_SHARE: f64 = 1.0 / 32.0;

fn text(e: impl std::fmt::Display) -> String {
    e.to_string()
}

/// A model loaded on the GPU with its KV cache and workspace, ready for steps.
pub(crate) struct Loaded {
    family: Qwen3,
    ckpt: Checkpoint,
    arena: Arena,
    model: Box<dyn Forward>,
    kernels: Kernels,
    kv: KvCache,
    ws: Workspace,
}

impl Loaded {
    /// Opens the checkpoint in `dir`, checks it against its configuration and plans weights,
    /// KV cache and workspace for `context` tokens, all before allocating; then loads and binds.
    pub(crate) fn open(
        gpu: &Gpu,
        dir: &Path,
        context: usize,
        overrides: &HfOverrides,
    ) -> Result<Loaded, String> {
        let json = read_config(dir).map_err(text)?;
        let family = Qwen3::new(Qwen3Config::parse_with(&json, overrides).map_err(text)?);
        let ckpt = Checkpoint::open(dir).map_err(text)?;
        let ckpt = family.loadable(&ckpt).map_err(text)?;
        let spec = family.state_spec();
        let request = run_request(
            family.planned_weight_bytes(&ckpt),
            &spec,
            family.shape(),
            context,
        );
        let available = mem_available_bytes().map_err(text)?;
        plan(available, DEFAULT_HOST_RESERVE_BYTES, request).map_err(text)?;

        let mut arena = Arena::new(gpu, ckpt.device_bytes()).map_err(text)?;
        let (weights, stats) = load(&ckpt, gpu, &mut arena).map_err(text)?;
        if stats.bytes > 1 << 30 {
            println!(
                "INFO loaded {:.2} GB in {:.1} s",
                stats.bytes as f64 / 1e9,
                stats.seconds
            );
        }
        Ok(Loaded {
            model: family.bind(gpu, &weights).map_err(text)?,
            kernels: Kernels::load(gpu.context()).map_err(text)?,
            kv: KvCache::new(gpu, &spec, context).map_err(text)?,
            ws: Workspace::new(gpu, family.shape(), context).map_err(text)?,
            family,
            ckpt,
            arena,
        })
    }

    /// One step over `batch` through every layer; its logits rows.
    fn step(&mut self, gpu: &Gpu, batch: &StepBatch) -> Result<Vec<Vec<f64>>, String> {
        let mut run = Run {
            gpu,
            kernels: &self.kernels,
            arena: &self.arena,
            kv: &mut self.kv,
            ws: &mut self.ws,
        };
        let layers = self.family.shape().layers;
        torclm_model::forward(self.model.as_ref(), &mut run, batch, layers).map_err(text)?;
        let logits = self
            .ws
            .logits_to_host(gpu, batch.logit_rows().len())
            .map_err(text)?;
        Ok(logits
            .into_iter()
            .map(|row| row.into_iter().map(f64::from).collect())
            .collect())
    }
}

/// Rows of one request: `tokens` at positions `first..`, all prompt rows.
fn batch(tokens: &[u32], first: u32, logit_rows: Vec<usize>) -> Result<StepBatch, String> {
    let rows = tokens
        .iter()
        .zip(first..)
        .map(|(&token, position)| Row {
            request: RequestId(1),
            position,
            token,
            kind: RowKind::Prompt,
        })
        .collect();
    StepBatch::new(rows, logit_rows).map_err(text)
}

/// Where a comparison of rows of `width` values failed, or how close it came.
struct RowReport {
    /// The comparator's verdict.
    verdict: Result<(), (usize, usize, Mismatch)>,
    /// The largest `|got - want| / bound`, and its row and column.
    worst: (f64, usize, usize),
    /// Values that differ from the reference at all.
    differ: usize,
    /// Values more than one BF16 step from the reference.
    beyond_ulp: usize,
    /// Values outside their bound.
    outside: usize,
}

/// The bound of each value (see the module documentation).
#[derive(Clone, Copy)]
enum Bound<'a> {
    /// `2^-5 · rms(row)` plus one BF16 step of the value and of each computed value of the
    /// layer's two residual adds, `o`, `h` and `a`: hidden states.
    Hidden {
        /// The reference's `o`, `h` and `a`.
        parts: &'a LayerParts,
    },
    /// `2^-5 · rms(row) + one BF16 step of the value`: logits.
    Logits,
}

/// Compares `got` with `want` (rows of `width`) through the comparator, each value within its
/// `bound`, computed from the reference.
fn compare_rows(got: &[f64], want: &[f64], width: usize, kind: Bound<'_>) -> RowReport {
    let rms: Vec<f64> = (0..want.len() / width)
        .map(|row| row_rms(want, row, width))
        .collect();
    let bound = |i: usize| {
        let (share, step) = (ROW_RMS_SHARE * rms[i / width], bf16::ulp(want[i]));
        match kind {
            Bound::Hidden { parts } => {
                let (o, h, a) = (parts.attn[i], parts.residual[i], parts.mlp[i]);
                share + step + bf16::ulp(o) + bf16::ulp(h) + bf16::ulp(a)
            }
            Bound::Logits => share + step,
        }
    };
    let verdict = compare(got, want, &bound)
        .map(|_| ())
        .map_err(|m| (m.index / width, m.index % width, m));
    let mut worst = (0.0, 0, 0);
    let (mut differ, mut beyond_ulp, mut outside) = (0, 0, 0);
    for (i, (g, w)) in got.iter().zip(want).enumerate() {
        let diff = (g - w).abs();
        if diff / bound(i) > worst.0 {
            worst = (diff / bound(i), i / width, i % width);
        }
        differ += usize::from(diff > 0.0);
        beyond_ulp += usize::from(diff > bf16::ulp(*w));
        outside += usize::from(diff > bound(i));
    }
    RowReport {
        verdict,
        worst,
        differ,
        beyond_ulp,
        outside,
    }
}

fn describe((row, column, m): &(usize, usize, Mismatch)) -> String {
    format!(
        "row {row}, column {column}: got {}, reference {}, bound {:.3e}",
        m.got, m.want, m.bound
    )
}

// ---- the tiny model ------------------------------------------------------------------------

/// A pseudo-random stream (splitmix64): reproducible, and enough for test weights.
pub(crate) struct Stream(pub(crate) u64);

impl Stream {
    /// A BF16-exact value, uniform in about `[-scale, scale]`.
    pub(crate) fn next(&mut self, scale: f64) -> f64 {
        self.0 = self.0.wrapping_add(0x9E37_79B9_7F4A_7C15);
        let mut z = self.0;
        z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
        let unit = (z ^ (z >> 31)) as f64 / u64::MAX as f64;
        bf16::round((2.0 * unit - 1.0) * scale)
    }
}

/// The served model's `config.json` with small numbers: two layers of 512, four query heads
/// and two key/value heads of 128 (the served head size), a vocabulary of 1024.
fn tiny_config(tied: bool) -> serde_json::Value {
    json!({
        "architectures": ["Qwen3ForCausalLM"],
        "attention_bias": false,
        "head_dim": 128,
        "hidden_act": "silu",
        "hidden_size": 512,
        "intermediate_size": 1024,
        "max_position_embeddings": 64,
        "num_attention_heads": 4,
        "num_hidden_layers": 2,
        "num_key_value_heads": 2,
        "rms_norm_eps": 1e-6,
        "rope_scaling": null,
        "rope_theta": 1_000_000,
        "tie_word_embeddings": tied,
        "torch_dtype": "bfloat16",
        "use_sliding_window": false,
        "vocab_size": 1024
    })
}

/// Writes `config.json` and a `model.safetensors` of random BF16 weights into `dir`. Matrices
/// are scaled by `sqrt(3 / in)` so every projection keeps values near 1; norm weights are
/// around 1.
fn write_tiny_model(dir: &Path, config: &serde_json::Value) -> Result<(), String> {
    let parsed = Qwen3Config::parse(&config.to_string()).map_err(text)?;
    std::fs::write(dir.join("config.json"), config.to_string()).map_err(text)?;
    let mut stream = Stream(0x7072_6f6d_7074);
    let tensors: Vec<(String, Vec<usize>, Vec<u8>)> = expected_tensors(&parsed)
        .into_iter()
        .map(|(name, shape)| {
            let shape: Vec<usize> = shape.iter().map(|&d| d as usize).collect();
            let len: usize = shape.iter().product();
            let values: Vec<f64> = match shape[..] {
                [_] => (0..len).map(|_| 1.0 + stream.next(0.25)).collect(),
                [_, k] if name != EMBED => (0..len)
                    .map(|_| stream.next((3.0 / k as f64).sqrt()))
                    .collect(),
                _ => (0..len).map(|_| stream.next(1.0)).collect(),
            };
            let bytes = values
                .iter()
                .flat_map(|&v| ((((v as f32).to_bits()) >> 16) as u16).to_le_bytes())
                .collect();
            (name, shape, bytes)
        })
        .collect();
    let views = tensors
        .iter()
        .map(|(name, shape, bytes)| {
            TensorView::new(safetensors::Dtype::BF16, shape.clone(), bytes)
                .map(|view| (name.clone(), view))
        })
        .collect::<Result<Vec<_>, _>>()
        .map_err(text)?;
    safetensors::serialize_to_file(views, None, &dir.join("model.safetensors")).map_err(text)
}

/// A tiny random model, written as a real checkpoint and loaded as one: seven prompt rows (the
/// GEMM path), then two decode steps (the GEMV path), each step's logits against the float64
/// forward of the whole sequence. Planted: the reference with every position + 1 must fail.
pub fn tiny_forward_matches_cpu(gpu: &Gpu, scratch: &Path) -> Result<(), String> {
    tiny_forward(gpu, scratch, false)
}

/// [`tiny_forward_matches_cpu`] with tied embeddings: the checkpoint has no `lm_head.weight`, the
/// head reads the embedding table, and the reference's head is that table too. Planted: the
/// reference with every position + 1 must fail, and so must the reference with the head read
/// from the table's rows in reverse order (a head that is not the table).
pub fn tiny_forward_tied_matches_cpu(gpu: &Gpu, scratch: &Path) -> Result<(), String> {
    tiny_forward(gpu, scratch, true)
}

fn tiny_forward(gpu: &Gpu, scratch: &Path, tied: bool) -> Result<(), String> {
    tiny_forward_with(gpu, scratch, tied, false)
}

/// The tiny model's three steps over `tokens`: seven prompt rows, then two decode rows; the
/// logits of each step's last row.
pub(crate) fn tiny_steps(
    loaded: &mut Loaded,
    gpu: &Gpu,
    tokens: &[u32],
) -> Result<Vec<Vec<f64>>, String> {
    let mut got = loaded.step(gpu, &batch(&tokens[..7], 0, vec![6])?)?;
    got.extend(loaded.step(gpu, &batch(&tokens[7..8], 7, vec![0])?)?);
    got.extend(loaded.step(gpu, &batch(&tokens[8..9], 8, vec![0])?)?);
    Ok(got)
}

/// The tiny model check, its projections BF16 or (`fp8`) e4m3 with block scales
/// (`checks_fp8`): the same prompt, steps, reference and bound; FP8 adds the planted fault of a
/// grid shifted by one block.
pub(crate) fn tiny_forward_with(
    gpu: &Gpu,
    scratch: &Path,
    tied: bool,
    fp8: bool,
) -> Result<(), String> {
    const CONTEXT: usize = 16;
    let label = match (tied, fp8) {
        (false, false) => "tiny model",
        (true, false) => "tiny model (tied)",
        (false, true) => "tiny FP8 model",
        (true, true) => "tiny FP8 model (tied)",
    };
    let dir = tempfile::Builder::new()
        .prefix("tiny-model-")
        .tempdir_in(scratch)
        .map_err(text)?;
    if fp8 {
        write_tiny_fp8_model(dir.path(), &with_block_fp8(tiny_config(tied)))?;
    } else {
        write_tiny_model(dir.path(), &tiny_config(tied))?;
    }
    let mut loaded = Loaded::open(gpu, dir.path(), CONTEXT, &HfOverrides::default())?;
    if loaded.ckpt.tensors.contains_key(LM_HEAD) == tied {
        return Err(format!(
            "the tiny checkpoint {} lm_head.weight",
            if tied { "has" } else { "lacks" }
        ));
    }
    let c = loaded.family.config().clone();

    let mut stream = Stream(19);
    let tokens: Vec<u32> = (0..9)
        .map(|_| ((stream.next(1.0) + 1.0) / 2.0 * (c.vocab_size - 1) as f64) as u32)
        .collect();
    let got = tiny_steps(&mut loaded, gpu, &tokens)?;
    if fp8 {
        // The FP8 kernels against the BF16 ones on the same weights, before the reference.
        let copy = dequantized_tiny_copy(scratch, &loaded.ckpt, &c, tiny_config(tied))?;
        let mut copy = Loaded::open(gpu, copy.path(), CONTEXT, &HfOverrides::default())?;
        same_bits(&got, &tiny_steps(&mut copy, gpu, &tokens)?, label)?;
    }

    let weights = read_model_f64(&c, &loaded.ckpt, 0)?;
    let table = c.rope_table(&(0..=10).collect::<Vec<_>>());
    let reference = |weights: &ModelWeightsF64, first: u32| {
        let positions: Vec<u32> = (first..first + 9).collect();
        logits_f64(&c, weights, &tokens, &positions, &table, &[6, 7, 8])
    };
    let want = reference(&weights, 0);
    // The planted faults, each a reference that must not match the GPU.
    let mut faults = vec![("positions + 1", reference(&weights, 1))];
    if fp8 {
        let shifted = read_model_f64(&c, &loaded.ckpt, 1)?;
        faults.push(("every grid shifted by one block", reference(&shifted, 0)));
    }
    if tied {
        // A head that is not the table: its rows in reverse order.
        let hidden = c.hidden_size;
        let reversed: Vec<f64> = weights
            .lm_head
            .chunks(hidden)
            .rev()
            .flatten()
            .copied()
            .collect();
        let other = ModelWeightsF64 {
            lm_head: reversed,
            ..weights.clone()
        };
        faults.push(("head rows reversed", reference(&other, 0)));
    }

    for (step, (got, want)) in got.iter().zip(&want).enumerate() {
        let report = compare_rows(got, want, c.vocab_size, Bound::Logits);
        if let Err(at) = &report.verdict {
            return Err(format!("logits of step {step}, {}", describe(at)));
        }
        println!(
            "INFO {label}, step {step} ({} rows): max |diff| / bound {:.4}; of {} logits, \
             {} differ, {} by more than one BF16 step",
            if step == 0 { 7 } else { 1 },
            report.worst.0,
            got.len(),
            report.differ,
            report.beyond_ulp,
        );
    }
    for (fault, planted) in &faults {
        let caught = got
            .iter()
            .zip(planted)
            .enumerate()
            .find_map(|(step, (got, bad))| {
                compare_rows(got, bad, c.vocab_size, Bound::Logits)
                    .verdict
                    .err()
                    .map(|at| (step, at))
            });
        match caught {
            Some((step, at)) => println!(
                "INFO {label}, planted fault ({fault}) caught at step {step}, {}",
                describe(&at)
            ),
            None => {
                return Err(format!("the planted fault ({fault}) passed the comparison"));
            }
        }
    }
    Ok(())
}

// ---- one layer of the real weights -----------------------------------------------------------

/// The oracle prompt whose tokens the layer check runs.
const ORACLE_PROMPT: &str = "01-one-line";

/// Layers 0 and 35 of the real model on the GPU, for the tokens of the oracle prompt
/// `01-one-line` at positions 0 to 18: layer 0 from the GPU's embedding, layer 35 from the GPU's
/// hidden state after layers 0 to 34, each against [`layer_f64`] from the same input, with the
/// weights read from the checkpoint's files on the CPU. Planted: the reference with every
/// position + 1, and the reference with query heads 0 and 4 (different key/value groups)
/// swapped, must each fail on both layers.
pub fn layer_matches_cpu(gpu: &Gpu, model_dir: &Path, oracle_dir: &Path) -> Result<(), String> {
    layer_matches_cpu_with(gpu, model_dir, oracle_dir, &HfOverrides::default())
}

/// [`layer_matches_cpu`] with `--hf-overrides` (YaRN): the GPU and the float64 layer both read
/// the YaRN table, so its larger `cos` and `sin` (times the attention factor) go through every
/// rounding of the layer.
pub fn layer_matches_cpu_with(
    gpu: &Gpu,
    model_dir: &Path,
    oracle_dir: &Path,
    overrides: &HfOverrides,
) -> Result<(), String> {
    const CONTEXT: usize = 64;
    let (_, prompts) = torclm_oracle::read_dir(oracle_dir).map_err(text)?;
    let prompt = prompts
        .iter()
        .find(|p| p.id == ORACLE_PROMPT)
        .ok_or_else(|| format!("no prompt {ORACLE_PROMPT} in the oracle folder"))?;
    let tokens = &prompt.input_ids;
    let rows = tokens.len();

    let mut loaded = Loaded::open(gpu, model_dir, CONTEXT, overrides)?;
    let c = loaded.family.config().clone();
    let last = c.num_hidden_layers - 1;
    let step = batch(tokens, 0, Vec::new())?;
    // The hidden state after the embedding, layer 0, layers 1 to 34, and layer 35: the inputs
    // and outputs of the two layers checked.
    let mut hidden = Vec::new();
    {
        let l = &mut loaded;
        let mut run = Run {
            gpu,
            kernels: &l.kernels,
            arena: &l.arena,
            kv: &mut l.kv,
            ws: &mut l.ws,
        };
        run.ws
            .upload_batch(gpu, &step, run.kv.capacity())
            .map_err(text)?;
        l.model.embed(&mut run, &step).map_err(text)?;
        for layers in [0..0, 0..1, 1..last, last..last + 1] {
            l.model.layers(&mut run, &step, layers).map_err(text)?;
            hidden.push(run.ws.hidden_to_host(gpu, rows).map_err(text)?);
        }
    }
    let ckpt = loaded.ckpt.clone();
    drop(loaded); // the GPU's part is done: free its memory before the CPU's

    let table = c.rope_table(&(0..=rows).collect::<Vec<_>>());
    let positions: Vec<u32> = (0..rows as u32).collect();
    let shifted: Vec<u32> = positions.iter().map(|p| p + 1).collect();
    // Query heads 0 and `group` (the first head of the second key/value group) trade places.
    let group = c.num_attention_heads / c.num_key_value_heads;
    let swapped_heads = format!("query heads 0 and {group} swapped");
    // Both layers are compared and reported before the verdict, so a failure shows both.
    let mut failures = Vec::new();
    for (layer, input, output) in [(0, &hidden[0], &hidden[1]), (last, &hidden[2], &hidden[3])] {
        let mut weights = read_layer_f64(&ckpt, layer, c.weight_format, 0)?;
        let want = layer_f64_parts(&c, &weights, input, &positions, &table);
        let bound = Bound::Hidden { parts: &want };
        let report = compare_rows(output, &want.out, c.hidden_size, bound);
        let (ratio, row, column) = report.worst;
        let at = row * c.hidden_size + column;
        println!(
            "INFO layer {layer}: max |diff| / bound {ratio:.4} (row {row}, column {column}: \
             got {}, reference {}, row RMS {:.4e}); of {} values, {} differ, {} by more than \
             one BF16 step, {} outside the bound",
            output[at],
            want.out[at],
            row_rms(&want.out, row, c.hidden_size),
            output.len(),
            report.differ,
            report.beyond_ulp,
            report.outside,
        );
        if let Err(at) = &report.verdict {
            failures.push(format!("layer {layer}, {}", describe(at)));
        }

        let moved = layer_f64_parts(&c, &weights, input, &shifted, &table);
        swap_query_heads(&mut weights, &c, 0, group);
        let swapped = layer_f64_parts(&c, &weights, input, &positions, &table);
        for (fault, planted) in [
            ("positions + 1", &moved),
            (swapped_heads.as_str(), &swapped),
        ] {
            let bound = Bound::Hidden { parts: planted };
            let caught = compare_rows(output, &planted.out, c.hidden_size, bound);
            match caught.verdict {
                Err(at) => println!(
                    "INFO layer {layer}, planted fault ({fault}) caught at {}; {} values \
                     outside the bound",
                    describe(&at),
                    caught.outside,
                ),
                Ok(()) => failures.push(format!(
                    "layer {layer}: the planted fault ({fault}) passed the comparison"
                )),
            }
        }
    }
    if failures.is_empty() {
        Ok(())
    } else {
        Err(failures.join("; "))
    }
}

/// Swaps the `q_proj` rows of query heads `a` and `b`: their queries trade places, so each
/// head's output goes to the other's columns of `o_proj`.
fn swap_query_heads(w: &mut LayerWeightsF64, c: &Qwen3Config, a: usize, b: usize) {
    let block = c.head_dim * c.hidden_size;
    let (low, high) = (a.min(b), a.max(b));
    let (first, rest) = w.q_proj.split_at_mut(high * block);
    first[low * block..][..block].swap_with_slice(&mut rest[..block]);
}

/// The RMS of row `row` of `values` (rows of `width`).
fn row_rms(values: &[f64], row: usize, width: usize) -> f64 {
    let row = &values[row * width..][..width];
    (row.iter().map(|v| v * v).sum::<f64>() / width as f64).sqrt()
}
