//! What a model family provides, and how a step runs through it.
//!
//! A family declares its configuration ([`ModelShape`]), the state each layer keeps
//! ([`StateSpec`]), how to check a checkpoint against itself, and how to [`bind`](Family::bind)
//! its loaded weights into a [`Forward`]. The forward pass is written by the family, in three
//! parts (embed, a range of layers, head) so a layer check can stop early and a later pipeline
//! split can cut between layers; [`forward`] runs all three. Families live under `models/`;
//! nothing here knows one by name.

use std::ops::Range;
use std::path::Path;

use torclm_gpu::{Arena, Gpu};
use torclm_kernels::registry::Kernels;

use crate::{
    Checkpoint, FusedWeight, HfOverrides, KvCache, LoadError, ModelError, StateSpec, StepBatch,
    WeightFormat, WeightMap, Workspace, Yarn,
};

/// The numbers a family reads from its configuration.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct ModelShape {
    /// Width of the residual stream.
    pub hidden: usize,
    /// Decoder layers.
    pub layers: usize,
    /// Query heads.
    pub heads: usize,
    /// Key/value heads.
    pub kv_heads: usize,
    /// Values per head.
    pub head_dim: usize,
    /// Width of the feed-forward layer.
    pub intermediate: usize,
    /// Embedding rows and logits.
    pub vocab: usize,
    /// The longest context the model supports.
    pub max_positions: usize,
}

/// Everything a step touches besides the model's own weights: the device, the kernels, the
/// arena that holds the weights, and the two buffers a step writes (the KV pool, the workspace).
pub struct Run<'a> {
    /// The device.
    pub gpu: &'a Gpu,
    /// The loaded kernels.
    pub kernels: &'a Kernels,
    /// The weights: a family takes views of its regions from here at each call.
    pub arena: &'a Arena,
    /// The KV pool, shared by the requests of the step through their block tables.
    pub kv: &'a mut KvCache,
    /// The activation buffers.
    pub ws: &'a mut Workspace,
}

/// A family's forward pass over a bound model. The batch's ids and positions must be on the
/// device: [`forward`] uploads them first; a caller that does not use `forward` (a layer check)
/// must call [`Workspace::upload_batch`] before `embed`. The blocks refuse a step whose
/// uploaded rows differ from the rows they are asked to compute.
pub trait Forward {
    /// Looks up the embeddings of the batch's tokens into the residual stream.
    fn embed(&self, run: &mut Run<'_>, batch: &StepBatch) -> Result<(), ModelError>;

    /// Runs the decoder layers in `layers` over the residual stream, writing their keys and
    /// values into the KV cache.
    fn layers(
        &self,
        run: &mut Run<'_>,
        batch: &StepBatch,
        layers: Range<usize>,
    ) -> Result<(), ModelError>;

    /// The head: gather the logit rows (`gather_logit_rows`), apply the final norm to those
    /// rows, then `lm_head` into `ws.logits`; rows of `logits` follow `batch.logit_rows()`.
    /// (RMSNorm is per row, so gathering first is bit-identical to norming every row, and far
    /// cheaper on a prefill.)
    fn head(&self, run: &mut Run<'_>, batch: &StepBatch) -> Result<(), ModelError>;
}

/// One step: uploads and checks the batch against the pool (its tables resolved to slots), then
/// embeds, runs the first `layer_count` layers and the head.
pub fn forward(
    model: &dyn Forward,
    run: &mut Run<'_>,
    batch: &StepBatch,
    layer_count: usize,
) -> Result<(), ModelError> {
    forward_marked(model, run, batch, layer_count, &mut || {}, &mut || {})
}

/// [`forward`] with two marks, for the bench's phase times: `staged` is called once the batch is
/// uploaded, `launched` once the head's launches are queued. They only read a clock; this is
/// the one body of the step, so a timed step and a served one cannot differ.
pub fn forward_marked(
    model: &dyn Forward,
    run: &mut Run<'_>,
    batch: &StepBatch,
    layer_count: usize,
    staged: &mut dyn FnMut(),
    launched: &mut dyn FnMut(),
) -> Result<(), ModelError> {
    stage(run, batch, None)?;
    staged();
    launch(model, run, batch, layer_count)?;
    launched();
    Ok(())
}

/// The first half of a step: checks `batch` against the pool and uploads it into the fixed step
/// inputs ([`Workspace::upload_batch_with_splits`]), the decode attention's grid forced to
/// `splits` when given (a graph capture's key; `None` for a step, whose grid follows its
/// longest context). Copies queued on the stream, nothing launched.
pub fn stage(
    run: &mut Run<'_>,
    batch: &StepBatch,
    splits: Option<usize>,
) -> Result<(), ModelError> {
    run.ws
        .upload_batch_with_splits(run.gpu, batch, run.kv.slots(), splits)
}

/// The second half of a step: the launches over the staged `batch` (embed, the first
/// `layer_count` layers, the head, the greedy choice). What a decode graph captures: it reads the batch only
/// through the fixed step inputs, so a replay over a newly staged batch of the same shape runs
/// the same launches on the new values.
pub fn launch(
    model: &dyn Forward,
    run: &mut Run<'_>,
    batch: &StepBatch,
    layer_count: usize,
) -> Result<(), ModelError> {
    model.embed(run, batch)?;
    model.layers(run, batch, 0..layer_count)?;
    model.head(run, batch)?;
    greedy_choice(run, batch.logit_rows().len())
}

/// The last launch of a step (0.7.0): the greedy choice of each of its `rows` logit rows into
/// `ws.ids` (`argmax::decode`'s words), on the device, so a verify or greedy step reads back
/// one word a row. Part of every step, eager or graphed, so a graph replays it too.
pub fn greedy_choice(run: &mut Run<'_>, rows: usize) -> Result<(), ModelError> {
    let vocab = run.ws.shape().vocab;
    Ok(run.kernels.argmax.argmax_rows(
        run.gpu.stream(),
        &run.ws.logits,
        rows,
        vocab,
        &mut run.ws.ids,
    )?)
}

/// A model family.
pub trait Family {
    /// The model's numbers.
    fn shape(&self) -> &ModelShape;

    /// The state each layer keeps per request.
    fn state_spec(&self) -> StateSpec;

    /// Refuses a checkpoint whose tensors do not match this family's configuration (a missing,
    /// extra or misshaped tensor, a dtype it does not implement), naming it. Reads headers only:
    /// it runs before any GPU allocation.
    fn check_weights(&self, ckpt: &Checkpoint) -> Result<(), ModelError>;

    /// A line saying so when the engine serves fewer positions than the model declares (the
    /// cap applies); `None` otherwise. Printed by `inspect` and at `serve` start-up.
    fn position_note(&self) -> Option<String> {
        None
    }

    /// YaRN's settings when `--hf-overrides` turned it on (`None`: the RoPE as configured). They
    /// change every key the model computes, so they name the prefix cache's root.
    fn yarn(&self) -> Option<Yarn> {
        None
    }

    /// For a context longer than the model serves, the `--hf-overrides` that would serve it, as
    /// a sentence to append to the refusal; `None` when no override can (or YaRN is already on).
    /// YaRN is never turned on by itself.
    fn context_hint(&self, _context: usize) -> Option<String> {
        None
    }

    /// The EAGLE-3 drafter this family pins for its checkpoints, the only one fetched by hub id
    /// (`None`: drafters are given as folders only).
    fn eagle3_drafter(&self) -> Option<crate::eagle3::PinnedDrafter> {
        None
    }

    /// The name of the embedding table in the family's checkpoints, which an EAGLE-3 drafter
    /// may use instead of its own (`None`: the drafter keeps its own).
    fn embedding_tensor(&self) -> Option<&'static str> {
        None
    }

    /// The RoPE base (`rope_theta`), for a check that compares the RoPE table with another
    /// implementation's; `None` for a family that does not say.
    fn rope_theta(&self) -> Option<f64> {
        None
    }

    /// For checks only, outside the serving interface: this family with its RoPE table built from `pos_freqs` (each pair's
    /// `theta^(2i / head_dim)`) instead of the correctly rounded ones, so a comparison with a
    /// reference implementation can run on that implementation's own frequencies. Refused by a
    /// family that does not offer it.
    #[doc(hidden)]
    fn with_rope_pos_freqs(&self, _pos_freqs: &[f32]) -> Result<Box<dyn Family>, ModelError> {
        Err(ModelError::Config {
            field: "rope frequencies".to_string(),
            detail: "this family does not take given RoPE frequencies".to_string(),
        })
    }

    /// For checks only, outside the serving interface: this family reading its projections as
    /// BF16, to bind a copy of an FP8 checkpoint whose projections were dequantized to BF16 on
    /// the device (the check that an FP8 run gives that copy's bits). Refused by a family whose
    /// checkpoint is not FP8, and by one that does not offer it.
    #[doc(hidden)]
    fn dequantized(&self) -> Result<Box<dyn Family>, ModelError> {
        Err(ModelError::Config {
            field: "quantization_config".to_string(),
            detail: "this family has no FP8 weights to read as BF16".to_string(),
        })
    }

    /// The output head is the embedding table (tied embeddings): the checkpoint has no tensor of
    /// its own for it and the table is loaded, and counted in the memory plan, once.
    fn tied_embeddings(&self) -> bool {
        false
    }

    /// Tensors a checkpoint may carry that this family does not load (a head that ties
    /// embeddings but ships its own tensor anyway, which `transformers` ignores too). Accepted by
    /// [`Family::check_weights`], left out of the load and of the memory plan.
    fn skipped_tensors(&self) -> Vec<String> {
        Vec::new()
    }

    /// Tensors this family loads back to back into one region each, so one matrix product reads
    /// them in one pass ([`FusedWeight`]); none by default. A loader detail: the checkpoint's
    /// names and [`Family::check_weights`] do not change, and [`Family::bind`] finds each fused
    /// region in [`WeightMap::fused`].
    fn fused_weights(&self) -> Vec<FusedWeight> {
        Vec::new()
    }

    /// How the checkpoint stores its projections (`quantization_config`): BF16 unless the
    /// family reads another format.
    fn weight_format(&self) -> WeightFormat {
        WeightFormat::Bf16
    }

    /// True when the checkpoint's weights are NVFP4 with a static input scale per projection,
    /// which FP4 activations (`--gemm-a fp4`, W4A4) need; false otherwise (by default, and for a
    /// weight-only NVFP4 file, `-NVFP4A16`, which serves W4A16 only).
    fn fp4_input_scales(&self) -> bool {
        false
    }

    /// Why this checkpoint does not serve FP4 activations (`--gemm-a fp4`), or `None` when it
    /// does: by default, when it has no input scales ([`Family::fp4_input_scales`]).
    fn fp4_refusal(&self) -> Option<String> {
        (!self.fp4_input_scales()).then(|| {
            "FP4 activations (W4A4) need the checkpoint's input scales; this NVFP4 checkpoint is \
             weight-only (no input_scale, e.g. -NVFP4A16): serve it with BF16 activations \
             (W4A16, the default)"
                .to_string()
        })
    }

    /// Lines for `serve`, `chat` and `inspect` about what the checkpoint `ckpt` ships and this
    /// engine does not use (KV cache scales with a BF16 KV cache); none by default.
    fn weight_notes(&self, _ckpt: &Checkpoint) -> Vec<String> {
        Vec::new()
    }

    /// Tensors read on the host when the family binds (FP8 scales, from which it builds what it
    /// uploads itself) or not read at all, never placed in the arena; none by default. Checked
    /// by [`Family::check_weights`] like every other tensor.
    fn host_tensors(&self) -> Vec<String> {
        Vec::new()
    }

    /// Device bytes the family allocates when it binds, besides the arena (the FP8 scale grids):
    /// counted with the weights in the memory plan. 0 by default.
    fn bound_bytes(&self) -> u64 {
        0
    }

    /// The weights a memory plan counts for `loaded` (a checkpoint from [`Family::loadable`]):
    /// its arena ([`Checkpoint::device_bytes`]) and the [`Family::bound_bytes`], saturating, so
    /// an overflow stays a size no plan accepts. Every planning site uses this.
    fn planned_weight_bytes(&self, loaded: &Checkpoint) -> u64 {
        loaded.device_bytes().saturating_add(self.bound_bytes())
    }

    /// Checks of tensor values a family needs before anything is allocated, beyond the headers
    /// [`Family::check_weights`] reads (NVFP4: fused partners' shared scalars, the block scales
    /// scanned for NaN or negative values); run by [`Family::loadable`]. None by default.
    fn check_values(&self, _ckpt: &Checkpoint) -> Result<(), ModelError> {
        Ok(())
    }

    /// The checkpoint as it is loaded: checked by [`Family::check_weights`], without the
    /// [`Family::skipped_tensors`], with the [`Family::fused_weights`] and the
    /// [`Family::host_tensors`]. Every caller that sizes or loads weights goes through this, and
    /// plans [`Family::planned_weight_bytes`] as the weights.
    fn loadable(&self, ckpt: &Checkpoint) -> Result<Checkpoint, ModelError> {
        self.check_weights(ckpt)?;
        self.check_values(ckpt)?;
        Ok(ckpt
            .without(&self.skipped_tensors())
            .with_fused(self.fused_weights())?
            .with_host(self.host_tensors())?)
    }

    /// Binds the loaded weights into a forward pass. It keeps the weights' regions, never a
    /// borrow of the arena: views are taken from `Run::arena` at each call.
    fn bind(&self, gpu: &Gpu, weights: &WeightMap) -> Result<Box<dyn Forward>, ModelError>;
}

/// How a family opens a model folder: its configuration, with the overrides applied.
pub type OpenFamily = fn(&Path, &HfOverrides) -> Result<Box<dyn Family>, ModelError>;

/// How a family announces itself: the `architectures` of a `config.json` it handles, and how to
/// open a model folder as that family, with the `--hf-overrides` given (refused when the family
/// does not implement them).
pub struct FamilyEntry {
    /// The family's name.
    pub name: &'static str,
    /// The `architectures` values (of `config.json`) it handles.
    pub architectures: &'static [&'static str],
    /// Reads the folder's configuration, with the overrides applied, into a family.
    pub open: OpenFamily,
}

/// The largest `config.json` read. Real ones are about a kilobyte.
const MAX_CONFIG_BYTES: u64 = 1 << 20;

/// The text of `config.json` in the model folder `dir`, which a registry reads to pick the
/// family and the family reads for its numbers. Refused when missing, unreadable, not UTF-8, or
/// larger than a megabyte.
pub fn read_config(dir: &Path) -> Result<String, ModelError> {
    use std::io::Read;
    let path = dir.join("config.json");
    let io = |source: std::io::Error| match source.kind() {
        std::io::ErrorKind::NotFound => LoadError::MissingFile { path: path.clone() },
        _ => LoadError::Io {
            path: path.clone(),
            source,
        },
    };
    let file = std::fs::File::open(&path).map_err(io)?;
    let mut text = String::new();
    // One byte past the limit is enough to know the file is too large.
    let read = file
        .take(MAX_CONFIG_BYTES + 1)
        .read_to_string(&mut text)
        .map_err(io)?;
    if read as u64 > MAX_CONFIG_BYTES {
        return Err(ModelError::Config {
            field: "config.json".to_string(),
            detail: format!("the file is larger than {MAX_CONFIG_BYTES} bytes"),
        });
    }
    Ok(text)
}
