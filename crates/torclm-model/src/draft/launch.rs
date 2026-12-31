//! The launches of one draft pass: the body an eager pass runs and a chain graph records.

use cuda_core::DeviceBuffer;
use torclm_gpu::{Gpu, Region, cast, cast_mut, prefix, range, range_mut};
use torclm_kernels::registry::Kernels;
use torclm_kernels::{Bf16, Strided};

use super::inputs::DraftInputs;
use super::proj_linear;
use super::{DraftHead, PassBatch, PassIds, shape_error};
use crate::blocks::{add, attention, embed, rms_norm, swiglu};
use crate::{AUX_PLANES, ModelError};

impl DraftHead {
    /// The launches of a staged pass of `n` rows asking `m` (`rows`): everything a pass queues
    /// on the device and nothing else (no upload, no allocation, no wait), so a graph can record
    /// it. Its rows are `batch`'s; its input rows the target's aux `planes` (`[plane][step
    /// rows][hidden]`, with the step's rows) when given, else the slots staged; its ids
    /// `batch`'s ([`PassIds::Staged`]) or the target ids of the last pass's words
    /// ([`PassIds::Mapped`]). The words of the rows asked land in the first `m` words of the
    /// pass's word buffer, their pre-norm outputs in the slots the scatter names.
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn launch(
        &mut self,
        gpu: &Gpu,
        kernels: &Kernels,
        batch: PassBatch<'_>,
        planes: Option<(&DeviceBuffer<Bf16>, usize)>,
        ids: PassIds,
        target_embed: Option<&DeviceBuffer<Bf16>>,
        (n, m): (usize, usize),
    ) -> Result<(), ModelError> {
        let d = self.dims;
        let (h, c, eps) = (d.hidden, d.chunk, self.eps);
        let s = gpu.stream();
        let DraftHead {
            arena,
            regions,
            buffers: b,
            inputs,
            kv,
            rope,
            shape,
            layout,
            chain_batch,
            ..
        } = self;
        let batch = match batch {
            PassBatch::Of(b) => b,
            PassBatch::Chain => chain_batch
                .as_ref()
                .ok_or_else(|| shape_error("the head holds no chain inputs".to_string()))?,
        };
        let view = |r: &Region| arena.view_as::<Bf16>(gpu, r);
        let own_embed = regions.embed.as_ref().map(view).transpose()?;
        let table = match (&own_embed, target_embed) {
            (Some(t), _) => &**t,
            (None, Some(t)) => t,
            (None, None) => {
                return Err(ModelError::Drafter(
                    "the drafter shares the target's embedding table, and none was given".into(),
                ));
            }
        };
        let DraftInputs {
            staged,
            interleave,
            d2t,
            mapped,
            ..
        } = inputs;
        let ix = staged
            .as_ref()
            .ok_or_else(|| shape_error("no draft indices were staged".to_string()))?;
        match ids {
            PassIds::Staged => embed(
                gpu,
                kernels,
                table,
                shape.vocab,
                h,
                n,
                batch.ids(),
                &mut b.emb,
            )?,
            PassIds::Mapped => {
                // The last pass's words, through the id table (two BF16 words a `u32`).
                let words = prefix(&b.words, n)?;
                let table_words = cast::<u32, Bf16>(d2t)?;
                kernels.embed.gather_rows(
                    s,
                    &table_words,
                    2,
                    d2t.len(),
                    &words,
                    &mut *cast_mut::<u32, Bf16>(mapped)?,
                )?;
                embed(
                    gpu,
                    kernels,
                    table,
                    shape.vocab,
                    h,
                    n,
                    &*prefix(mapped, n)?,
                    &mut b.emb,
                )?;
            }
        }
        match planes {
            Some((planes, step)) => {
                kernels.embed.gather_rows(
                    s,
                    planes,
                    h,
                    AUX_PLANES * step,
                    &ix.source,
                    &mut b.fc_in,
                )?;
                proj_linear(
                    gpu,
                    kernels,
                    arena,
                    &regions.fc,
                    &b.fc_in,
                    n,
                    h,
                    AUX_PLANES * h,
                    &mut b.h,
                )?;
            }
            None => {
                kernels
                    .embed
                    .gather_rows(s, &b.frontier, h, d.slots, &ix.source, &mut b.h)?;
            }
        }
        // [en | hn]: en in plane 0, hn (also the residual) in plane 1, interleaved by rows.
        let interleave = prefix(interleave, 2 * n)?;
        let (input_norm, hidden_norm) = (view(&regions.input_norm)?, view(&regions.hidden_norm)?);
        rms_norm(
            gpu,
            kernels,
            &b.emb,
            &input_norm,
            n,
            h,
            eps,
            &mut *range_mut(&mut b.planes, 0, n * h)?,
        )?;
        rms_norm(
            gpu,
            kernels,
            &b.h,
            &hidden_norm,
            n,
            h,
            eps,
            &mut *range_mut(&mut b.planes, c * h, n * h)?,
        )?;
        kernels
            .embed
            .gather_rows(s, &b.planes, h, 2 * c, &interleave, &mut b.cat)?;
        let [wq, wk, wv] = &regions.qkv;
        proj_linear(gpu, kernels, arena, wq, &b.cat, n, d.q, 2 * h, &mut b.q)?;
        proj_linear(gpu, kernels, arena, wk, &b.cat, n, d.kv, 2 * h, &mut b.k)?;
        proj_linear(gpu, kernels, arena, wv, &b.cat, n, d.kv, 2 * h, &mut b.v)?;
        {
            let crate::LayerKvMut { view: cache, .. } = kv.layer_mut(0);
            let crate::state::KvViewMut::Bf16 { k, v } = cache else {
                return Err(shape_error("the draft cache is not BF16".to_string()));
            };
            kernels.rope.apply_and_store(
                s,
                &b.q,
                &b.k,
                (&b.v, Strided::contiguous(d.kv)),
                batch.rope_rows()?,
                rope,
                n,
                layout.heads,
                layout.kv_heads,
                layout.head_dim,
                &mut b.q_rot,
                k,
                v,
            )?;
        }
        attention(
            gpu,
            kernels,
            shape,
            n,
            &b.q_rot,
            kv.layer(0),
            batch,
            &mut b.att,
        )?;
        proj_linear(gpu, kernels, arena, &regions.o, &b.att, n, h, d.q, &mut b.o)?;
        add(
            gpu,
            kernels,
            &*range(&b.planes, c * h, n * h)?,
            &b.o,
            n * h,
            &mut b.x,
        )?;
        let post_norm = view(&regions.post_norm)?;
        rms_norm(gpu, kernels, &b.x, &post_norm, n, h, eps, &mut b.n)?;
        let [wg, wu, wd] = &regions.mlp;
        let i = d.inter;
        proj_linear(
            gpu,
            kernels,
            arena,
            wg,
            &b.n,
            n,
            i,
            h,
            &mut *range_mut(&mut b.mlp_planes, 0, n * i)?,
        )?;
        proj_linear(
            gpu,
            kernels,
            arena,
            wu,
            &b.n,
            n,
            i,
            h,
            &mut *range_mut(&mut b.mlp_planes, c * i, n * i)?,
        )?;
        kernels
            .embed
            .gather_rows(s, &b.mlp_planes, i, 2 * c, &interleave, &mut b.gate_up)?;
        swiglu(gpu, kernels, &b.gate_up, n, i, &mut b.act)?;
        proj_linear(gpu, kernels, arena, wd, &b.act, n, h, i, &mut b.down)?;
        add(gpu, kernels, &b.x, &b.down, n * h, &mut b.out)?;
        if m == 0 {
            return Ok(());
        }
        // The rows asked: through the head, and kept in their slots with one gather (a slot not
        // asked has an index past the rows, which the gather leaves as it was).
        kernels
            .embed
            .gather_rows(s, &b.out, h, n, &ix.outs, &mut b.last)?;
        kernels
            .embed
            .gather_rows(s, &b.last, h, m, &ix.scatter, &mut b.frontier)?;
        let norm = view(&regions.norm)?;
        rms_norm(gpu, kernels, &b.last, &norm, m, h, eps, &mut b.last_n)?;
        proj_linear(
            gpu,
            kernels,
            arena,
            &regions.head,
            &b.last_n,
            m,
            d.vocab,
            h,
            &mut b.logits,
        )?;
        Ok(kernels
            .argmax
            .argmax_rows(s, &b.logits, m, d.vocab, &mut b.words)?)
    }
}
