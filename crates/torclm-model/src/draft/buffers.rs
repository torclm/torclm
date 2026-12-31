//! The draft head's buffers and the sizes they are made from.

use cuda_core::DeviceBuffer;
use torclm_gpu::Gpu;
use torclm_kernels::Bf16;

use crate::eagle3::Eagle3Layout;
use crate::{AUX_PLANES, ModelError};

/// The activation buffers of a pass of `chunk` rows, and the per-slot rows.
pub(super) struct Buffers {
    pub(super) emb: DeviceBuffer<Bf16>,
    pub(super) h: DeviceBuffer<Bf16>,
    /// `[en | hn]` as two planes of `chunk` rows.
    pub(super) planes: DeviceBuffer<Bf16>,
    pub(super) cat: DeviceBuffer<Bf16>,
    pub(super) fc_in: DeviceBuffer<Bf16>,
    pub(super) q: DeviceBuffer<Bf16>,
    pub(super) k: DeviceBuffer<Bf16>,
    pub(super) v: DeviceBuffer<Bf16>,
    pub(super) q_rot: DeviceBuffer<Bf16>,
    pub(super) att: DeviceBuffer<Bf16>,
    pub(super) o: DeviceBuffer<Bf16>,
    pub(super) x: DeviceBuffer<Bf16>,
    pub(super) n: DeviceBuffer<Bf16>,
    /// `[gate | up]` as two planes of `chunk` rows.
    pub(super) mlp_planes: DeviceBuffer<Bf16>,
    pub(super) gate_up: DeviceBuffer<Bf16>,
    pub(super) act: DeviceBuffer<Bf16>,
    pub(super) down: DeviceBuffer<Bf16>,
    pub(super) out: DeviceBuffer<Bf16>,
    /// The kept pre-norm outputs, `slots x hidden`.
    pub(super) frontier: DeviceBuffer<Bf16>,
    pub(super) last: DeviceBuffer<Bf16>,
    pub(super) last_n: DeviceBuffer<Bf16>,
    pub(super) logits: DeviceBuffer<Bf16>,
    pub(super) words: DeviceBuffer<u32>,
}

/// The numbers a pass's buffers are sized by.
#[derive(Debug, Clone, Copy)]
pub(super) struct Dims {
    pub(super) hidden: usize,
    pub(super) q: usize,
    pub(super) kv: usize,
    pub(super) inter: usize,
    pub(super) vocab: usize,
    pub(super) chunk: usize,
    pub(super) slots: usize,
}

impl Dims {
    pub(super) fn of(layout: &Eagle3Layout, chunk: usize, slots: usize) -> Dims {
        Dims {
            hidden: layout.fc[0] as usize,
            q: layout.qkv[0][0] as usize,
            kv: layout.qkv[1][0] as usize,
            inter: layout.mlp[0][0] as usize,
            vocab: layout.head[0] as usize,
            chunk,
            slots,
        }
    }

    /// BF16 values of every buffer, and `u32` words.
    pub(super) fn values(&self) -> (usize, usize) {
        let Dims {
            hidden: h,
            q,
            kv,
            inter: i,
            vocab,
            chunk: c,
            slots: s,
        } = *self;
        let per_row = h * 2 + 2 * h + 2 * h + 3 * h + q * 3 + kv * 2 + h * 5 + 2 * i * 2 + i;
        (c * per_row + s * (3 * h + vocab), s)
    }
}

impl Buffers {
    /// Lists every buffer (what a captured chain pass bakes in).
    pub(super) fn fingerprint<'a>(&'a self, fp: &mut torclm_gpu::Fingerprint<'a>) {
        for b in [
            &self.emb,
            &self.h,
            &self.planes,
            &self.cat,
            &self.fc_in,
            &self.q,
            &self.k,
            &self.v,
            &self.q_rot,
            &self.att,
            &self.o,
            &self.x,
            &self.n,
            &self.mlp_planes,
            &self.gate_up,
            &self.act,
            &self.down,
            &self.out,
            &self.frontier,
            &self.last,
            &self.last_n,
            &self.logits,
        ] {
            fp.buffer(b);
        }
        fp.buffer(&self.words);
    }

    pub(super) fn new(gpu: &Gpu, d: Dims) -> Result<Buffers, ModelError> {
        let z = |n: usize| torclm_gpu::alloc::zeroed::<Bf16>(gpu.stream(), n.max(1));
        let (h, c, i, s) = (d.hidden, d.chunk, d.inter, d.slots);
        Ok(Buffers {
            emb: z(c * h)?,
            h: z(c * h)?,
            planes: z(2 * c * h)?,
            cat: z(c * 2 * h)?,
            fc_in: z(c * AUX_PLANES * h)?,
            q: z(c * d.q)?,
            k: z(c * d.kv)?,
            v: z(c * d.kv)?,
            q_rot: z(c * d.q)?,
            att: z(c * d.q)?,
            o: z(c * h)?,
            x: z(c * h)?,
            n: z(c * h)?,
            mlp_planes: z(2 * c * i)?,
            gate_up: z(c * 2 * i)?,
            act: z(c * i)?,
            down: z(c * h)?,
            out: z(c * h)?,
            frontier: z(s * h)?,
            last: z(s * h)?,
            last_n: z(s * h)?,
            logits: z(s * d.vocab)?,
            words: torclm_gpu::alloc::zeroed::<u32>(gpu.stream(), s)?,
        })
    }
}
