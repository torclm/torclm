//! Checks of `qk_norm_rope_store`: against its chain (two `rmsnorm_rows` and
//! `rope_apply_and_store`), refusals and the bench, and the helpers `qk_cpu` (the float64 kit)
//! shares.

use std::path::Path;

use cuda_core::DeviceBuffer;
use torclm_gpu::{Gpu, GpuError};
use torclm_kernels::Bf16;
use torclm_kernels::qk_norm_rope::{QkNormRopeKernels, QkvAt};
use torclm_kernels::rmsnorm::RmsnormKernels;
use torclm_kernels::rope::{RopeKernels, RopeRows};
use torclm_reference::ops;

use super::{bits, chain_rows, refused, same_bits};
use crate::kernels_attention::{HEAD_DIM, HEADS, KV_HEADS, SLOT, THETA};
use crate::kernels_rows::{EPS, ceiling_gb_s, text, zeroed};
use crate::kit::{bench as bench_kernel, random_bf16, splitmix, time_median, upload};

pub(super) const HALF: usize = HEAD_DIM / 2;
pub(super) const Q_WIDTH: usize = HEADS * HEAD_DIM;
pub(super) const KV_WIDTH: usize = KV_HEADS * HEAD_DIM;
/// A fused q/k/v row.
pub(super) const ROW: usize = Q_WIDTH + 2 * KV_WIDTH;
/// The served model's positions: the angle table the chain comparisons use.
const TABLE_POSITIONS: usize = 40_960;
/// The cache's slots (more than the 4,096 rows of the largest case).
pub(super) const SLOTS: usize = 4096;

/// The served model's query and key heads a row.
pub(super) const SERVED: (usize, usize) = (HEADS, KV_HEADS);

/// The fused layout of rows of `heads` query and `kv_heads` key heads.
pub(super) fn at((heads, kv_heads): (usize, usize)) -> QkvAt {
    QkvAt::fused(heads * HEAD_DIM, kv_heads * HEAD_DIM)
}

pub(super) fn table(positions: usize) -> Vec<f64> {
    ops::rope_table(HEAD_DIM, THETA, &(0..positions).collect::<Vec<_>>())
}

/// Positions below `table_positions` and distinct slots below `SLOTS` for `rows` rows, in a
/// random order made from `seed`.
pub(super) fn positions_and_slots(
    rows: usize,
    seed: u64,
    table_positions: usize,
) -> (Vec<u32>, Vec<u32>) {
    let mut state = seed;
    let positions = (0..rows)
        .map(|_| (splitmix(&mut state) % table_positions as u64) as u32)
        .collect();
    let mut slots: Vec<u32> = (0..SLOTS as u32).collect();
    for i in (1..slots.len()).rev() {
        slots.swap(i, (splitmix(&mut state) % (i as u64 + 1)) as usize);
    }
    slots.truncate(rows);
    (positions, slots)
}

/// `rows` fused q/k/v rows: random values, and from 17 rows on a token whose query and key heads
/// are zero (the norm's `eps` keeps the divide finite) and a token of large values.
pub(super) fn qkv_rows(rows: usize, seed: u64) -> Vec<f64> {
    let mut qkv = random_bf16(seed, rows * ROW, 4.0);
    if rows >= 17 {
        qkv[3 * ROW..3 * ROW + Q_WIDTH + KV_WIDTH].fill(0.0);
        let large = random_bf16(seed + 1, ROW, 3.0e4);
        qkv[5 * ROW..6 * ROW].copy_from_slice(&large);
    }
    qkv
}

fn device(gpu: &Gpu, host: &[Bf16]) -> Result<DeviceBuffer<Bf16>, String> {
    let buffer = DeviceBuffer::from_host(gpu.stream(), host).map_err(text)?;
    gpu.stream().synchronize().map_err(text)?;
    Ok(buffer)
}

/// The three outputs of a launch, started from the given contents.
pub(super) struct Outputs {
    pub(super) q_out: DeviceBuffer<Bf16>,
    pub(super) k_cache: DeviceBuffer<Bf16>,
    pub(super) v_cache: DeviceBuffer<Bf16>,
}

impl Outputs {
    pub(super) fn new(
        gpu: &Gpu,
        (q, k, v): (&[Bf16], &[Bf16], &[Bf16]),
    ) -> Result<Outputs, String> {
        Ok(Outputs {
            q_out: device(gpu, q)?,
            k_cache: device(gpu, k)?,
            v_cache: device(gpu, v)?,
        })
    }

    fn bits(&self, gpu: &Gpu) -> Result<[Vec<u16>; 3], String> {
        Ok([
            bits(gpu, &self.q_out)?,
            bits(gpu, &self.k_cache)?,
            bits(gpu, &self.v_cache)?,
        ])
    }
}

/// What a launch reads besides its rows.
pub(super) struct Inputs<'a> {
    pub(super) qkv: &'a DeviceBuffer<Bf16>,
    pub(super) q_w: &'a DeviceBuffer<Bf16>,
    pub(super) k_w: &'a DeviceBuffer<Bf16>,
    pub(super) table: &'a DeviceBuffer<Bf16>,
    pub(super) eps: f32,
    /// The query and key heads of a row (`qkv`'s rows are laid out by [`at`]).
    pub(super) heads: (usize, usize),
}

pub(super) fn fused(
    gpu: &Gpu,
    kernels: &QkNormRopeKernels,
    input: &Inputs<'_>,
    rows: &RopeRows,
    out: &mut Outputs,
) -> Result<(), String> {
    kernels
        .norm_rope_and_store(
            gpu.stream(),
            (input.qkv, at(input.heads)),
            (input.q_w, input.k_w),
            rows,
            input.table,
            rows.len(),
            (input.heads.0, input.heads.1, HEAD_DIM),
            input.eps,
            &mut out.q_out,
            &mut out.k_cache,
            &mut out.v_cache,
        )
        .map_err(text)
}

/// The chain the fused kernel replaces, as the forward pass ran it before: the per-head norms of
/// the queries and keys read from the fused rows (into `normed`, the queries' and the keys'
/// buffers), then RoPE and the cache write.
fn chain(
    gpu: &Gpu,
    (rmsnorm, rope): (&RmsnormKernels, &RopeKernels),
    input: &Inputs<'_>,
    rows: &RopeRows,
    (q_normed, k_normed): (&mut DeviceBuffer<Bf16>, &mut DeviceBuffer<Bf16>),
    out: &mut Outputs,
) -> Result<(), GpuError> {
    let (s, n) = (gpu.stream(), rows.len());
    let [q_at, k_at, v_at] = at(input.heads).views();
    let (eps, (heads, kv_heads)) = (input.eps, input.heads);
    rmsnorm.rmsnorm_strided(
        s,
        (input.qkv, q_at),
        input.q_w,
        q_normed,
        (n, heads),
        HEAD_DIM,
        eps,
    )?;
    rmsnorm.rmsnorm_strided(
        s,
        (input.qkv, k_at),
        input.k_w,
        k_normed,
        (n, kv_heads),
        HEAD_DIM,
        eps,
    )?;
    rope.apply_and_store(
        s,
        q_normed,
        k_normed,
        (input.qkv, v_at),
        rows,
        input.table,
        n,
        heads,
        kv_heads,
        HEAD_DIM,
        &mut out.q_out,
        &mut out.k_cache,
        &mut out.v_cache,
    )
}

pub(super) fn to_bf16(values: &[f64]) -> Vec<Bf16> {
    values.iter().map(|&v| Bf16::from_f32(v as f32)).collect()
}

pub(super) fn equals_chain(gpu: &Gpu, _scratch: &Path) -> Result<(), String> {
    let kernels = QkNormRopeKernels::load(gpu.context()).map_err(text)?;
    let rmsnorm = RmsnormKernels::load(gpu.context()).map_err(text)?;
    let rope = RopeKernels::load(gpu.context()).map_err(text)?;
    let table = upload(gpu, &table(TABLE_POSITIONS))?;
    let (q_w, k_w) = (
        upload(gpu, &random_bf16(500, HEAD_DIM, 2.0))?,
        upload(gpu, &random_bf16(501, HEAD_DIM, 2.0))?,
    );
    // The outputs start from random contents, the same for both, so a stray write shows.
    let start_q = to_bf16(&random_bf16(502, 2048 * Q_WIDTH, 4.0));
    let start_k = to_bf16(&random_bf16(503, SLOTS * SLOT, 4.0));
    let start_v = to_bf16(&random_bf16(504, SLOTS * SLOT, 4.0));
    let compare = |what: &str,
                   heads: (usize, usize),
                   n: usize,
                   (positions, slots): (&[u32], &[u32]),
                   new: bool| {
        let q_width = heads.0 * HEAD_DIM;
        let qkv = if heads == SERVED {
            qkv_rows(n, 510 + n as u64)
        } else {
            random_bf16(540 + n as u64, n * at(heads).stride, 4.0)
        };
        let qkv = upload(gpu, &qkv)?;
        let input = Inputs {
            qkv: &qkv,
            q_w: &q_w,
            k_w: &k_w,
            table: &table,
            eps: EPS,
            heads,
        };
        let s = gpu.stream();
        let rows = if new {
            RopeRows::new(s, positions, slots, TABLE_POSITIONS, SLOTS)
        } else {
            RopeRows::new_allowing_out_of_range(s, positions, slots, TABLE_POSITIONS, SLOTS)
        }
        .map_err(text)?;
        let start = (&start_q[..n * q_width], &start_k[..], &start_v[..]);
        let (mut got, mut want) = (Outputs::new(gpu, start)?, Outputs::new(gpu, start)?);
        fused(gpu, &kernels, &input, &rows, &mut got)?;
        let mut normed = (
            zeroed(gpu, n * q_width)?,
            zeroed(gpu, n * heads.1 * HEAD_DIM)?,
        );
        let normed = (&mut normed.0, &mut normed.1);
        chain(gpu, (&rmsnorm, &rope), &input, &rows, normed, &mut want).map_err(text)?;
        let (got, want) = (got.bits(gpu)?, want.bits(gpu)?);
        for (name, (g, w)) in ["Q", "K cache", "V cache"]
            .iter()
            .zip(got.iter().zip(&want))
        {
            same_bits(&format!("qk_norm_rope {what}, {name}"), g, w)?;
        }
        Ok::<_, String>(got)
    };
    for n in chain_rows() {
        let (positions, slots) = positions_and_slots(n, 520 + n as u64, TABLE_POSITIONS);
        compare(&format!("{n} rows"), SERVED, n, (&positions, &slots), true)?;
    }
    println!(
        "INFO qk_norm_rope: Q and both caches bit-identical to rmsnorm_rows (queries, keys) then \
         rope_apply_and_store at 1 to 32, 63, 64, 65, 1207 and 2048 rows, every value"
    );
    // The idle warps of the last block: every served shape has a multiple of 8 heads a row (a
    // block's eight warps), so its grid has none. 2 + 1 and 5 + 1 heads a row leave 1 to 7 warps
    // idle at most row counts; they must write nothing, and the live ones as the chain.
    for heads in [(2, 1), (5, 1)] {
        for n in chain_rows() {
            let (positions, slots) = positions_and_slots(n, 550 + n as u64, TABLE_POSITIONS);
            let what = format!("{} + {} heads, {n} rows", heads.0, heads.1);
            compare(&what, heads, n, (&positions, &slots), true)?;
        }
    }
    println!(
        "INFO qk_norm_rope: the same at 2 + 1 and 5 + 1 heads a row (idle warps in the last block)"
    );
    // A row at a position past the table and a row at a slot past the cache write nothing.
    let (mut positions, mut slots) = positions_and_slots(5, 530, TABLE_POSITIONS);
    positions[1] = TABLE_POSITIONS as u32;
    slots[3] = SLOTS as u32;
    let [q, ..] = compare("out of range", SERVED, 5, (&positions, &slots), false)?;
    let start_bits: Vec<u16> = start_q[..5 * Q_WIDTH].iter().map(|v| v.to_bits()).collect();
    for row in [1, 3] {
        let at = row * Q_WIDTH..(row + 1) * Q_WIDTH;
        if q[at.clone()] != start_bits[at] {
            return Err(format!(
                "qk_norm_rope: row {row}, out of range, wrote its queries"
            ));
        }
    }
    Ok(())
}

/// The fused kernel over 4,096 rows of the served model, then the chain it replaces. Bytes: the
/// queries and keys read once (the second read of a pair is a cache hit), the values read, the
/// rotated queries, keys and values written. FLOP: per output the square and its addition, the
/// two norm multiplies of both pair members, the two products and the sum: 9 (a convention).
pub(super) fn bench(gpu: &Gpu, _scratch: &Path) -> Result<(), String> {
    let n = 4096;
    let kernels = QkNormRopeKernels::load(gpu.context()).map_err(text)?;
    let rmsnorm = RmsnormKernels::load(gpu.context()).map_err(text)?;
    let rope = RopeKernels::load(gpu.context()).map_err(text)?;
    let qkv = upload(gpu, &random_bf16(1, n * ROW, 4.0))?;
    let (q_w, k_w) = (
        upload(gpu, &random_bf16(2, HEAD_DIM, 2.0))?,
        upload(gpu, &random_bf16(3, HEAD_DIM, 2.0))?,
    );
    let table = upload(gpu, &table(TABLE_POSITIONS))?;
    let input = Inputs {
        qkv: &qkv,
        q_w: &q_w,
        k_w: &k_w,
        table: &table,
        eps: EPS,
        heads: SERVED,
    };
    let (positions, slots) = positions_and_slots(n, 4, TABLE_POSITIONS);
    let rows =
        RopeRows::new(gpu.stream(), &positions, &slots, TABLE_POSITIONS, SLOTS).map_err(text)?;
    let mut out = Outputs {
        q_out: zeroed(gpu, n * Q_WIDTH)?,
        k_cache: zeroed(gpu, SLOTS * SLOT)?,
        v_cache: zeroed(gpu, SLOTS * SLOT)?,
    };
    let outputs = n * (Q_WIDTH + KV_WIDTH);
    let bytes = 2 * (n * ROW + outputs + n * KV_WIDTH) as u64;
    let s = gpu.stream();
    bench_kernel(
        gpu,
        "qk_norm_rope_store 4096 rows of 32 + 8 heads",
        bytes,
        9 * outputs as u64,
        ceiling_gb_s(gpu)?,
        &mut || {
            kernels.norm_rope_and_store(
                s,
                (&qkv, at(SERVED)),
                (&q_w, &k_w),
                &rows,
                &table,
                n,
                (HEADS, KV_HEADS, HEAD_DIM),
                EPS,
                &mut out.q_out,
                &mut out.k_cache,
                &mut out.v_cache,
            )?;
            Ok(())
        },
    )?;
    let (mut q_normed, mut k_normed) = (zeroed(gpu, n * Q_WIDTH)?, zeroed(gpu, n * KV_WIDTH)?);
    let micros = time_median(gpu, "rmsnorm_rows x 2 + rope_apply_and_store", &mut || {
        chain(
            gpu,
            (&rmsnorm, &rope),
            &input,
            &rows,
            (&mut q_normed, &mut k_normed),
            &mut out,
        )
    })?;
    println!(
        "INFO bench rmsnorm_rows x 2 + rope_apply_and_store, 4096 rows (the chain): {micros:.1} µs"
    );
    Ok(())
}

/// The refusals of `norm_rope_and_store`, with nothing launched: 2 rows of 2 query heads and 1
/// key head of 128 (fused rows of 512), a pool of 4 slots and a table of 8 positions.
pub(super) fn refusals(gpu: &Gpu) -> Result<(), String> {
    let kernels = QkNormRopeKernels::load(gpu.context()).map_err(text)?;
    let s = gpu.stream();
    let buffer = |n: usize| upload(gpu, &random_bf16(n as u64, n, 1.0));
    let (qkv, short_qkv) = (buffer(1024)?, buffer(1023)?);
    let (w, short_w) = (buffer(128)?, buffer(127)?);
    let table = buffer(1024)?;
    let rows = RopeRows::new(s, &[0, 7], &[0, 3], 8, 4).map_err(text)?;
    let long_table = RopeRows::new(s, &[0, 8], &[0, 3], 9, 4).map_err(text)?;
    let good = QkvAt::fused(256, 128);
    let (mut q_out, mut k_cache, mut v_cache) =
        (zeroed(gpu, 512)?, zeroed(gpu, 512)?, zeroed(gpu, 512)?);
    let mut short = zeroed(gpu, 511)?;
    // The launch with one thing changed at a time.
    struct Case<'a> {
        qkv: &'a DeviceBuffer<Bf16>,
        at: QkvAt,
        w: (&'a DeviceBuffer<Bf16>, &'a DeviceBuffer<Bf16>),
        rows: &'a RopeRows,
        n: usize,
        dims: (usize, usize, usize),
        eps: f32,
    }
    let base = Case {
        qkv: &qkv,
        at: good,
        w: (&w, &w),
        rows: &rows,
        n: 2,
        dims: (2, 1, HEAD_DIM),
        eps: EPS,
    };
    let mut launch = |c: &Case<'_>, out: Option<usize>| {
        let (q, k, v) = match out {
            Some(0) => (&mut short, &mut k_cache, &mut v_cache),
            Some(1) => (&mut q_out, &mut short, &mut v_cache),
            Some(_) => (&mut q_out, &mut k_cache, &mut short),
            None => (&mut q_out, &mut k_cache, &mut v_cache),
        };
        kernels.norm_rope_and_store(
            s,
            (c.qkv, c.at),
            c.w,
            c.rows,
            &table,
            c.n,
            c.dims,
            c.eps,
            q,
            k,
            v,
        )
    };
    let cases = [
        (
            "a head size other than 128",
            Case {
                dims: (2, 1, 64),
                ..base
            },
        ),
        (
            "no query heads",
            Case {
                dims: (0, 1, HEAD_DIM),
                ..base
            },
        ),
        (
            "no key heads",
            Case {
                dims: (2, 0, HEAD_DIM),
                ..base
            },
        ),
        (
            "eps not finite",
            Case {
                eps: f32::INFINITY,
                ..base
            },
        ),
        ("eps negative", Case { eps: -1.0, ..base }),
        ("rows other than the RoPE rows", Case { n: 1, ..base }),
        (
            "a row narrower than the queries",
            Case {
                at: QkvAt {
                    stride: 255,
                    ..good
                },
                ..base
            },
        ),
        (
            "values running into the next row",
            Case {
                at: QkvAt { v: 385, ..good },
                ..base
            },
        ),
        (
            "qkv too short",
            Case {
                qkv: &short_qkv,
                ..base
            },
        ),
        (
            "query weight too short",
            Case {
                w: (&short_w, &w),
                ..base
            },
        ),
        (
            "key weight too short",
            Case {
                w: (&w, &short_w),
                ..base
            },
        ),
        (
            "table too short",
            Case {
                rows: &long_table,
                ..base
            },
        ),
    ];
    for (what, case) in &cases {
        refused(&format!("qk_norm_rope, {what}"), || launch(case, None))?;
    }
    for (which, what) in ["q_out", "k_cache", "v_cache"].iter().enumerate() {
        refused(&format!("qk_norm_rope, {what} too short"), || {
            launch(&base, Some(which))
        })?;
    }
    launch(&base, None).map_err(|e| format!("qk_norm_rope, exact sizes were refused: {e}"))?;
    s.synchronize().map_err(text)
}
