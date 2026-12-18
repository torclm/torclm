//! Checks of the fast attention kernels: the tiled prefill (`attention_prefill_tiled`), the
//! tensor-core prefill (`attention_prefill_mma_flash`) and the split-K decode
//! (`attention_decode_split`, `attention_decode_merge`).
//!
//! Every request's keys and values are scattered over a pool of random keys through its own
//! block table, and every output is held, through the kit's comparator, to
//! `bounds::attention_rescaled` (FP32 weights) or `bounds::attention_mma` (BF16 weights) with the
//! kernel's stated depths and rescales, against the float64 reference over the request's keys in
//! order. Planted faults must fail the same
//! comparator at the planted place. Two checks hold the kernels' reason to exist bit for bit: a
//! prompt row gets the same output whatever chunk of the prompt it came in, and a decode row the
//! same alone or in a batch.
//!
//! The tensor-core prefill over an FP8 pool (0.4.0) has its own checks, `fp8.rs`.

mod bench;
mod decode;
mod edges;
mod fp8;
mod grid;
mod heads;
mod long;
mod mma;
mod prefill;

use torclm_gpu::Gpu;
use torclm_kernels::attention_decode::{self, AttentionDecodeKernels};
use torclm_kernels::attention_prefill::{self, AttentionPrefillKernels, PrefillRows};
use torclm_kernels::attention_prefill_mma::{self, AttentionPrefillMmaKernels};
use torclm_kernels::paged::{BLOCK_SIZE, PagedRows, RowSet};
use torclm_reference::compare::bounds;
use torclm_reference::ops::{self, Attention};

use crate::checks::Check;
use crate::kernels_attention::{HEAD_DIM, HEADS, KV_HEADS, SLOT, scale};
use crate::kernels_rows::{text, zeroed};
use crate::kit::{download, random_bf16, splitmix, upload};

/// Every check of the fast attention kernels, in the order they run.
pub fn all() -> Vec<Check> {
    let mut checks: Vec<Check> = vec![
        (
            "attention_prefill_matches_cpu",
            prefill::attention_prefill_matches_cpu,
        ),
        (
            "attention_prefill_chunk_start_invariance",
            prefill::attention_prefill_chunk_start_invariance,
        ),
        (
            "attention_prefill_mma_matches_cpu",
            mma::attention_prefill_mma_matches_cpu,
        ),
        (
            "attention_prefill_mma_chunk_start_invariance",
            mma::attention_prefill_mma_chunk_start_invariance,
        ),
        (
            "attention_prefill_mma_head_groups",
            heads::attention_prefill_mma_head_groups,
        ),
        (
            "attention_prefill_mma_head_groups_chunk_start_invariance",
            heads::attention_prefill_mma_head_groups_chunk_start_invariance,
        ),
        (
            "attention_decode_matches_cpu",
            decode::attention_decode_matches_cpu,
        ),
        (
            "attention_decode_batch_invariance",
            decode::attention_decode_batch_invariance,
        ),
        (
            "attention_long_contexts_match_cpu",
            long::attention_long_contexts_match_cpu,
        ),
        ("attention_fast_small", edges::attention_fast_small),
        (
            "attention_fast_small_head_groups",
            heads::attention_fast_small_head_groups,
        ),
        (
            "attention_fast_exact_inputs",
            edges::attention_fast_exact_inputs,
        ),
        (
            "attention_fast_survives_a_huge_score",
            edges::attention_fast_survives_a_huge_score,
        ),
        (
            "attention_fast_refuses_bad_launches",
            edges::attention_fast_refuses_bad_launches,
        ),
        (
            "attention_fast_ignores_bad_tables",
            edges::attention_fast_ignores_bad_tables,
        ),
        (
            "attention_fast_vs_reference",
            bench::attention_fast_vs_reference,
        ),
        ("attention_fast_bench", bench::attention_fast_bench),
        ("attention_decode_grid", grid::attention_decode_grid),
        (
            "decode_split_bucket_is_bit_neutral",
            grid::decode_split_bucket_is_bit_neutral,
        ),
    ];
    checks.extend(fp8::all());
    checks
}

/// Which fast kernel a launch runs.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum Kind {
    /// `attention_prefill_tiled`, FP32 weights.
    Prefill,
    /// `attention_prefill_mma_flash`, weights rounded to BF16 on the tensor cores.
    PrefillMma,
    Decode,
}

impl Kind {
    /// The kernel's name in the checks' messages.
    pub(crate) fn name(self) -> &'static str {
        match self {
            Kind::Prefill => "attention_prefill",
            Kind::PrefillMma => "attention_prefill_mma",
            Kind::Decode => "attention_decode",
        }
    }

    /// The bound of an output of a row at a context of `context` keys: `bounds::attention_rescaled`
    /// (`bounds::attention_mma` for the tensor-core kernel) with the reference's two numbers for
    /// its (row, head) and the kernel's depths and rescales.
    fn bound(self, want: f64, max_abs_v: f64, terms: f64, context: usize) -> f64 {
        let (depth, rescales) = match self {
            Kind::PrefillMma => {
                return bounds::attention_mma(
                    want,
                    max_abs_v,
                    terms,
                    attention_prefill_mma::SCORE_DEPTH,
                    attention_prefill_mma::sum_depth(context),
                    attention_prefill_mma::rescales(context),
                );
            }
            Kind::Prefill => (
                attention_prefill::SCORE_DEPTH,
                attention_prefill::rescales(context),
            ),
            Kind::Decode => (
                attention_decode::SCORE_DEPTH,
                attention_decode::rescales(context),
            ),
        };
        bounds::attention_rescaled(want, max_abs_v, terms, depth, context, rescales)
    }
}

/// A pool of `blocks` blocks of random keys in [-1, 1] and values in [-2, 2], on the host (for
/// the reference) and on the device.
pub(crate) struct Pool {
    pub(crate) blocks: usize,
    pub(crate) k: Vec<f64>,
    pub(crate) v: Vec<f64>,
    pub(crate) k_device: cuda_core::DeviceBuffer<torclm_kernels::Bf16>,
    pub(crate) v_device: cuda_core::DeviceBuffer<torclm_kernels::Bf16>,
}

impl Pool {
    pub(crate) fn random(gpu: &Gpu, seed: u64, blocks: usize) -> Result<Pool, String> {
        let values = blocks * BLOCK_SIZE * SLOT;
        Pool::new(
            gpu,
            blocks,
            random_bf16(seed, values, 1.0),
            random_bf16(seed + 1, values, 2.0),
        )
    }

    pub(crate) fn new(gpu: &Gpu, blocks: usize, k: Vec<f64>, v: Vec<f64>) -> Result<Pool, String> {
        Ok(Pool {
            blocks,
            k_device: upload(gpu, &k)?,
            v_device: upload(gpu, &v)?,
            k,
            v,
        })
    }

    /// The keys and values of positions `0..held` of a request with `table`, in order.
    pub(crate) fn gather(&self, table: &[u32], held: usize) -> (Vec<f64>, Vec<f64>) {
        let (mut k, mut v) = (
            Vec::with_capacity(held * SLOT),
            Vec::with_capacity(held * SLOT),
        );
        for p in 0..held {
            let slot = (table[p / BLOCK_SIZE] as usize * BLOCK_SIZE + p % BLOCK_SIZE) * SLOT;
            k.extend_from_slice(&self.k[slot..][..SLOT]);
            v.extend_from_slice(&self.v[slot..][..SLOT]);
        }
        (k, v)
    }
}

/// A table of `held.div_ceil(16)` distinct blocks of a pool of `blocks`, in a random order made
/// from `seed`, never the pool's last block (kept free for planted faults). Tables of different
/// requests may share blocks: the kernels only read the pool.
pub(crate) fn random_table(seed: u64, held: usize, blocks: usize) -> Vec<u32> {
    let mut all: Vec<u32> = (0..blocks as u32 - 1).collect();
    let mut state = seed;
    let want = held.div_ceil(BLOCK_SIZE);
    // A partial Fisher-Yates: the first `want` places.
    for i in 0..want {
        let j = i + (splitmix(&mut state) % (all.len() - i) as u64) as usize;
        all.swap(i, j);
    }
    all.truncate(want);
    all
}

/// One request of a launch: rows at positions `first..first + rows` (or the listed positions),
/// its table over the pool, and its queries of `heads` query heads a row (the served model's
/// [`HEADS`] unless a check of other head counts says otherwise; the pool's key/value heads are
/// always [`KV_HEADS`]).
pub(crate) struct Request {
    pub(crate) positions: Vec<u32>,
    pub(crate) table: Vec<u32>,
    pub(crate) q: Vec<f64>,
    pub(crate) heads: usize,
}

impl Request {
    /// Rows at `first..first + rows` with a random table and queries in [-1, 1].
    pub(crate) fn new(seed: u64, first: usize, rows: usize, blocks: usize) -> Request {
        Request::with_heads(seed, first, rows, blocks, HEADS)
    }

    /// [`Request::new`] with `heads` query heads a row.
    pub(crate) fn with_heads(
        seed: u64,
        first: usize,
        rows: usize,
        blocks: usize,
        heads: usize,
    ) -> Request {
        let positions = (first..first + rows).map(|p| p as u32).collect();
        Request::at_with_heads(seed, positions, blocks, heads)
    }

    /// Rows at `positions` (any order, any gaps) with a random table and queries in [-1, 1].
    pub(crate) fn at(seed: u64, positions: Vec<u32>, blocks: usize) -> Request {
        Request::at_with_heads(seed, positions, blocks, HEADS)
    }

    fn at_with_heads(seed: u64, positions: Vec<u32>, blocks: usize, heads: usize) -> Request {
        let held = positions.iter().map(|&p| p as usize + 1).max().unwrap_or(0);
        Request {
            table: random_table(seed, held, blocks),
            q: random_bf16(seed + 1, positions.len() * heads * HEAD_DIM, 1.0),
            positions,
            heads,
        }
    }

    /// One past the furthest position.
    fn held(&self) -> usize {
        self.positions
            .iter()
            .map(|&p| p as usize + 1)
            .max()
            .unwrap_or(0)
    }
}

/// The float64 reference of a request's rows and the bound of every output, for `kind`.
pub(crate) fn reference(pool: &Pool, r: &Request, kind: Kind) -> (Vec<f64>, Vec<f64>) {
    let (k, v) = pool.gather(&r.table, r.held());
    let width = r.heads * HEAD_DIM;
    let (mut want, mut bound) = (Vec::new(), Vec::new());
    // `ops::attention` takes consecutive rows; one call per row keeps any position list.
    for (i, &p) in r.positions.iter().enumerate() {
        let p = p as usize;
        let seen = (p + 1) * SLOT;
        let one: Attention = ops::attention(
            &r.q[i * width..][..width],
            &k[..seen],
            &v[..seen],
            r.heads,
            KV_HEADS,
            HEAD_DIM,
            p,
            f64::from(scale()),
        );
        for (j, &w) in one.out.iter().enumerate() {
            let th = j / HEAD_DIM;
            bound.push(kind.bound(w, one.max_abs_v[th], one.max_abs_score_terms[th], p + 1));
        }
        want.extend(one.out);
    }
    (want, bound)
}

/// A launch of requests, rows in request order: what the kernels take, and the row set of the
/// rows of `kind` (by default all of them).
pub(crate) struct Launch {
    pub(crate) q: Vec<f64>,
    pub(crate) positions: Vec<u32>,
    pub(crate) seq: Vec<u32>,
    pub(crate) tables: Vec<Vec<u32>>,
    /// The query heads of every row (one count for the whole launch, as the kernels take it).
    pub(crate) heads: usize,
}

impl Launch {
    pub(crate) fn of(requests: &[Request]) -> Launch {
        let heads = requests.first().map_or(HEADS, |r| r.heads);
        assert!(
            requests.iter().all(|r| r.heads == heads),
            "the requests of one launch have one head count"
        );
        let mut launch = Launch {
            q: Vec::new(),
            positions: Vec::new(),
            seq: Vec::new(),
            tables: Vec::new(),
            heads,
        };
        for (s, r) in requests.iter().enumerate() {
            launch.q.extend_from_slice(&r.q);
            launch.positions.extend_from_slice(&r.positions);
            launch
                .seq
                .extend(std::iter::repeat_n(s as u32, r.positions.len()));
            launch.tables.push(r.table.clone());
        }
        launch
    }

    pub(crate) fn rows(&self) -> usize {
        self.positions.len()
    }
}

/// Runs `kind`'s kernel over `rows` of `launch` (every row when `None`), its tables as given,
/// over `pool`, into an output that starts as `marker` (zeros when `None`); returns the output.
pub(crate) fn run(
    gpu: &Gpu,
    kind: Kind,
    pool: &Pool,
    launch: &Launch,
    rows: Option<&[u32]>,
    marker: Option<&[f64]>,
) -> Result<Vec<f64>, String> {
    let (matrix, width) = crate::kernels_attention::table_matrix(&launch.tables);
    let paged = PagedRows::new(
        gpu.stream(),
        &launch.positions,
        &launch.seq,
        &matrix,
        width,
        pool.blocks,
    )
    .map_err(text)?;
    run_paged(gpu, kind, pool, launch, &paged, rows, marker)
}

/// [`run`] with the paged rows given (for faults the CPU check would refuse).
pub(crate) fn run_paged(
    gpu: &Gpu,
    kind: Kind,
    pool: &Pool,
    launch: &Launch,
    paged: &PagedRows,
    rows: Option<&[u32]>,
    marker: Option<&[f64]>,
) -> Result<Vec<f64>, String> {
    let all: Vec<u32> = (0..launch.rows() as u32).collect();
    let rows = rows.unwrap_or(&all);
    let mut out = match marker {
        Some(m) => upload(gpu, m)?,
        None => zeroed(gpu, launch.q.len())?,
    };
    let q = upload(gpu, &launch.q)?;
    let (k, v) = (&pool.k_device, &pool.v_device);
    let s = gpu.stream();
    match kind {
        Kind::Prefill => {
            let kernels = AttentionPrefillKernels::load(gpu.context()).map_err(text)?;
            let set = PrefillRows::new(s, rows, &launch.seq).map_err(text)?;
            kernels
                .attention(
                    s,
                    &q,
                    k,
                    v,
                    paged,
                    &set,
                    launch.heads,
                    KV_HEADS,
                    HEAD_DIM,
                    scale(),
                    &mut out,
                )
                .map_err(text)?;
        }
        Kind::PrefillMma => {
            let kernels = AttentionPrefillMmaKernels::load(gpu.context()).map_err(text)?;
            let set = PrefillRows::new(s, rows, &launch.seq).map_err(text)?;
            kernels
                .attention(
                    s,
                    &q,
                    k,
                    v,
                    paged,
                    &set,
                    launch.heads,
                    KV_HEADS,
                    HEAD_DIM,
                    scale(),
                    &mut out,
                )
                .map_err(text)?;
        }
        Kind::Decode => {
            let kernels = AttentionDecodeKernels::load(gpu.context()).map_err(text)?;
            let set = RowSet::new(s, rows, launch.rows()).map_err(text)?;
            let mut scratch = decode_scratch_for(gpu, launch.heads, paged.positions_end())?;
            kernels
                .attention(
                    s,
                    &q,
                    k,
                    v,
                    paged,
                    &set,
                    launch.heads,
                    KV_HEADS,
                    HEAD_DIM,
                    scale(),
                    &mut scratch,
                    &mut out,
                    exact_splits(paged),
                )
                .map_err(text)?;
        }
    }
    download(gpu, &out)
}

/// The splits the rows of `paged` need, `ceil(positions_end / 512)` (at least 1): the exact grid
/// the decode launch took before 0.5.0's split buckets, which the kernel checks keep (the
/// engine's bucketed grid is checked against it bit for bit, `decode_split_bucket_is_bit_neutral`).
pub(crate) fn exact_splits(paged: &PagedRows) -> usize {
    paged
        .positions_end()
        .div_ceil(attention_decode::SPLIT)
        .max(1)
}

/// A decode scratch for contexts up to `positions`.
pub(crate) fn decode_scratch(
    gpu: &Gpu,
    positions: usize,
) -> Result<cuda_core::DeviceBuffer<f32>, String> {
    decode_scratch_for(gpu, HEADS, positions)
}

/// [`decode_scratch`] for `heads` query heads a row.
fn decode_scratch_for(
    gpu: &Gpu,
    heads: usize,
    positions: usize,
) -> Result<cuda_core::DeviceBuffer<f32>, String> {
    let len = attention_decode::scratch_len(heads, HEAD_DIM, positions.max(1))
        .ok_or("the scratch size overflows")?;
    cuda_core::DeviceBuffer::<f32>::zeroed(gpu.stream(), len).map_err(text)
}

/// The reference and bounds of every row of `requests`, in launch order.
pub(crate) fn want_of(pool: &Pool, requests: &[Request], kind: Kind) -> (Vec<f64>, Vec<f64>) {
    let (mut want, mut bound) = (Vec::new(), Vec::new());
    for r in requests {
        let (w, b) = reference(pool, r, kind);
        want.extend(w);
        bound.extend(b);
    }
    (want, bound)
}

/// The first value whose bits differ between two outputs, as text naming its row.
pub(crate) fn first_difference(a: &[f64], b: &[f64]) -> Option<String> {
    first_difference_in(a, b, HEADS)
}

/// [`first_difference`] for rows of `heads` query heads.
pub(crate) fn first_difference_in(a: &[f64], b: &[f64], heads: usize) -> Option<String> {
    a.iter()
        .zip(b)
        .position(|(x, y)| x.to_bits() != y.to_bits())
        .map(|i| {
            format!(
                "value {i} (row {}, head {}) is {} then {}",
                i / (heads * HEAD_DIM),
                i / HEAD_DIM % heads,
                a[i],
                b[i]
            )
        })
}
