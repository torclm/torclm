//! Checks of `attention_reference` through block tables: requests whose keys are scattered over
//! the pool, against the float64 reference over each request's keys in order.

use std::path::Path;

use torclm_gpu::Gpu;
use torclm_kernels::attention::AttentionKernels;
use torclm_kernels::paged::{BLOCK_SIZE, PagedRows};
use torclm_reference::compare::bounds;
use torclm_reference::ops;

use super::attn::{bound, report_fp32_part, scale};
use super::{
    HEAD_DIM, HEADS, KV_HEADS, POOL_BLOCKS, POOL_SLOTS, SLOT, scattered_tables, slot_of,
    table_matrix,
};
use crate::kernels_rows::{text, zeroed};
use crate::kit::{download, expect_pass, expect_planted, random_bf16, upload};

/// One request of a launch: rows at positions `first..first + rows`, its own keys and values for
/// positions `0..first + rows` (in order, as the reference reads them) and its block table.
struct Request {
    first: usize,
    rows: usize,
    k: Vec<f64>,
    v: Vec<f64>,
    table: Vec<u32>,
}

impl Request {
    fn held(&self) -> usize {
        self.first + self.rows
    }
}

/// Requests of `(first, rows)` with keys in [-1, 1] and values in [-2, 2] made from `seed`
/// (each its own, so a row reading another request's table reads other values), over `tables`.
fn make_requests(seed: u64, shapes: &[(usize, usize)], tables: Vec<Vec<u32>>) -> Vec<Request> {
    shapes
        .iter()
        .zip(tables)
        .enumerate()
        .map(|(i, (&(first, rows), table))| {
            let held = first + rows;
            let s = seed + 10 * i as u64;
            Request {
                first,
                rows,
                k: random_bf16(s, held * SLOT, 1.0),
                v: random_bf16(s + 1, held * SLOT, 2.0),
                table,
            }
        })
        .collect()
}

/// A pool of `POOL_SLOTS` slots holding random values (so a wrong block holds real, different
/// keys), each request's keys and values written at its slots.
fn pool(seed: u64, requests: &[Request]) -> (Vec<f64>, Vec<f64>) {
    let mut k = random_bf16(seed, POOL_SLOTS * SLOT, 1.0);
    let mut v = random_bf16(seed + 1, POOL_SLOTS * SLOT, 2.0);
    for r in requests {
        for p in 0..r.held() {
            let at = slot_of(&r.table, p) as usize * SLOT;
            k[at..][..SLOT].copy_from_slice(&r.k[p * SLOT..][..SLOT]);
            v[at..][..SLOT].copy_from_slice(&r.v[p * SLOT..][..SLOT]);
        }
    }
    (k, v)
}

/// What one launch of all `requests` (rows in request order) is given and must give.
struct Launch {
    q: Vec<f64>,
    positions: Vec<u32>,
    seq: Vec<u32>,
    want: Vec<f64>,
    bounds: Vec<f64>,
}

impl Launch {
    fn new(seed: u64, requests: &[Request]) -> Launch {
        let mut launch = Launch {
            q: Vec::new(),
            positions: Vec::new(),
            seq: Vec::new(),
            want: Vec::new(),
            bounds: Vec::new(),
        };
        for (s, r) in requests.iter().enumerate() {
            let q = random_bf16(seed + s as u64, r.rows * HEADS * HEAD_DIM, 1.0);
            let want = ops::attention(
                &q,
                &r.k,
                &r.v,
                HEADS,
                KV_HEADS,
                HEAD_DIM,
                r.first,
                f64::from(scale()),
            );
            launch
                .bounds
                .extend((0..want.out.len()).map(|i| bound(&want, r.first, i)));
            launch.want.extend_from_slice(&want.out);
            launch.q.extend(q);
            launch
                .positions
                .extend((r.first..r.held()).map(|p| p as u32));
            launch.seq.extend(std::iter::repeat_n(s as u32, r.rows));
        }
        launch
    }
}

/// Runs the kernel over a pool with the given tables, and returns its output.
fn run(
    gpu: &Gpu,
    kernels: &AttentionKernels,
    (k, v): (&[f64], &[f64]),
    launch: &Launch,
    tables: &[Vec<u32>],
) -> Result<Vec<f64>, String> {
    let (matrix, width) = table_matrix(tables);
    let paged = PagedRows::new(
        gpu.stream(),
        &launch.positions,
        &launch.seq,
        &matrix,
        width,
        POOL_BLOCKS,
    )
    .map_err(text)?;
    let mut out = zeroed(gpu, launch.q.len())?;
    kernels
        .attention(
            gpu.stream(),
            &upload(gpu, &launch.q)?,
            &upload(gpu, k)?,
            &upload(gpu, v)?,
            &paged,
            launch.positions.len(),
            HEADS,
            KV_HEADS,
            HEAD_DIM,
            scale(),
            &mut out,
        )
        .map_err(text)?;
    download(gpu, &out)
}

/// The decode contexts: around the first block, around the 512-position split boundary of the
/// decode kernel to come (Task 6), and the 4,096 context cap.
const DECODE_CONTEXTS: [usize; 8] = [1, 15, 16, 17, 511, 512, 513, 4096];

/// One launch of eleven requests with random tables: a decode row at each of
/// [`DECODE_CONTEXTS`], prefill rows of 31 and 1,207 from position 0, and 40 rows from position
/// 1,000 (a later chunk of a prompt), each within `bounds::attention`. Planted, through the same
/// comparator: one table entry of the 1,207-row prefill (block 40, positions 640 to 655) points at
/// the pool's free block, so the rows from position 640 on read other keys and fail, the first
/// mismatch in the row at 640; and a decode row, and a prefill row, given one position too many
/// see a key of the future.
pub(super) fn attention_matches_cpu(gpu: &Gpu, _scratch: &Path) -> Result<(), String> {
    let kernels = AttentionKernels::load(gpu.context()).map_err(text)?;
    let mut shapes: Vec<(usize, usize)> = DECODE_CONTEXTS.iter().map(|&c| (c - 1, 1)).collect();
    shapes.extend([(0, 31), (0, 1207), (1000, 40)]);
    let held: Vec<usize> = shapes.iter().map(|&(f, n)| f + n).collect();
    let tables = scattered_tables(11, &held);
    let requests = make_requests(1000, &shapes, tables.clone());
    let (k, v) = pool(2000, &requests);
    let launch = Launch::new(3000, &requests);
    let got = run(gpu, &kernels, (&k, &v), &launch, &tables)?;
    let what = format!(
        "attention through scattered tables: decode at contexts {DECODE_CONTEXTS:?}, prefill \
         of 31 and 1,207 rows, 40 rows from position 1,000"
    );
    expect_pass(&what, &got, &launch.want, &|i| launch.bounds[i])?;
    report_fp32_part(&what, &got, &launch.want, &|i| launch.bounds[i]);
    // The same numbers per request, so a margin is traced to its shape.
    let mut row = 0;
    for r in &requests {
        let values = r.rows * HEADS * HEAD_DIM;
        let at = row * HEADS * HEAD_DIM;
        expect_pass(
            &format!("attention, {} rows from position {}", r.rows, r.first),
            &got[at..][..values],
            &launch.want[at..][..values],
            &|i| launch.bounds[at + i],
        )?;
        row += r.rows;
    }

    // The planted table entry.
    let prefill = DECODE_CONTEXTS.len() + 1;
    let first_row: usize = requests[..prefill].iter().map(|r| r.rows).sum();
    const PLANTED_ENTRY: usize = 40;
    let mut faulty = tables.clone();
    faulty[prefill][PLANTED_ENTRY] = (POOL_BLOCKS - 1) as u32;
    let got = run(gpu, &kernels, (&k, &v), &launch, &faulty)?;
    let planted_row = first_row + PLANTED_ENTRY * BLOCK_SIZE;
    expect_planted(
        "attention planted table entry",
        &got,
        &launch.want,
        &|i| launch.bounds[i],
        &|i| i / (HEADS * HEAD_DIM) == planted_row,
    )?;

    // The planted position: a request holds 1,208 keys; its decode row at position 1,206 is
    // given position 1,207, so it also sees the key at 1,207, from its future.
    let tables = scattered_tables(12, &[1208]);
    let mut requests = make_requests(4000, &[(1206, 2)], tables.clone());
    let (k, v) = pool(6000, &requests);
    requests[0].rows = 1;
    let mut launch = Launch::new(5000, &requests);
    launch.positions[0] = 1207;
    let got = run(gpu, &kernels, (&k, &v), &launch, &tables)?;
    expect_planted(
        "attention planted position in a decode",
        &got,
        &launch.want,
        &|i| launch.bounds[i],
        &|i| i < HEADS * HEAD_DIM,
    )?;

    // The same in a prefill: a request holds 32 keys; of its 31 prompt rows (positions 0 to 30),
    // row 10 is given position 11, so it also sees the key at 11, from its future; the rows
    // before it are untouched, so the first mismatch is in row 10.
    let tables = scattered_tables(15, &[32]);
    let mut requests = make_requests(4100, &[(0, 32)], tables.clone());
    let (k, v) = pool(6100, &requests);
    requests[0].rows = 31;
    let mut launch = Launch::new(5100, &requests);
    launch.positions[10] = 11;
    let got = run(gpu, &kernels, (&k, &v), &launch, &tables)?;
    expect_planted(
        "attention planted position in a prefill (row 10)",
        &got,
        &launch.want,
        &|i| launch.bounds[i],
        &|i| i / (HEADS * HEAD_DIM) == 10,
    )
}

/// The same keys at the identity table (request after request in pool order) and at scattered
/// blocks give bit-identical outputs: where a key lives changes no arithmetic.
pub(super) fn attention_layout_invariance(gpu: &Gpu, _scratch: &Path) -> Result<(), String> {
    let kernels = AttentionKernels::load(gpu.context()).map_err(text)?;
    let shapes = [(0usize, 1207usize), (4095, 1), (512, 1), (16, 17)];
    let held: Vec<usize> = shapes.iter().map(|&(f, n)| f + n).collect();
    let mut next = 0u32;
    let identity: Vec<Vec<u32>> = held
        .iter()
        .map(|&h| {
            let blocks = h.div_ceil(BLOCK_SIZE) as u32;
            next += blocks;
            (next - blocks..next).collect()
        })
        .collect();
    let scattered = scattered_tables(13, &held);
    let mut bits = Vec::new();
    for tables in [&identity, &scattered] {
        let requests = make_requests(7000, &shapes, tables.clone());
        let (k, v) = pool(8000, &requests);
        let launch = Launch::new(9000, &requests);
        let got = run(gpu, &kernels, (&k, &v), &launch, tables)?;
        expect_pass("attention, layout check", &got, &launch.want, &|i| {
            launch.bounds[i]
        })?;
        bits.push(got.iter().map(|v| v.to_bits()).collect::<Vec<u64>>());
    }
    match bits[0].iter().zip(&bits[1]).position(|(a, b)| a != b) {
        None => {
            println!(
                "INFO attention: {} values bit-identical at the identity and scattered tables",
                bits[0].len()
            );
            Ok(())
        }
        Some(i) => Err(format!(
            "attention: value {i} (row {}) differs between the identity and scattered tables",
            i / (HEADS * HEAD_DIM)
        )),
    }
}

/// Rows the kernel must ignore write nothing; the rows between them are right. Only the
/// constructor that exists to test this lets such rows through (`PagedRows::new` refuses them,
/// checked here too, naming the first: row 3, whose sequence has no table): a table entry outside
/// the pool, a sequence without a table, a position past its table's width.
pub(super) fn attention_ignores_bad_tables(gpu: &Gpu, _scratch: &Path) -> Result<(), String> {
    let kernels = AttentionKernels::load(gpu.context()).map_err(text)?;
    // Request 0 is good (rows at 20 and 21); request 1's table has an entry outside the pool.
    let shapes = [(20usize, 2usize), (0, 1)];
    let mut tables = scattered_tables(14, &[22, 1]);
    tables[1][0] = POOL_BLOCKS as u32;
    let requests = make_requests(10_000, &shapes, tables.clone());
    let (k, v) = pool(11_000, &requests[..1]);
    let launch = Launch::new(12_000, &requests[..1]);
    // Rows: good (20), entry outside the pool, good (21), no table (sequence 2), past the width.
    let positions = [20, 0, 21, 0, 16 * 2];
    let seq = [0, 1, 0, 2, 1];
    let (matrix, width) = table_matrix(&tables);
    let refusal = PagedRows::new(gpu.stream(), &positions, &seq, &matrix, width, POOL_BLOCKS);
    match refusal {
        Err(e) if e.to_string().contains("row 3") => {}
        Err(e) => return Err(format!("the refusal does not name row 3: {e}")),
        Ok(_) => return Err("rows outside the pool were accepted".to_string()),
    }
    let paged = PagedRows::new_allowing_out_of_range(
        gpu.stream(),
        &positions,
        &seq,
        &matrix,
        width,
        POOL_BLOCKS,
    )
    .map_err(text)?;
    let rows = positions.len();
    let width_q = HEADS * HEAD_DIM;
    let mut q = random_bf16(13_000, rows * width_q, 1.0);
    for (row, good) in [(0, 0), (2, 1)] {
        q[row * width_q..][..width_q].copy_from_slice(&launch.q[good * width_q..][..width_q]);
    }
    let marker = random_bf16(13_001, rows * width_q, 1.0);
    let mut out = upload(gpu, &marker)?;
    kernels
        .attention(
            gpu.stream(),
            &upload(gpu, &q)?,
            &upload(gpu, &k)?,
            &upload(gpu, &v)?,
            &paged,
            rows,
            HEADS,
            KV_HEADS,
            HEAD_DIM,
            scale(),
            &mut out,
        )
        .map_err(text)?;
    let got = download(gpu, &out)?;
    let mut want = marker.clone();
    let mut bound_of = vec![0.0; want.len()];
    for (row, good) in [(0, 0), (2, 1)] {
        want[row * width_q..][..width_q].copy_from_slice(&launch.want[good * width_q..][..width_q]);
        bound_of[row * width_q..][..width_q]
            .copy_from_slice(&launch.bounds[good * width_q..][..width_q]);
    }
    // The ignored rows are compared exactly with the marker, the good rows within their bound.
    expect_pass("attention with bad tables", &got, &want, &|i| {
        bound_of[i].max(bounds::exact())
    })?;
    Ok(())
}
