//! Paged KV addressing: where a token's keys and values live in the pool, for the kernels that
//! read them.
//!
//! The KV cache is a pool of blocks of [`BLOCK_SIZE`] token slots. Each request (a *sequence* of
//! a step) has a block table: its block `i` holds its positions `i * 16 .. (i + 1) * 16`. Position
//! `p` of sequence `s` is in slot
//!
//! ```text
//! slot = tables[s * table_width + p / 16] * 16 + p % 16
//! ```
//!
//! of the pool, whose caches are `[slot][kv_head][head_dim]`. The tables of a step are one
//! matrix, `[sequence][table_width]`, the shorter tables padded with `u32::MAX` (never a block).
//!
//! [`PagedRows`] holds, for each row of a step, its position and its sequence, and the tables:
//! checked on the CPU, uploaded, then read by the attention kernel. It is the only way the tables
//! reach a kernel, and every block a row can read is checked to be in the pool. The kernels check
//! the indices again (a launch contract cannot see device memory).

use cuda_core::{CudaStream, DeviceBuffer};
use torclm_gpu::GpuError;

/// Token slots per block, for device code. The host's one definition is
/// `torclm_cache::BLOCK_SIZE`; this crate keeps a copy because its kernels cannot depend on a
/// host crate, and a test (`torclm-model/tests/paged.rs`) asserts the two are equal.
pub const BLOCK_SIZE: usize = 16;

/// The padding of a table shorter than the matrix is wide: never a block of any pool.
pub const NO_BLOCK: u32 = u32::MAX;

/// The first problem with the rows of a paged launch, if any, as text naming the row: lengths
/// that differ, a table matrix that is not whole rows of `table_width`, a row whose sequence
/// has no table, a position past its table's width, or a table entry the row reads (entries
/// `0..=position / 16`) that is not a block of a pool of `pool_blocks`.
#[doc(hidden)] // the pure check behind `PagedRows::new`, public so the CPU tests can run it
pub fn check_paged_rows(
    positions: &[u32],
    seq: &[u32],
    tables: &[u32],
    table_width: usize,
    pool_blocks: usize,
) -> Result<(), String> {
    check_shape(positions, seq, tables, table_width)?;
    let sequences = tables.len() / table_width;
    // The furthest entry each sequence's rows read: checking entries 0..=furthest once per
    // sequence covers every row of it.
    let mut furthest: Vec<Option<(usize, usize)>> = vec![None; sequences];
    for (row, (&p, &s)) in positions.iter().zip(seq).enumerate() {
        let s = s as usize;
        if s >= sequences {
            return Err(format!(
                "row {row}: sequence {s} has no table ({sequences} tables)"
            ));
        }
        let entry = p as usize / BLOCK_SIZE;
        if entry >= table_width {
            return Err(format!(
                "row {row}: position {p} needs entry {entry} of its table, which is \
                 {table_width} entries wide"
            ));
        }
        if furthest[s].is_none_or(|(e, _)| entry > e) {
            furthest[s] = Some((entry, row));
        }
    }
    for (s, reach) in furthest.iter().enumerate() {
        let Some((entry, row)) = *reach else { continue };
        let table = &tables[s * table_width..][..=entry];
        if let Some((i, &block)) = table
            .iter()
            .enumerate()
            .find(|&(_, &b)| b as usize >= pool_blocks)
        {
            return Err(format!(
                "row {row}: entry {i} of the table of sequence {s} is {block}, not a block of a \
                 pool of {pool_blocks}"
            ));
        }
    }
    Ok(())
}

/// What every launch needs whatever the values: one sequence per position, whole table rows.
fn check_shape(
    positions: &[u32],
    seq: &[u32],
    tables: &[u32],
    table_width: usize,
) -> Result<(), String> {
    if positions.len() != seq.len() {
        return Err(format!(
            "{} positions for {} sequence indices",
            positions.len(),
            seq.len()
        ));
    }
    if table_width == 0 || !tables.len().is_multiple_of(table_width) {
        return Err(format!(
            "a table matrix of {} entries is not whole tables of {table_width}",
            tables.len()
        ));
    }
    Ok(())
}

/// The rows of one paged launch, checked on the CPU and uploaded: each row's position and
/// sequence, and the `[sequence][table_width]` table matrix. Invariant: every table entry a row
/// reads is a block of a pool of `pool_blocks` (unless built by `new_allowing_out_of_range`,
/// which exists to test the kernels' own check and is harmless because of it).
pub struct PagedRows {
    positions: DeviceBuffer<u32>,
    seq: DeviceBuffer<u32>,
    tables: DeviceBuffer<u32>,
    table_width: usize,
    pool_blocks: usize,
}

impl PagedRows {
    /// Checks the rows ([`check_paged_rows`]) and uploads them, waiting for the copies (the GB10
    /// copy rule). Refused with [`GpuError::KernelLaunch`] naming the row.
    pub fn new(
        stream: &CudaStream,
        positions: &[u32],
        seq: &[u32],
        tables: &[u32],
        table_width: usize,
        pool_blocks: usize,
    ) -> Result<Self, GpuError> {
        check_paged_rows(positions, seq, tables, table_width, pool_blocks).map_err(refusal)?;
        Self::upload(stream, positions, seq, tables, table_width, pool_blocks)
    }

    /// Like [`new`](Self::new) but accepting table entries and sequences the kernels must ignore,
    /// to check the kernels' own bound checks. The lengths and the matrix shape are still
    /// checked.
    #[doc(hidden)] // only for checking the kernels' own bound checks
    pub fn new_allowing_out_of_range(
        stream: &CudaStream,
        positions: &[u32],
        seq: &[u32],
        tables: &[u32],
        table_width: usize,
        pool_blocks: usize,
    ) -> Result<Self, GpuError> {
        check_shape(positions, seq, tables, table_width).map_err(refusal)?;
        Self::upload(stream, positions, seq, tables, table_width, pool_blocks)
    }

    fn upload(
        stream: &CudaStream,
        positions: &[u32],
        seq: &[u32],
        tables: &[u32],
        table_width: usize,
        pool_blocks: usize,
    ) -> Result<Self, GpuError> {
        let up = |host: &[u32]| {
            DeviceBuffer::from_host(stream, host).map_err(GpuError::driver("uploading paged rows"))
        };
        let rows = Self {
            positions: up(positions)?,
            seq: up(seq)?,
            tables: up(tables)?,
            table_width,
            pool_blocks,
        };
        // The copies must finish before a kernel reads (GB10 copy rule).
        stream
            .synchronize()
            .map_err(GpuError::driver("waiting for paged rows"))?;
        Ok(rows)
    }

    /// The number of rows.
    pub fn len(&self) -> usize {
        self.positions.len()
    }

    /// True when there are no rows.
    pub fn is_empty(&self) -> bool {
        self.positions.is_empty()
    }

    /// Entries per table (the matrix's row length).
    pub fn table_width(&self) -> usize {
        self.table_width
    }

    /// Blocks in the pool the tables were checked against.
    pub fn pool_blocks(&self) -> usize {
        self.pool_blocks
    }

    /// Each row's position, on the device.
    pub fn positions(&self) -> &DeviceBuffer<u32> {
        &self.positions
    }

    /// Each row's sequence (its row of the table matrix), on the device.
    pub fn seq(&self) -> &DeviceBuffer<u32> {
        &self.seq
    }

    /// The table matrix, `[sequence][table_width]`, on the device.
    pub fn tables(&self) -> &DeviceBuffer<u32> {
        &self.tables
    }
}

fn refusal(detail: String) -> GpuError {
    GpuError::KernelLaunch {
        kernel: "attention_reference",
        detail,
    }
}
