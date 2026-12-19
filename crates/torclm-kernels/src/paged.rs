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
//! checked on the CPU, uploaded, then read by the attention kernels. It is the only way the tables
//! reach a kernel, and every block a row can read is checked to be in the pool. The kernels check
//! the indices again (a launch contract cannot see device memory).
//!
//! [`RowSet`] is a set of rows of a launch (the decode rows, or the prompt rows): distinct row
//! indices, checked on the CPU. The fast attention kernels each take one, so two launches over
//! disjoint sets write disjoint rows of the output.

use cuda_core::{CudaStream, DeviceBuffer};
use torclm_gpu::{FixedInput, GpuError, StagingArea, UploadBuffer};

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
#[doc(hidden)] // the pure check behind `PagedRows::new`, public for the CPU tests and a graph replay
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
    positions_end: usize,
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
        let up = &mut |_: usize, host: &[u32]| fresh(stream, host);
        let rows = Self::upload((positions, seq, tables), table_width, pool_blocks, up)?;
        waited(stream, rows, "waiting for paged rows")
    }

    /// [`new`](Self::new), uploading into `buffers` (positions, sequences, tables) instead of
    /// fresh allocations: a step's batch then costs no `cuMemAlloc` or `cuMemFree`. The same
    /// checks.
    pub fn new_in(
        stream: &CudaStream,
        buffers: &mut [UploadBuffer<u32>; 3],
        (positions, seq, tables): (&[u32], &[u32], &[u32]),
        table_width: usize,
        pool_blocks: usize,
    ) -> Result<Self, GpuError> {
        check_paged_rows(positions, seq, tables, table_width, pool_blocks).map_err(refusal)?;
        let up = &mut |i: usize, host: &[u32]| buffers[i].upload(stream, host);
        let rows = Self::upload((positions, seq, tables), table_width, pool_blocks, up)?;
        waited(stream, rows, "waiting for paged rows")
    }

    /// The check of [`new`](Self::new) ([`check_paged_rows`]), alone, as the constructors
    /// refuse: what a caller runs before it gives up anything the constructor would replace.
    pub fn check(
        (positions, seq, tables): (&[u32], &[u32], &[u32]),
        table_width: usize,
        pool_blocks: usize,
    ) -> Result<(), GpuError> {
        check_paged_rows(positions, seq, tables, table_width, pool_blocks).map_err(refusal)
    }

    /// The same checks as [`new`](Self::new), on `tables` as rows of `table_width` entries, then
    /// each field staged into its fixed input (positions, sequences, tables) through `area`
    /// ([`FixedInput::stage`]): queued on `stream`, **not waited for**. The kernels queued after
    /// it on `stream` read the staged values. The tables land at a fixed stride of
    /// `table_stride` entries a sequence (one strided copy of the `table_width` entries used,
    /// [`FixedInput::stage_2d`]), which is the matrix width the kernels are given: the entries
    /// past `table_width` keep what they held, and no row reads them (a row reads entries up to
    /// `position / 16`, below `table_width`, checked). The table view holds every table the
    /// fixed input has room for, not only this step's (the tables past them keep what they
    /// held, and no row's sequence reaches them, checked): a fixed stride and a fixed matrix
    /// length keep the kernels' arguments the same from one step to the next, which a captured
    /// graph needs (the decode split kernel ignores a row whose sequence is past the matrix it
    /// was given, so a graph captured over one table and replayed over two lost the second row's
    /// attention before 0.5.0 T5 fixed the length).
    pub fn staged(
        stream: &CudaStream,
        inputs: (
            &mut FixedInput<u32>,
            &mut FixedInput<u32>,
            &mut FixedInput<u32>,
        ),
        area: &mut StagingArea<'_>,
        (positions, seq, tables): (&[u32], &[u32], &[u32]),
        (table_width, table_stride): (usize, usize),
        pool_blocks: usize,
    ) -> Result<Self, GpuError> {
        Self::check((positions, seq, tables), table_width, pool_blocks)?;
        let (a, b, c) = inputs;
        let up = &mut |i: usize, host: &[u32]| match i {
            0 => a.stage(stream, area, host),
            1 => b.stage(stream, area, host),
            _ => c.stage_2d(stream, area, host, table_width, table_stride),
        };
        Self::upload((positions, seq, tables), table_stride, pool_blocks, up)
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
        let up = &mut |_: usize, host: &[u32]| fresh(stream, host);
        let rows = Self::upload((positions, seq, tables), table_width, pool_blocks, up)?;
        waited(stream, rows, "waiting for paged rows")
    }

    /// Uploads checked rows with `up` (given the field's index and its values; it returns a
    /// buffer holding exactly those values: a private closure of this type's constructors).
    /// Waits for nothing: the constructors that promise the copies done wait after it.
    fn upload(
        (positions, seq, tables): (&[u32], &[u32], &[u32]),
        table_width: usize,
        pool_blocks: usize,
        up: Uploader<'_>,
    ) -> Result<Self, GpuError> {
        Ok(Self {
            positions: up(0, positions)?,
            seq: up(1, seq)?,
            tables: up(2, tables)?,
            table_width,
            pool_blocks,
            positions_end: positions.iter().map(|&p| p as usize + 1).max().unwrap_or(0),
        })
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

    /// One past the largest position of any row (0 with no rows): the longest context a row of
    /// the launch can see, known on the host.
    pub fn positions_end(&self) -> usize {
        self.positions_end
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

/// The first problem with a set of rows of a launch of `batch_rows` rows, if any: an index
/// that is not a row of the launch, or a row twice.
#[doc(hidden)] // the pure check behind `RowSet::new`, public for the CPU tests and a graph replay
pub fn check_row_set(rows: &[u32], batch_rows: usize) -> Result<(), String> {
    let mut seen = vec![false; batch_rows];
    for (i, &row) in rows.iter().enumerate() {
        match seen.get_mut(row as usize) {
            None => {
                return Err(format!(
                    "entry {i} of the row set is row {row}, not a row of a launch of {batch_rows}"
                ));
            }
            Some(true) => return Err(format!("entry {i} of the row set repeats row {row}")),
            Some(slot) => *slot = true,
        }
    }
    Ok(())
}

/// Some rows of a launch of `batch_rows` rows, in order: distinct indices, each below
/// `batch_rows`, checked on the CPU and uploaded. A kernel that writes the output rows of a set
/// writes each at most once, and two kernels given disjoint sets write disjoint rows.
pub struct RowSet {
    rows: DeviceBuffer<u32>,
    batch_rows: usize,
}

impl RowSet {
    /// Checks the rows ([`check_row_set`]) and uploads them, waiting for the copy (the GB10 copy
    /// rule). Refused with [`GpuError::KernelLaunch`] naming the entry.
    pub fn new(stream: &CudaStream, rows: &[u32], batch_rows: usize) -> Result<Self, GpuError> {
        check_row_set(rows, batch_rows).map_err(refusal)?;
        let up = &mut |_: usize, host: &[u32]| fresh(stream, host);
        let set = Self::upload(rows, batch_rows, up)?;
        waited(stream, set, "waiting for a row set")
    }

    /// [`new`](Self::new), uploading into `buffer` instead of a fresh allocation. The same check.
    pub fn new_in(
        stream: &CudaStream,
        buffer: &mut UploadBuffer<u32>,
        rows: &[u32],
        batch_rows: usize,
    ) -> Result<Self, GpuError> {
        check_row_set(rows, batch_rows).map_err(refusal)?;
        let set = Self::upload(rows, batch_rows, &mut |_, host| buffer.upload(stream, host))?;
        waited(stream, set, "waiting for a row set")
    }

    /// The check of [`new`](Self::new) ([`check_row_set`]), alone, as the constructors refuse.
    pub fn check(rows: &[u32], batch_rows: usize) -> Result<(), GpuError> {
        check_row_set(rows, batch_rows).map_err(refusal)
    }

    /// The same check as [`new`](Self::new), then the rows staged into `input` through `area`
    /// ([`FixedInput::stage`]): queued on `stream`, **not waited for**.
    pub fn staged(
        stream: &CudaStream,
        input: &mut FixedInput<u32>,
        area: &mut StagingArea<'_>,
        rows: &[u32],
        batch_rows: usize,
    ) -> Result<Self, GpuError> {
        check_row_set(rows, batch_rows).map_err(refusal)?;
        Self::upload(rows, batch_rows, &mut |_, host| {
            input.stage(stream, area, host)
        })
    }

    /// Uploads a checked set with `up` (a private closure of this type's constructors); waits
    /// for nothing.
    fn upload(rows: &[u32], batch_rows: usize, up: Uploader<'_>) -> Result<Self, GpuError> {
        Ok(Self {
            rows: up(0, rows)?,
            batch_rows,
        })
    }

    /// The number of rows in the set.
    pub fn len(&self) -> usize {
        self.rows.len()
    }

    /// True when the set is empty.
    pub fn is_empty(&self) -> bool {
        self.rows.is_empty()
    }

    /// The rows of the launch the set was checked against.
    pub fn batch_rows(&self) -> usize {
        self.batch_rows
    }

    /// The row indices, on the device.
    pub fn rows(&self) -> &DeviceBuffer<u32> {
        &self.rows
    }
}

fn refusal(detail: String) -> GpuError {
    GpuError::KernelLaunch {
        kernel: "paged attention",
        detail,
    }
}

/// How the checked row types upload their fields: given a field's index and its values, a
/// buffer holding exactly those values. Only the types' own constructors make one (a fresh
/// allocation, an [`UploadBuffer`], which never overwrites a live upload, or a [`FixedInput`],
/// which refuses to while a view of its last values is alive), so the values a type checked on
/// the host are the values its kernels read.
pub(crate) type Uploader<'a> =
    &'a mut dyn FnMut(usize, &[u32]) -> Result<DeviceBuffer<u32>, GpuError>;

/// `host` in a fresh device allocation, the copy waited for.
pub(crate) fn fresh(stream: &CudaStream, host: &[u32]) -> Result<DeviceBuffer<u32>, GpuError> {
    torclm_gpu::alloc::from_host(stream, host)
}

/// `value` once the work queued on `stream` has run: the copies of the constructors that wait
/// (the GB10 copy rule before 0.5.0's staging; kept for checks and tests).
pub(crate) fn waited<T>(stream: &CudaStream, value: T, what: &'static str) -> Result<T, GpuError> {
    stream.synchronize().map_err(GpuError::driver(what))?;
    Ok(value)
}
