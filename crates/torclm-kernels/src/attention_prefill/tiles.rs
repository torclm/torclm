//! The prompt rows of a launch cut into the tiles the prefill kernel takes: at most
//! [`ROW_TILE`](super::ROW_TILE) consecutive entries of the row set, all of one sequence, so a
//! tile never crosses from one request into another.

use cuda_core::{CudaStream, DeviceBuffer};
use torclm_gpu::{FixedInput, GpuError, StagingArea, UploadBuffer};

use super::ROW_TILE;
use crate::paged::{RowSet, Uploader, check_row_set, fresh, waited};

/// The tiles of `rows` (entries of a row set; `seq[r]` the sequence of launch row `r`), as
/// `(first entry, entries)` pairs, flattened: a new tile starts at the first entry, at an entry
/// whose sequence is not the previous entry's, and after [`ROW_TILE`] entries. Assumes every
/// entry is below `seq.len()` (checked by [`PrefillRows::new`] first).
pub fn plan_tiles(rows: &[u32], seq: &[u32]) -> Vec<u32> {
    let mut tiles: Vec<u32> = Vec::new();
    for (entry, &row) in rows.iter().enumerate() {
        let sequence = seq[row as usize];
        let continues = match tiles.rchunks_exact(2).next() {
            Some(&[first, count]) => {
                count < ROW_TILE as u32 && seq[rows[first as usize] as usize] == sequence
            }
            _ => false,
        };
        if continues {
            let last = tiles.len() - 1;
            tiles[last] += 1;
        } else {
            tiles.extend([entry as u32, 1]);
        }
    }
    tiles
}

/// The prompt rows of a launch: a [`RowSet`] and its tiles ([`plan_tiles`]), uploaded.
pub struct PrefillRows {
    set: RowSet,
    tiles: DeviceBuffer<u32>,
    tile_count: usize,
}

impl PrefillRows {
    /// Checks `rows` as a row set of a launch of `seq.len()` rows (distinct, each a row of the
    /// launch), plans its tiles by the rows' sequences `seq`, and uploads both, waiting for the
    /// copies (the GB10 copy rule). Refused with [`GpuError::KernelLaunch`] naming the entry.
    pub fn new(stream: &CudaStream, rows: &[u32], seq: &[u32]) -> Result<Self, GpuError> {
        Self::check(rows, seq)?;
        let set = RowSet::new(stream, rows, seq.len())?;
        let up = &mut |_: usize, host: &[u32]| fresh(stream, host);
        let uploaded = Self::upload(set, rows, seq, up)?;
        waited(stream, uploaded, "waiting for prefill tiles")
    }

    /// [`new`](Self::new), uploading into `buffers` (the rows, then the tiles) instead of fresh
    /// allocations. The same checks.
    pub fn new_in(
        stream: &CudaStream,
        buffers: &mut [UploadBuffer<u32>; 2],
        rows: &[u32],
        seq: &[u32],
    ) -> Result<Self, GpuError> {
        Self::check(rows, seq)?;
        let [set_buffer, tiles_buffer] = buffers;
        let set = RowSet::new_in(stream, set_buffer, rows, seq.len())?;
        let uploaded = Self::upload(set, rows, seq, &mut |_, host| {
            tiles_buffer.upload(stream, host)
        })?;
        waited(stream, uploaded, "waiting for prefill tiles")
    }

    /// The same checks as [`new`](Self::new), then the rows and the tiles staged into `inputs`
    /// (the rows, then the tiles) through `area` ([`FixedInput::stage`]): queued on `stream`,
    /// **not waited for**.
    pub fn staged(
        stream: &CudaStream,
        inputs: (&mut FixedInput<u32>, &mut FixedInput<u32>),
        area: &mut StagingArea<'_>,
        rows: &[u32],
        seq: &[u32],
    ) -> Result<Self, GpuError> {
        Self::check(rows, seq)?;
        let (set_input, tiles_input) = inputs;
        let set = RowSet::staged(stream, set_input, area, rows, seq.len())?;
        Self::upload(set, rows, seq, &mut |_, host| {
            tiles_input.stage(stream, area, host)
        })
    }

    fn check(rows: &[u32], seq: &[u32]) -> Result<(), GpuError> {
        check_row_set(rows, seq.len()).map_err(|detail| GpuError::KernelLaunch {
            kernel: "attention_prefill_tiled",
            detail,
        })
    }

    /// Plans the tiles of a checked, uploaded set and uploads them with `up` (a private closure
    /// of this type's constructors); waits for nothing.
    fn upload(set: RowSet, rows: &[u32], seq: &[u32], up: Uploader<'_>) -> Result<Self, GpuError> {
        let tiles = plan_tiles(rows, seq);
        Ok(Self {
            set,
            tile_count: tiles.len() / 2,
            tiles: up(0, &tiles)?,
        })
    }

    /// The rows.
    pub fn set(&self) -> &RowSet {
        &self.set
    }

    /// The number of rows.
    pub fn len(&self) -> usize {
        self.set.len()
    }

    /// True when there are no rows.
    pub fn is_empty(&self) -> bool {
        self.set.is_empty()
    }

    /// The number of tiles.
    pub fn tile_count(&self) -> usize {
        self.tile_count
    }

    /// The tiles, `(first entry, entries)` pairs, on the device.
    pub fn tiles(&self) -> &DeviceBuffer<u32> {
        &self.tiles
    }
}
