//! The step's batch on the device: what [`Workspace::upload_batch`](crate::Workspace::upload_batch)
//! uploads and the blocks read.

use cuda_core::DeviceBuffer;
use torclm_gpu::{Gpu, GpuError};
use torclm_kernels::rope::RopePositions;

use crate::{ModelError, Row};

/// The step's batch on the device: token ids and positions, one per row, uploaded together.
/// Validated by [`Workspace::upload_batch`](crate::Workspace::upload_batch) (the only way to
/// make one), so the ids, the positions and the validated RoPE positions always describe the
/// same rows.
pub struct DeviceBatch {
    ids: DeviceBuffer<u32>,
    positions: DeviceBuffer<u32>,
    rope_positions: Option<RopePositions>,
    rows: usize,
}

impl DeviceBatch {
    /// No rows: what a workspace holds before its first upload. A step cannot pass the blocks'
    /// row checks with it.
    pub(crate) fn empty(gpu: &Gpu) -> Result<DeviceBatch, ModelError> {
        let words = || {
            DeviceBuffer::<u32>::zeroed(gpu.stream(), 0)
                .map_err(GpuError::driver("allocating the workspace"))
        };
        Ok(DeviceBatch {
            ids: words()?,
            positions: words()?,
            rope_positions: None,
            rows: 0,
        })
    }

    /// Uploads `rows`, already checked against `capacity` and the vocabulary, and waits for the
    /// copies (the GB10 copy rule).
    pub(crate) fn upload(
        gpu: &Gpu,
        rows: &[Row],
        capacity: usize,
    ) -> Result<DeviceBatch, ModelError> {
        let ids: Vec<u32> = rows.iter().map(|r| r.token).collect();
        let positions: Vec<u32> = rows.iter().map(|r| r.position).collect();
        let upload = |host: &[u32]| {
            DeviceBuffer::from_host(gpu.stream(), host)
                .map_err(GpuError::driver("uploading the batch"))
        };
        // RopePositions refuses a position twice, the last guard before cache writes.
        let rope_positions = RopePositions::new(gpu.stream(), &positions, capacity)?;
        let (ids, positions) = (upload(&ids)?, upload(&positions)?);
        gpu.stream()
            .synchronize()
            .map_err(GpuError::driver("waiting for the batch"))?;
        Ok(DeviceBatch {
            ids,
            positions,
            rope_positions: Some(rope_positions),
            rows: rows.len(),
        })
    }

    /// The token ids, one per row.
    pub fn ids(&self) -> &DeviceBuffer<u32> {
        &self.ids
    }

    /// The positions, one per row (the ones `rope_positions` validated).
    pub fn positions(&self) -> &DeviceBuffer<u32> {
        &self.positions
    }

    /// Rows of the uploaded batch (zero before the first upload).
    pub fn rows(&self) -> usize {
        self.rows
    }

    /// The validated positions, for the RoPE launch.
    pub fn rope_positions(&self) -> Result<&RopePositions, ModelError> {
        self.rope_positions.as_ref().ok_or(ModelError::Shape {
            block: "workspace",
            detail: "no batch has been uploaded".to_string(),
        })
    }
}
