//! The L2 prefetch of a GEMV's own weight rows before its PDL wait (0.5.0 T7).
//!
//! A GEMV launched with programmatic dependent launch starts while the kernel before it finishes,
//! then waits (`griddepcontrol.wait`, [`pdl::wait`](crate::pdl)) before it reads anything. Its
//! weights are not step data: they are written once, when the model loads, and never again for
//! the session. So before its wait, each block may ask the L2 for the start of the weight rows it
//! is about to stream, and the first loads after the wait find them there instead of in memory.
//! The idea is inferrous's prefetch before the wait (see `CREDITS.md`).
//!
//! The prefetch is the bulk tensor prefetch (`cp.async.bulk.prefetch.tensor.2d.L2`), through
//! cuda-oxide's intrinsic: the pinned cuda-oxide has no plain `prefetch.global.L2`, and the
//! kernels take no inline PTX. It needs a tensor map of the weight, [`weight_map`], encoded on the
//! host by the launcher and passed by value in the launch parameters (`#[grid_constant]`): the
//! weight seen as `rows` rows of `row_bytes` bytes, in tiles of [`ROW_BYTES`] bytes of
//! [`ROWS_PER_BLOCK`] rows. Before its wait, thread 0 of block `b` asks for one tile, the first
//! [`ROW_BYTES`] bytes of the block's rows `8 b ..` ([`weight_rows`]).
//!
//! A prefetch returns no data and writes nothing a thread can read, so it cannot read a stale
//! value or change a computed bit; the SASS gate still fails any load above the wait
//! (`torclm-gpu-checks`, `sass`).

use cuda_core::sys;
use cuda_device::thread;
use cuda_device::tma::{TmaDescriptor, cp_async_bulk_prefetch_tensor_2d_l2};
use torclm_gpu::GpuError;

use crate::gemv::ROWS_PER_BLOCK;

/// Bytes of each weight row a block asks the L2 for before its wait: one tile of the map, the
/// most a tile of bytes can hold (256 values a side). It is about what the memory streams in the
/// few microseconds between a kernel's launch and the end of its wait, spread over the blocks
/// that can be resident by then; more would only move later reads earlier.
pub const ROW_BYTES: usize = 256;

/// The tensor map of a weight of `rows` rows of `row_bytes` bytes each, row-major from `address`,
/// read as bytes in tiles of [`ROW_BYTES`] (or the whole row when it is shorter) by
/// [`ROWS_PER_BLOCK`] rows: what [`weight_rows`] prefetches through.
///
/// Refused ([`GpuError::KernelLaunch`] of `kernel`) when the driver refuses the map: an address
/// off a 16-byte boundary, a row length that is zero or not a multiple of 16 bytes, more rows
/// than a map holds (or than an `i32` coordinate). The GEMV launchers check the alignment and
/// the row length first, so a refusal here is a shape past the map's limits.
pub(crate) fn weight_map(
    kernel: &'static str,
    address: u64,
    rows: usize,
    row_bytes: usize,
) -> Result<TmaDescriptor, GpuError> {
    if i32::try_from(rows).is_err() {
        return Err(GpuError::KernelLaunch {
            kernel,
            detail: format!("{rows} weight rows are more than a tensor map's coordinate holds"),
        });
    }
    let (global_dim, global_strides, box_dim) = map_shape(rows, row_bytes);
    let element_strides = [1u32, 1];
    let mut map = std::mem::MaybeUninit::<sys::CUtensorMap>::uninit();
    // SAFETY: every pointer argument points at a live local array of the length the rank (2)
    // asks for (`global_strides` holds rank - 1 entries), and `map` is the driver's output type.
    // The call only encodes a descriptor on the host: it reads no device memory.
    let result = unsafe {
        sys::cuTensorMapEncodeTiled(
            map.as_mut_ptr(),
            sys::CUtensorMapDataType_enum_CU_TENSOR_MAP_DATA_TYPE_UINT8,
            2,
            address as *mut std::ffi::c_void,
            global_dim.as_ptr(),
            global_strides.as_ptr(),
            box_dim.as_ptr(),
            element_strides.as_ptr(),
            sys::CUtensorMapInterleave_enum_CU_TENSOR_MAP_INTERLEAVE_NONE,
            sys::CUtensorMapSwizzle_enum_CU_TENSOR_MAP_SWIZZLE_NONE,
            sys::CUtensorMapL2promotion_enum_CU_TENSOR_MAP_L2_PROMOTION_NONE,
            sys::CUtensorMapFloatOOBfill_enum_CU_TENSOR_MAP_FLOAT_OOB_FILL_NONE,
        )
    };
    if result != sys::cudaError_enum_CUDA_SUCCESS {
        return Err(GpuError::KernelLaunch {
            kernel,
            detail: format!(
                "the weight's tensor map ({rows} rows of {row_bytes} bytes) was refused: {result:?}"
            ),
        });
    }
    const { assert!(size_of::<sys::CUtensorMap>() == size_of::<[u64; 16]>()) };
    // SAFETY: the successful call initialized all 128 bytes of `map`; they are read as the 16
    // words the device type holds (an unaligned read: the two types' alignments differ).
    let words = unsafe { map.as_ptr().cast::<[u64; 16]>().read_unaligned() };
    // SAFETY: the words come from the driver's encoder, above. The map points at the weight,
    // which the caller's borrow keeps alive for the launch, and is only ever prefetched through.
    Ok(unsafe { TmaDescriptor::from_raw_words(words) })
}

/// The map's dimensions, innermost first: the global sizes (bytes of a row, rows), the row
/// stride in bytes, and the tile ([`ROW_BYTES`] or the whole row, by [`ROWS_PER_BLOCK`] rows).
fn map_shape(rows: usize, row_bytes: usize) -> ([u64; 2], [u64; 1], [u32; 2]) {
    (
        [row_bytes as u64, rows as u64],
        [row_bytes as u64],
        [ROW_BYTES.min(row_bytes) as u32, ROWS_PER_BLOCK as u32],
    )
}

/// The prefetch of the [contract](crate::pdl)'s one allowed step before the wait: thread 0 of the
/// block asks the L2 for the first tile of the block's weight rows (`8 b ..` for block `b`, the
/// rows its warps compute). Called by every thread before [`wait`](crate::pdl::wait); a block
/// past the last row asks for a tile outside the map, which the hardware skips.
#[inline(always)]
pub(crate) fn weight_rows(map: &TmaDescriptor) {
    if thread::threadIdx_x() == 0 {
        let first_row = thread::blockIdx_x() as usize * ROWS_PER_BLOCK;
        // SAFETY: `map` is the launch's grid-constant tensor map of this kernel's own weight
        // (`weight_map`), immutable for the session; a prefetch reads nothing into a register
        // and writes no memory a thread can see. `weight_map` refuses more rows than an `i32`
        // holds, so the row coordinate fits one.
        unsafe { cp_async_bulk_prefetch_tensor_2d_l2(map, 0, first_row as i32) };
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_tile_is_the_first_bytes_of_a_blocks_rows() {
        // An 8B model's down projection, BF16: 4,096 rows of 12,288 values (24,576 bytes).
        let (dim, stride, tile) = map_shape(4096, 24_576);
        assert_eq!(dim, [24_576, 4096]);
        assert_eq!(stride, [24_576]);
        assert_eq!(tile, [256, 8]);
        // A row shorter than a tile: the whole row (a multiple of 16 bytes, as the map needs).
        assert_eq!(map_shape(3, 64).2, [64, 8]);
        // The tile's bytes a row are a multiple of 16, the map's rule for its innermost side.
        assert!(ROW_BYTES.is_multiple_of(16) && ROW_BYTES <= 256);
    }
}
