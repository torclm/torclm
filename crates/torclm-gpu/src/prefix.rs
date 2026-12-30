//! The first values of a device buffer as a buffer of exactly that length.
//!
//! The launchers take `&DeviceBuffer<T>` (or `&mut` for an output) and read its length as part of
//! their contract: a launch whose scale buffer must hold exactly `m · k / 128` values refuses a
//! longer one, so a buffer sized once for the largest step cannot be passed whole to a smaller
//! one. [`prefix`] and [`prefix_mut`] give its first `len` values as a `DeviceBuffer<T>` of exactly
//! `len` that shares the allocation (cuda-core's storage views, as [`Arena::view_as`] and
//! [`UploadBuffer`] make them): no copy, no second owner, and dropping the view frees nothing.
//!
//! [`Arena::view_as`]: crate::Arena::view_as
//! [`UploadBuffer`]: crate::UploadBuffer

use std::marker::PhantomData;
use std::ops::{Deref, DerefMut};

use bytemuck::AnyBitPattern;
use cuda_core::{DeviceBuffer, DeviceCopy};

use crate::GpuError;

/// The first values of a buffer, read-only: made by [`prefix`]; it borrows the buffer.
pub struct Prefix<'a, T: DeviceCopy> {
    buffer: DeviceBuffer<T>,
    _parent: PhantomData<&'a DeviceBuffer<T>>,
}

impl<T: DeviceCopy> Deref for Prefix<'_, T> {
    type Target = DeviceBuffer<T>;

    fn deref(&self) -> &DeviceBuffer<T> {
        &self.buffer
    }
}

/// The first values of a buffer, to write: made by [`prefix_mut`]; it borrows the buffer
/// mutably, so nothing else reads or writes the buffer while it is alive.
pub struct PrefixMut<'a, T: DeviceCopy> {
    buffer: DeviceBuffer<T>,
    _parent: PhantomData<&'a mut DeviceBuffer<T>>,
}

impl<T: DeviceCopy> Deref for PrefixMut<'_, T> {
    type Target = DeviceBuffer<T>;

    fn deref(&self) -> &DeviceBuffer<T> {
        &self.buffer
    }
}

impl<T: DeviceCopy> DerefMut for PrefixMut<'_, T> {
    fn deref_mut(&mut self) -> &mut DeviceBuffer<T> {
        &mut self.buffer
    }
}

/// The view of the `len` values of `buffer` from `start`, or the refusal when it holds fewer.
fn view<T: DeviceCopy + AnyBitPattern>(
    buffer: &DeviceBuffer<T>,
    start: usize,
    len: usize,
) -> Result<DeviceBuffer<T>, GpuError> {
    if start.checked_add(len).is_none_or(|end| end > buffer.len()) {
        return Err(GpuError::KernelLaunch {
            kernel: "prefix",
            detail: format!(
                "{len} values from {start} of a buffer of {} were asked for",
                buffer.len()
            ),
        });
    }
    let driver = || GpuError::driver("viewing part of a buffer");
    // `start + len <= buffer.len()`, whose bytes fit `usize` (it was allocated).
    let storage = buffer
        .storage()
        .slice_bytes(start * size_of::<T>(), len * size_of::<T>())
        .map_err(driver())?;
    // SAFETY: the contract of `from_storage_copy` (that of `from_storage`, plus `T: DeviceCopy`
    // for no interior mutability), point by point.
    // - Initialization and validity: `T: AnyBitPattern` makes every byte pattern of the
    //   allocation a valid `T`, written or not, so a read yields an arbitrary but valid value,
    //   never undefined behaviour.
    // - Validity across aliases: the only handles are `buffer` and its views, all typed `T`.
    // - `storage` is `len · size_of::<T>()` bytes of `buffer`'s allocation from value `start`
    //   (`slice_bytes` checks the range), `len` values of `T` at a whole number of values from
    //   where `buffer` starts, so aligned for `T` (the constructor checks both again).
    // - Raw accesses obey the access-exclusion contract: the view shares the allocation's access
    //   tracker, so a launch through it is ordered with any other cuda-core access to the buffer.
    // Ownership: the view holds a reference-counted handle to the allocation, so dropping it frees
    // nothing; the allocation is freed once, when its last handle is gone. A handle moved out of
    // a `PrefixMut` (by `std::mem::swap`) can outlive the borrow: that delays the free and
    // aliases the bytes, both safe for device memory read and written only through tracked
    // launches and copies.
    unsafe { DeviceBuffer::<T>::from_storage_copy(storage, len) }.map_err(driver())
}

/// The first `len` values of `buffer`, as a buffer of exactly `len` values sharing its memory,
/// to pass to a launcher that reads the length. Refused when `buffer` holds fewer than `len`.
pub fn prefix<T: DeviceCopy + AnyBitPattern>(
    buffer: &DeviceBuffer<T>,
    len: usize,
) -> Result<Prefix<'_, T>, GpuError> {
    Ok(Prefix {
        buffer: view(buffer, 0, len)?,
        _parent: PhantomData,
    })
}

/// [`prefix`], to write through: a launcher's output of exactly `len` values that lands in the
/// first `len` values of `buffer`.
pub fn prefix_mut<T: DeviceCopy + AnyBitPattern>(
    buffer: &mut DeviceBuffer<T>,
    len: usize,
) -> Result<PrefixMut<'_, T>, GpuError> {
    Ok(PrefixMut {
        buffer: view(buffer, 0, len)?,
        _parent: PhantomData,
    })
}

/// The `len` values of `buffer` from value `start`, as a buffer of exactly `len` values sharing
/// its memory (as [`prefix`]): a launcher's input that is a later part of a buffer. Refused when
/// `buffer` holds fewer than `start + len`. The kernels' vector loads need the view aligned as
/// the buffer is: a caller keeps `start · size_of::<T>()` a multiple of 16.
pub fn range<T: DeviceCopy + AnyBitPattern>(
    buffer: &DeviceBuffer<T>,
    start: usize,
    len: usize,
) -> Result<Prefix<'_, T>, GpuError> {
    Ok(Prefix {
        buffer: view(buffer, start, len)?,
        _parent: PhantomData,
    })
}

/// [`range`], to write through: a launcher's output that lands in `len` values of `buffer` from
/// value `start` (one plane of a buffer of several, 0.7.0's EAGLE-3 rows).
pub fn range_mut<T: DeviceCopy + AnyBitPattern>(
    buffer: &mut DeviceBuffer<T>,
    start: usize,
    len: usize,
) -> Result<PrefixMut<'_, T>, GpuError> {
    Ok(PrefixMut {
        buffer: view(buffer, start, len)?,
        _parent: PhantomData,
    })
}

/// The whole of `buffer` seen as values of `U` (0.8.0 W5: a `u32` id table read by the BF16 row
/// gather as pairs of BF16 words, which it copies bit for bit), sharing its memory as [`prefix`]
/// does. Refused when its bytes are not a whole number of `U`, or its address is not aligned
/// for `U`.
pub fn cast<T: DeviceCopy + AnyBitPattern, U: DeviceCopy + AnyBitPattern>(
    buffer: &DeviceBuffer<T>,
) -> Result<Prefix<'_, U>, GpuError> {
    Ok(Prefix {
        buffer: view_as(buffer)?,
        _parent: PhantomData,
    })
}

/// [`cast`], to write through.
pub fn cast_mut<T: DeviceCopy + AnyBitPattern, U: DeviceCopy + AnyBitPattern>(
    buffer: &mut DeviceBuffer<T>,
) -> Result<PrefixMut<'_, U>, GpuError> {
    Ok(PrefixMut {
        buffer: view_as(buffer)?,
        _parent: PhantomData,
    })
}

/// The whole of `buffer` as values of `U`, or the refusal.
fn view_as<T: DeviceCopy + AnyBitPattern, U: DeviceCopy + AnyBitPattern>(
    buffer: &DeviceBuffer<T>,
) -> Result<DeviceBuffer<U>, GpuError> {
    let bytes = buffer.num_bytes();
    let elem = size_of::<U>();
    if elem == 0
        || !bytes.is_multiple_of(elem)
        || !buffer.cu_deviceptr().is_multiple_of(align_of::<U>() as u64)
    {
        return Err(GpuError::KernelLaunch {
            kernel: "cast",
            detail: format!(
                "a buffer of {bytes} bytes at {:#x} is not a whole number of {elem}-byte values",
                buffer.cu_deviceptr()
            ),
        });
    }
    let driver = || GpuError::driver("viewing a buffer as another type");
    let storage = buffer.storage().slice_bytes(0, bytes).map_err(driver())?;
    // SAFETY: the contract of `from_storage_copy`, point by point.
    // - Initialization and validity: `U: AnyBitPattern` makes every byte pattern a valid `U`.
    // - Validity across aliases: `buffer`'s values stay valid whatever a write through the view
    //   leaves, because `T: AnyBitPattern` too.
    // - `storage` is the whole allocation of `buffer`, `bytes / elem` values of `U`, at an address
    //   aligned for `U` (checked above; the constructor checks both again).
    // - Raw accesses obey the access-exclusion contract: the view shares the allocation's access
    //   tracker, so launches through either handle are ordered as for one buffer.
    // Ownership: a reference-counted handle, as in `view`; dropping it frees nothing.
    unsafe { DeviceBuffer::<U>::from_storage_copy(storage, bytes / elem) }.map_err(driver())
}
