//! The one 16-bit BF16 element type, the same bits on the host and in kernels.

use cuda_core::DeviceCopy;

/// A BF16 value: the upper 16 bits of an `f32`. `repr(transparent)` over `u16`, so a buffer of
/// them is exactly the checkpoint's bytes. cuda-device has no BF16 element type that exists on
/// the host (its `bf16` module carries values as `u16` bit patterns), hence this wrapper.
#[derive(Clone, Copy, PartialEq, Eq, Default, Debug)]
#[repr(transparent)]
pub struct Bf16(u16);

impl Bf16 {
    /// The value with these bits.
    pub const fn from_bits(bits: u16) -> Self {
        Self(bits)
    }

    /// The bits.
    pub const fn to_bits(self) -> u16 {
        self.0
    }

    /// The value as an `f32` (exact: BF16 is the upper half of an `f32`).
    pub fn to_f32(self) -> f32 {
        f32::from_bits(u32::from(self.0) << 16)
    }
}

// SAFETY: `Bf16` is `repr(transparent)` over `u16`: plain `Copy` data with no padding, no
// pointers, and every bit pattern a valid value.
unsafe impl DeviceCopy for Bf16 {}

// SAFETY: `repr(transparent)` over `u16`: all-zero bits are a valid value (positive zero).
unsafe impl bytemuck::Zeroable for Bf16 {}

// SAFETY: `repr(transparent)` over `u16`, which is `Pod`: `Copy`, `'static`, no padding, and every
// bit pattern a valid value.
unsafe impl bytemuck::Pod for Bf16 {}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn bits_round_trip_and_widen_exactly() {
        assert_eq!(Bf16::from_bits(0x3f80).to_bits(), 0x3f80);
        assert_eq!(Bf16::from_bits(0x3f80).to_f32(), 1.0);
        assert_eq!(Bf16::from_bits(0xc040).to_f32(), -3.0);
        assert_eq!(size_of::<Bf16>(), 2);
        assert_eq!(align_of::<Bf16>(), 2);
    }
}
