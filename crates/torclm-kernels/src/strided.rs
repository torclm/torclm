//! Rows read out of a wider buffer.
//!
//! A fused projection writes, for each token, several outputs side by side in one row:
//! `[queries | keys | values]` of `(heads + 2 kv_heads) head_dim` values, or `[gate | up]` of
//! `2 intermediate`. The kernels that read one of those outputs take it where it is, as a
//! [`Strided`] view of the row-major buffer: no copy, no other layout. A buffer of plain rows is
//! [`Strided::contiguous`].

/// Rows of `width` values inside a buffer: row `r` starts at value `offset + r * stride`.
/// `stride >= width` is checked by the launchers that take one, so rows never overlap.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct Strided {
    /// The first row's first value.
    pub offset: usize,
    /// Values from one row's start to the next's.
    pub stride: usize,
}

impl Strided {
    /// Rows of `width` values one after the other from the buffer's start.
    pub const fn contiguous(width: usize) -> Self {
        Strided {
            offset: 0,
            stride: width,
        }
    }

    /// Values a buffer must hold for `rows` rows of `width` at this layout: one past the last
    /// row's last value (`offset + (rows - 1) stride + width`), 0 for no rows; `None` when that
    /// overflows.
    pub fn needed(&self, rows: usize, width: usize) -> Option<usize> {
        if rows == 0 {
            return Some(0);
        }
        (rows - 1)
            .checked_mul(self.stride)?
            .checked_add(self.offset)?
            .checked_add(width)
    }

    /// Refuses, as text, a layout whose rows of `width` would overlap (`stride < width`) or
    /// whose rows would run into the next row (`offset % stride + width > stride`: a view
    /// placed past the end of the part of a row it means to read).
    pub fn check(&self, width: usize) -> Result<(), String> {
        if self.stride < width {
            return Err(format!(
                "a stride of {} values is shorter than a row of {width}",
                self.stride
            ));
        }
        if self.offset % self.stride + width > self.stride {
            return Err(format!(
                "a row of {width} values at offset {} runs into the next row of {}",
                self.offset, self.stride
            ));
        }
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn needed_is_one_past_the_last_value() {
        let qkv = 4096 + 2 * 1024;
        // The keys of 3 tokens of a fused q/k/v row: last key value at 2 * 6144 + 4096 + 1023.
        let keys = Strided {
            offset: 4096,
            stride: qkv,
        };
        assert_eq!(keys.needed(3, 1024), Some(2 * qkv + 4096 + 1024));
        assert_eq!(Strided::contiguous(8).needed(5, 8), Some(40));
        assert_eq!(keys.needed(0, 1024), Some(0));
        assert_eq!(keys.needed(usize::MAX, 1024), None);
        assert!(keys.check(1024).is_ok());
        assert!(Strided::contiguous(4).check(5).is_err());
        // The values end a fused row exactly; one value further runs into the next row.
        let values = Strided {
            offset: 5120,
            stride: qkv,
        };
        assert!(values.check(1024).is_ok());
        let past = Strided {
            offset: 5121,
            stride: qkv,
        };
        assert!(
            past.check(1024)
                .unwrap_err()
                .contains("runs into the next row")
        );
    }
}
