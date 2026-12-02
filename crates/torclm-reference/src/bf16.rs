//! BF16 as a rounding of float64: 8 bits of significand, the exponent range of `f32`.

/// `x` rounded to the nearest BF16, ties to even, directly from float64 (never through `f32`,
/// which would round twice). Returned as a float64 holding a BF16 value; overflow gives
/// infinity, NaN and infinities pass through, and the sign of zero is kept.
///
/// Written out rather than taken from the `half` crate: its `from_f64` was measured to round
/// through `f32` (see the test `bf16_round_goes_straight_from_f64`).
pub fn round(x: f64) -> f64 {
    if !x.is_finite() || x == 0.0 {
        return x;
    }
    // Dividing by a power of two is exact, so the tie rule applies to the true value.
    let step = ulp(x);
    let rounded = (x / step).round_ties_even() * step;
    if rounded.abs() >= 2f64.powi(128) {
        return f64::INFINITY.copysign(x);
    }
    // A value that rounds to zero keeps its sign.
    if rounded == 0.0 {
        0.0f64.copysign(x)
    } else {
        rounded
    }
}

/// The BF16 spacing at `|x|`: `2^(e - 7)` for `|x|` in `[2^e, 2^(e+1))`, and `2^-133` (the
/// subnormal spacing) at zero and below `2^-126`.
pub fn ulp(x: f64) -> f64 {
    let min = 2f64.powi(-133);
    let x = x.abs();
    if !x.is_finite() || x < 2f64.powi(-126) {
        return min;
    }
    // The exponent field of a float64, unbiased.
    let exponent = ((x.to_bits() >> 52) & 0x7ff) as i32 - 1023;
    2f64.powi(exponent - 7).max(min)
}

/// True when `x` is exactly a BF16 value (and not NaN).
pub fn is_exact(x: f64) -> bool {
    round(x) == x
}
