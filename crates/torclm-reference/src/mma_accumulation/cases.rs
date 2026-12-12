//! The probe's cases: e4m3 tiles crafted so that every model of the references gives another
//! output somewhere (the unit tests prove it for each pair), plus random tiles.
//!
//! `B`'s eight columns are the same in every crafted case, so each row of `A` meets eight
//! weightings of its terms (`j` is the position along the whole chain's `k`):
//!
//! | Column | `b[c][j]` | What it does to row `r`'s terms |
//! | --- | --- | --- |
//! | 0 | 1 | the terms as `A` holds them |
//! | 1 | 256 at `j = 0`, else 1 | the first term 2^8 times larger than the others |
//! | 2 | 256 at `j = 0`, else 2^-4 | a gap of 12 more bits |
//! | 3 | 256 at `j = 0`, else 2^-9 | a gap of 17 more bits (2^-9: the smallest subnormal) |
//! | 4 | 256 at `j = 0`, else -1 | the others subtracted from a large first term |
//! | 5 | 1.5 | every term with a second significant bit |
//! | 6 | 1 at odd `j`, else 0 | half the terms dropped |
//! | 7 | 1.875 at `j = 0`, else 1.25 | full significands |
//!
//! With `A`'s first term 2^8 and one small term `2^(7 - r)` (the ladder), output `(r, c)` adds a
//! term `g` bits below the largest, `g` from 1 to 33 across the rows and columns 0 to 3: a model
//! that keeps `b` bits keeps that term exactly when `g <= b - 1`, so every kept-bit count shows.
//! FP32 keeps it up to `g = 23`. Many equal small terms after a large one tell rounding per
//! addition from one rounding of the exact sum; cancellations, a large `C`, small terms before the
//! large one and random tiles complete the set. Every value is a multiple of `2^-18` below `2^30`,
//! so the models' float64 sums are exact.

use super::{AccumulationCase, COLS, MMA_K, OUTPUTS, ROWS};
use crate::fp8::e4m3_to_f32;
use crate::fp8_rows::e4m3_rne_satfinite;

/// Small e4m3 values, one per row, from 6 down to 2^-9 (subnormals included), with assorted
/// significands.
const SMALL: [f64; ROWS] = [
    6.0,
    2.0,
    1.25,
    0.5,
    0.4375,
    0.125,
    0.0703125,
    0.03125,
    0.0234375,
    0.0078125,
    0.005859375,
    0.00390625,
    0.001953125,
    0.009765625,
    0.013671875,
    0.9375,
];

/// The e4m3 code nearest `x` (ties to even, saturated).
fn code(x: f64) -> u8 {
    e4m3_rne_satfinite(x as f32)
}

/// `B`'s crafted columns (see the module documentation).
fn column(c: usize, j: usize) -> f64 {
    let head = j == 0;
    match (c, head) {
        (0, _) => 1.0,
        (1..=4, true) => 256.0,
        (1, false) => 1.0,
        (2, false) => 2f64.powi(-4),
        (3, false) => 2f64.powi(-9),
        (4, false) => -1.0,
        (5, _) => 1.5,
        (6, _) => f64::from(u8::from(j % 2 == 1)),
        (7, true) => 1.875,
        _ => 1.25,
    }
}

/// A crafted case: `A` from `a(r, j)` (rounded to e4m3), `B` the crafted columns, `C` from
/// `c(r, col)`.
fn crafted(
    name: &'static str,
    mmas: usize,
    a: impl Fn(usize, usize) -> f64,
    c: impl Fn(usize, usize) -> f32,
) -> AccumulationCase {
    let k = mmas * MMA_K;
    AccumulationCase {
        name,
        mmas,
        a: (0..ROWS * k).map(|i| code(a(i / k, i % k))).collect(),
        b: (0..COLS * k).map(|i| code(column(i / k, i % k))).collect(),
        c: (0..OUTPUTS).map(|i| c(i / COLS, i % COLS)).collect(),
    }
}

fn zero(_: usize, _: usize) -> f32 {
    0.0
}

/// The next splitmix64 output.
fn splitmix(state: &mut u64) -> u64 {
    *state = state.wrapping_add(0x9E37_79B9_7F4A_7C15);
    let mut z = *state;
    z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
    z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
    z ^ (z >> 31)
}

/// A random e4m3 code that is not NaN: every finite value, from ±2^-9 to ±448, and zeros.
fn random_code(state: &mut u64) -> u8 {
    loop {
        let byte = (splitmix(state) & 0xff) as u8;
        if e4m3_to_f32(byte).is_some() {
            return byte;
        }
    }
}

/// A random FP32 value `m · 2^s`, `|m| < 2^24`, `s` from -18 to 0: a multiple of 2^-18 below
/// 2^24, with up to 24 significant bits.
fn random_c(state: &mut u64) -> f32 {
    let m = (splitmix(state) % (1 << 25)) as i64 - (1 << 24);
    let s = (splitmix(state) % 19) as i32 - 18;
    (m as f64 * 2f64.powi(s)) as f32
}

/// A case of random codes in `A` and `B`, and a random `C` when `with_c`.
fn random(name: &'static str, seed: u64, mmas: usize, with_c: bool) -> AccumulationCase {
    let mut state = seed;
    let k = mmas * MMA_K;
    let a = (0..ROWS * k).map(|_| random_code(&mut state)).collect();
    let b = (0..COLS * k).map(|_| random_code(&mut state)).collect();
    let c = (0..OUTPUTS)
        .map(|_| if with_c { random_c(&mut state) } else { 0.0 })
        .collect();
    AccumulationCase {
        name,
        mmas,
        a,
        b,
        c,
    }
}

/// `-1` for every third `j`, else 1.
fn sign(j: usize) -> f64 {
    if j.is_multiple_of(3) { -1.0 } else { 1.0 }
}

/// The probe's cases, in the order the kernel runs them (one block each).
pub fn cases() -> Vec<AccumulationCase> {
    let ladder = |r: usize| 2f64.powi(7 - r as i32);
    vec![
        crafted(
            "ladder: 2^8 and one term 1 to 33 bits below",
            1,
            |r, j| match j {
                0 => 256.0,
                1 => ladder(r),
                _ => 0.0,
            },
            zero,
        ),
        crafted(
            "ladder, the small term negative and with two significant bits",
            1,
            |r, j| match j {
                0 => 256.0,
                1 => -1.5 * ladder(r + 1),
                _ => 0.0,
            },
            zero,
        ),
        crafted(
            "2^8 then 31 equal small terms",
            1,
            |r, j| if j == 0 { 256.0 } else { SMALL[r] },
            zero,
        ),
        crafted(
            "31 equal small terms then 2^8",
            1,
            |r, j| if j == MMA_K - 1 { 256.0 } else { SMALL[r] },
            zero,
        ),
        crafted(
            "2^8 - 2^8 first or last, small terms of both signs",
            1,
            |r, j| {
                let big = if r % 2 == 0 { j < 2 } else { j >= MMA_K - 2 };
                match (big, j % 2) {
                    (true, 0) => 256.0,
                    (true, _) => -256.0,
                    (false, _) => SMALL[(r + j) % ROWS] * sign(j),
                }
            },
            zero,
        ),
        crafted(
            "large C, small terms of both signs",
            1,
            |r, j| SMALL[(r + j) % ROWS] * sign(j),
            |r, c| {
                let i = r * COLS + c;
                let s = if i.is_multiple_of(2) { 1.0 } else { -1.0 };
                (s * 2f64.powi(4 + (i % 14) as i32) * (1.0 + (i % 8) as f64 / 8.0)) as f32
            },
        ),
        crafted(
            "C near 2^24, then ones",
            1,
            |r, j| if j <= r { 1.0 } else { 0.0 },
            |r, c| (16_777_216.0 + 2.0 * (r * COLS + c) as f64) as f32,
        ),
        random("random, one MMA", 0x4b35_0001, 1, false),
        random("random, one MMA, random C", 0x4b35_0002, 1, true),
        crafted(
            "chained: 2^8 in the first MMA, one small term in each of the others",
            4,
            |r, j| match j {
                0 => 256.0,
                33 => ladder(r),
                65 => ladder(r + 1),
                97 => -ladder(r + 2),
                _ => 0.0,
            },
            zero,
        ),
        crafted(
            "chained: small terms in three MMAs, 2^8 in the last",
            4,
            |r, j| {
                if j == 3 * MMA_K {
                    256.0
                } else {
                    SMALL[r] * sign(j)
                }
            },
            zero,
        ),
        crafted(
            "chained: 2^8 in the first MMA, -2^8 in the second, small terms after",
            4,
            |r, j| match j {
                0 => 256.0,
                32 => -256.0,
                _ if j >= 2 * MMA_K => SMALL[r],
                _ => 0.0,
            },
            zero,
        ),
        random("random, four chained MMAs", 0x4b35_0003, 4, false),
        random("random, four chained MMAs, random C", 0x4b35_0004, 4, true),
    ]
}

/// The exact-input case: four chained MMAs of integers, `A` and `B` in `[-3, 3]`, `C` in
/// `[-16, 16]`. Every sum is an integer of magnitude at most `16 + 128 · 9 = 1,168 < 2^11`, so
/// every model that keeps 11 bits or more gives the exact result, and the probe must too, with a
/// bound of zero.
pub fn exact_case() -> AccumulationCase {
    let mut state = 0x4b35_00e0u64;
    let mut int = |max: u64| (splitmix(&mut state) % (2 * max + 1)) as f64 - max as f64;
    let k = 4 * MMA_K;
    let a = (0..ROWS * k).map(|_| code(int(3))).collect();
    let b = (0..COLS * k).map(|_| code(int(3))).collect();
    let c = (0..OUTPUTS).map(|_| int(16) as f32).collect();
    AccumulationCase {
        name: "exact: integers, four chained MMAs",
        mmas: 4,
        a,
        b,
        c,
    }
}
