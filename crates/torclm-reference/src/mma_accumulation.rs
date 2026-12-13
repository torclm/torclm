//! How an FP8 tensor-core MMA accumulates, on the CPU: the models the 0.4.0 W8A8 references
//! choose from, and the classification of what the GPU returned for the probe's cases (0.4.0
//! K5a, `mma_probe_fp8_accumulation`).
//!
//! One `mma.sync.aligned.m16n8k32.row.col.f32.e4m3.e4m3.f32` computes, for each of its `16 x 8`
//! outputs, `D = C + the sum of 32 products`. Each product of two e4m3 values is exact in FP32;
//! how the 33 terms are added is not documented. The models are `oracle/w8a8.py`'s, which takes
//! the probe's answer by name (`--mma-accumulation`, [`Accumulation::oracle_name`]):
//!
//! - `wider`: `D = rn32(C + the exact sum)`, one rounding to nearest (ties to even) per MMA.
//! - `fp32-rn`: the products added to `C` one at a time, in `k` order, each sum rounded to
//!   nearest FP32.
//! - `narrower:<b>`: the 33 terms (`C` and the products) truncated toward zero to multiples of
//!   `2^(e + 1 - b)`, `2^e <= |largest term| < 2^(e + 1)`, summed exactly, the sum rounded to
//!   nearest FP32.
//! - `truncated:<b>`: the 33 terms aligned to the largest *exponent* among `C`'s and the
//!   products', a product's exponent being the sum of its operands'
//!   (`floor(log2 |a|) + floor(log2 |b|)`, one less than the product's own when the significands
//!   multiply to 2 or more); each term truncated toward zero to multiples of `2^(E + 1 - b)`, `E`
//!   that largest exponent; summed exactly; the sum truncated (toward zero) to FP32. The GB10
//!   does this with `b = 26` (0.4.0 K5a).
//!
//! MMAs chained through `C` pass each `D` on as the next `C`, under every model: that is what the
//! hardware does with `C`, which the probe tests. (How a kernel *uses* the answer is another
//! matter: under `narrower`, `w8a8.py` and the W8A8 kernel start each MMA from zero and add the
//! results in FP32 on the CUDA cores.)
//!
//! [`cases`] are crafted e4m3 tiles, one MMA or four chained, that tell every model from every
//! other ([`classify`] must find exactly one); [`classify`] names the model that explains every
//! output bit for bit. When none does, [`diagnose`] tries a wider family (the products added in
//! blocks, up to 40 kept bits, either alignment, the sum rounded or truncated), for the report:
//! the references are not bent to fit. (That is how `truncated` was found: on the GB10 the first
//! three models missed, and exactly one model of the family fitted.)

mod cases;

use std::fmt;
use std::ops::RangeInclusive;

pub use cases::{cases, exact_case};

use crate::fp8::e4m3_to_f32;

/// Rows of an MMA's output tile.
pub const ROWS: usize = 16;
/// Columns of an MMA's output tile.
pub const COLS: usize = 8;
/// Values of `k` one MMA multiplies.
pub const MMA_K: usize = 32;
/// Outputs of one tile, row-major (`r * COLS + c`).
pub const OUTPUTS: usize = ROWS * COLS;
/// The kept bits `narrower` takes (`w8a8.parse_accumulation`: 1 to 23).
pub const NARROWER_BITS: RangeInclusive<u32> = 1..=23;
/// The bits `truncated` takes (`w8a8.parse_accumulation`: 1 to 32).
pub const TRUNCATED_BITS: RangeInclusive<u32> = 1..=32;

/// How one FP8 MMA adds its terms: the models of the module documentation.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Accumulation {
    /// `fp32-rn`: one FP32 rounding to nearest per product, in `k` order.
    Fp32Rn,
    /// `wider`: the exact sum, one rounding to nearest per MMA.
    Wider,
    /// `narrower:<kept_bits>`: terms truncated to `kept_bits` below the largest term's leading bit
    /// (that bit counted), summed exactly, rounded to nearest.
    Narrower {
        /// Bits kept, the leading one included.
        kept_bits: u32,
    },
    /// `truncated:<bits>`: terms truncated to `bits` below the largest operand exponent sum's
    /// leading bit, summed exactly, the sum truncated to FP32.
    Truncated {
        /// Bits kept below the alignment, its leading one included.
        bits: u32,
    },
}

impl Accumulation {
    /// Every model the references take: `wider`, `fp32-rn`, `narrower` at each of
    /// [`NARROWER_BITS`], then `truncated` at each of [`TRUNCATED_BITS`].
    pub fn candidates() -> Vec<Self> {
        [Self::Wider, Self::Fp32Rn]
            .into_iter()
            .chain(NARROWER_BITS.map(|kept_bits| Self::Narrower { kept_bits }))
            .chain(TRUNCATED_BITS.map(|bits| Self::Truncated { bits }))
            .collect()
    }

    /// The name `oracle/generate.py --mma-accumulation` takes: `wider`, `fp32-rn`,
    /// `narrower:<kept_bits>` or `truncated:<bits>`.
    pub fn oracle_name(self) -> String {
        match self {
            Self::Wider => "wider".to_string(),
            Self::Fp32Rn => "fp32-rn".to_string(),
            Self::Narrower { kept_bits } => format!("narrower:{kept_bits}"),
            Self::Truncated { bits } => format!("truncated:{bits}"),
        }
    }

    /// One FP8 MMA under this model, for one output: `c` plus the products of the e4m3 codes
    /// `a[j] · b[j]` (the same number of each, [`MMA_K`] for a whole MMA), in `k` order. This is
    /// what [`AccumulationCase::predict`] computes for each MMA of a chain, and what the W8A8
    /// reference ([`crate::w8a8`]) computes for each of a block's four MMAs.
    ///
    /// # Panics
    /// If a code is a NaN code (`0x7f`, `0xff`), if `a` and `b` differ in length or hold more than
    /// [`MMA_K`] codes, or (for the aligned models) if `c` is not a multiple of `2^-18` below
    /// `2^30` (see `exact_sum`): the callers check their codes first, and every `C` of a chain
    /// from zero is such a multiple.
    pub fn mma(self, c: f32, a: &[u8], b: &[u8]) -> f32 {
        assert!(
            a.len() == b.len() && a.len() <= MMA_K,
            "an MMA of {} and {} codes",
            a.len(),
            b.len()
        );
        let mut products = [Product::ZERO; MMA_K];
        for (slot, (&x, &y)) in products.iter_mut().zip(a.iter().zip(b)) {
            *slot = Product::of(value(x), value(y));
        }
        self.model().mma(c, &products[..a.len()])
    }

    fn model(self) -> Model {
        match self {
            Self::Fp32Rn => Model::Sequential,
            Self::Wider => Model::Aligned {
                block: MMA_K,
                kept: None,
                truncate: false,
                by_operands: false,
            },
            Self::Narrower { kept_bits } => Model::Aligned {
                block: MMA_K,
                kept: Some(kept_bits),
                truncate: false,
                by_operands: false,
            },
            Self::Truncated { bits } => Model::Aligned {
                block: MMA_K,
                kept: Some(bits),
                truncate: true,
                by_operands: true,
            },
        }
    }
}

impl fmt::Display for Accumulation {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(&self.oracle_name())
    }
}

/// The arithmetic of one MMA, general enough for [`diagnose`]; the references' models are the
/// cases `Sequential`, and `Aligned` with blocks of 32 rounded to nearest.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum Model {
    /// Each product added to the accumulator and rounded to nearest FP32, in `k` order.
    Sequential,
    /// The products taken `block` at a time, in `k` order; each block's terms (the accumulator
    /// and the products) truncated toward zero to `kept` bits below the largest leading bit
    /// (exact when `None`), summed exactly, and the sum rounded to FP32: to nearest, or toward
    /// zero when `truncate`. The leading bit is the largest term's, or with `by_operands` the
    /// largest *exponent* among the accumulator's and the products', a product's exponent being
    /// the sum of its two operands' (`floor(log2 |a|) + floor(log2 |b|)`, one less than the
    /// product's own when the significands multiply to 2 or more): what a multiplier that aligns
    /// before it normalises sees.
    Aligned {
        block: usize,
        kept: Option<u32>,
        truncate: bool,
        by_operands: bool,
    },
}

impl Model {
    fn name(self) -> String {
        match self {
            Self::Sequential => "fp32-rn".to_string(),
            Self::Aligned {
                block,
                kept,
                truncate,
                by_operands,
            } => format!(
                "the products {block} at a time with the accumulator, {}{}, the sum {}",
                kept.map_or("exact".to_string(), |b| format!("{b} bits kept")),
                if by_operands && kept.is_some() {
                    " below the largest operand exponent sum"
                } else {
                    ""
                },
                if truncate {
                    "truncated"
                } else {
                    "rounded to nearest"
                }
            ),
        }
    }

    /// One MMA's output: `c` plus the exact `products` (each with its operands' exponent sum).
    fn mma(self, c: f32, products: &[Product]) -> f32 {
        match self {
            Self::Sequential => products.iter().fold(c, |d, p| d + p.value as f32),
            Self::Aligned {
                block,
                kept,
                truncate,
                by_operands,
            } => products.chunks(block).fold(c, |d, part| {
                let d = f64::from(d);
                // On the stack: a block holds at most MMA_K products (W8A8 calls this per MMA).
                let mut buffer = [0.0f64; MMA_K + 1];
                buffer[0] = d;
                for (slot, p) in buffer[1..].iter_mut().zip(part) {
                    *slot = p.value;
                }
                let terms = &mut buffer[..=part.len()];
                let sum = match kept {
                    None => exact_sum(terms),
                    Some(bits) => {
                        let lead = if by_operands {
                            part.iter()
                                .filter(|p| p.value != 0.0)
                                .map(|p| p.exponents)
                                .chain((d != 0.0).then(|| exponent(d)))
                                .max()
                        } else {
                            terms
                                .iter()
                                .filter(|t| **t != 0.0)
                                .map(|t| exponent(*t))
                                .max()
                        };
                        match lead {
                            None => 0.0,
                            Some(e) => {
                                align(terms, e, bits);
                                exact_sum(terms)
                            }
                        }
                    }
                };
                if truncate {
                    f32_toward_zero(sum)
                } else {
                    sum as f32
                }
            }),
        }
    }
}

/// `floor(log2 |x|)` of a non-zero value of the cases: normal in float64 (at least 2^-18 in
/// magnitude), so the exponent field gives it exactly.
fn exponent(x: f64) -> i32 {
    ((x.to_bits() >> 52) & 0x7ff) as i32 - 1023
}

/// The terms truncated toward zero to multiples of `2^(e + 1 - bits)`, in place, `e` the leading
/// exponent (a power of two: every division and product here is exact).
fn align(terms: &mut [f64], e: i32, bits: u32) {
    let quantum = 2f64.powi(e + 1 - bits as i32);
    for t in terms {
        *t = (*t / quantum).trunc() * quantum;
    }
}

/// The sum of `terms`, which must be exact in float64 (the cases keep every value a multiple of
/// `2^-18` below `2^30`, so it always is).
///
/// # Panics
/// If an addition rounds (TwoSum's error is not zero): a case outside that range.
fn exact_sum(terms: &[f64]) -> f64 {
    terms.iter().fold(0.0, |s, &t| {
        let sum = s + t;
        let back = sum - s;
        let error = (s - (sum - back)) + (t - back);
        assert!(error == 0.0, "an inexact float64 sum: {s} + {t}");
        sum
    })
}

/// `x` rounded to FP32 toward zero.
fn f32_toward_zero(x: f64) -> f32 {
    let r = x as f32;
    if f64::from(r).abs() > x.abs() {
        f32::from_bits(r.to_bits() - 1)
    } else {
        r
    }
}

/// One probe case: `mmas` MMAs of `16 x 8 x 32` chained through `C`, from the starting `c`.
#[derive(Debug, Clone, PartialEq)]
pub struct AccumulationCase {
    /// What the case shows.
    pub name: &'static str,
    /// MMAs chained through `C`.
    pub mmas: usize,
    /// `A`, `16 x (32 mmas)` e4m3 codes, row-major (`k` contiguous); never a NaN code.
    pub a: Vec<u8>,
    /// `B`, `8 x (32 mmas)` e4m3 codes stored `[n][k]`, row-major; never a NaN code.
    pub b: Vec<u8>,
    /// The first `C`, [`OUTPUTS`] FP32 values row-major, each a multiple of `2^-18` below `2^30`.
    pub c: Vec<f32>,
}

impl AccumulationCase {
    /// `k` of the whole chain: `32 mmas`.
    pub fn k(&self) -> usize {
        self.mmas * MMA_K
    }

    /// The case's [`OUTPUTS`] values under `model`, row-major.
    pub fn predict(&self, model: Accumulation) -> Vec<f32> {
        self.predict_with(model.model())
    }

    /// The exact sums (`C` plus every product of the chain), row-major, as float64, and the
    /// same with only the first `mmas` MMAs, or without `C`: what a correct probe returns on
    /// [`exact_case`], and what its planted faults do.
    pub fn exact(&self, mmas: usize, with_c: bool) -> Vec<f64> {
        (0..OUTPUTS)
            .map(|i| {
                let c = if with_c { f64::from(self.c[i]) } else { 0.0 };
                let products = self.products(i / COLS, i % COLS);
                let values: Vec<f64> = products[..mmas * MMA_K].iter().map(|p| p.value).collect();
                exact_sum(&[c, exact_sum(&values)])
            })
            .collect()
    }

    fn predict_with(&self, model: Model) -> Vec<f32> {
        (0..OUTPUTS)
            .map(|i| {
                let products = self.products(i / COLS, i % COLS);
                products
                    .chunks(MMA_K)
                    .fold(self.c[i], |c, mma| model.mma(c, mma))
            })
            .collect()
    }

    /// The `32 mmas` products of output `(r, c)`, in `k` order, each exact in float64 (and in
    /// FP32: two e4m3 values have 4 significant bits each).
    fn products(&self, r: usize, c: usize) -> Vec<Product> {
        let k = self.k();
        (0..k)
            .map(|j| Product::of(value(self.a[r * k + j]), value(self.b[c * k + j])))
            .collect()
    }
}

/// One product of two e4m3 values: its exact value, and the sum of its operands' exponents
/// (`i32::MIN` when it is zero).
#[derive(Debug, Clone, Copy)]
struct Product {
    value: f64,
    exponents: i32,
}

impl Product {
    /// A zero product (no term).
    const ZERO: Self = Self {
        value: 0.0,
        exponents: i32::MIN,
    };

    /// The product of two e4m3 values (exact in float64), and their exponents' sum.
    fn of(a: f64, b: f64) -> Self {
        Self {
            value: a * b,
            exponents: if a == 0.0 || b == 0.0 {
                i32::MIN
            } else {
                exponent(a) + exponent(b)
            },
        }
    }
}

/// The value of an e4m3 code the cases hold (never a NaN code).
fn value(code: u8) -> f64 {
    f64::from(e4m3_to_f32(code).expect("the cases hold no NaN code"))
}

/// Whether `got` is `want`, bit for bit (the two zeros counted equal).
fn same(got: f32, want: f32) -> bool {
    got.to_bits() == want.to_bits() || (got == 0.0 && want == 0.0)
}

/// How well one model explains the observed outputs.
#[derive(Debug, Clone, PartialEq)]
pub struct Fit {
    /// The model's name.
    pub name: String,
    /// Outputs it does not explain.
    pub mismatches: usize,
    /// The first of them: case, row, column, observed and predicted values.
    pub first: Option<String>,
}

fn fit_of(cases: &[AccumulationCase], observed: &[f32], model: Model) -> Fit {
    let mut mismatches = 0;
    let mut first = None;
    for (case, got) in cases.iter().zip(observed.chunks(OUTPUTS)) {
        for (i, (&got, want)) in got.iter().zip(case.predict_with(model)).enumerate() {
            if !same(got, want) {
                mismatches += 1;
                first.get_or_insert_with(|| {
                    format!(
                        "{}, output ({}, {}): got {got:e}, the model gives {want:e}",
                        case.name,
                        i / COLS,
                        i % COLS
                    )
                });
            }
        }
    }
    Fit {
        name: model.name(),
        mismatches,
        first,
    }
}

/// How `model` fits `observed` (the cases' outputs one after the other, [`OUTPUTS`] each).
pub fn fit(cases: &[AccumulationCase], observed: &[f32], model: Accumulation) -> Fit {
    Fit {
        name: model.oracle_name(),
        ..fit_of(cases, observed, model.model())
    }
}

/// The one model of [`Accumulation::candidates`] that explains every observed output bit for
/// bit (`observed`: the cases' outputs one after the other, [`OUTPUTS`] each). An error when
/// none does (with the closest models and their first mismatch) or when several do (the cases
/// cannot tell them apart), or when `observed` is not one tile per case.
pub fn classify(cases: &[AccumulationCase], observed: &[f32]) -> Result<Accumulation, String> {
    if observed.len() != cases.len() * OUTPUTS {
        return Err(format!(
            "{} observed values for {} cases of {OUTPUTS}",
            observed.len(),
            cases.len()
        ));
    }
    let mut fits: Vec<(Accumulation, Fit)> = Accumulation::candidates()
        .into_iter()
        .map(|m| (m, fit(cases, observed, m)))
        .collect();
    let explaining: Vec<Accumulation> = fits
        .iter()
        .filter(|(_, f)| f.mismatches == 0)
        .map(|(m, _)| *m)
        .collect();
    match explaining.as_slice() {
        [one] => Ok(*one),
        [] => {
            fits.sort_by_key(|(_, f)| f.mismatches);
            let closest: Vec<String> = fits
                .iter()
                .take(3)
                .map(|(_, f)| {
                    format!(
                        "{} misses {} of {} ({})",
                        f.name,
                        f.mismatches,
                        observed.len(),
                        f.first.as_deref().unwrap_or("")
                    )
                })
                .collect();
            Err(format!(
                "no model of the references explains every output; closest: {}",
                closest.join("; ")
            ))
        }
        several => Err(format!(
            "the cases do not tell these models apart: {}",
            several
                .iter()
                .map(|m| m.oracle_name())
                .collect::<Vec<_>>()
                .join(", ")
        )),
    }
}

/// The models of a wider family that explain every observed output, by name: `fp32-rn`, and the
/// products added 32, 16, 8 or 4 at a time with the accumulator, 1 to 40 bits kept (below the
/// largest term's leading bit, or below the largest operand exponent sum) or exact, the sum
/// rounded to nearest or truncated. For the report when [`classify`] finds no model of the
/// references; empty when none of these fits either.
pub fn diagnose(cases: &[AccumulationCase], observed: &[f32]) -> Vec<String> {
    let mut models = vec![Model::Sequential];
    for block in [32, 16, 8, 4] {
        for truncate in [false, true] {
            for kept in (1..=40).map(Some).chain([None]) {
                for by_operands in [false, kept.is_some()] {
                    models.push(Model::Aligned {
                        block,
                        kept,
                        truncate,
                        by_operands,
                    });
                }
            }
        }
    }
    models
        .into_iter()
        .map(|m| fit_of(cases, observed, m))
        .filter(|f| f.mismatches == 0)
        .map(|f| f.name)
        .collect()
}

#[cfg(test)]
mod tests;
