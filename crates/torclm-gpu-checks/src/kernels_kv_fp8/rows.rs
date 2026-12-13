//! The two roundings on the device against `torclm_reference::fp8_rows`, bound zero: the committed
//! vectors (K1's, which the oracle's Python is held to as well) and 1,048,576 random rows.

use std::path::Path;

use cuda_core::DeviceBuffer;
use serde::Deserialize;
use torclm_gpu::Gpu;
use torclm_kernels::Bf16;
use torclm_kernels::kv_fp8::{KvFp8Kernels, ROW};
use torclm_reference::fp8_rows::{E4M3_MAX, bf16_to_f32, kv_read, quantize_row};

use super::to_host;
use crate::kernels_rows::text;
use crate::kit::splitmix;

/// The committed vectors, compiled in.
const VECTORS: &str = include_str!("../../../torclm-reference/tests/data/fp8_rows_vectors.json");

/// Random rows of each check: 2^20.
const RANDOM_ROWS: usize = 1 << 20;

#[derive(Deserialize)]
struct Vectors {
    rows: Vec<VectorRow>,
}

/// One row of the vectors: BF16 bits (4 hex digits a value), the scale's FP32 bits, the codes
/// (2 hex digits a code), the BF16 bits read back.
#[derive(Deserialize)]
struct VectorRow {
    name: String,
    bf16: String,
    scale_bits: String,
    codes: String,
    read_back: String,
}

/// A row of the vectors, decoded.
pub(crate) struct Vector {
    pub(crate) name: String,
    pub(crate) bf16: Vec<u16>,
    pub(crate) scale: f32,
    pub(crate) codes: Vec<u8>,
    read_back: Vec<u16>,
}

fn hex_values(text: &str, digits: usize) -> Result<Vec<u32>, String> {
    if !text.len().is_multiple_of(digits) {
        return Err(format!("{} hex digits are not whole values", text.len()));
    }
    (0..text.len() / digits)
        .map(|i| {
            u32::from_str_radix(&text[i * digits..][..digits], 16)
                .map_err(|e| format!("hex value {i}: {e}"))
        })
        .collect()
}

pub(crate) fn vectors() -> Result<Vec<Vector>, String> {
    let file: Vectors =
        serde_json::from_str(VECTORS).map_err(|e| format!("fp8_rows_vectors.json: {e}"))?;
    file.rows
        .into_iter()
        .map(|row| {
            let scale = u32::from_str_radix(&row.scale_bits, 16)
                .map_err(|e| format!("{}: scale_bits: {e}", row.name))?;
            let vector = Vector {
                bf16: hex_values(&row.bf16, 4)?
                    .into_iter()
                    .map(|v| v as u16)
                    .collect(),
                scale: f32::from_bits(scale),
                codes: hex_values(&row.codes, 2)?
                    .into_iter()
                    .map(|v| v as u8)
                    .collect(),
                read_back: hex_values(&row.read_back, 4)?
                    .into_iter()
                    .map(|v| v as u16)
                    .collect(),
                name: row.name,
            };
            let lens = [
                vector.bf16.len(),
                vector.codes.len(),
                vector.read_back.len(),
            ];
            if lens != [ROW; 3] {
                return Err(format!("{}: lengths {lens:?}, not {ROW}", vector.name));
            }
            Ok(vector)
        })
        .collect()
}

/// `rows` random rows of BF16 bits from `seed`, every value finite, in four kinds by row: any
/// finite bits (magnitudes from the subnormals to the largest), uniform values times a power of
/// two from `2^-133` to `2^120` (so every scale range, subnormal scales included), rows that are
/// zero but for a few values (signed zeros among them), and uniform values in `[-448, 448]` whose
/// codes land on ties and near 448.
pub(crate) fn random_rows(seed: u64, rows: usize) -> Vec<u16> {
    let mut state = seed;
    let mut out = Vec::with_capacity(rows * ROW);
    let finite = |state: &mut u64| -> u16 {
        loop {
            let bits = splitmix(state) as u16;
            if bits & 0x7f80 != 0x7f80 {
                return bits;
            }
        }
    };
    for r in 0..rows {
        match r % 4 {
            0 => out.extend((0..ROW).map(|_| finite(&mut state))),
            1 => {
                let shift = (splitmix(&mut state) % 254) as i32 - 133;
                out.extend((0..ROW).map(|_| {
                    let unit = (splitmix(&mut state) >> 11) as f64 / (1u64 << 53) as f64;
                    bf16_bits((2.0 * unit - 1.0) * 2f64.powi(shift))
                }));
            }
            2 => {
                let mut row = vec![0u16; ROW];
                for value in row.iter_mut() {
                    *value = if splitmix(&mut state).is_multiple_of(2) {
                        0x8000
                    } else {
                        0
                    };
                }
                for _ in 0..(splitmix(&mut state) % 4) {
                    let at = (splitmix(&mut state) % ROW as u64) as usize;
                    row[at] = finite(&mut state);
                }
                out.extend(row);
            }
            _ => out.extend((0..ROW).map(|_| {
                let unit = (splitmix(&mut state) >> 11) as f64 / (1u64 << 53) as f64;
                bf16_bits((2.0 * unit - 1.0) * f64::from(E4M3_MAX))
            })),
        }
    }
    out
}

/// The BF16 bits of `x` rounded to nearest even, straight from float64 (finite inputs only).
fn bf16_bits(x: f64) -> u16 {
    ((torclm_reference::bf16::round(x) as f32).to_bits() >> 16) as u16
}

/// Quantizes `rows` rows of `x` (BF16 bits) on the device; returns the codes and scales.
fn quantize(gpu: &Gpu, x: &[u16], rows: usize) -> Result<(Vec<u8>, Vec<f32>), String> {
    let kernels = KvFp8Kernels::load(gpu.context()).map_err(text)?;
    let s = gpu.stream();
    let host: Vec<Bf16> = x.iter().map(|&b| Bf16::from_bits(b)).collect();
    let x = DeviceBuffer::from_host(s, &host).map_err(text)?;
    s.synchronize().map_err(text)?;
    let mut codes = DeviceBuffer::<u8>::zeroed(s, rows * ROW).map_err(text)?;
    let mut scales = DeviceBuffer::<f32>::zeroed(s, rows).map_err(text)?;
    kernels
        .quantize(s, &x, rows, &mut codes, &mut scales)
        .map_err(text)?;
    Ok((to_host(gpu, &codes)?, to_host(gpu, &scales)?))
}

/// Reads `rows` rows of codes with their scales on the device; returns the BF16 bits.
fn dequantize(gpu: &Gpu, codes: &[u8], scales: &[f32], rows: usize) -> Result<Vec<u16>, String> {
    let kernels = KvFp8Kernels::load(gpu.context()).map_err(text)?;
    let s = gpu.stream();
    let codes = DeviceBuffer::from_host(s, codes).map_err(text)?;
    let scales = DeviceBuffer::from_host(s, scales).map_err(text)?;
    s.synchronize().map_err(text)?;
    let mut out = DeviceBuffer::<Bf16>::zeroed(s, rows * ROW).map_err(text)?;
    kernels
        .dequantize(s, &codes, &scales, rows, &mut out)
        .map_err(text)?;
    Ok(to_host(gpu, &out)?.iter().map(|v| v.to_bits()).collect())
}

/// The first row whose codes or scale bits differ from the CPU's, as text.
pub(crate) fn first_quantize_difference(
    x: &[u16],
    (codes, scales): (&[u8], &[f32]),
    name: &dyn Fn(usize) -> String,
) -> Option<String> {
    for (r, row) in x.chunks(ROW).enumerate() {
        let widened: Vec<f32> = row.iter().map(|&b| bf16_to_f32(b)).collect();
        let (want_codes, want_scale) = quantize_row(&widened);
        if scales[r].to_bits() != want_scale.to_bits() {
            return Some(format!(
                "{}: scale bits {:#010x}, the CPU's {:#010x}",
                name(r),
                scales[r].to_bits(),
                want_scale.to_bits()
            ));
        }
        let got = &codes[r * ROW..][..ROW];
        if let Some(i) = (0..ROW).find(|&i| got[i] != want_codes[i]) {
            return Some(format!(
                "{}: code {i} (BF16 {:#06x}) is {:#04x}, the CPU's {:#04x}",
                name(r),
                row[i],
                got[i],
                want_codes[i]
            ));
        }
    }
    None
}

/// `kv_fp8_quantize` equals the CPU rounding, codes and scale bits, on the 520 committed vectors
/// (each also equal to its committed codes and scale) and on 1,048,576 random rows.
pub(super) fn kv_fp8_quantize_matches_cpu(gpu: &Gpu, _scratch: &Path) -> Result<(), String> {
    let vectors = vectors()?;
    let x: Vec<u16> = vectors
        .iter()
        .flat_map(|v| v.bf16.iter().copied())
        .collect();
    let (codes, scales) = quantize(gpu, &x, vectors.len())?;
    for (r, v) in vectors.iter().enumerate() {
        if scales[r].to_bits() != v.scale.to_bits() || codes[r * ROW..][..ROW] != v.codes[..] {
            return Err(format!(
                "kv_fp8_quantize, vector `{}`: not the committed codes and scale (scale bits \
                 {:#010x}, committed {:#010x})",
                v.name,
                scales[r].to_bits(),
                v.scale.to_bits()
            ));
        }
    }
    if let Some(diff) = first_quantize_difference(&x, (&codes, &scales), &|r| {
        format!("kv_fp8_quantize, vector `{}`", vectors[r].name)
    }) {
        return Err(diff);
    }
    let x = random_rows(0x0f8_0001, RANDOM_ROWS);
    let (codes, scales) = quantize(gpu, &x, RANDOM_ROWS)?;
    if let Some(diff) = first_quantize_difference(&x, (&codes, &scales), &|r| {
        format!("kv_fp8_quantize, random row {r}")
    }) {
        return Err(diff);
    }
    let subnormal = scales.iter().filter(|s| s.is_subnormal()).count();
    println!(
        "INFO kv_fp8_quantize: {} vectors and {RANDOM_ROWS} random rows ({subnormal} with a \
         subnormal scale) give the CPU's codes and scale bits",
        vectors.len()
    );
    Ok(())
}

/// `kv_fp8_dequantize` equals `kv_read`, bit for bit: on the vectors' codes and scales (and their
/// committed `read_back`) and on 1,048,576 random rows of every code that is a value with the
/// scale of a random BF16 row (`amax / 448`, or 1).
pub(super) fn kv_fp8_dequantize_matches_cpu(gpu: &Gpu, _scratch: &Path) -> Result<(), String> {
    let vectors = vectors()?;
    let codes: Vec<u8> = vectors
        .iter()
        .flat_map(|v| v.codes.iter().copied())
        .collect();
    let scales: Vec<f32> = vectors.iter().map(|v| v.scale).collect();
    let got = dequantize(gpu, &codes, &scales, vectors.len())?;
    for (r, v) in vectors.iter().enumerate() {
        let row = &got[r * ROW..][..ROW];
        if let Some(i) = (0..ROW).find(|&i| row[i] != v.read_back[i]) {
            return Err(format!(
                "kv_fp8_dequantize, vector `{}`: value {i} (code {:#04x}) is {:#06x}, committed \
                 {:#06x}",
                v.name, v.codes[i], row[i], v.read_back[i]
            ));
        }
    }
    let mut state = 0x0f8_0002u64;
    let mut codes = Vec::with_capacity(RANDOM_ROWS * ROW);
    let mut scales = Vec::with_capacity(RANDOM_ROWS);
    for _ in 0..RANDOM_ROWS {
        codes.extend((0..ROW).map(|_| {
            loop {
                let c = splitmix(&mut state) as u8;
                if c & 0x7f != 0x7f {
                    break c;
                }
            }
        }));
        let amax = loop {
            let bits = splitmix(&mut state) as u16 & 0x7fff;
            if bits < 0x7f80 {
                break bf16_to_f32(bits);
            }
        };
        scales.push(if amax == 0.0 { 1.0 } else { amax / E4M3_MAX });
    }
    let got = dequantize(gpu, &codes, &scales, RANDOM_ROWS)?;
    for (i, (&c, &g)) in codes.iter().zip(&got).enumerate() {
        let want = kv_read(c, scales[i / ROW]);
        if g != want {
            return Err(format!(
                "kv_fp8_dequantize, random row {}: code {c:#04x} with scale bits {:#010x} reads \
                 {g:#06x}, kv_read says {want:#06x}",
                i / ROW,
                scales[i / ROW].to_bits()
            ));
        }
    }
    println!(
        "INFO kv_fp8_dequantize: {} vectors and {RANDOM_ROWS} random rows read back as kv_read \
         reads them",
        vectors.len()
    );
    Ok(())
}
