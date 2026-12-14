//! The tiny model on an FP8 KV cache (`kv=fp8`, 0.4.0 K7): `family_qwen3_tiny_kv8_*`.
//!
//! The tiny BF16 model of `checks`, loaded twice as a real checkpoint: on an FP8 pool (the run
//! checked) and on a BF16 pool (its twin, which shows what the BF16 store wrote). The three steps
//! of the tiny check (seven prompt rows, then two decode rows) run one layer at a time; before
//! each layer the twin is given the checked run's input, so both store the keys and values of
//! the same input. After each layer the check reads both pools (`KvCache::layer_to_host`) and
//! the checked run's output, and judges two things:
//!
//! - **The store.** Every stored row of the FP8 pool (every position the request holds, both KV
//!   heads, keys and values) is `fp8_rows::quantize_row` of the twin's BF16 row: the same codes
//!   and the same scale bits. The bound is zero. This is design §3's write rule at the model
//!   level: the right rows (keys to keys, values to values, each with its own scale), in the
//!   right slots, at every layer.
//! - **The layer.** The checked run's output against `layer_f64_parts_reading` from the run's
//!   own input, whose attention reads every position's keys and values as the FP8 pool holds
//!   them, each value `kv_read(code, scale)`: that is, the twin's BF16 rows through
//!   `round_trip_bf16_row`. The bound is the layer check's, unchanged (`checks`' module
//!   documentation: `2^-5 · rms(row) + step(out) + step(h) + step(a) + step(o)`). Why it holds
//!   unchanged: the reference reads exactly the values the GPU reads (`kv_read` is the rule the
//!   FP8 attention kernels read by, bit for bit: K3's and K4's checks, equal to the BF16 kernels
//!   on the dequantized pool), so the cache adds no difference between the two sides; what is
//!   left is what the BF16 layer check already counts (the queries, the scores and every
//!   rounding after them), where the reference's own keys and values could even differ from the
//!   GPU's by a step. Reading the keys and values the reference computed itself would not do:
//!   a value one BF16 step away from the GPU's can land on the other side of an e4m3 rounding
//!   midpoint, a step of 1/16 of its size, which no rounding of the layer check counts.
//!
//! **Planted** (each must fail the layer comparison at every layer of every step): the reference
//! reading each row's codes with the neighbour KV head's scale (Review Focus 1), and the keys
//! read with the values' scales and the values with the keys' (K3 review, M2: a swap of the two
//! scale buffers between the store and the read).

use std::path::Path;

use cuda_core::DeviceBuffer;
use torclm_gpu::Gpu;
use torclm_kernels::Bf16;
use torclm_model::{HfOverrides, KvDtype, KvHost, Run, StepBatch};
use torclm_reference::fp8_rows::{ROW, bf16_to_f32, kv_read, quantize_row};

use crate::check_compare::{Bound, compare_rows, describe};
use crate::checks::{Loaded, Stream, batch, text, tiny_config, write_tiny_model};
use crate::checks_fp8::{ScaleReading, read_model_f64};
use crate::reference::layer_f64_parts_reading;

const CONTEXT: usize = 16;
const LABEL: &str = "tiny model on an FP8 KV cache";

/// The tiny model on an FP8 pool, layer by layer, against its BF16-pool twin (the store) and the
/// float64 layer reading the pool's rows (module documentation).
pub fn tiny_kv8_forward_matches_cpu(gpu: &Gpu, scratch: &Path) -> Result<(), String> {
    let dir = tempfile::Builder::new()
        .prefix("tiny-kv8-")
        .tempdir_in(scratch)
        .map_err(text)?;
    write_tiny_model(dir.path(), &tiny_config(false))?;
    let open = |kv| Loaded::open_kv(gpu, dir.path(), CONTEXT, &HfOverrides::default(), kv);
    let (mut fp8, mut twin) = (open(KvDtype::Fp8E4m3)?, open(KvDtype::Bf16)?);
    if fp8.kv.dtype() != KvDtype::Fp8E4m3 || twin.kv.dtype() != KvDtype::Bf16 {
        return Err("the two pools are not FP8 and BF16".to_string());
    }
    let c = fp8.family.config().clone();
    let weights = read_model_f64(&c, &fp8.ckpt, ScaleReading::AsStored)?;
    let table = c.rope_table(&(0..=CONTEXT).collect::<Vec<_>>());
    let mut stream = Stream(19);
    let tokens: Vec<u32> = (0..9)
        .map(|_| ((stream.next(1.0) + 1.0) / 2.0 * (c.vocab_size - 1) as f64) as u32)
        .collect();
    let geometry = Geometry {
        kv_heads: c.num_key_value_heads,
        head_dim: c.head_dim,
    };
    if geometry.head_dim != ROW {
        return Err(format!("a head of {}, not {ROW}", geometry.head_dim));
    }

    let mut stored = 0usize;
    for (step, (first, end)) in [(0usize, 7usize), (7, 8), (8, 9)].into_iter().enumerate() {
        let rows = end - first;
        let b = batch(&tokens[first..end], first as u32, vec![rows - 1])?;
        let positions: Vec<u32> = (first as u32..end as u32).collect();
        embed(&mut fp8, gpu, &b)?;
        embed(&mut twin, gpu, &b)?;
        let mut x = fp8.ws.hidden_to_host(gpu, rows).map_err(text)?;
        for (i, layer) in weights.layers.iter().enumerate() {
            set_hidden(gpu, &mut twin, &x)?;
            layer_alone(&mut fp8, gpu, &b, i)?;
            layer_alone(&mut twin, gpu, &b, i)?;
            let out = fp8.ws.hidden_to_host(gpu, rows).map_err(text)?;
            let pool = fp8.kv.layer_to_host(gpu, i).map_err(text)?;
            let written = twin.kv.layer_to_host(gpu, i).map_err(text)?;
            stored += store_matches(&pool, &written, geometry, end)
                .map_err(|e| format!("{LABEL}, step {step}, layer {i}: {e}"))?;

            let reference = |read: Reading| {
                layer_f64_parts_reading(&c, layer, &x, &positions, &table, &mut |_, _, _| {
                    read_pool(&pool, geometry, end, read)
                })
            };
            let want = reference(Reading::AsStored);
            let real = compare_rows(
                &out,
                &want.out,
                c.hidden_size,
                Bound::Hidden { parts: &want },
            );
            if let Err(at) = &real.verdict {
                return Err(format!("{LABEL}, step {step}, layer {i}, {}", describe(at)));
            }
            let mut planted = Vec::new();
            for (fault, read) in [
                ("the neighbour KV head's scale", Reading::NeighbourHead),
                ("keys and values with each other's scales", Reading::Swapped),
            ] {
                let bad = reference(read);
                let caught =
                    compare_rows(&out, &bad.out, c.hidden_size, Bound::Hidden { parts: &bad });
                if caught.verdict.is_ok() {
                    return Err(format!(
                        "{LABEL}, step {step}, layer {i}: the planted fault ({fault}) passed the \
                         comparison"
                    ));
                }
                planted.push(format!("{fault} caught at {:.2} times", caught.worst.0));
            }
            println!(
                "INFO {LABEL}, step {step} ({rows} rows), layer {i}: the pool's {end} positions \
                 are the BF16 store's rows quantized; max |diff| / bound {:.4}, {} of {} values \
                 differ; planted: {}",
                real.worst.0,
                real.differ,
                out.len(),
                planted.join(", ")
            );
            x = out;
        }
    }
    println!(
        "INFO {LABEL}: {stored} stored rows (codes and scale) equal to quantize_row of the BF16 \
         store's"
    );
    Ok(())
}

/// The pool's shape a position.
#[derive(Clone, Copy)]
struct Geometry {
    kv_heads: usize,
    head_dim: usize,
}

/// How the reference reads the FP8 pool's rows.
#[derive(Clone, Copy)]
enum Reading {
    /// Each row's codes with its own scale.
    AsStored,
    /// Planted: each row's codes with the next KV head's scale (same position).
    NeighbourHead,
    /// Planted: the keys' codes with the values' scales, the values' with the keys'.
    Swapped,
}

/// Uploads the batch `b` and runs the embedding.
fn embed(loaded: &mut Loaded, gpu: &Gpu, b: &StepBatch) -> Result<(), String> {
    let model = &loaded.model;
    let mut run = Run {
        gpu,
        kernels: &loaded.kernels,
        arena: &loaded.arena,
        kv: &mut loaded.kv,
        ws: &mut loaded.ws,
    };
    run.ws
        .upload_batch(gpu, b, run.kv.capacity())
        .map_err(text)?;
    model.embed(&mut run, b).map_err(text)
}

/// Layer `i` alone over the batch the workspace holds.
fn layer_alone(loaded: &mut Loaded, gpu: &Gpu, b: &StepBatch, i: usize) -> Result<(), String> {
    let model = &loaded.model;
    let mut run = Run {
        gpu,
        kernels: &loaded.kernels,
        arena: &loaded.arena,
        kv: &mut loaded.kv,
        ws: &mut loaded.ws,
    };
    model.layers(&mut run, b, i..i + 1).map_err(text)
}

/// Makes `x` (BF16 values, widened) the first rows of `loaded`'s residual stream, the rest of the
/// buffer unchanged.
fn set_hidden(gpu: &Gpu, loaded: &mut Loaded, x: &[f64]) -> Result<(), String> {
    let mut host = loaded.ws.stream_a.to_host_vec(gpu.stream()).map_err(text)?;
    if x.len() > host.len() {
        return Err(format!("{} values for a stream of {}", x.len(), host.len()));
    }
    for (h, &v) in host.iter_mut().zip(x) {
        let bits = Bf16::from_f32(v as f32);
        if f64::from(bits.to_f32()) != v {
            return Err(format!("{v} is not a BF16 value"));
        }
        *h = bits;
    }
    loaded.ws.stream_a = DeviceBuffer::from_host(gpu.stream(), &host).map_err(text)?;
    Ok(())
}

/// Checks every row of positions `0..end` of the FP8 pool against `quantize_row` of the BF16
/// pool's row (identity table: position `p` in slot `p`); returns the rows checked.
fn store_matches(
    pool: &KvHost,
    written: &KvHost,
    g: Geometry,
    end: usize,
) -> Result<usize, String> {
    let (
        KvHost::Fp8 {
            k,
            k_scales,
            v,
            v_scales,
        },
        KvHost::Bf16 { k: bk, v: bv },
    ) = (pool, written)
    else {
        return Err("the pools are not FP8 and BF16".to_string());
    };
    let mut rows = 0;
    for (what, codes, scales, bits) in [("key", k, k_scales, bk), ("value", v, v_scales, bv)] {
        for slot in 0..end {
            for head in 0..g.kv_heads {
                let row = slot * g.kv_heads + head;
                let at = row * g.head_dim;
                let x: Vec<f32> = bits[at..at + g.head_dim]
                    .iter()
                    .map(|&b| bf16_to_f32(b))
                    .collect();
                let (want_codes, want_scale) = quantize_row(&x);
                if codes[at..at + g.head_dim] != want_codes[..]
                    || scales[row].to_bits() != want_scale.to_bits()
                {
                    return Err(format!(
                        "the {what} row of position {slot}, KV head {head}: scale {} against \
                         {want_scale}, codes {}",
                        scales[row],
                        if codes[at..at + g.head_dim] == want_codes[..] {
                            "equal"
                        } else {
                            "differ"
                        }
                    ));
                }
                rows += 1;
            }
        }
    }
    Ok(rows)
}

/// The keys and values of positions `0..end` as the FP8 pool holds them, each value
/// `kv_read(code, scale)` widened, the scale chosen by `read`.
fn read_pool(pool: &KvHost, g: Geometry, end: usize, read: Reading) -> (Vec<f64>, Vec<f64>) {
    let KvHost::Fp8 {
        k,
        k_scales,
        v,
        v_scales,
    } = pool
    else {
        unreachable!("store_matches checked the pool is FP8");
    };
    let values = |codes: &[u8], own: &[f32], other: &[f32]| -> Vec<f64> {
        let mut out = Vec::with_capacity(end * g.kv_heads * g.head_dim);
        for slot in 0..end {
            for head in 0..g.kv_heads {
                let row = slot * g.kv_heads + head;
                let scale = match read {
                    Reading::AsStored => own[row],
                    Reading::NeighbourHead => own[slot * g.kv_heads + (head + 1) % g.kv_heads],
                    Reading::Swapped => other[row],
                };
                let at = row * g.head_dim;
                out.extend(
                    codes[at..at + g.head_dim]
                        .iter()
                        .map(|&code| f64::from(bf16_to_f32(kv_read(code, scale)))),
                );
            }
        }
        out
    };
    (values(k, k_scales, v_scales), values(v, v_scales, k_scales))
}
