//! Checks of W4A4 (0.6.0 N6): `gemm_w4a4_quantize` and `gemm_w4a4_mma` against the CPU model of
//! `oracle/w4a4.py` (`torclm_reference::w4a4`, held to the script by the committed vectors),
//! bit for bit, and against float64 within the bound of an FP32 accumulator truncated toward zero
//! (`torclm_reference::w4a4::bound`, written before the kernels first ran).
//!
//! The ruling of N2's review rests W4A4's correctness here, not on its oracle verdict (whose
//! references themselves diverge under FP4 activations): the kernels must give exactly the
//! script's codes, scales and outputs, on random tiles and on tiles of the checkpoint when
//! `--model-dir` is an NVFP4 one.
//!
//! - `gemm_w4a4_quantize_equals_reference`: codes and block scales byte for byte, on rows with
//!   zeros, signed zeros, values spread over 24 binades, values at the E2M1 midpoints, and
//!   `input_scale`s that clamp the block scale at both ends.
//! - `gemm_w4a4_equals_reference`: the product of the GPU's codes, every output bit for bit
//!   against `mma64` with `rz` accumulation, on edges and the served projections (`k` up to
//!   12,288: 192 chained MMAs, which measures how the accumulator carried from one MMA to the next
//!   is added: the probe of N2 only measured MMAs from zero); and within the float64 bound.
//! - `gemm_w4a4_on_checkpoint_tiles`: the same on the first 256 rows of each projection of layer 0
//!   of the `--model-dir` checkpoint, with its own `input_scale` and `weight_scale_2` (skipped for
//!   another checkpoint).
//! - `gemm_w4a4_rows_are_invariant`: a row's bits do not depend on `m` or the tile, in batches up
//!   to 8,192 rows (the largest prompt chunk, 0.9.0 W2).
//! - `w4a4_planted`: a wrong `input_scale`, the next block's scale, `alpha` left out, the nibbles
//!   of the activations swapped, the two `k` halves of an MMA's fragment exchanged
//!   (`gemm_w4a4_planted_fragment_pair_swapped`, 0.9.0 W4): each must make the product differ from
//!   the reference.
//! - `w4a4_decode_rows_equal_w4a16`: through `blocks::linear` with `gemm_a=fp4`, a step of 1 to 16
//!   rows gives the bits of `gemm_a=bf16` (W4A16), on W4A4's route (the tc kernel, `tc (nvfp4,
//!   w4a4)`, 0.8.0 W3) and on the GEMV route, and a step of 17 rows the bits of the W4A4 kernels.
//! - `gemm_w4a4_refuses_bad_shapes`: refusals with nothing launched.
//! - `gemm_w4a4_bench`: information, W4A4 (quantize and product) beside W4A16 (`gemm_mma_nvfp4`).

mod bench;
mod refusals;

use std::path::Path;

use cuda_core::DeviceBuffer;
use torclm_gpu::Gpu;
use torclm_kernels::Bf16;
use torclm_kernels::gemm_w4a4::GemmW4a4Kernels;
use torclm_kernels::gemv_nvfp4::Nvfp4Weight;
use torclm_kernels::registry::{GemmInput, Kernels, LinearRoute, Projection, TcFormats};
use torclm_model::blocks::{A8Scratch, LinearWeight, linear};
use torclm_reference::w4a4;

use crate::checks::Check;
use crate::kernels_gemv_fp8::{bits, same_bits, upload_bf16};
use crate::kernels_gemv_nvfp4::{GLOBALS, random_packed, random_scales};
use crate::kernels_rows::{text, zeroed};
use crate::kit::{expect_pass, random_bf16};

/// Every check of W4A4, in the order they run.
pub fn all() -> Vec<Check> {
    vec![
        (
            "gemm_w4a4_quantize_equals_reference",
            gemm_w4a4_quantize_equals_reference,
        ),
        ("gemm_w4a4_equals_reference", gemm_w4a4_equals_reference),
        (
            "gemm_w4a4_on_checkpoint_tiles",
            gemm_w4a4_on_checkpoint_tiles,
        ),
        ("gemm_w4a4_rows_are_invariant", gemm_w4a4_rows_are_invariant),
        ("w4a4_planted", w4a4_planted),
        ("w4a4_decode_rows_equal_w4a16", w4a4_decode_rows_equal_w4a16),
        (
            "gemm_w4a4_refuses_bad_shapes",
            refusals::gemm_w4a4_refuses_bad_shapes,
        ),
        ("gemm_w4a4_bench", bench::gemm_w4a4_bench),
    ]
}

/// `input_scale`s as a checkpoint has them (FP32 values that are not BF16 values), and two that
/// clamp the block scales: at `448` (a tiny scale, every code saturating) and at `2^-9`.
const INPUT_SCALES: [f32; 5] = [0.012_3, 2.531e-3, 0.071_7, 1e-7, 40.0];

/// The served projections `(n, k)`: q/k/v, o, gate/up, down (the 8B checkpoint's).
pub(super) const SERVED: [(usize, usize); 4] =
    [(6144, 4096), (4096, 4096), (24576, 4096), (4096, 12288)];

/// A small deterministic generator (SplitMix64).
fn splitmix(state: &mut u64) -> u64 {
    *state = state.wrapping_add(0x9e37_79b9_7f4a_7c15);
    let mut z = *state;
    z = (z ^ (z >> 30)).wrapping_mul(0xbf58_476d_1ce4_e5b9);
    z = (z ^ (z >> 27)).wrapping_mul(0x94d0_49bb_1331_11eb);
    z ^ (z >> 31)
}

/// `m x k` BF16 activations from `seed`, with `scale` the order of their largest values: values
/// spread over 24 binades below it; row 1 zeros, row 2 signed zeros and one value, row 3 the
/// E2M1 midpoints of blocks whose largest value is 6 (ties, at `input_scale` 1), when `m > 3`.
pub(super) fn activations(seed: u64, m: usize, k: usize, scale: f64) -> Vec<Bf16> {
    let base = random_bf16(seed, m * k, 1.0);
    let mut state = seed ^ 0x5a5a;
    let mut x: Vec<Bf16> = base
        .iter()
        .map(|&v| {
            let e = (splitmix(&mut state) % 24) as i32;
            Bf16::from_f32((v * scale * 2f64.powi(-e)) as f32)
        })
        .collect();
    if m > 3 {
        for j in 0..k {
            x[k + j] = Bf16::from_f32(0.0);
            x[2 * k + j] = Bf16::from_bits(if splitmix(&mut state) & 1 == 0 {
                0x8000
            } else {
                0
            });
        }
        x[2 * k + k / 3] = Bf16::from_f32(1.5);
        const TIES: [f32; 16] = [
            6.0, 0.25, 0.75, 1.25, 1.75, 2.5, 3.5, 5.0, -0.25, -0.75, -1.25, -1.75, -2.5, -3.5,
            -5.0, -6.0,
        ];
        for j in 0..k {
            x[3 * k + j] = Bf16::from_f32(TIES[j % 16]);
        }
    }
    x
}

pub(super) fn bits_of(x: &[Bf16]) -> Vec<u16> {
    x.iter().map(|v| v.to_bits()).collect()
}

pub(super) fn device_u8(gpu: &Gpu, v: &[u8]) -> Result<DeviceBuffer<u8>, String> {
    let d = DeviceBuffer::from_host(gpu.stream(), v).map_err(text)?;
    gpu.stream().synchronize().map_err(text)?;
    Ok(d)
}

fn host_u8(gpu: &Gpu, d: &DeviceBuffer<u8>) -> Result<Vec<u8>, String> {
    let v = d.to_host_vec(gpu.stream()).map_err(text)?;
    gpu.stream().synchronize().map_err(text)?;
    Ok(v)
}

/// `gemm_w4a4_quantize` on `x` (`m x k`): the packed codes and the block scales, on the device.
fn quantize(
    gpu: &Gpu,
    w4a4: &GemmW4a4Kernels,
    x: &DeviceBuffer<Bf16>,
    (m, k): (usize, usize),
    input_scale: f32,
) -> Result<(DeviceBuffer<u8>, DeviceBuffer<u8>), String> {
    let mut packed = device_u8(gpu, &vec![0xa5; m * k / 2])?;
    let mut scales = device_u8(gpu, &vec![0xa5; m * k / 16])?;
    w4a4.quantize(gpu.stream(), x, m, k, input_scale, &mut packed, &mut scales)
        .map_err(text)?;
    Ok((packed, scales))
}

fn gemm_w4a4_quantize_equals_reference(gpu: &Gpu, _scratch: &Path) -> Result<(), String> {
    let w4a4 = GemmW4a4Kernels::load(gpu.context()).map_err(text)?;
    let mut checked = 0usize;
    for (i, &(m, k)) in [(1usize, 128usize), (17, 4096), (300, 384), (5, 12288)]
        .iter()
        .enumerate()
    {
        for (j, &input_scale) in INPUT_SCALES.iter().enumerate() {
            let x = activations(7000 + 10 * i as u64 + j as u64, m, k, 6.0 * 0.05);
            let xd = upload_bf16(gpu, &x)?;
            let (packed, scales) = quantize(gpu, &w4a4, &xd, (m, k), input_scale)?;
            let (want_p, want_s) = w4a4::quantize_rows(&bits_of(&x), m, k, input_scale)?;
            let what = format!("m {m} k {k} input_scale {input_scale:e}");
            let (got_p, got_s) = (host_u8(gpu, &packed)?, host_u8(gpu, &scales)?);
            if let Some(at) = got_s.iter().zip(&want_s).position(|(a, b)| a != b) {
                return Err(format!(
                    "{what}: block scale {at} is {:#04x}, the reference {:#04x}",
                    got_s[at], want_s[at]
                ));
            }
            if let Some(at) = got_p.iter().zip(&want_p).position(|(a, b)| a != b) {
                return Err(format!(
                    "{what}: packed byte {at} is {:#04x}, the reference {:#04x}",
                    got_p[at], want_p[at]
                ));
            }
            checked += got_p.len() * 2;
        }
    }
    println!("INFO gemm_w4a4_quantize: {checked} codes and their scales equal the reference");
    Ok(())
}

/// One W4A4 product on the GPU from BF16 `x` and an NVFP4 weight, against the reference at
/// `rows` (all when `None`): bit for bit, then within the float64 bound. Returns the outputs.
#[allow(clippy::too_many_arguments)]
fn product_against_reference(
    gpu: &Gpu,
    w4a4: &GemmW4a4Kernels,
    what: &str,
    x: &[Bf16],
    (packed, scales, global): (&[u8], &[u8], f32),
    input_scale: f32,
    (m, n, k): (usize, usize, usize),
    rows: Option<&[usize]>,
) -> Result<Vec<u16>, String> {
    let xd = upload_bf16(gpu, x)?;
    let (a, sa) = quantize(gpu, w4a4, &xd, (m, k), input_scale)?;
    let (b, sb) = (device_u8(gpu, packed)?, device_u8(gpu, scales)?);
    let mut y = zeroed(gpu, m * n)?;
    let alpha = input_scale * global;
    w4a4.matmul_t(gpu.stream(), (&a, &sa), (&b, &sb), alpha, m, n, k, &mut y)
        .map_err(text)?;
    let got = bits(gpu, &y)?;
    let (a_host, sa_host) = (host_u8(gpu, &a)?, host_u8(gpu, &sa)?);
    let all: Vec<usize> = (0..m).collect();
    let rows = rows.unwrap_or(&all);
    let pick = |v: &[u8], per: usize| -> Vec<u8> {
        rows.iter()
            .flat_map(|&r| v[r * per..][..per].iter().copied())
            .collect()
    };
    let (ar, sar) = (pick(&a_host, k / 2), pick(&sa_host, k / 16));
    let r = rows.len();
    let want = w4a4::gemm((&ar, &sar), (packed, scales), alpha, r, n, k)?;
    let got_rows: Vec<u16> = rows
        .iter()
        .flat_map(|&i| got[i * n..][..n].iter().copied())
        .collect();
    same_bits(what, &got_rows, &want)?;
    let exact = w4a4::exact((&ar, &sar), (packed, scales), alpha, r, n, k)?;
    let got_f: Vec<f64> = got_rows
        .iter()
        .map(|&b| f64::from(Bf16::from_bits(b).to_f32()))
        .collect();
    let want_f: Vec<f64> = exact.iter().map(|e| e.0).collect();
    expect_pass(what, &got_f, &want_f, &|i| w4a4::bound(exact[i].1, k))?;
    Ok(got)
}

fn gemm_w4a4_equals_reference(gpu: &Gpu, _scratch: &Path) -> Result<(), String> {
    let w4a4 = GemmW4a4Kernels::load(gpu.context()).map_err(text)?;
    let sanitizer = crate::under_sanitizer();
    // Edges: one row; rows off the 128-row tile; one stage; three stages; two column tiles.
    let mut shapes = vec![
        (1usize, 128usize, 128usize),
        (17, 128, 384),
        (130, 256, 128),
        (300, 384, 1024),
    ];
    if !sanitizer {
        shapes.extend(SERVED.iter().map(|&(n, k)| (257, n, k)));
    }
    for (i, &(m, n, k)) in shapes.iter().enumerate() {
        let seed = 7100 + 10 * i as u64;
        let input_scale = INPUT_SCALES[i % 3];
        let x = activations(seed, m, k, 6.0 * f64::from(input_scale) * 20.0);
        let packed = random_packed(seed + 1, n * k / 2);
        let scales = random_scales(seed + 2, n * k / 16);
        let global = GLOBALS[i % GLOBALS.len()];
        // The served shapes are compared at sampled rows (each a full row of `n` outputs).
        let sampled = [0usize, 3, 64, 127, 128, 200, m - 1];
        let rows = (m > 200).then_some(&sampled[..]);
        product_against_reference(
            gpu,
            &w4a4,
            &format!("gemm_w4a4_mma m {m} n {n} k {k}"),
            &x,
            (&packed, &scales, global),
            input_scale,
            (m, n, k),
            rows,
        )?;
    }
    println!(
        "INFO gemm_w4a4: the accumulator carried across up to {} chained MMAs follows rz32(C + \
         the step's exact sum), as the references assume",
        if sanitizer { 1024 / 64 } else { 12288 / 64 }
    );
    Ok(())
}

fn gemm_w4a4_on_checkpoint_tiles(gpu: &Gpu, _scratch: &Path) -> Result<(), String> {
    let Some(dir) = crate::args::arg_value("--model-dir") else {
        println!("INFO gemm_w4a4_on_checkpoint_tiles: nothing to check without --model-dir");
        return Ok(());
    };
    let ckpt = torclm_model::Checkpoint::open(Path::new(&dir)).map_err(text)?;
    let layer = "model.layers.0.";
    let names = [
        "self_attn.q_proj.",
        "self_attn.o_proj.",
        "mlp.gate_proj.",
        "mlp.down_proj.",
    ];
    if !ckpt
        .tensors
        .contains_key(&format!("{layer}{}weight_scale_2", names[0]))
    {
        println!(
            "INFO gemm_w4a4_on_checkpoint_tiles: nothing to check, the checkpoint is not NVFP4"
        );
        return Ok(());
    }
    if !ckpt
        .tensors
        .contains_key(&format!("{layer}{}input_scale", names[0]))
    {
        println!(
            "INFO gemm_w4a4_on_checkpoint_tiles: nothing to check, the checkpoint is weight-only \
             NVFP4 (no input_scale)"
        );
        return Ok(());
    }
    let w4a4 = GemmW4a4Kernels::load(gpu.context()).map_err(text)?;
    let read = |name: String| ckpt.read_tensor_bytes(&name).map_err(text);
    let scalar = |name: String| -> Result<f32, String> {
        let b = read(name)?;
        Ok(f32::from_le_bytes([b[0], b[1], b[2], b[3]]))
    };
    for (i, proj) in names.iter().enumerate() {
        let base = format!("{layer}{proj}");
        let packed = read(format!("{base}weight"))?;
        let scales = read(format!("{base}weight_scale"))?;
        let (global, input_scale) = (
            scalar(format!("{base}weight_scale_2"))?,
            scalar(format!("{base}input_scale"))?,
        );
        let info = &ckpt.tensors[&format!("{base}weight")];
        let k = 2 * info.shape[1] as usize;
        let n = 256usize;
        let (packed, scales) = (&packed[..n * k / 2], &scales[..n * k / 16]);
        // Activations of the order the static input scale was calibrated for: its 6 · 448 is the
        // largest value the quantization keeps unsaturated.
        let m = 33usize;
        let x = activations(7300 + i as u64, m, k, 6.0 * f64::from(input_scale) * 64.0);
        product_against_reference(
            gpu,
            &w4a4,
            &format!(
                "gemm_w4a4_mma on {base}weight rows 0..{n} (k {k}, input_scale {input_scale:e})"
            ),
            &x,
            (packed, scales, global),
            input_scale,
            (m, n, k),
            None,
        )?;
    }
    Ok(())
}

fn gemm_w4a4_rows_are_invariant(gpu: &Gpu, _scratch: &Path) -> Result<(), String> {
    let w4a4 = GemmW4a4Kernels::load(gpu.context()).map_err(text)?;
    let (n, k, input_scale) = (256usize, 1024usize, INPUT_SCALES[0]);
    // Up to the largest prompt chunk (8,192 rows, 0.9.0 W2).
    let x = activations(7400, INVARIANT_MAX_ROWS, k, 1.0);
    let w = (
        random_packed(7401, n * k / 2),
        random_scales(7402, n * k / 16),
    );
    let run = |m: usize, from: usize| -> Result<Vec<u16>, String> {
        let xd = upload_bf16(gpu, &x[from * k..(from + m) * k])?;
        let (a, sa) = quantize(gpu, &w4a4, &xd, (m, k), input_scale)?;
        let (b, sb) = (device_u8(gpu, &w.0)?, device_u8(gpu, &w.1)?);
        let mut y = zeroed(gpu, m * n)?;
        w4a4.matmul_t(gpu.stream(), (&a, &sa), (&b, &sb), 0.37, m, n, k, &mut y)
            .map_err(text)?;
        bits(gpu, &y)
    };
    let all = run(INVARIANT_MAX_ROWS, 0)?;
    for (m, from) in [
        (1usize, 0usize),
        (17, 0),
        (17, 130),
        (128, 172),
        (300, 0),
        (2048, 4096),
        (4096, 0),
        (4096, 4000),
        (1000, 7192),
    ] {
        let part = run(m, from)?;
        same_bits(
            &format!(
                "rows {from}..{} alone against within {INVARIANT_MAX_ROWS}",
                from + m
            ),
            &part,
            &all[from * n..(from + m) * n],
        )?;
    }
    Ok(())
}

/// The largest batch of `gemm_w4a4_rows_are_invariant`: W2's largest prompt chunk.
const INVARIANT_MAX_ROWS: usize = 8192;

fn w4a4_planted(gpu: &Gpu, _scratch: &Path) -> Result<(), String> {
    let w4a4 = GemmW4a4Kernels::load(gpu.context()).map_err(text)?;
    let (m, n, k, input_scale) = (40usize, 128usize, 512usize, INPUT_SCALES[0]);
    let x = activations(7500, m, k, 6.0 * f64::from(input_scale) * 20.0);
    let (packed, scales) = (
        random_packed(7501, n * k / 2),
        random_scales(7502, n * k / 16),
    );
    let global = GLOBALS[0];
    let alpha = input_scale * global;
    let (want_a, want_sa) = w4a4::quantize_rows(&bits_of(&x), m, k, input_scale)?;
    let want = w4a4::gemm((&want_a, &want_sa), (&packed, &scales), alpha, m, n, k)?;
    let xd = upload_bf16(gpu, &x)?;
    let (b, sb) = (device_u8(gpu, &packed)?, device_u8(gpu, &scales)?);
    let product = |a: &[u8], sa: &[u8], alpha: f32| -> Result<Vec<u16>, String> {
        let (a, sa) = (device_u8(gpu, a)?, device_u8(gpu, sa)?);
        let mut y = zeroed(gpu, m * n)?;
        w4a4.matmul_t(gpu.stream(), (&a, &sa), (&b, &sb), alpha, m, n, k, &mut y)
            .map_err(text)?;
        bits(gpu, &y)
    };
    let (good_a, good_sa) = quantize(gpu, &w4a4, &xd, (m, k), input_scale)?;
    let (good_a, good_sa) = (host_u8(gpu, &good_a)?, host_u8(gpu, &good_sa)?);
    same_bits("unplanted", &product(&good_a, &good_sa, alpha)?, &want)?;
    let (wrong_a, wrong_sa) = quantize(gpu, &w4a4, &xd, (m, k), input_scale * 1.5)?;
    let (wrong_a, wrong_sa) = (host_u8(gpu, &wrong_a)?, host_u8(gpu, &wrong_sa)?);
    let mut next_sa = good_sa.clone();
    next_sa.rotate_left(1);
    let swapped: Vec<u8> = good_a.iter().map(|b| b.rotate_left(4)).collect();
    // The two fragment registers of an MMA's `k` halves exchanged (`a[0]`/`a[1]` against
    // `a[2]`/`a[3]`, fp4mma's layout): the first and last 16 bytes of every 32-byte (64-value)
    // group of a row, as a wrong ldmatrix address would load them. The scales stay in place.
    let mut pair_swapped = good_a.clone();
    for group in pair_swapped.as_chunks_mut::<32>().0 {
        let (lo, hi) = group.split_at_mut(16);
        lo.swap_with_slice(hi);
    }
    let faults: [(&str, Vec<u16>); 5] = [
        (
            "w4a4_planted_wrong_input_scale",
            product(&wrong_a, &wrong_sa, alpha)?,
        ),
        (
            "w4a4_planted_next_block_scale",
            product(&good_a, &next_sa, alpha)?,
        ),
        (
            "w4a4_planted_alpha_missing",
            product(&good_a, &good_sa, 1.0)?,
        ),
        (
            "w4a4_planted_nibble_swap",
            product(&swapped, &good_sa, alpha)?,
        ),
        (
            "gemm_w4a4_planted_fragment_pair_swapped",
            product(&pair_swapped, &good_sa, alpha)?,
        ),
    ];
    for (name, got) in faults {
        let differ = got.iter().zip(&want).filter(|(g, w)| g != w).count();
        if differ == 0 {
            return Err(format!(
                "{name}: the planted fault gives the reference's bits"
            ));
        }
        println!(
            "INFO {name}: caught, {differ} of {} outputs differ",
            want.len()
        );
    }
    Ok(())
}

fn w4a4_decode_rows_equal_w4a16(gpu: &Gpu, _scratch: &Path) -> Result<(), String> {
    let mut kernels = Kernels::load(gpu.context()).map_err(text)?;
    let (n, k, input_scale) = (512usize, 1024usize, INPUT_SCALES[1]);
    let (packed, scales) = (
        device_u8(gpu, &random_packed(7600, n * k / 2))?,
        device_u8(gpu, &random_scales(7601, n * k / 16))?,
    );
    let weight = LinearWeight::Nvfp4 {
        w: Nvfp4Weight {
            packed: &packed,
            scales: &scales,
            global: GLOBALS[1],
        },
        input_scale,
    };
    let rows_max = 17usize;
    let x = upload_bf16(gpu, &activations(7602, rows_max, k, 1.0))?;
    let mut scratch = A8Scratch::new_a4(gpu, rows_max, k).map_err(text)?;
    let mut run = |kernels: &Kernels, rows: usize| -> Result<Vec<u16>, String> {
        let mut y = zeroed(gpu, rows * n)?;
        linear(
            gpu,
            kernels,
            &x,
            weight,
            Projection::Down,
            &mut scratch,
            rows,
            n,
            k,
            &mut y,
        )
        .map_err(text)?;
        bits(gpu, &y)
    };
    // W4A4's route (what `--gemm-a fp4` serves, 0.8.0 W3), then 0.6.0's GEMV route.
    let w4a4_route = LinearRoute::TcForDecodeRows {
        formats: TcFormats::NVFP4.union(TcFormats::W4A4),
    };
    for route in [w4a4_route, LinearRoute::GemvForSmallBatches] {
        kernels.linear_route = route;
        for rows in 1..=16 {
            kernels.gemm_a = GemmInput::Bf16;
            let w4a16 = run(&kernels, rows)?;
            kernels.gemm_a = GemmInput::Fp4;
            let fp4 = run(&kernels, rows)?;
            same_bits(
                &format!(
                    "a decode step of {rows} rows, gemm_a=fp4, route {}",
                    route.as_str()
                ),
                &fp4,
                &w4a16,
            )?;
        }
    }
    kernels.linear_route = w4a4_route;
    kernels.gemm_a = GemmInput::Fp4;
    let fp4 = run(&kernels, rows_max)?;
    let w4a4 = GemmW4a4Kernels::load(gpu.context()).map_err(text)?;
    let (a, sa) = quantize(gpu, &w4a4, &x, (rows_max, k), input_scale)?;
    let mut y = zeroed(gpu, rows_max * n)?;
    w4a4.matmul_t(
        gpu.stream(),
        (&a, &sa),
        (&packed, &scales),
        input_scale * GLOBALS[1],
        rows_max,
        n,
        k,
        &mut y,
    )
    .map_err(text)?;
    same_bits(
        "a step of 17 rows, gemm_a=fp4, against the W4A4 kernels",
        &fp4,
        &bits(gpu, &y)?,
    )?;
    kernels.gemm_a = GemmInput::Bf16;
    if run(&kernels, rows_max)? == fp4 {
        return Err("a step of 17 rows gives the same bits in W4A16 and W4A4".into());
    }
    println!(
        "INFO w4a4_decode_rows: steps of 1 to 16 rows are W4A16 under gemm_a=fp4; 17 rows W4A4"
    );
    Ok(())
}
