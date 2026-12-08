//! Checks of SwiGLU and RMSNorm.

use std::path::Path;

use torclm_gpu::{Arena, Gpu, copy_file_to_device};
use torclm_kernels::Bf16;
use torclm_kernels::rmsnorm::RmsnormKernels;
use torclm_kernels::swiglu::SwigluKernels;
use torclm_reference::compare::bounds;
use torclm_reference::ops;

use super::{EPS, ceiling_gb_s, text, zeroed};
use crate::checks::PrivateDir;
use crate::kit::{
    bench, download, exact_in_fp32, expect_pass, expect_planted, random_bf16, small_integers,
    splitmix, upload,
};

// ---- swiglu ---------------------------------------------------------------------------------

const FFN: usize = 12_288;

/// Gates that every row starts with: the edges of SiLU (large positive, large negative where
/// `exp` is near its overflow at 88, zero, small).
const EDGE_GATES: [f64; 12] = [
    20.0, -20.0, 88.0, -88.0, 0.0, 1.0, -1.0, 30.0, -30.0, 60.0, -60.0, 0.5,
];

fn swiglu_gates(rows: usize, seed: u64) -> Vec<f64> {
    let mut gate = random_bf16(seed, rows * FFN, 6.0);
    for row in gate.chunks_mut(FFN) {
        row[..EDGE_GATES.len()].copy_from_slice(&EDGE_GATES);
    }
    gate
}

/// The fused gate/up projection's output for rows of `FFN` gates and `FFN` up values: each row
/// the gates, then the up values.
pub(crate) fn fuse_rows(gate: &[f64], up: &[f64], width: usize) -> Vec<f64> {
    gate.chunks(width)
        .zip(up.chunks(width))
        .flat_map(|(g, u)| g.iter().chain(u).copied())
        .collect()
}

pub(super) fn swiglu_matches_cpu(gpu: &Gpu, _scratch: &Path) -> Result<(), String> {
    let kernels = SwigluKernels::load(gpu.context()).map_err(text)?;
    let stream = gpu.stream();
    // The kernel reads the fused `[row][gate | up]` layout; the reference takes the two apart.
    let run = |gate: &[f64], up: &[f64]| -> Result<Vec<f64>, String> {
        let mut out = zeroed(gpu, gate.len())?;
        let gate_up = upload(gpu, &fuse_rows(gate, up, FFN))?;
        kernels
            .swiglu(stream, &gate_up, &mut out, gate.len() / FFN, FFN)
            .map_err(text)?;
        download(gpu, &out)
    };
    for rows in [1, 17, 1143, 4096] {
        let gate = swiglu_gates(rows, 50 + rows as u64);
        let up = random_bf16(60 + rows as u64, rows * FFN, 4.0);
        let want = ops::swiglu(&gate, &up);
        expect_pass(
            &format!("swiglu {rows} rows"),
            &run(&gate, &up)?,
            &want,
            &|i| bounds::swiglu(want[i]),
        )?;
    }
    // The exact-input case. Gates from 20 up are far enough past the knee that
    // `round(silu(g)) == g` in FP32 and float64 alike (`silu(g)` is `g` less 2e-9 of itself, a
    // thousandth of half a BF16 step), and zero gives zero: no `exp` result decides a rounding.
    // The product of two small integers is exact in FP32, so the bound is zero.
    let rows = 17;
    let mut state = 70;
    let gate: Vec<f64> = (0..rows * FFN)
        .map(|i| {
            if i % 7 == 0 {
                0.0
            } else {
                20.0 + (splitmix(&mut state) % 237) as f64
            }
        })
        .collect();
    let up = small_integers(71, rows * FFN, 16);
    let want = ops::swiglu(&gate, &up);
    expect_pass("swiglu exact inputs", &run(&gate, &up)?, &want, &|_| {
        bounds::exact()
    })?;
    // The planted fault: one `up` value negated, at an element whose result is large.
    let gate = swiglu_gates(rows, 80);
    let up = random_bf16(81, rows * FFN, 4.0);
    let want = ops::swiglu(&gate, &up);
    let planted = (5000..want.len())
        .find(|&i| want[i].abs() > 0.05)
        .ok_or("no element with a large result to plant a fault in")?;
    let mut faulty = up.clone();
    faulty[planted] = -up[planted];
    expect_planted(
        "swiglu planted up value",
        &run(&gate, &faulty)?,
        &want,
        &|i| bounds::swiglu(want[i]),
        &|i| i == planted,
    )
}

// ---- rmsnorm --------------------------------------------------------------------------------

/// `rows` rows of `width` integers whose mean square is exactly 4 (`eps = 0` then gives
/// `rsqrt(4) = 0.5`, exact): every row starts as all twos (square 4) and some groups keep
/// their sum of squares with other values: four twos (16) become one 4 and three zeros, and 64
/// twos (256) become one 16 and 63 zeros. The sum of squares, `4 * width`, is exact in FP32 in
/// every order, so only a wrong kernel can miss it, and the normalized values are exact.
pub(crate) fn mean_square_four_rows(rows: usize, width: usize, seed: u64) -> Vec<f64> {
    assert!(width.is_multiple_of(64));
    let mut state = seed;
    let mut x = Vec::with_capacity(rows * width);
    for r in 0..rows {
        let mut mags = vec![2.0f64; width];
        let big = (r % (width / 64)) * 64;
        mags[big..big + 64].fill(0.0);
        mags[big] = 16.0;
        for g in (0..width / 4).filter(|g| (r + g) % 5 == 0) {
            let at = g * 4;
            if at >= big && at < big + 64 {
                continue;
            }
            mags[at..at + 4].fill(0.0);
            mags[at] = 4.0;
        }
        x.extend(
            mags.iter()
                .map(|&m| if splitmix(&mut state) & 1 == 0 { m } else { -m }),
        );
    }
    x
}

pub(super) fn rmsnorm_matches_cpu(gpu: &Gpu, _scratch: &Path) -> Result<(), String> {
    let kernels = RmsnormKernels::load(gpu.context()).map_err(text)?;
    let stream = gpu.stream();
    let run = |x: &[f64], weight: &[f64], width: usize, eps: f32| -> Result<Vec<f64>, String> {
        let rows = x.len() / width;
        let mut out = zeroed(gpu, x.len())?;
        kernels
            .rmsnorm(
                stream,
                &upload(gpu, x)?,
                &upload(gpu, weight)?,
                &mut out,
                rows,
                width,
                eps,
            )
            .map_err(text)?;
        download(gpu, &out)
    };
    // 300 is not a multiple of the 256 threads of a block: threads 0 to 43 take two values.
    for width in [4096, 128, 300] {
        for rows in [1, 17, 1143, 4096] {
            let mut x = random_bf16(90 + rows as u64, rows * width, 4.0);
            if rows >= 17 {
                // An all-zero row (the output is zero: `eps` keeps the divide finite) and a row
                // of large values (a sum of squares near 10^13).
                x[3 * width..4 * width].fill(0.0);
                x[5 * width..6 * width].copy_from_slice(&random_bf16(91, width, 6.0e4));
            }
            let weight = random_bf16(92, width, 2.0);
            let want = ops::rms_norm(&x, width, &weight, f64::from(EPS));
            expect_pass(
                &format!("rmsnorm {rows} rows of {width}"),
                &run(&x, &weight, width, EPS)?,
                &want,
                &|i| bounds::rms_norm(want[i]),
            )?;
        }
    }
    // The exact-input case: mean square 4 and `eps = 0`, integer weights.
    for width in [4096, 128] {
        let rows = 17;
        // The sum of squares, 4 * width, stays below 2^24: exact in any order.
        if !exact_in_fp32(width, 2) {
            return Err(format!(
                "a sum of {width} squares of at most 4 is not exact in FP32"
            ));
        }
        let x = mean_square_four_rows(rows, width, 100);
        let weight = small_integers(101, width, 8);
        let want = ops::rms_norm(&x, width, &weight, 0.0);
        expect_pass(
            &format!("rmsnorm exact inputs, width {width}"),
            &run(&x, &weight, width, 0.0)?,
            &want,
            &|_| bounds::exact(),
        )?;
    }
    // The planted fault: one weight value negated. Every row's value at that column differs, and
    // the first mismatch is that column of row 0.
    const COLUMN: usize = 1000;
    let (rows, width) = (17, 4096);
    let x = random_bf16(110, rows * width, 4.0);
    let weight = random_bf16(111, width, 2.0);
    let want = ops::rms_norm(&x, width, &weight, f64::from(EPS));
    if want[COLUMN] == 0.0 {
        return Err("the planted column holds a zero result: the fault could not show".into());
    }
    let mut faulty = weight.clone();
    faulty[COLUMN] = -weight[COLUMN];
    expect_planted(
        "rmsnorm planted weight value",
        &run(&x, &faulty, width, EPS)?,
        &want,
        &|i| bounds::rms_norm(want[i]),
        &|i| i % width == COLUMN,
    )
}

/// The weight comes from an arena region, as the model's weights will: `view_as` and the
/// view's buffer go straight into the launcher. The region sits off offset zero.
pub(super) fn rmsnorm_weight_from_arena_view(gpu: &Gpu, scratch: &Path) -> Result<(), String> {
    let (rows, width) = (17, 4096);
    let x = random_bf16(120, rows * width, 4.0);
    let weight = random_bf16(121, width, 2.0);
    let bytes: Vec<u8> = weight
        .iter()
        .map(|&w| ((w as f32).to_bits() >> 16) as u16)
        .flat_map(u16::to_le_bytes)
        .collect();
    let dir = PrivateDir::new(scratch)?;
    std::io::Write::write_all(&mut dir.create("weight.bin")?, &bytes).map_err(text)?;
    let mut arena = Arena::new(gpu, 1 << 20).map_err(text)?;
    arena.alloc("lead", 1).map_err(text)?;
    let region = arena.alloc("weight", bytes.len() as u64).map_err(text)?;
    if region.offset == 0 {
        return Err("the weight region starts at offset zero".into());
    }
    copy_file_to_device(gpu, &arena, &region, &dir.open("weight.bin")?, 0).map_err(text)?;
    let view = arena.view_as::<Bf16>(gpu, &region).map_err(text)?;

    let kernels = RmsnormKernels::load(gpu.context()).map_err(text)?;
    let mut out = zeroed(gpu, x.len())?;
    kernels
        .rmsnorm(
            gpu.stream(),
            &upload(gpu, &x)?,
            view.buffer(),
            &mut out,
            rows,
            width,
            EPS,
        )
        .map_err(text)?;
    let want = ops::rms_norm(&x, width, &weight, f64::from(EPS));
    expect_pass(
        "rmsnorm with its weight from an arena view",
        &download(gpu, &out)?,
        &want,
        &|i| bounds::rms_norm(want[i]),
    )?;
    Ok(())
}

/// Bytes moved: two inputs read, one output written. FLOP: 5 a value (`exp` counted as one, the
/// addition, the divide, the two multiplies), a convention rather than a throughput claim.
pub(super) fn swiglu_bench(gpu: &Gpu, _scratch: &Path) -> Result<(), String> {
    let (rows, n) = (4096, 4096 * FFN);
    let kernels = SwigluKernels::load(gpu.context()).map_err(text)?;
    let gate_up = upload(gpu, &random_bf16(1, 2 * n, 6.0))?;
    let mut out = zeroed(gpu, n)?;
    bench(
        gpu,
        "swiglu_apply 4096 x 12288",
        3 * 2 * n as u64,
        5 * n as u64,
        ceiling_gb_s(gpu)?,
        &mut || {
            kernels.swiglu(gpu.stream(), &gate_up, &mut out, rows, FFN)?;
            Ok(())
        },
    )
}

/// Bytes moved: the input read and the output written; the input is read twice by the kernel and
/// counted once, the second read being a cache hit (the weight, 8 KB, is negligible). FLOP: per
/// value the square, the addition into the sum, the multiply by the inverse and by the weight,
/// 4 operations (the per-row work is negligible).
pub(super) fn rmsnorm_bench(gpu: &Gpu, _scratch: &Path) -> Result<(), String> {
    let (rows, width) = (4096, 4096);
    let kernels = RmsnormKernels::load(gpu.context()).map_err(text)?;
    let x = upload(gpu, &random_bf16(1, rows * width, 4.0))?;
    let weight = upload(gpu, &random_bf16(2, width, 2.0))?;
    let mut out = zeroed(gpu, rows * width)?;
    let bytes = 2 * (rows * width * 2) as u64;
    bench(
        gpu,
        "rmsnorm_rows 4096 x 4096",
        bytes,
        4 * (rows * width) as u64,
        ceiling_gb_s(gpu)?,
        &mut || {
            kernels.rmsnorm(gpu.stream(), &x, &weight, &mut out, rows, width, EPS)?;
            Ok(())
        },
    )
}

#[cfg(test)]
mod tests {
    use torclm_kernels::rmsnorm::{sum_depth, terms_per_thread};
    use torclm_reference::bf16;

    use super::*;

    #[test]
    fn rmsnorm_sum_of_squares_is_far_below_one_bf16_step() {
        // `bounds::rms_norm` allows three BF16 steps, which assumes the inverse RMS is off by far
        // less than one step (a relative 2^-8). The kernel's depth gives Higham's relative error
        // of the sum of squares (all terms positive, so it is relative to the sum itself); the
        // inverse takes half of it. It must stay under a sixteenth of a step.
        assert_eq!(terms_per_thread(4096), 16);
        assert_eq!(sum_depth(4096), 1 + 16 + 5 + 7);
        assert_eq!(sum_depth(128), 1 + 1 + 5 + 7);
        for width in [128, 4096, 12_288] {
            let relative = bounds::gamma(sum_depth(width)) / 2.0;
            assert!(
                relative < 2f64.powi(-8) / 16.0,
                "width {width}: {relative:e}"
            );
        }
    }

    #[test]
    fn exact_input_rows_have_mean_square_four() {
        for width in [128, 4096] {
            let x = mean_square_four_rows(17, width, 5);
            assert!(x.iter().all(|&v| bf16::is_exact(v)));
            assert!(exact_in_fp32(width, 16));
            for row in x.chunks(width) {
                let sum: f64 = row.iter().map(|v| v * v).sum();
                assert_eq!(sum, 4.0 * width as f64);
                assert!(row.contains(&16.0) || row.contains(&-16.0));
                assert!(row.iter().any(|v| v.abs() == 4.0));
            }
        }
    }
}
