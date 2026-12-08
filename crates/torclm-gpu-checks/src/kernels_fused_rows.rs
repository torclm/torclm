//! Checks of the fused row kernels: `add_rmsnorm_rows` (the residual add and the RMSNorm after
//! it) and `qk_norm_rope_store` (the per-head norms of the queries and keys, RoPE and the KV-cache
//! write).
//!
//! - `*_equals_chain`: each fused kernel against the chain of kernels it replaces, raw bits, every
//!   value of every output (the whole caches too, so a stray write shows), at every decode batch
//!   of 1 to 32 rows and at prompt chunks at the tile edges and beyond (63, 64, 65, 1,207 and
//!   2,048 rows). The fused kernels keep the chain's arithmetic and order, so any difference
//!   fails. `qk_norm_rope_store` also runs at 2 + 1 and 5 + 1 heads a row, so that the last
//!   block has idle warps (no served shape gives any).
//! - `*_matches_cpu`: the kit (`docs/kernels.md`): the float64 reference with the chain's bounds
//!   (`bounds::add` and `bounds::rms_norm`; `bounds::rope_of_norm` for a rotation of norm
//!   outputs), an exact-input case at bound zero, planted faults caught where they were planted.
//! - `fused_rows_refuse_wrong_lengths`: refusals, with nothing launched.
//! - `*_bench`: information, each fused kernel and the chain it replaces at the largest served
//!   shape.

mod qk;
mod qk_cpu;

use std::path::Path;

use cuda_core::DeviceBuffer;
use torclm_gpu::{Gpu, GpuError};
use torclm_kernels::Bf16;
use torclm_kernels::add::AddKernels;
use torclm_kernels::add_rmsnorm::AddRmsnormKernels;
use torclm_kernels::launches;
use torclm_kernels::rmsnorm::RmsnormKernels;
use torclm_reference::compare::bounds;
use torclm_reference::ops;

use crate::checks::Check;
use crate::kernels_rows::{EPS, ceiling_gb_s, mean_square_four_rows, text, zeroed};
use crate::kit::{
    bench, download, exact_in_fp32, expect_pass, expect_planted, random_bf16, small_integers,
    time_median, upload,
};

/// Every check of the fused row kernels, in the order they run.
pub fn all() -> Vec<Check> {
    vec![
        ("add_rmsnorm_equals_chain", add_rmsnorm_equals_chain),
        ("add_rmsnorm_matches_cpu", add_rmsnorm_matches_cpu),
        ("add_rmsnorm_bench", add_rmsnorm_bench),
        ("qk_norm_rope_equals_chain", qk::equals_chain),
        ("qk_norm_rope_matches_cpu", qk_cpu::matches_cpu),
        ("qk_norm_rope_bench", qk::bench),
        (
            "fused_rows_refuse_wrong_lengths",
            fused_rows_refuse_wrong_lengths,
        ),
    ]
}

/// The served model's hidden size.
const HIDDEN: usize = 4096;

/// The row counts of the chain comparisons: every decode batch of 1 to 32 rows (which holds the
/// prompt chunks of 1, 15 and 17 rows), the chunks at a 64-row tile's edges, an odd long chunk and
/// a full one.
fn chain_rows() -> impl Iterator<Item = usize> {
    (1..=32).chain([63, 64, 65, 1207, 2048])
}

/// The first `len` values of `buffer` as raw BF16 bits, after the queued work.
pub(crate) fn bits(gpu: &Gpu, buffer: &DeviceBuffer<Bf16>) -> Result<Vec<u16>, String> {
    let host = buffer.to_host_vec(gpu.stream()).map_err(text)?;
    gpu.stream().synchronize().map_err(text)?;
    Ok(host.iter().map(|v| v.to_bits()).collect())
}

/// The first index where `got` and `want` differ, with both values' bits, as text.
pub(crate) fn same_bits(what: &str, got: &[u16], want: &[u16]) -> Result<(), String> {
    if got.len() != want.len() {
        return Err(format!("{what}: {} values for {}", got.len(), want.len()));
    }
    match (0..got.len()).find(|&i| got[i] != want[i]) {
        Some(i) => Err(format!(
            "{what}: value {i} has bits {:#06x}, the chain's {:#06x}",
            got[i], want[i]
        )),
        None => Ok(()),
    }
}

/// `rows` rows of `width` for an add: random values, and from 17 rows on a row whose sum is zero
/// (`b = -a`: the norm's `eps` keeps the divide finite) and a row of large values.
fn add_inputs(rows: usize, width: usize, seed: u64) -> (Vec<f64>, Vec<f64>) {
    let mut a = random_bf16(seed, rows * width, 4.0);
    let mut b = random_bf16(seed + 1, rows * width, 4.0);
    if rows >= 17 {
        for j in 3 * width..4 * width {
            b[j] = -a[j];
        }
        a[5 * width..6 * width].copy_from_slice(&random_bf16(seed + 2, width, 3.0e4));
        b[5 * width..6 * width].copy_from_slice(&random_bf16(seed + 3, width, 3.0e4));
    }
    (a, b)
}

/// The fused kernel's two outputs, `sum` and `out`, for `a + b` and `weight`.
fn add_rmsnorm_run(
    gpu: &Gpu,
    kernels: &AddRmsnormKernels,
    (a, b): (&DeviceBuffer<Bf16>, &DeviceBuffer<Bf16>),
    weight: &DeviceBuffer<Bf16>,
    (rows, width): (usize, usize),
    eps: f32,
) -> Result<(DeviceBuffer<Bf16>, DeviceBuffer<Bf16>), String> {
    let (mut sum, mut out) = (zeroed(gpu, rows * width)?, zeroed(gpu, rows * width)?);
    kernels
        .add_rmsnorm(
            gpu.stream(),
            (a, b),
            weight,
            &mut sum,
            &mut out,
            rows,
            width,
            eps,
        )
        .map_err(text)?;
    Ok((sum, out))
}

fn add_rmsnorm_equals_chain(gpu: &Gpu, _scratch: &Path) -> Result<(), String> {
    let fused = AddRmsnormKernels::load(gpu.context()).map_err(text)?;
    let add = AddKernels::load(gpu.context()).map_err(text)?;
    let rmsnorm = RmsnormKernels::load(gpu.context()).map_err(text)?;
    let s = gpu.stream();
    // The hidden size, a head's width, and a width that is not a multiple of the 256 threads.
    for width in [HIDDEN, 128, 300] {
        let weight = upload(gpu, &random_bf16(400 + width as u64, width, 2.0))?;
        for rows in chain_rows() {
            let (a, b) = add_inputs(rows, width, 410 + rows as u64);
            let (a, b) = (upload(gpu, &a)?, upload(gpu, &b)?);
            let n = rows * width;
            let (mut sum, mut out) = (zeroed(gpu, n)?, zeroed(gpu, n)?);
            add.add(s, &a, &b, &mut sum, n).map_err(text)?;
            rmsnorm
                .rmsnorm(s, &sum, &weight, &mut out, rows, width, EPS)
                .map_err(text)?;
            let (got_sum, got_out) =
                add_rmsnorm_run(gpu, &fused, (&a, &b), &weight, (rows, width), EPS)?;
            let what = format!("add_rmsnorm {rows} rows of {width}");
            same_bits(
                &format!("{what}, sum"),
                &bits(gpu, &got_sum)?,
                &bits(gpu, &sum)?,
            )?;
            same_bits(
                &format!("{what}, norm"),
                &bits(gpu, &got_out)?,
                &bits(gpu, &out)?,
            )?;
        }
        println!(
            "INFO add_rmsnorm, rows of {width}: the sum and the norm are bit-identical to \
             add_apply then rmsnorm_rows at 1 to 32, 63, 64, 65, 1207 and 2048 rows, every value"
        );
    }
    Ok(())
}

fn add_rmsnorm_matches_cpu(gpu: &Gpu, _scratch: &Path) -> Result<(), String> {
    let kernels = AddRmsnormKernels::load(gpu.context()).map_err(text)?;
    // The sum against `ops::add` (`bounds::add`), the norm against `ops::rms_norm` of the sum the
    // kernel wrote (`bounds::rms_norm`): each part held to its own bound, on its own input.
    let run = |a: &[f64], b: &[f64], weight: &[f64], width: usize, eps: f32| {
        let rows = a.len() / width;
        let (sum, out) = add_rmsnorm_run(
            gpu,
            &kernels,
            (&upload(gpu, a)?, &upload(gpu, b)?),
            &upload(gpu, weight)?,
            (rows, width),
            eps,
        )?;
        Ok::<_, String>((download(gpu, &sum)?, download(gpu, &out)?))
    };
    for width in [HIDDEN, 128, 300] {
        for rows in [1, 17, 1143] {
            let (a, b) = add_inputs(rows, width, 420 + rows as u64);
            let weight = random_bf16(421, width, 2.0);
            let (sum, out) = run(&a, &b, &weight, width, EPS)?;
            let what = format!("add_rmsnorm {rows} rows of {width}");
            let want_sum = ops::add(&a, &b);
            expect_pass(&format!("{what}, sum"), &sum, &want_sum, &|i| {
                bounds::add(want_sum[i])
            })?;
            let want = ops::rms_norm(&sum, width, &weight, f64::from(EPS));
            expect_pass(&format!("{what}, norm"), &out, &want, &|i| {
                bounds::rms_norm(want[i])
            })?;
        }
    }
    // The exact-input case: `a + b` integers whose sum has mean square 4 (each sum is `a`'s
    // value, `b` moves half of it into `a`'s twin), `eps = 0`, integer weights: the sum, `inv =
    // 0.5` and every product are exact.
    for width in [HIDDEN, 128] {
        if !exact_in_fp32(width, 2) {
            return Err(format!(
                "a sum of {width} squares of at most 4 is not exact"
            ));
        }
        let rows = 17;
        let sums = mean_square_four_rows(rows, width, 430);
        let b: Vec<f64> = sums.iter().map(|&x| (x / 2.0).trunc()).collect();
        let a: Vec<f64> = sums.iter().zip(&b).map(|(x, y)| x - y).collect();
        let weight = small_integers(431, width, 8);
        let (sum, out) = run(&a, &b, &weight, width, 0.0)?;
        let what = format!("add_rmsnorm exact inputs, width {width}");
        expect_pass(&format!("{what}, sum"), &sum, &sums, &|_| bounds::exact())?;
        let want = ops::rms_norm(&sums, width, &weight, 0.0);
        expect_pass(&format!("{what}, norm"), &out, &want, &|_| bounds::exact())?;
    }
    // Planted faults: one weight value negated shows in the norm at that column only; one `b`
    // value changed (to 64, which no random `b` holds) shows in the sum at that place first.
    const COLUMN: usize = 1000;
    let (rows, width) = (17, HIDDEN);
    let (a, b) = (
        random_bf16(440, rows * width, 4.0),
        random_bf16(441, rows * width, 4.0),
    );
    let weight = random_bf16(442, width, 2.0);
    let mut faulty = weight.clone();
    faulty[COLUMN] = -weight[COLUMN];
    let (sum, out) = run(&a, &b, &faulty, width, EPS)?;
    let want = ops::rms_norm(&sum, width, &weight, f64::from(EPS));
    if want[COLUMN] == 0.0 {
        return Err("the planted column holds a zero result: the fault could not show".into());
    }
    expect_planted(
        "add_rmsnorm planted weight value",
        &out,
        &want,
        &|i| bounds::rms_norm(want[i]),
        &|i| i % width == COLUMN,
    )?;
    let at = 7 * width + 2053;
    let mut faulty = b.clone();
    faulty[at] = 64.0;
    let (sum, _) = run(&a, &faulty, &weight, width, EPS)?;
    let want_sum = ops::add(&a, &b);
    expect_planted(
        "add_rmsnorm planted b value",
        &sum,
        &want_sum,
        &|i| bounds::add(want_sum[i]),
        &|i| i == at,
    )
}

/// The fused kernel at the hidden size over 4,096 rows, then the chain it replaces. Bytes: `a`
/// and `b` read and `sum` and `out` written once each (the second pass's reads of `a` and `b` are
/// cache hits; the weight, 8 KB, is negligible). FLOP: per value the add, the square and its
/// addition, the two multiplies, 5 (a convention).
fn add_rmsnorm_bench(gpu: &Gpu, _scratch: &Path) -> Result<(), String> {
    let (rows, width) = (4096, HIDDEN);
    let n = rows * width;
    let fused = AddRmsnormKernels::load(gpu.context()).map_err(text)?;
    let add = AddKernels::load(gpu.context()).map_err(text)?;
    let rmsnorm = RmsnormKernels::load(gpu.context()).map_err(text)?;
    let (a, b) = (
        upload(gpu, &random_bf16(1, n, 4.0))?,
        upload(gpu, &random_bf16(2, n, 4.0))?,
    );
    let weight = upload(gpu, &random_bf16(3, width, 2.0))?;
    let (mut sum, mut out) = (zeroed(gpu, n)?, zeroed(gpu, n)?);
    let ceiling = ceiling_gb_s(gpu)?;
    let s = gpu.stream();
    bench(
        gpu,
        "add_rmsnorm_rows 4096 x 4096",
        4 * 2 * n as u64,
        5 * n as u64,
        ceiling,
        &mut || {
            fused.add_rmsnorm(s, (&a, &b), &weight, &mut sum, &mut out, rows, width, EPS)?;
            Ok(())
        },
    )?;
    let chain = time_median(gpu, "add_apply + rmsnorm_rows", &mut || {
        add.add(s, &a, &b, &mut sum, n)?;
        rmsnorm.rmsnorm(s, &sum, &weight, &mut out, rows, width, EPS)?;
        Ok(())
    })?;
    println!("INFO bench add_apply + rmsnorm_rows 4096 x 4096 (the chain): {chain:.1} µs");
    Ok(())
}

/// A refused launch: `launch` returns `KernelLaunch`, and the process's launch count did not move
/// (nothing reached the driver).
pub(crate) fn refused(
    what: &str,
    launch: impl FnOnce() -> Result<(), GpuError>,
) -> Result<(), String> {
    let before = launches::count();
    let outcome = match launch() {
        Err(GpuError::KernelLaunch { .. }) => Ok(()),
        Err(other) => Err(format!("{what}: wrong error: {other}")),
        Ok(()) => Err(format!("{what}: was accepted")),
    };
    if launches::count() != before {
        return Err(format!("{what}: a kernel was launched"));
    }
    outcome
}

fn fused_rows_refuse_wrong_lengths(gpu: &Gpu, _scratch: &Path) -> Result<(), String> {
    let kernels = AddRmsnormKernels::load(gpu.context()).map_err(text)?;
    let s = gpu.stream();
    let eight = upload(gpu, &random_bf16(1, 8, 1.0))?;
    let seven = upload(gpu, &random_bf16(2, 7, 1.0))?;
    let four = upload(gpu, &random_bf16(3, 4, 1.0))?;
    let (mut sum, mut out) = (zeroed(gpu, 8)?, zeroed(gpu, 8)?);
    let mut short = zeroed(gpu, 7)?;
    // Rows of `width` in buffers of eight values (two rows of four, one of eight).
    let call = |a: &DeviceBuffer<Bf16>,
                b: &DeviceBuffer<Bf16>,
                w: &DeviceBuffer<Bf16>,
                (sum, out): (&mut DeviceBuffer<Bf16>, &mut DeviceBuffer<Bf16>),
                width: usize,
                eps: f32| {
        kernels.add_rmsnorm(s, (a, b), w, sum, out, 8 / width.max(1), width, eps)
    };
    for (what, a, b, w, width, eps) in [
        ("a too short", &seven, &eight, &four, 4, EPS),
        ("b too short", &eight, &seven, &four, 4, EPS),
        ("weight too short", &eight, &eight, &seven, 8, EPS),
        ("eps not finite", &eight, &eight, &four, 4, f32::NAN),
        ("eps negative", &eight, &eight, &four, 4, -1e-6),
        ("rows of zero values", &eight, &eight, &four, 0, EPS),
    ] {
        refused(&format!("add_rmsnorm, {what}"), || {
            call(a, b, w, (&mut sum, &mut out), width, eps)
        })?;
    }
    refused("add_rmsnorm, sum too short", || {
        call(&eight, &eight, &four, (&mut short, &mut out), 4, EPS)
    })?;
    refused("add_rmsnorm, out too short", || {
        call(&eight, &eight, &four, (&mut sum, &mut short), 4, EPS)
    })?;
    call(&eight, &eight, &four, (&mut sum, &mut out), 4, EPS)
        .map_err(|e| format!("add_rmsnorm, exact sizes were refused: {e}"))?;
    s.synchronize().map_err(text)?;
    qk::refusals(gpu)
}
