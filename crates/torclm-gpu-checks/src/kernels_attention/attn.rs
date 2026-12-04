//! Checks of `attention_reference`.

use std::path::Path;

use cuda_core::DeviceBuffer;
use torclm_gpu::{Gpu, GpuError};
use torclm_kernels::Bf16;
use torclm_kernels::attention::{AttentionKernels, SCORE_DEPTH};
use torclm_reference::compare::bounds;
use torclm_reference::ops::{self, Attention};

use super::{CAPACITY, HEAD_DIM, HEADS, KV_HEADS, SLOT};
use crate::kernels_rows::{ceiling_gb_s, text, upload_ids, zeroed};
use crate::kit::{
    bench, download, expect_pass, expect_planted, random_bf16, small_integers, upload,
};

/// The served score scale, `1 / sqrt(128)`, as the kernel takes it.
fn scale() -> f32 {
    (1.0 / (HEAD_DIM as f64).sqrt()) as f32
}

/// A pair of caches on the device and the same values on the host.
struct Caches {
    k: Vec<f64>,
    v: Vec<f64>,
    k_device: DeviceBuffer<Bf16>,
    v_device: DeviceBuffer<Bf16>,
}

impl Caches {
    fn new(gpu: &Gpu, k: Vec<f64>, v: Vec<f64>) -> Result<Self, String> {
        Ok(Self {
            k_device: upload(gpu, &k)?,
            v_device: upload(gpu, &v)?,
            k,
            v,
        })
    }

    /// Random caches over the whole capacity: keys in [-1, 1], values in [-2, 2], so a key past
    /// a row's position (a mask fault) holds a real, different value.
    fn random(gpu: &Gpu, seed: u64) -> Result<Self, String> {
        Self::new(
            gpu,
            random_bf16(seed, CAPACITY * SLOT, 1.0),
            random_bf16(seed + 1, CAPACITY * SLOT, 2.0),
        )
    }
}

/// Runs the kernel for rows at `device_positions` and returns its output.
fn run(
    gpu: &Gpu,
    kernels: &AttentionKernels,
    caches: &Caches,
    q: &[f64],
    device_positions: &[u32],
    scale: f32,
) -> Result<Vec<f64>, String> {
    let mut out = zeroed(gpu, q.len())?;
    kernels
        .attention(
            gpu.stream(),
            &upload(gpu, q)?,
            &caches.k_device,
            &caches.v_device,
            &upload_ids(gpu, device_positions)?,
            device_positions.len(),
            HEADS,
            KV_HEADS,
            HEAD_DIM,
            CAPACITY,
            scale,
            &mut out,
        )
        .map_err(text)?;
    download(gpu, &out)
}

/// The float64 reference for `tokens` rows at positions `first..first + tokens`, over the prefix
/// of the caches those rows can see.
fn reference(caches: &Caches, q: &[f64], first: usize, scale: f32) -> Attention {
    let tokens = q.len() / (HEADS * HEAD_DIM);
    let seen = (first + tokens) * SLOT;
    ops::attention(
        q,
        &caches.k[..seen],
        &caches.v[..seen],
        HEADS,
        KV_HEADS,
        HEAD_DIM,
        first,
        f64::from(scale),
    )
}

/// The bound of output element `i` of rows at positions `first..`: `bounds::attention` with that
/// (row, head)'s numbers from the reference and the kernel's own score depth.
fn bound(want: &Attention, first: usize, i: usize) -> f64 {
    let th = i / HEAD_DIM;
    let context = first + th / HEADS + 1;
    bounds::attention(
        want.out[i],
        want.max_abs_v[th],
        want.max_abs_score_terms[th],
        SCORE_DEPTH,
        context,
    )
}

/// What the check's percentage hides: the bound is one BF16 step at the result plus the FP32
/// terms, and a flip of a near tie uses the whole step, so the percentage sits near 100 whatever
/// the FP32 error is. This prints the FP32 part alone: the largest `(|got - want| - ulp(want))`
/// above zero as a share of the bound's FP32 terms (`bound - ulp(want)`), and how many values
/// differ from the float64 one at all (each by one step or less). It is information; the pass
/// or fail is [`expect_pass`]'s.
fn report_fp32_part(what: &str, got: &[f64], want: &[f64], bound: &dyn Fn(usize) -> f64) {
    let (mut worst, mut worst_excess, mut differ) = (0.0f64, 0.0f64, 0usize);
    for (i, (&g, &w)) in got.iter().zip(want).enumerate() {
        let diff = (g - w).abs();
        differ += usize::from(diff > 0.0);
        let step = torclm_reference::bf16::ulp(w);
        let excess = (diff - step).max(0.0);
        let terms = bound(i) - step;
        if terms > 0.0 {
            worst = worst.max(excess / terms);
        }
        worst_excess = worst_excess.max(excess);
    }
    println!(
        "INFO {what}: FP32 part, largest excess over one BF16 step {worst_excess:e}, {:.1}% of \
         the bound's FP32 terms; {differ} of {} values differ from float64",
        worst * 100.0,
        got.len()
    );
}

pub(super) fn attention_matches_cpu(gpu: &Gpu, _scratch: &Path) -> Result<(), String> {
    let kernels = AttentionKernels::load(gpu.context()).map_err(text)?;
    let caches = Caches::random(gpu, 1)?;
    // Decode: one row at the last position of a context of 1, 2, 31, 1,207 and 4,096 tokens.
    for context in [1usize, 2, 31, 1207, 4096] {
        let q = random_bf16(100 + context as u64, HEADS * HEAD_DIM, 1.0);
        let first = context - 1;
        let want = reference(&caches, &q, first, scale());
        let got = run(gpu, &kernels, &caches, &q, &[first as u32], scale())?;
        expect_pass(
            &format!("attention decode, context {context}"),
            &got,
            &want.out,
            &|i| bound(&want, first, i),
        )?;
        report_fp32_part(
            &format!("attention decode, context {context}"),
            &got,
            &want.out,
            &|i| bound(&want, first, i),
        );
    }
    // Prefill: 31 and 1,207 rows at positions 0..n; row t sees t + 1 keys.
    for rows in [31usize, 1207] {
        let q = random_bf16(200 + rows as u64, rows * HEADS * HEAD_DIM, 1.0);
        let positions: Vec<u32> = (0..rows as u32).collect();
        let want = reference(&caches, &q, 0, scale());
        let got = run(gpu, &kernels, &caches, &q, &positions, scale())?;
        expect_pass(
            &format!("attention prefill, {rows} rows"),
            &got,
            &want.out,
            &|i| bound(&want, 0, i),
        )?;
        report_fp32_part(
            &format!("attention prefill, {rows} rows"),
            &got,
            &want.out,
            &|i| bound(&want, 0, i),
        );
    }
    // A prefill that starts past position 0 (the second chunk of a long prompt).
    let (first, rows) = (1000usize, 40usize);
    let q = random_bf16(300, rows * HEADS * HEAD_DIM, 1.0);
    let positions: Vec<u32> = (first as u32..(first + rows) as u32).collect();
    let want = reference(&caches, &q, first, scale());
    let got = run(gpu, &kernels, &caches, &q, &positions, scale())?;
    expect_pass(
        "attention prefill from position 1000",
        &got,
        &want.out,
        &|i| bound(&want, first, i),
    )?;
    report_fp32_part(
        "attention prefill from position 1000",
        &got,
        &want.out,
        &|i| bound(&want, first, i),
    );

    // The planted faults: the device is given a position one too high for one row, so the
    // mask lets it see a key from the future. That row's output differs, no other row's does.
    let rows = 31;
    let q = random_bf16(400, rows * HEADS * HEAD_DIM, 1.0);
    let positions: Vec<u32> = (0..rows as u32).collect();
    let want = reference(&caches, &q, 0, scale());
    const PLANTED_ROW: usize = 17;
    let mut faulty = positions.clone();
    faulty[PLANTED_ROW] += 1;
    let got = run(gpu, &kernels, &caches, &q, &faulty, scale())?;
    expect_planted(
        "attention planted position in a prefill",
        &got,
        &want.out,
        &|i| bound(&want, 0, i),
        &|i| i / (HEADS * HEAD_DIM) == PLANTED_ROW,
    )?;
    // The same in decode, where the future key is a real cached one.
    let q = random_bf16(401, HEADS * HEAD_DIM, 1.0);
    let want = reference(&caches, &q, 1206, scale());
    let got = run(gpu, &kernels, &caches, &q, &[1207], scale())?;
    expect_planted(
        "attention planted position in a decode",
        &got,
        &want.out,
        &|i| bound(&want, 1206, i),
        &|i| i < HEADS * HEAD_DIM,
    )
}

/// The exact-input case. Softmax cannot be made exact in general (`exp` of a general score is
/// irrational), but it is when every score is the same: `exp(score - max)` is then exactly 1.
/// Every key position of a key/value head holds the same key, the dot products are sums of
/// small integer products (exact in FP32, any order), the weights are exactly 1, the sum of the
/// weights is the context (an integer), the weighted sum of small-integer values is an integer
/// below 2^24, and a context that is a power of two divides exactly. The result is the mean of
/// the visible values rounded to BF16: bound zero. Any wrong mask, head group or position shows
/// as a different mean.
pub(super) fn attention_exact_inputs(gpu: &Gpu, _scratch: &Path) -> Result<(), String> {
    let kernels = AttentionKernels::load(gpu.context()).map_err(text)?;
    let key_per_head = small_integers(500, KV_HEADS * HEAD_DIM, 8);
    let k: Vec<f64> = (0..CAPACITY)
        .flat_map(|_| key_per_head.iter().copied())
        .collect();
    let v = small_integers(501, CAPACITY * SLOT, 200);
    let caches = Caches::new(gpu, k, v)?;
    for context in [1usize, 2, 64, 1024, 4096] {
        let q = small_integers(600 + context as u64, HEADS * HEAD_DIM, 8);
        let first = context - 1;
        let want = reference(&caches, &q, first, 0.5);
        // A scale of one half is exact too, and both sides use it.
        let got = run(gpu, &kernels, &caches, &q, &[first as u32], 0.5)?;
        expect_pass(
            &format!("attention exact inputs, context {context}"),
            &got,
            &want.out,
            &|_| bounds::exact(),
        )?;
    }
    Ok(())
}

/// A score of about 10^4 makes `exp(score)` overflow in FP32 many times over; the maximum
/// subtracted first keeps it finite: the key's weight is 1, every other weight underflows to 0.
pub(super) fn attention_survives_a_huge_score(gpu: &Gpu, _scratch: &Path) -> Result<(), String> {
    let kernels = AttentionKernels::load(gpu.context()).map_err(text)?;
    let (context, huge) = (31usize, 7usize);
    let mut k = random_bf16(700, CAPACITY * SLOT, 1.0);
    k[huge * SLOT..][..SLOT].fill(100.0);
    let v = random_bf16(701, CAPACITY * SLOT, 2.0);
    let caches = Caches::new(gpu, k, v)?;
    // 128 products of 8 * 100, times the scale: about 9,051.
    let q = vec![8.0; HEADS * HEAD_DIM];
    let first = context - 1;
    let want = reference(&caches, &q, first, scale());
    let top = want.max_abs_score_terms.iter().copied().fold(0.0, f64::max);
    if !(8_000.0..12_000.0).contains(&top) {
        return Err(format!("the planted score is {top}, not about 10^4"));
    }
    let got = run(gpu, &kernels, &caches, &q, &[first as u32], scale())?;
    if let Some(i) = got.iter().position(|v| !v.is_finite()) {
        return Err(format!("output {i} is not finite: {}", got[i]));
    }
    expect_pass("attention with a huge score", &got, &want.out, &|i| {
        bound(&want, first, i)
    })?;
    // Stronger: the other weights are exactly 0 and the huge key's weight exactly 1, so the
    // output is that key's value, with no error at all.
    let value: Vec<f64> = (0..HEADS * HEAD_DIM)
        .map(|i| {
            let (head, d) = (i / HEAD_DIM, i % HEAD_DIM);
            caches.v[huge * SLOT + (head / (HEADS / KV_HEADS)) * HEAD_DIM + d]
        })
        .collect();
    expect_pass(
        "attention returns the value of the huge key",
        &got,
        &value,
        &|_| bounds::exact(),
    )?;
    Ok(())
}

/// A launch whose sizes or values are wrong is refused with `KernelLaunch`, before anything runs.
pub(super) fn attention_refuses_bad_launches(gpu: &Gpu, _scratch: &Path) -> Result<(), String> {
    let kernels = AttentionKernels::load(gpu.context()).map_err(text)?;
    let (rows, capacity) = (2usize, 3usize);
    let buf = |n: usize| upload(gpu, &random_bf16(80, n, 1.0));
    let q = buf(rows * 2 * HEAD_DIM)?;
    let cache = buf(capacity * HEAD_DIM)?;
    let positions = upload_ids(gpu, &[0, 1])?;
    let mut out = zeroed(gpu, rows * 2 * HEAD_DIM)?;
    // (what, heads, kv_heads, head_dim, capacity, scale)
    let launch = |what: &str,
                  q: &DeviceBuffer<Bf16>,
                  cache: &DeviceBuffer<Bf16>,
                  positions: &DeviceBuffer<u32>,
                  shape: (usize, usize, usize, usize, f32),
                  out: &mut DeviceBuffer<Bf16>|
     -> Result<bool, String> {
        let (heads, kv, hd, cap, scale) = shape;
        match kernels.attention(
            gpu.stream(),
            q,
            cache,
            cache,
            positions,
            rows,
            heads,
            kv,
            hd,
            cap,
            scale,
            out,
        ) {
            Ok(()) => Ok(true),
            Err(GpuError::KernelLaunch { .. }) => Ok(false),
            Err(other) => Err(format!("{what}: wrong error: {other}")),
        }
    };
    let good = (2, 1, HEAD_DIM, capacity, 0.5);
    if !launch("a valid launch", &q, &cache, &positions, good, &mut out)? {
        return Err("a valid launch was refused".into());
    }
    gpu.stream().synchronize().map_err(text)?;
    let short = buf(HEAD_DIM)?;
    let one_position = upload_ids(gpu, &[0])?;
    let mut short_out = zeroed(gpu, HEAD_DIM)?;
    let cases = [
        (
            "q too short",
            launch("q", &short, &cache, &positions, good, &mut out)?,
        ),
        (
            "cache too short",
            launch("cache", &q, &short, &positions, good, &mut out)?,
        ),
        (
            "output too short",
            launch("out", &q, &cache, &positions, good, &mut short_out)?,
        ),
        (
            "capacity beyond the cache",
            launch(
                "capacity",
                &q,
                &cache,
                &positions,
                (2, 1, HEAD_DIM, capacity + 1, 0.5),
                &mut out,
            )?,
        ),
        (
            "positions of the wrong count",
            launch("positions", &q, &cache, &one_position, good, &mut out)?,
        ),
        (
            "head_dim 64",
            launch(
                "head_dim",
                &q,
                &cache,
                &positions,
                (2, 1, 64, capacity, 0.5),
                &mut out,
            )?,
        ),
        (
            "heads not a multiple of kv_heads",
            launch(
                "group",
                &q,
                &cache,
                &positions,
                (3, 2, HEAD_DIM, capacity, 0.5),
                &mut out,
            )?,
        ),
        (
            "zero heads",
            launch(
                "zero heads",
                &q,
                &cache,
                &positions,
                (0, 1, HEAD_DIM, capacity, 0.5),
                &mut out,
            )?,
        ),
        (
            "zero kv_heads",
            launch(
                "zero kv",
                &q,
                &cache,
                &positions,
                (2, 0, HEAD_DIM, capacity, 0.5),
                &mut out,
            )?,
        ),
        (
            "NaN scale",
            launch(
                "nan",
                &q,
                &cache,
                &positions,
                (2, 1, HEAD_DIM, capacity, f32::NAN),
                &mut out,
            )?,
        ),
    ];
    for (what, accepted) in cases {
        if accepted {
            return Err(format!("attention, {what}: was accepted"));
        }
    }
    // Positions at or past the capacity: nothing is written, whatever the buffer held.
    let marker = random_bf16(81, rows * 2 * HEAD_DIM, 1.0);
    let mut out = upload(gpu, &marker)?;
    let beyond = upload_ids(gpu, &[capacity as u32, u32::MAX])?;
    if !launch(
        "positions past the capacity",
        &q,
        &cache,
        &beyond,
        good,
        &mut out,
    )? {
        return Err("positions past the capacity are the kernel's to ignore, not to refuse".into());
    }
    expect_pass(
        "attention with positions past the capacity leaves the output alone",
        &download(gpu, &out)?,
        &marker,
        &|_| bounds::exact(),
    )?;
    Ok(())
}

pub(super) fn attention_bench(gpu: &Gpu, _scratch: &Path) -> Result<(), String> {
    let kernels = AttentionKernels::load(gpu.context()).map_err(text)?;
    let caches = Caches::random(gpu, 1)?;
    // (rows, first position): decode at a context of 4,096, and a 1,207-row prefill.
    for (rows, first) in [(1usize, 4095usize), (1207, 0)] {
        let q = upload(gpu, &random_bf16(2, rows * HEADS * HEAD_DIM, 1.0))?;
        let positions: Vec<u32> = (first as u32..(first + rows) as u32).collect();
        let ids = upload_ids(gpu, &positions)?;
        let mut out = zeroed(gpu, rows * HEADS * HEAD_DIM)?;
        // The bytes are the KV cache read once (K and V, 2 bytes each, every position the rows
        // can see); the kernel reads K twice and shares each group's keys through the cache.
        let visible = first + rows;
        let bytes = 2 * 2 * (visible * SLOT) as u64;
        // Two dot-product-sized passes: q.k and p.v, 2 flops per multiply-add, each key seen by
        // each row's head (the work, not the second pass over K).
        let keys_seen: u64 = (0..rows).map(|t| (first + t + 1) as u64).sum();
        let flops = 2 * 2 * HEADS as u64 * HEAD_DIM as u64 * keys_seen;
        bench(
            &format!("attention_reference {rows} rows, context {visible}"),
            bytes,
            flops,
            ceiling_gb_s(gpu)?,
            &mut || {
                kernels.attention(
                    gpu.stream(),
                    &q,
                    &caches.k_device,
                    &caches.v_device,
                    &ids,
                    rows,
                    HEADS,
                    KV_HEADS,
                    HEAD_DIM,
                    CAPACITY,
                    scale(),
                    &mut out,
                )?;
                gpu.stream()
                    .synchronize()
                    .map_err(GpuError::driver("waiting for a benchmark run"))
            },
        )?;
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use torclm_kernels::attention::SCORE_DEPTH;

    use super::*;

    #[test]
    fn score_depth_is_what_the_kernel_does() {
        // product, 5 butterfly levels, 3 additions of 4 warp sums, the scale.
        assert_eq!(SCORE_DEPTH, 1 + 5 + 3 + 1);
        assert_eq!(HEAD_DIM / 32, 4, "four warps of 32 lanes");
    }

    #[test]
    fn the_exact_case_stays_below_two_to_the_24() {
        // The sum of the weighted values: 4,096 values of at most 200.
        assert!(CAPACITY as u64 * 200 < 1 << 24);
        // And the dot product of 128 products of at most 8 * 8.
        assert!(crate::kit::exact_in_fp32(HEAD_DIM, 8));
    }

    #[test]
    fn the_huge_score_is_about_ten_thousand() {
        let score = 8.0 * 100.0 * HEAD_DIM as f64 * f64::from(scale());
        assert!((8_000.0..12_000.0).contains(&score), "{score}");
    }
}
