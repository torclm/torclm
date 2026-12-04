//! Checks of `attention_reference` at the identity table (M2's contiguous cache): the
//! exact-input case, a huge score, the refusals and the bench. The paged checks are in
//! [`super::paged`].

use std::path::Path;

use cuda_core::DeviceBuffer;
use torclm_gpu::{Gpu, GpuError};
use torclm_kernels::Bf16;
use torclm_kernels::attention::{AttentionKernels, SCORE_DEPTH};
use torclm_kernels::paged::PagedRows;
use torclm_reference::compare::bounds;
use torclm_reference::ops::{self, Attention};

use super::{CAPACITY, HEAD_DIM, HEADS, KV_HEADS, SLOT, identity_rows};
use crate::kernels_rows::{ceiling_gb_s, text, zeroed};
use crate::kit::{bench, download, expect_pass, random_bf16, small_integers, upload};

/// The served score scale, `1 / sqrt(128)`, as the kernel takes it.
pub(super) fn scale() -> f32 {
    (1.0 / (HEAD_DIM as f64).sqrt()) as f32
}

/// A pair of caches on the device and the same values on the host.
pub(super) struct Caches {
    pub(super) k: Vec<f64>,
    pub(super) v: Vec<f64>,
    pub(super) k_device: DeviceBuffer<Bf16>,
    pub(super) v_device: DeviceBuffer<Bf16>,
}

impl Caches {
    pub(super) fn new(gpu: &Gpu, k: Vec<f64>, v: Vec<f64>) -> Result<Self, String> {
        Ok(Self {
            k_device: upload(gpu, &k)?,
            v_device: upload(gpu, &v)?,
            k,
            v,
        })
    }

    /// Random caches over the whole capacity: keys in [-1, 1], values in [-2, 2], so a key past
    /// a row's position (a mask fault) holds a real, different value.
    pub(super) fn random(gpu: &Gpu, seed: u64) -> Result<Self, String> {
        Self::new(
            gpu,
            random_bf16(seed, CAPACITY * SLOT, 1.0),
            random_bf16(seed + 1, CAPACITY * SLOT, 2.0),
        )
    }
}

/// Runs the kernel for rows at `device_positions` of one request at the identity table over the
/// `CAPACITY` slots of `caches`, and returns its output.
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
            &identity_rows(gpu, device_positions, CAPACITY)?,
            device_positions.len(),
            HEADS,
            KV_HEADS,
            HEAD_DIM,
            scale,
            &mut out,
        )
        .map_err(text)?;
    download(gpu, &out)
}

/// The float64 reference for `tokens` rows at positions `first..first + tokens`, over the prefix
/// of the caches those rows can see.
pub(super) fn reference(caches: &Caches, q: &[f64], first: usize, scale: f32) -> Attention {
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
pub(super) fn bound(want: &Attention, first: usize, i: usize) -> f64 {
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
pub(super) fn report_fp32_part(
    what: &str,
    got: &[f64],
    want: &[f64],
    bound: &dyn Fn(usize) -> f64,
) {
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
    // Two rows of two heads, one key/value head, a pool of one block (16 slots).
    let (rows, slots) = (2usize, 16usize);
    let buf = |n: usize| upload(gpu, &random_bf16(80, n, 1.0));
    let q = buf(rows * 2 * HEAD_DIM)?;
    let cache = buf(slots * HEAD_DIM)?;
    let paged = identity_rows(gpu, &[0, 1], slots)?;
    let bigger_pool = identity_rows(gpu, &[0, 1], 2 * slots)?;
    let one_row = identity_rows(gpu, &[0], slots)?;
    let mut out = zeroed(gpu, rows * 2 * HEAD_DIM)?;
    // (heads, kv_heads, head_dim, scale)
    let launch = |what: &str,
                  q: &DeviceBuffer<Bf16>,
                  cache: &DeviceBuffer<Bf16>,
                  paged: &PagedRows,
                  shape: (usize, usize, usize, f32),
                  out: &mut DeviceBuffer<Bf16>|
     -> Result<bool, String> {
        let (heads, kv, hd, scale) = shape;
        match kernels.attention(
            gpu.stream(),
            q,
            cache,
            cache,
            paged,
            rows,
            heads,
            kv,
            hd,
            scale,
            out,
        ) {
            Ok(()) => Ok(true),
            Err(GpuError::KernelLaunch { .. }) => Ok(false),
            Err(other) => Err(format!("{what}: wrong error: {other}")),
        }
    };
    let good = (2, 1, HEAD_DIM, 0.5);
    if !launch("a valid launch", &q, &cache, &paged, good, &mut out)? {
        return Err("a valid launch was refused".into());
    }
    gpu.stream().synchronize().map_err(text)?;
    let short = buf(HEAD_DIM)?;
    let mut short_out = zeroed(gpu, HEAD_DIM)?;
    let cases = [
        (
            "q too short",
            launch("q", &short, &cache, &paged, good, &mut out)?,
        ),
        (
            "cache too short",
            launch("cache", &q, &short, &paged, good, &mut out)?,
        ),
        (
            "output too short",
            launch("out", &q, &cache, &paged, good, &mut short_out)?,
        ),
        (
            "a pool beyond the cache",
            launch("pool", &q, &cache, &bigger_pool, good, &mut out)?,
        ),
        (
            "rows of the wrong count",
            launch("rows", &q, &cache, &one_row, good, &mut out)?,
        ),
        (
            "head_dim 64",
            launch("head_dim", &q, &cache, &paged, (2, 1, 64, 0.5), &mut out)?,
        ),
        (
            "heads not a multiple of kv_heads",
            launch("group", &q, &cache, &paged, (3, 2, HEAD_DIM, 0.5), &mut out)?,
        ),
        (
            "zero heads",
            launch(
                "zero heads",
                &q,
                &cache,
                &paged,
                (0, 1, HEAD_DIM, 0.5),
                &mut out,
            )?,
        ),
        (
            "zero kv_heads",
            launch(
                "zero kv",
                &q,
                &cache,
                &paged,
                (2, 0, HEAD_DIM, 0.5),
                &mut out,
            )?,
        ),
        (
            "NaN scale",
            launch(
                "nan",
                &q,
                &cache,
                &paged,
                (2, 1, HEAD_DIM, f32::NAN),
                &mut out,
            )?,
        ),
    ];
    for (what, accepted) in cases {
        if accepted {
            return Err(format!("attention, {what}: was accepted"));
        }
    }
    Ok(())
}

pub(super) fn attention_bench(gpu: &Gpu, _scratch: &Path) -> Result<(), String> {
    let kernels = AttentionKernels::load(gpu.context()).map_err(text)?;
    let caches = Caches::random(gpu, 1)?;
    // (rows, first position): decode at a context of 4,096, and a 1,207-row prefill.
    for (rows, first) in [(1usize, 4095usize), (1207, 0)] {
        let q = upload(gpu, &random_bf16(2, rows * HEADS * HEAD_DIM, 1.0))?;
        let positions: Vec<u32> = (first as u32..(first + rows) as u32).collect();
        let ids = identity_rows(gpu, &positions, CAPACITY)?;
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
