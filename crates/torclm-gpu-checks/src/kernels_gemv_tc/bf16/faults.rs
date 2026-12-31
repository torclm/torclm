//! The planted faults of the BF16 tensor-core kernel (`gemv_tc::Plant`, the entries
//! `gemv_tc_bf16_planted` and `gemv_tc_bf16_planted_split4`): each must fail the comparison that
//! guards against it, and the same launch without the fault must pass it.

use super::*;

/// The warps' partials added in order 7 to 0: on the warp-order case every output moves by a
/// BF16 step, which only a bit-exact comparison sees; the planted result is the CPU order
/// reference's in order 7 to 0, bit for bit.
pub(super) fn gemv_tc_bf16_planted_warp_order_swapped(
    gpu: &Gpu,
    _scratch: &Path,
) -> Result<(), String> {
    let tc = load(gpu)?;
    let xs = case_x();
    let (x, w) = order_case(gpu, 1024, &xs)?;
    let shape = (MAX_ROWS, CASE_N, 1024);
    let got = download(
        gpu,
        &run(gpu, &tc, &x, &w, MAX_ROWS, Plant::WarpOrderSwapped)?,
    )?;
    expect_planted(
        "gemv_tc_bf16_planted_warp_order_swapped",
        &got,
        &gemv_tc_order_reference(&xs, &w.host, shape, WARP_ORDER, 1),
        &|_| bounds::exact(),
        &|_| true,
    )?;
    expect_pass(
        "gemv_tc_bf16_planted_warp_order_swapped against the reference in order 7 to 0",
        &got,
        &gemv_tc_order_reference(&xs, &w.host, shape, WARP_ORDER_SWAPPED, 1),
        &|_| bounds::exact(),
    )?;
    println!("INFO gemv_tc_bf16_planted_warp_order_swapped: caught, bit for bit");
    Ok(())
}

/// Batch row `g` reads row `g ^ 1` of `x`: at 4 and 9 rows the outputs leave the bound; at one
/// row there is no neighbour, and the planted launch passes.
pub(super) fn gemv_tc_bf16_planted_neighbour_b_fragment(
    gpu: &Gpu,
    _scratch: &Path,
) -> Result<(), String> {
    const N: usize = 1024;
    const K: usize = 4096;
    let tc = load(gpu)?;
    let w = Bf16Matrix::random(gpu, 13_100, (N, K))?;
    let x = random_bf16(13_101, 9 * K, 1.0);
    let (want, sum_abs) = w.reference(&x, 9);
    let bound = bound(&want, &sum_abs, K);
    let x = upload(gpu, &x)?;
    for m in [4, 9] {
        let got = download(gpu, &run(gpu, &tc, &x, &w, m, Plant::NeighbourBFragment)?)?;
        expect_planted(
            &format!("gemv_tc_bf16_planted_neighbour_b_fragment m {m}"),
            &got,
            &want[..m * N],
            &bound,
            &|_| true,
        )?;
    }
    expect_pass(
        "gemv_tc_bf16_planted_neighbour_b_fragment m 1 (no neighbour)",
        &download(gpu, &run(gpu, &tc, &x, &w, 1, Plant::NeighbourBFragment)?)?,
        &want[..N],
        &bound,
    )?;
    println!("INFO gemv_tc_bf16_planted_neighbour_b_fragment: caught at 4 and 9 rows");
    Ok(())
}

/// The ranks' sums added in order 3 to 0 (entry `gemv_tc_bf16_planted_split4`): on the
/// rank-order case every output moves by a BF16 step; the planted result is the reversed
/// reference's, bit for bit. A shape that does not split in 4 is refused for this plant, and so
/// is the next-scale plant (a BF16 weight has no scale).
pub(super) fn gemv_tc_bf16_planted_rank_order_reversed(
    gpu: &Gpu,
    _scratch: &Path,
) -> Result<(), String> {
    let tc = load(gpu)?;
    let xs = rank_case_x();
    let (x, w) = order_case(gpu, RANK_K, &xs)?;
    let got = download(
        gpu,
        &run(gpu, &tc, &x, &w, MAX_ROWS, Plant::RankOrderReversed)?,
    )?;
    expect_planted(
        "gemv_tc_bf16_planted_rank_order_reversed",
        &got,
        &rank_order_want(&xs, &w.host, (CASE_N, RANK_K), true),
        &|_| bounds::exact(),
        &|_| true,
    )?;
    expect_pass(
        "gemv_tc_bf16_planted_rank_order_reversed against the reference in rank order 3 to 0",
        &got,
        &rank_order_want(&xs, &w.host, (CASE_N, RANK_K), false),
        &|_| bounds::exact(),
    )?;
    let (x2, w2) = order_case(gpu, 2048, &split_case_x(2048, 2))?;
    let before = launches::count();
    if run(gpu, &tc, &x2, &w2, MAX_ROWS, Plant::RankOrderReversed).is_ok()
        || run(gpu, &tc, &x2, &w2, MAX_ROWS, Plant::NextBlockScale).is_ok()
        || launches::count() != before
    {
        return Err(
            "the rank-order plant ran on a shape split in 2, or the next-scale plant ran"
                .to_string(),
        );
    }
    println!("INFO gemv_tc_bf16_planted_rank_order_reversed: caught, bit for bit");
    Ok(())
}
