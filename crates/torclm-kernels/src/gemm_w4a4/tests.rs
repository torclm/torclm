//! The W4A4 helpers and host checks (no GPU).

use super::*;

#[test]
fn e4m3_bytes_read_exactly() {
    assert_eq!(ue4m3_to_f32(0x00), 0.0);
    assert_eq!(ue4m3_to_f32(0x01), MIN_SCALE);
    assert_eq!(ue4m3_to_f32(0x07), 7.0 / 512.0);
    assert_eq!(ue4m3_to_f32(0x08), 1.0 / 64.0);
    assert_eq!(ue4m3_to_f32(0x38), 1.0);
    assert_eq!(ue4m3_to_f32(0x7e), 448.0);
}

#[test]
fn block_scale_clamps_and_takes_one_for_zero() {
    assert_eq!(block_scale(0.0, 0.01), 1.0);
    assert_eq!(block_scale(1e-9, 1.0), MIN_SCALE);
    assert_eq!(block_scale(1e9, 1.0), E4M3_MAX);
    assert_eq!(block_scale(6.0, 1.0), 1.0);
    assert_eq!(block_inverse(MIN_SCALE, 1e-38), f32::MAX);
}

#[test]
fn the_swizzle_keeps_chunks_whole_and_spreads_scalar_word_reads() {
    for r in 0..TILE {
        for p in 0..4 {
            let base = swizzled(r, 4 * p);
            assert_eq!(base % 4, 0);
            for w in 1..4 {
                assert_eq!(swizzled(r, 4 * p + w), base + w);
            }
        }
    }
    // The word-level property of the swizzle (the fragments were read this way before 0.9.0 W4;
    // ldmatrix's phases are checked in `ldmatrix_reads_are_free_of_bank_conflicts`): lane (g, t)
    // reading word 8 kk + t (or + 4) of row base + g hits 32 different banks.
    for base in (0..TILE).step_by(8) {
        for kk in 0..2 {
            for h in 0..2 {
                let mut banks = [false; 32];
                for lane in 0..32 {
                    let (g, t) = (lane / 4, lane % 4);
                    let bank = swizzled(base + g, 8 * kk + 4 * h + t) % 32;
                    assert!(!banks[bank], "row tile {base}, kk {kk}, h {h}");
                    banks[bank] = true;
                }
            }
        }
    }
}

#[test]
fn ldmatrix_reads_are_free_of_bank_conflicts() {
    // ldmatrix reads each 8 x 8 matrix in one phase: eight rows of 16 bytes (one chunk of a
    // stage row) at 8-row boundaries (`8 (j % 2)` for A, a column tile of 8 for B), chunk
    // `2 kk + h`: the eight chunks must fall on eight different groups of four banks.
    for base in (0..TILE).step_by(8) {
        for chunk in 0..4 {
            let mut groups = [false; 8];
            for row in 0..8 {
                let word = swizzled(base + row, 4 * chunk);
                let group = (word % 32) / 4;
                assert!(!groups[group], "rows {base}.., chunk {chunk}");
                groups[group] = true;
            }
        }
    }
}

#[test]
fn quantize_launches_are_refused_or_sized() {
    let (m, k) = (3usize, 256usize);
    let lens = (m * k, m * k / 2, m * k / 16);
    let at = (1u64 << 20, 1u64 << 21);
    assert_eq!(quantize_grid((m, k, 0.5), lens, at), Ok(Some(1)));
    assert_eq!(quantize_grid((0, k, 0.5), (0, 0, 0), at), Ok(None));
    let refused = |r: Result<Option<u32>, String>, why: &str| {
        let err = r.unwrap_err();
        assert!(err.contains(why), "{why}: {err}");
    };
    refused(quantize_grid((m, 192, 0.5), lens, at), "multiples of 128");
    refused(quantize_grid((m, 0, 0.5), lens, at), "multiples of 128");
    for bad in [0.0, -1.0, f32::NAN, f32::INFINITY] {
        refused(quantize_grid((m, k, bad), lens, at), "input_scale");
    }
    refused(quantize_grid((usize::MAX, k, 0.5), lens, at), "overflow");
    refused(
        quantize_grid((m, k, 0.5), (lens.0 - 1, lens.1, lens.2), at),
        "x holds",
    );
    refused(
        quantize_grid((m, k, 0.5), (lens.0, lens.1 - 1, lens.2), at),
        "packed holds",
    );
    refused(
        quantize_grid((m, k, 0.5), (lens.0, lens.1, lens.2 - 1), at),
        "scales holds",
    );
    refused(
        quantize_grid((m, k, 0.5), lens, (at.0 + 2, at.1)),
        "x starts",
    );
    refused(
        quantize_grid((m, k, 0.5), lens, (at.0, at.1 + 8)),
        "packed starts",
    );
}

#[test]
fn matmul_launches_are_refused_or_sized() {
    let (m, n, k) = (130usize, 256usize, 384usize);
    let lens = [m * k / 2, m * k / 16, n * k / 2, n * k / 16, m * n];
    let at = [1u64 << 20, 1 << 21, 1 << 22, 1 << 23];
    assert_eq!(matmul_grid((m, n, k, 0.5), lens, at), Ok(Some(4)));
    assert_eq!(
        matmul_grid((0, n, k, 0.5), [0, 0, n * k / 2, n * k / 16, 0], at),
        Ok(None)
    );
    let refused = |r: Result<Option<u32>, String>, why: &str| {
        let err = r.unwrap_err();
        assert!(err.contains(why), "{why}: {err}");
    };
    refused(matmul_grid((m, 192, k, 0.5), lens, at), "output columns");
    refused(matmul_grid((m, 0, k, 0.5), lens, at), "output columns");
    refused(matmul_grid((m, n, 64, 0.5), lens, at), "multiples of 128");
    for bad in [0.0, -1.0, f32::NAN] {
        refused(matmul_grid((m, n, k, bad), lens, at), "alpha");
    }
    refused(matmul_grid((usize::MAX, n, k, 0.5), lens, at), "overflow");
    let huge = 1usize << 20;
    refused(
        matmul_grid((huge, n, 8192, 0.5), [usize::MAX; 5], at),
        "4 GiB",
    );
    for (i, what) in ["a ", "a_scales", "b ", "b_scales", "y "]
        .iter()
        .enumerate()
    {
        let mut short = lens;
        short[i] -= 1;
        refused(matmul_grid((m, n, k, 0.5), short, at), what.trim());
    }
    for (i, what) in ["a starts", "a_scales starts", "b starts", "b_scales starts"]
        .iter()
        .enumerate()
    {
        let mut off = at;
        off[i] += 2;
        refused(matmul_grid((m, n, k, 0.5), lens, off), what);
    }
}

#[test]
fn the_grouped_order_covers_every_tile_once() {
    // The served prompt shapes and a ragged last group (m not a multiple of 8 row tiles).
    for (m, n) in [
        (1024usize, 4096usize),
        (4096, 24576),
        (17, 128),
        (1300, 6144),
        (128 * 9 + 5, 384),
    ] {
        let (tiles_m, tiles_n) = (m.div_ceil(TILE), n / TILE);
        let mut seen = vec![false; tiles_m * tiles_n];
        for block in 0..tiles_m * tiles_n {
            let (r, c) = tile_of(block, m, n);
            assert!(r < tiles_m && c < tiles_n, "{m} {n} block {block}");
            assert!(!seen[r * tiles_n + c], "{m} {n} tile ({r}, {c}) twice");
            seen[r * tiles_n + c] = true;
        }
        // Within a full group the row tile moves fastest.
        if tiles_m >= 8 {
            assert_eq!(tile_of(0, m, n), (0, 0));
            assert_eq!(tile_of(1, m, n), (1, 0));
            assert_eq!(tile_of(8, m, n), (0, 1));
        }
    }
}
