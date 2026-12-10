//! The e4m3 decoding of every code, and the dequantization rule's single rounding (design §3).

use torclm_reference::fp8::{dequantize, e4m3_to_f32, find_nan};

/// The BF16 value of the bits `bits`.
fn bf16(bits: u16) -> f32 {
    f32::from_bits(u32::from(bits) << 16)
}

/// A 128 x 128 block holding `byte` once (at row 0, column 0) and zeros elsewhere.
fn one_block(byte: u8) -> Vec<u8> {
    let mut weight = vec![0u8; 128 * 128];
    weight[0] = byte;
    weight
}

#[test]
fn every_e4m3_code_decodes_to_its_value() {
    for byte in 0..=255u8 {
        let sign = if byte & 0x80 == 0 { 1.0 } else { -1.0 };
        let (e, m) = (i32::from((byte >> 3) & 0xf), f64::from(byte & 7));
        let want = match (e, byte & 7) {
            (15, 7) => None,
            (0, _) => Some(sign * 2f64.powi(-6) * m / 8.0),
            _ => Some(sign * 2f64.powi(e - 7) * (1.0 + m / 8.0)),
        };
        assert_eq!(e4m3_to_f32(byte).map(f64::from), want, "{byte:#04x}");
    }
    let negative_zero = e4m3_to_f32(0x80).unwrap();
    assert_eq!(negative_zero, 0.0);
    assert!(negative_zero.is_sign_negative());
    assert_eq!(e4m3_to_f32(0x7e), Some(448.0));
    assert_eq!(e4m3_to_f32(0xfe), Some(-448.0));
    assert_eq!(
        e4m3_to_f32(0x01),
        Some(2f32.powi(-9)),
        "the smallest subnormal"
    );
    assert_eq!(
        e4m3_to_f32(0x08),
        Some(2f32.powi(-6)),
        "the smallest normal"
    );
    assert_eq!(e4m3_to_f32(0x7f), None);
    assert_eq!(e4m3_to_f32(0xff), None);
    assert_eq!(find_nan(&[0x00, 0x7e, 0xfe, 0x80]), None);
    assert_eq!(find_nan(&[0x00, 0x7e, 0xff, 0x7f]), Some(2));
}

#[test]
fn dequantize_rounds_once_to_nearest_even() {
    // 1.125 (0x39) times a BF16 scale: the FP32 product (bits given) is exact, so BF16 rounds
    // the true value.
    let cases = [
        // 1.125 x 1.03125 = 1.16015625, halfway between 0x3f94 and 0x3f95: to the even 0x3f94.
        (0x3f84, 0x3f94_8000, 0x3f94),
        // 1.125 x 1.09375 = 1.23046875, halfway between 0x3f9d and 0x3f9e: to the even 0x3f9e.
        (0x3f8c, 0x3f9d_8000, 0x3f9e),
        // 1.125 x 1.0234375 = 1.1513671875, three eighths of a step above 0x3f93: down.
        (0x3f83, 0x3f93_6000, 0x3f93),
    ];
    for (scale_bits, product, want) in cases {
        let scale = bf16(scale_bits);
        assert_eq!(
            (1.125 * scale).to_bits(),
            product,
            "the FP32 product is exact"
        );
        let out = dequantize(&one_block(0x39), &[scale], 128, 128).unwrap();
        assert_eq!(out[0], want, "scale {scale_bits:#06x}");
        assert!(out[1..].iter().all(|&b| b == 0), "zeros stay +0");
    }
    // A NaN byte is refused, named by its place; a matrix not of whole blocks too.
    let mut nan = vec![0u8; 128 * 256];
    nan[128 * 256 - 1] = 0xff;
    let refused = dequantize(&nan, &[1.0, 1.0], 128, 256).unwrap_err();
    assert!(refused.contains("row 127, column 255"), "{refused}");
    assert!(dequantize(&[0; 64 * 128], &[1.0], 64, 128).is_err());
    assert!(dequantize(&[0; 128 * 128], &[1.0, 1.0], 128, 128).is_err());
}

#[test]
fn per_tensor_f32_scale_rounds_in_fp32_then_bf16() {
    // An FP32 scale (NVIDIA's checkpoint): 1.125 x 1.0104166269302368 (bits 0x3f815555) is
    // 1.13671870529651641845703125 exactly, just under the BF16 halfway point 1.13671875
    // between 0x3f91 and 0x3f92. One rounding of the true product gives 0x3f91; the FP32 product
    // rounds up onto the halfway point, which then goes to the even 0x3f92. The rule is the two
    // steps, as the kernels compute.
    let scale = f32::from_bits(0x3f81_5555);
    let exact = 1.125f64 * f64::from(scale);
    let halfway = f64::from(f32::from_bits(0x3f91_8000));
    assert_eq!(halfway, 1.136_718_75);
    assert!(
        exact < halfway && halfway - exact < 2f64.powi(-24),
        "{exact}"
    );
    assert_eq!((1.125f32 * scale).to_bits(), 0x3f91_8000);
    let one_rounding = torclm_reference::bf16::round(exact);
    assert_eq!(one_rounding, f64::from(bf16(0x3f91)));
    let out = dequantize(&one_block(0x39), &[scale], 128, 128).unwrap();
    assert_eq!(out[0], 0x3f92);
}

#[test]
fn every_block_takes_its_own_scale() {
    // A [256][384] matrix: 2 x 3 blocks with six distinct power-of-two scales (exact products),
    // every byte 4.0 (0x48). A transposed or wrong-width scale index puts another block's scale
    // at one of the corners checked: rows 0, 127, 128, 255 and columns 0, 127, 128, 255, 256,
    // 383, and one interior cell.
    let (n, k) = (256, 384);
    assert_eq!(e4m3_to_f32(0x48), Some(4.0));
    let grid: Vec<f32> = (1..=6).map(|i| 2f32.powi(-i)).collect();
    let out = dequantize(&vec![0x48; n * k], &grid, n, k).unwrap();
    let mut cells = vec![(200, 300)];
    for row in [0, 127, 128, 255] {
        for col in [0, 127, 128, 255, 256, 383] {
            cells.push((row, col));
        }
    }
    for (row, col) in cells {
        let want = 4.0 * grid[(row / 128) * 3 + col / 128];
        assert_eq!(bf16(out[row * k + col]), want, "row {row}, column {col}");
    }
    // The transposed index would differ: block (0, 1) and block (1, 0) hold other scales.
    assert_ne!(grid[1], grid[3]);
    // Zero dimensions are refused, not a panic.
    assert!(dequantize(&[], &[], 0, 128).is_err());
    assert!(dequantize(&[], &[], 128, 0).is_err());
}
