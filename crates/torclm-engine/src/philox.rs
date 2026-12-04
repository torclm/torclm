//! Philox 4x32 with 10 rounds, the counter-based generator of Salmon et al. ("Parallel random
//! numbers: as easy as 1, 2, 3", SC 2011), as cuRAND, PyTorch and JAX use it.
//!
//! Written from the Random123 specification, not taken from a crate: the M4 GPU sampler must
//! compute exactly this function inside a kernel, and no CPU crate gives that. The known
//! answers of Random123's `kat_vectors` are in `tests/sample.rs`.

const M0: u32 = 0xD251_1F53;
const M1: u32 = 0xCD9E_8D57;
/// The key schedule's increments (the golden ratio and sqrt(3) - 1, scaled to 32 bits).
const W0: u32 = 0x9E37_79B9;
const W1: u32 = 0xBB67_AE85;

/// The high and low halves of the 64-bit product.
fn mulhilo(a: u32, b: u32) -> (u32, u32) {
    let p = u64::from(a) * u64::from(b);
    ((p >> 32) as u32, p as u32)
}

/// One block of Philox 4x32-10: four random words from a counter and a key.
pub fn philox4x32_10(counter: [u32; 4], key: [u32; 2]) -> [u32; 4] {
    let [mut c0, mut c1, mut c2, mut c3] = counter;
    let [mut k0, mut k1] = key;
    for round in 0..10 {
        if round > 0 {
            k0 = k0.wrapping_add(W0);
            k1 = k1.wrapping_add(W1);
        }
        let (hi0, lo0) = mulhilo(M0, c0);
        let (hi1, lo1) = mulhilo(M1, c2);
        (c0, c1, c2, c3) = (hi1 ^ c1 ^ k0, lo1, hi0 ^ c3 ^ k1, lo0);
    }
    [c0, c1, c2, c3]
}

/// The uniform draw in (0, 1] for one token at one position under one seed: key = (seed low 32
/// bits, seed high 32 bits), counter = (position, token, 0, 0); the first two output words give
/// 53 bits, `((o0 << 21 | o1 >> 11) + 1) * 2^-53`. Never zero, so `-ln(u)` is finite.
pub fn uniform(seed: u64, position: u32, token: u32) -> f64 {
    let out = philox4x32_10([position, token, 0, 0], [seed as u32, (seed >> 32) as u32]);
    unit_from_bits((u64::from(out[0]) << 21) | (u64::from(out[1]) >> 11))
}

/// The map from 53 random bits to (0, 1]: `(bits + 1) * 2^-53`, exact in `f64`.
pub fn unit_from_bits(bits: u64) -> f64 {
    debug_assert!(bits < 1 << 53);
    (bits + 1) as f64 * (-53_f64).exp2()
}
