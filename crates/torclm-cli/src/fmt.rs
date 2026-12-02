//! Numbers as the command prints them.

const GIB: f64 = (1u64 << 30) as f64;

/// `12.3 GiB`.
pub fn gib(bytes: u64) -> String {
    format!("{:.1} GiB", bytes as f64 / GIB)
}

/// `15.26 GiB (16.38 GB)`: binary and decimal side by side, so sizes and memory compare at a
/// glance whichever unit the reader thinks in.
pub fn size(bytes: u64) -> String {
    format!("{:.2} GiB ({})", bytes as f64 / GIB, gb(bytes))
}

/// `16.38 GB` (decimal, as file sizes and bandwidths are quoted).
pub fn gb(bytes: u64) -> String {
    format!("{:.2} GB", bytes as f64 / 1e9)
}

/// Billions of bytes per second; zero if no time passed.
pub fn gb_per_s(bytes: u64, seconds: f64) -> f64 {
    if seconds > 0.0 {
        bytes as f64 / 1e9 / seconds
    } else {
        0.0
    }
}

/// `13000` as `13.0`.
pub fn cuda_version(v: u32) -> String {
    format!("{}.{}", v / 1000, (v % 1000) / 10)
}
