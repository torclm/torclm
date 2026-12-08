//! Checks of the row kernels: embedding gather, residual add, SwiGLU and RMSNorm.
//!
//! Each kernel is run over the shapes the engine serves and the edge sizes, and compared with the
//! float64 reference (`torclm_reference::ops`) through the kit's comparator and the named bound
//! of its operation. Each also runs the exact-input case (integers whose FP32 arithmetic is
//! exact, bound zero) and a planted fault that the same comparator must catch at the planted
//! place. Information only: a micro-benchmark of each at its largest served shape.

mod gather_add;
mod swiglu_norm;

pub(crate) use swiglu_norm::mean_square_four_rows;

use std::path::Path;

use cuda_core::DeviceBuffer;
use torclm_gpu::{Gpu, GpuError};
use torclm_kernels::add::AddKernels;
use torclm_kernels::embed::EmbedKernels;
use torclm_kernels::rmsnorm::RmsnormKernels;
use torclm_kernels::swiglu::SwigluKernels;
use torclm_kernels::{Bf16, Strided};

use crate::checks::Check;
pub(crate) use crate::kit::ceiling_gb_s;
use crate::kit::{random_bf16, upload};

/// Every check of the row kernels, in the order they run.
pub fn all() -> Vec<Check> {
    vec![
        ("embed_matches_cpu", gather_add::embed_matches_cpu),
        (
            "embed_out_of_range_id_writes_nothing",
            gather_add::embed_out_of_range_id_writes_nothing,
        ),
        ("embed_bench", gather_add::embed_bench),
        ("add_matches_cpu", gather_add::add_matches_cpu),
        ("add_bench", gather_add::add_bench),
        ("swiglu_matches_cpu", swiglu_norm::swiglu_matches_cpu),
        ("swiglu_bench", swiglu_norm::swiglu_bench),
        ("rmsnorm_matches_cpu", swiglu_norm::rmsnorm_matches_cpu),
        (
            "rmsnorm_weight_from_arena_view",
            swiglu_norm::rmsnorm_weight_from_arena_view,
        ),
        ("rmsnorm_bench", swiglu_norm::rmsnorm_bench),
        ("rows_refuse_wrong_lengths", rows_refuse_wrong_lengths),
    ]
}

pub(crate) fn text<E: ToString>(e: E) -> String {
    e.to_string()
}

pub(crate) fn upload_ids(gpu: &Gpu, ids: &[u32]) -> Result<DeviceBuffer<u32>, String> {
    let buffer = DeviceBuffer::from_host(gpu.stream(), ids).map_err(text)?;
    gpu.stream().synchronize().map_err(text)?;
    Ok(buffer)
}

pub(crate) fn zeroed(gpu: &Gpu, n: usize) -> Result<DeviceBuffer<Bf16>, String> {
    DeviceBuffer::<Bf16>::zeroed(gpu.stream(), n).map_err(text)
}

/// The `rms_norm_eps` of the served model, used by every RMSNorm check.
pub(crate) const EPS: f32 = 1e-6;

// ---- refusals -------------------------------------------------------------------------------

/// A launch whose sizes or value are wrong is refused with `KernelLaunch`, before anything runs.
fn rows_refuse_wrong_lengths(gpu: &Gpu, _scratch: &Path) -> Result<(), String> {
    fn refused(what: &str, result: Result<(), GpuError>) -> Result<(), String> {
        match result {
            Err(GpuError::KernelLaunch { .. }) => Ok(()),
            Err(other) => Err(format!("{what}: wrong error: {other}")),
            Ok(()) => Err(format!("{what}: was accepted")),
        }
    }
    let stream = gpu.stream();
    let four = upload(gpu, &random_bf16(1, 4, 1.0))?;
    let eight = upload(gpu, &random_bf16(2, 8, 1.0))?;
    let mut out4 = zeroed(gpu, 4)?;
    let mut out8 = zeroed(gpu, 8)?;
    let ids = upload_ids(gpu, &[0, 1])?;

    let add = AddKernels::load(gpu.context()).map_err(text)?;
    refused(
        "add, input too short",
        add.add(stream, &four, &eight, &mut out8, 8),
    )?;
    refused(
        "add, output too short",
        add.add(stream, &eight, &eight, &mut out4, 8),
    )?;
    let swiglu = SwigluKernels::load(gpu.context()).map_err(text)?;
    // Two rows of two values need four of output and eight of gate/up.
    refused(
        "swiglu, input too short",
        swiglu.swiglu(stream, &four, &mut out8, 2, 2),
    )?;
    refused(
        "swiglu, output too short",
        swiglu.swiglu(stream, &eight, &mut zeroed(gpu, 3)?, 2, 2),
    )?;
    swiglu
        .swiglu(stream, &eight, &mut out4, 2, 2)
        .map_err(|e| format!("swiglu, exact sizes were refused: {e}"))?;
    stream.synchronize().map_err(text)?;

    let embed = EmbedKernels::load(gpu.context()).map_err(text)?;
    // Two rows of four in a table of eight values; a table of three rows would need twelve.
    refused(
        "embed, table too short",
        embed.gather_rows(stream, &eight, 4, 3, &ids, &mut out8),
    )?;
    refused(
        "embed, output too short",
        embed.gather_rows(stream, &eight, 4, 2, &ids, &mut out4),
    )?;
    // The output holds all 65,536 rows of four values, so the only thing short is the grid: the
    // row count alone is the cause of the refusal, and the largest count is accepted.
    let max_rows = torclm_kernels::embed::MAX_ROWS as usize;
    let mut out_max = zeroed(gpu, 4 * (max_rows + 1))?;
    let too_many = upload_ids(gpu, &vec![0; max_rows + 1])?;
    refused(
        "embed, more rows than a grid holds",
        embed.gather_rows(stream, &eight, 4, 2, &too_many, &mut out_max),
    )?;
    let most = upload_ids(gpu, &vec![0; max_rows])?;
    embed
        .gather_rows(stream, &eight, 4, 2, &most, &mut out_max)
        .map_err(|e| format!("embed, {max_rows} rows (the most a grid holds) was refused: {e}"))?;
    stream.synchronize().map_err(text)?;
    refused(
        "embed, width zero",
        embed.gather_rows(stream, &eight, 0, 2, &ids, &mut out8),
    )?;

    let norm = RmsnormKernels::load(gpu.context()).map_err(text)?;
    refused(
        "rmsnorm, input too short",
        norm.rmsnorm(stream, &four, &four, &mut out8, 2, 4, EPS),
    )?;
    refused(
        "rmsnorm, weight too short",
        norm.rmsnorm(stream, &eight, &four, &mut out8, 2, 8, EPS),
    )?;
    refused(
        "rmsnorm, output too short",
        norm.rmsnorm(stream, &eight, &four, &mut out4, 2, 4, EPS),
    )?;
    refused(
        "rmsnorm, width zero",
        norm.rmsnorm(stream, &eight, &four, &mut out8, 2, 0, EPS),
    )?;
    refused(
        "rmsnorm, negative eps",
        norm.rmsnorm(stream, &eight, &four, &mut out8, 2, 4, -1.0),
    )?;
    refused(
        "rmsnorm, NaN eps",
        norm.rmsnorm(stream, &eight, &four, &mut out8, 2, 4, f32::NAN),
    )?;
    // Strided rows: two tokens of one row of 4 at offset 2, stride 6, need 2 + 6 + 4 = 12
    // values of x; a stride shorter than a token's rows (2 rows of 4 in a stride of 6), rows
    // that run into the next token's (offset 3: 3 + 4 > 6) and a group of zero are refused
    // before anything runs.
    let at = |offset, stride| Strided { offset, stride };
    let twelve = upload(gpu, &random_bf16(3, 12, 1.0))?;
    refused(
        "rmsnorm strided, input too short",
        norm.rmsnorm_strided(stream, (&eight, at(2, 6)), &four, &mut out8, (2, 1), 4, EPS),
    )?;
    refused(
        "rmsnorm strided, overlapping tokens",
        norm.rmsnorm_strided(
            stream,
            (&twelve, at(0, 6)),
            &four,
            &mut out8,
            (1, 2),
            4,
            EPS,
        ),
    )?;
    refused(
        "rmsnorm strided, rows running into the next token",
        norm.rmsnorm_strided(
            stream,
            (&twelve, at(3, 6)),
            &four,
            &mut out8,
            (1, 1),
            4,
            EPS,
        ),
    )?;
    refused(
        "rmsnorm strided, group zero",
        norm.rmsnorm_strided(
            stream,
            (&twelve, at(0, 6)),
            &four,
            &mut out8,
            (2, 0),
            4,
            EPS,
        ),
    )?;
    norm.rmsnorm_strided(
        stream,
        (&twelve, at(2, 6)),
        &four,
        &mut out8,
        (2, 1),
        4,
        EPS,
    )
    .map_err(|e| format!("rmsnorm strided, exact sizes were refused: {e}"))?;
    stream.synchronize().map_err(text)?;
    Ok(())
}

#[cfg(test)]
mod tests {
    use torclm_reference::bf16;

    use super::*;
    use crate::kit::splitmix;

    #[test]
    fn bf16_from_f32_matches_the_reference_rounding() {
        let mut state = 1;
        let mut values: Vec<f32> = (0..200_000)
            .map(|_| f32::from_bits(splitmix(&mut state) as u32))
            .filter(|v| v.is_finite())
            .collect();
        // Ties (the dropped half is exactly 0x8000), with an even and an odd kept bit, both
        // signs, in a normal binade, the subnormals, and at the top (rounding up to infinity).
        for kept in [
            0x3f80_u32, 0x3f81, 0xc2c8, 0xc2c9, 0x0001, 0x0000, 0x7f7f, 0x7f7e,
        ] {
            values.push(f32::from_bits(kept << 16 | 0x8000));
            values.push(f32::from_bits(kept << 16 | 0x7fff));
            values.push(f32::from_bits(kept << 16 | 0x8001));
        }
        values.extend([0.0, -0.0, f32::MAX, f32::MIN, f32::MIN_POSITIVE, 1.0e-45]);
        for v in values {
            let got = f64::from(Bf16::from_f32(v).to_f32());
            let want = bf16::round(f64::from(v));
            assert!(
                got == want && got.is_sign_negative() == want.is_sign_negative(),
                "{v:e} ({:#010x}): got {got:e}, expected {want:e}",
                v.to_bits()
            );
        }
        assert!(Bf16::from_f32(f32::NAN).to_f32().is_nan());
        assert_eq!(Bf16::from_f32(f32::INFINITY).to_f32(), f32::INFINITY);
        assert_eq!(
            Bf16::from_f32(f32::NEG_INFINITY).to_f32(),
            f32::NEG_INFINITY
        );
    }
}
