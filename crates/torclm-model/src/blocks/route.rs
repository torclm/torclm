//! The names and questions a linear route asks of a weight format: which tensor-core decode
//! kernel (if any) a format has, whether a route sends its decode rows there, and the route's
//! name for a checkpoint.

use torclm_kernels::registry::{LinearRoute, TcFormats};

use super::LinearFormat;

/// The tc formats' bit of a weight format: NVFP4's (0.7.0 V4) and FP8's (V9); BF16 has no tc
/// kernel yet (V12).
fn tc_bit(format: LinearFormat) -> Option<TcFormats> {
    match format {
        LinearFormat::Nvfp4 => Some(TcFormats::NVFP4),
        LinearFormat::Fp8 => Some(TcFormats::FP8),
        LinearFormat::Bf16 => None,
    }
}

/// True when `route` sends the decode rows of weights in `format` to the tensor-core decode
/// kernel (for the shapes it takes): the start-up line's and the checks' question.
pub fn decode_rows_on_tc(route: LinearRoute, format: LinearFormat) -> bool {
    match (route, tc_bit(format)) {
        (LinearRoute::TcForDecodeRows { formats }, Some(bit)) => formats.contains(bit),
        _ => false,
    }
}

/// The route's name for a checkpoint whose weights are in `format`, as the start-up line and the
/// prefix cache's root spell it: only the tc formats the checkpoint can use (`tc (nvfp4)` on an
/// NVFP4 checkpoint, `tc (fp8)` on an FP8 one), and `gemv` where the route is the tc one but
/// the checkpoint's format takes none of its kernels (BF16 always; FP8 in an opt-in
/// configuration). Two routes that launch different kernels for the checkpoint never share a
/// name; two that launch the same ones do.
pub fn route_label(route: LinearRoute, format: LinearFormat) -> String {
    match (route, tc_bit(format)) {
        (LinearRoute::TcForDecodeRows { formats }, Some(bit)) if formats.contains(bit) => {
            format!("tc ({bit})")
        }
        (LinearRoute::TcForDecodeRows { .. }, _) => "gemv".to_string(),
        _ => route.as_str(),
    }
}
