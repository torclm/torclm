//! The stale-read test on this machine (basalt's, see `CREDITS.md`), with the copy rule of 0.5.0:
//! pinned source, stream-ordered, the staging area not rewritten before an event says its copy
//! ran. Each round the host writes a round-specific pattern into one of two pinned areas (used in
//! turn; writing waits for that area's last copy), queues its copy into one fixed device buffer
//! and a kernel that copies the device buffer into the round's own output, all on one stream with
//! no synchronize. After the last round, one synchronize, and every output must hold its round's
//! pattern: a kernel that read before its copy landed (a stale read) shows the round before's.

use std::path::Path;

use cuda_core::DeviceBuffer;
use torclm_gpu::{Gpu, PinnedBuffer};
use torclm_kernels::pdl_probe::PdlProbeKernels;

use crate::kernels_rows::text;

/// Rounds of write, copy and read.
const ROUNDS: usize = 500;
/// Values a round copies (64 KiB).
const N: usize = 1 << 14;

/// Value `i` of round `r`: distinct per round and position.
fn value(r: usize, i: usize) -> u32 {
    ((r as u32) << 16) ^ (i as u32).wrapping_mul(2_654_435_761) ^ 0x5a5a_0000
}

pub(super) fn pinned_copy_fresh(gpu: &Gpu, _scratch: &Path) -> Result<(), String> {
    let stream = gpu.stream();
    let kernels = PdlProbeKernels::load(gpu.context()).map_err(text)?;
    let mut areas = [
        PinnedBuffer::<u32>::new(gpu.context(), N).map_err(text)?,
        PinnedBuffer::<u32>::new(gpu.context(), N).map_err(text)?,
    ];
    let mut staged = DeviceBuffer::<u32>::zeroed(stream, N).map_err(text)?;
    let mut outputs = (0..ROUNDS)
        .map(|_| DeviceBuffer::<u32>::zeroed(stream, N).map_err(text))
        .collect::<Result<Vec<_>, _>>()?;
    stream.synchronize().map_err(text)?;
    for (r, output) in outputs.iter_mut().enumerate() {
        let area = &mut areas[r % 2];
        for (i, slot) in area.as_mut_slice().map_err(text)?.iter_mut().enumerate() {
            *slot = value(r, i);
        }
        area.copy_to_device(stream, &mut staged).map_err(text)?;
        kernels
            .reader(stream, &staged, output, N, false)
            .map_err(text)?;
    }
    stream.synchronize().map_err(text)?;
    let mut stale = Vec::new();
    for (r, output) in outputs.iter().enumerate() {
        let got = output.to_host_vec(stream).map_err(text)?;
        let wrong = got
            .iter()
            .enumerate()
            .filter(|&(i, &v)| v != value(r, i))
            .count();
        if wrong > 0 {
            stale.push((r, wrong));
        }
    }
    stream.synchronize().map_err(text)?;
    println!(
        "INFO proof_pinned_copy_fresh: {ROUNDS} rounds of {N} values, two pinned areas in turn, \
         one synchronize in all: {} rounds read stale values",
        stale.len()
    );
    if stale.is_empty() {
        Ok(())
    } else {
        Err(format!(
            "{} of {ROUNDS} rounds read stale values (round, values): {:?}",
            stale.len(),
            &stale[..stale.len().min(10)]
        ))
    }
}
