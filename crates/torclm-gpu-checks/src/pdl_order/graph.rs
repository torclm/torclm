//! The order checks inside a captured graph whose index structures the graph does not own
//! (0.5.0 T5): the slow writer, then the kernel, captured over the case's carving, weights and
//! index structures ([`Extra`]) as a decode step's graph is captured over the session's step
//! inputs (`torclm_gpu::capture_baked`), and replayed [`TRIES`] times. Every replay must give the
//! plain launch's bits, and the captured graph must hold one programmatic edge for every PDL
//! launch it recorded behind another node (none lost in the capture).
//!
//! It covers every kernel of `PDL_KERNELS`, the five whose launches read index structures
//! (`qk_norm_rope_store`, `qk_norm_rope_store_fp8`, `attention_decode_split`,
//! `attention_decode_split_fp8`, `attention_decode_merge`) included, which T4's owned graphs
//! could not hold.

use cuda_core::CudaStream;
use torclm_gpu::{EdgeType, Fingerprint, Gpu, capture_baked};
use torclm_kernels::launches;
use torclm_kernels::registry::Kernels;

use super::{DELAY_CYCLES, Data, Extra, Fixed, Order, Setup, TRIES, first_difference, read, reset};
use crate::kernels_rows::text;

/// Every allocation of a try: the writer's source, the carving (whole and parts), the weights
/// and the index structures.
fn listed<'a>(data: &'a Data, fixed: &'a Fixed, extra: &'a Extra) -> Fingerprint<'a> {
    let mut fp = Fingerprint::new();
    fp.buffer(&data.src).buffer(&data.whole);
    let ((bf16, u8s), (f32s, u32s)) = &data.parts;
    bf16.iter().for_each(|b| _ = fp.buffer(b));
    u8s.iter().for_each(|b| _ = fp.buffer(b));
    f32s.iter().for_each(|b| _ = fp.buffer(b));
    u32s.iter().for_each(|b| _ = fp.buffer(b));
    let (weights, (codes, scales)) = fixed;
    weights.iter().for_each(|b| _ = fp.buffer(b));
    codes.iter().for_each(|b| _ = fp.buffer(b));
    scales.iter().for_each(|b| _ = fp.buffer(b));
    if let Some(p) = &extra.paged {
        fp.buffer(p.positions()).buffer(p.seq()).buffer(p.tables());
    }
    if let Some(r) = &extra.rows {
        fp.buffer(r.rows());
    }
    if let Some(r) = &extra.rope {
        fp.buffer(r.positions()).buffer(r.slots());
    }
    fp
}

/// Whether `edges` are what a graph recording `pdl` PDL launches behind its first node holds:
/// that many programmatic edges, every other edge a full one.
pub(super) fn edges_ok(edges: &[EdgeType], pdl: u64) -> Result<(), String> {
    let programmatic = edges
        .iter()
        .filter(|e| **e == EdgeType::Programmatic)
        .count() as u64;
    let other = edges
        .iter()
        .filter(|e| matches!(e, EdgeType::Other(_)))
        .count();
    if programmatic != pdl || other != 0 {
        return Err(format!(
            "the graph holds {programmatic} programmatic edges (and {other} of another type) \
             for {pdl} PDL launches behind another node: an edge was lost in the capture"
        ));
    }
    Ok(())
}

/// The writer then the kernel of `O`, PDL on, captured over `setup` and replayed [`TRIES`]
/// times; each replay's carving must be `want`. Returns the graph's edges and its PDL launches.
pub(super) fn baked_tries<O: Order>(
    gpu: &Gpu,
    setup: &Setup,
    want: &[u32],
) -> Result<(usize, u64), String> {
    let mut data = Data::new(gpu, &setup.parts)?;
    let mut kernels = Kernels::load(gpu.context()).map_err(text)?;
    kernels.set_pdl(true);
    let s: &CudaStream = gpu.stream();
    let baked = listed(&data, &setup.fixed, &setup.extra).into_baked();
    let before = launches::pdl_count();
    let graph = {
        let Data {
            parts, whole, src, ..
        } = &mut data;
        let n = whole.len();
        capture_baked(s, baked, |s| {
            kernels
                .pdl_probe
                .slow_writer(s, src, whole, n, DELAY_CYCLES)?;
            O::launch(&kernels, s, parts, &setup.fixed, &setup.extra)
        })
        .map_err(text)?
    };
    // The writer is a plain launch and the graph's first node: every PDL launch is behind it.
    let pdl = launches::pdl_count() - before;
    let edges = graph.edge_types().map_err(text)?;
    edges_ok(&edges, pdl)?;
    for t in 0..TRIES {
        reset(s, &mut data.whole, &mut data.src, &data.real)?;
        graph
            .launch(s, &listed(&data, &setup.fixed, &setup.extra))
            .map_err(text)?;
        let got = read(gpu, &data.whole)?;
        if let Some(d) = first_difference(&got, want) {
            return Err(format!(
                "replayed graph over borrowed indices, try {t}: {d}"
            ));
        }
    }
    Ok((edges.len(), pdl))
}
