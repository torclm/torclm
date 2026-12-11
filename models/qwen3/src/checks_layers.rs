//! The tiny model check's per-layer comparison (owner's decision of 11 December 2026: the
//! strict logits bound of [`logits_bound`](crate::logits_bound) is too wide to see a planted
//! position fault, so that fault is judged at the layers, under the layer check's derived bound,
//! unchanged: `2^-5 · rms(row) + step(out) + step(h) + step(a) + step(o)`).

use torclm_gpu::Gpu;
use torclm_model::{Family, Run};

use crate::check_compare::{Bound, compare_rows, describe};
use crate::checks::{Loaded, batch, text};
use crate::reference::{ModelWeightsF64, layer_f64_parts};

/// The GPU's residual stream after the embedding and after each layer, for one prefill of
/// `tokens` at positions 0.. (`hidden_to_host` after each layer alone).
fn layer_inputs(loaded: &mut Loaded, gpu: &Gpu, tokens: &[u32]) -> Result<Vec<Vec<f64>>, String> {
    let (rows, layers) = (tokens.len(), loaded.family.shape().layers);
    let step = batch(tokens, 0, Vec::new())?;
    let l = loaded;
    let mut run = Run {
        gpu,
        kernels: &l.kernels,
        arena: &l.arena,
        kv: &mut l.kv,
        ws: &mut l.ws,
    };
    run.ws
        .upload_batch(gpu, &step, run.kv.capacity())
        .map_err(text)?;
    l.model.embed(&mut run, &step).map_err(text)?;
    let mut hidden = vec![run.ws.hidden_to_host(gpu, rows).map_err(text)?];
    for i in 0..layers {
        l.model.layers(&mut run, &step, i..i + 1).map_err(text)?;
        hidden.push(run.ws.hidden_to_host(gpu, rows).map_err(text)?);
    }
    Ok(hidden)
}

/// The tiny model's prompt through each layer, against [`layer_f64_parts`] from the GPU's own
/// input under the layer check's bound: each layer must pass, and the reference with every
/// position moved by one must fail at some layer (the planted position fault, which the strict
/// logits bound is too wide to see). Prints each layer's ratios.
pub(crate) fn tiny_layers_catch_moved_positions(
    loaded: &mut Loaded,
    gpu: &Gpu,
    tokens: &[u32],
    weights: &ModelWeightsF64,
    label: &str,
) -> Result<(), String> {
    let c = loaded.family.config().clone();
    let hidden = layer_inputs(loaded, gpu, tokens)?;
    let table = c.rope_table(&(0..=tokens.len() + 1).collect::<Vec<_>>());
    let positions: Vec<u32> = (0..tokens.len() as u32).collect();
    let moved: Vec<u32> = positions.iter().map(|p| p + 1).collect();
    let mut caught = Vec::new();
    for (i, layer) in weights.layers.iter().enumerate() {
        let (input, output) = (&hidden[i], &hidden[i + 1]);
        let want = layer_f64_parts(&c, layer, input, &positions, &table);
        let real = compare_rows(
            output,
            &want.out,
            c.hidden_size,
            Bound::Hidden { parts: &want },
        );
        if let Err(at) = &real.verdict {
            return Err(format!("{label}, layer {i}, {}", describe(at)));
        }
        let bad = layer_f64_parts(&c, layer, input, &moved, &table);
        let fault = compare_rows(
            output,
            &bad.out,
            c.hidden_size,
            Bound::Hidden { parts: &bad },
        );
        println!(
            "INFO {label}, layer {i}: max |diff| / bound {:.4}; planted fault (positions + 1) \
             {} at {:.2} times its bound, {} values outside",
            real.worst.0,
            if fault.verdict.is_err() {
                "caught"
            } else {
                "NOT caught"
            },
            fault.worst.0,
            fault.outside
        );
        if fault.verdict.is_err() {
            caught.push(i);
        }
    }
    if caught.is_empty() {
        return Err(format!(
            "{label}: the planted fault (positions + 1) passed every layer's comparison"
        ));
    }
    Ok(())
}
