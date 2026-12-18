//! `hidden_states_report`: the engine's hidden states against a dump from the transformers
//! reference (`oracle/generate.py --dump-hidden`), layer by layer, for finding where a
//! divergence starts. Information only, no verdict: the oracle rule judges the outputs.
//!
//! The dump is `hidden-<prompt id>.safetensors`: `embeddings` and `layer.<i>` for each decoder
//! layer, BF16 `[tokens, hidden]`, over the prompt's tokens. The engine runs the same tokens
//! (the oracle file's `input_ids`) through the same layers, with the references' `--hf-overrides`
//! (YaRN) and the run's precision configuration, and each line gives the largest
//! `|engine − reference|` relative to the reference row's RMS, and where.

use std::path::Path;

use safetensors::{Dtype, SafeTensors};
use torclm_engine::{Session, SessionOptions};
use torclm_gpu::{DEFAULT_HOST_RESERVE_BYTES, Gpu};
use torclm_model::{RequestId, Row, RowKind, StepBatch};

fn text(e: impl std::fmt::Display) -> String {
    e.to_string()
}

/// The prompt id a dump file is named after: `hidden-<id>.safetensors`.
pub fn prompt_id(file: &Path) -> Option<&str> {
    file.file_name()?
        .to_str()?
        .strip_prefix("hidden-")?
        .strip_suffix(".safetensors")
        .filter(|id| !id.is_empty())
}

/// A BF16 tensor of the dump as `f64`, checked to be `[rows, width]`.
fn tensor(dump: &SafeTensors, name: &str, rows: usize, width: usize) -> Result<Vec<f64>, String> {
    let t = dump
        .tensor(name)
        .map_err(|e| format!("the dump has no `{name}`: {e}"))?;
    if t.dtype() != Dtype::BF16 || t.shape() != [rows, width] {
        return Err(format!(
            "`{name}` is {:?} {:?}, expected BF16 [{rows}, {width}]",
            t.dtype(),
            t.shape()
        ));
    }
    let (pairs, _) = t.data().as_chunks::<2>();
    Ok(pairs
        .iter()
        .map(|&b| f64::from(f32::from_bits(u32::from(u16::from_le_bytes(b)) << 16)))
        .collect())
}

/// The largest `|got − want| / rms(want's row)` and its (row, column).
pub fn worst_relative(got: &[f64], want: &[f64], width: usize) -> (f64, usize, usize) {
    let mut worst = (0.0, 0, 0);
    for (row, (g, w)) in got.chunks(width).zip(want.chunks(width)).enumerate() {
        let rms = (w.iter().map(|x| x * x).sum::<f64>() / width as f64).sqrt();
        for (column, (a, b)) in g.iter().zip(w).enumerate() {
            let ratio = (a - b).abs() / rms.max(f64::MIN_POSITIVE);
            if ratio > worst.0 {
                worst = (ratio, row, column);
            }
        }
    }
    worst
}

/// Runs the report. `Err` only when it cannot run (a missing prompt, a dump of another shape).
pub fn report(
    gpu: &Gpu,
    model_dir: &Path,
    oracle_dir: &Path,
    reference: &Path,
) -> Result<(), String> {
    let id = prompt_id(reference).ok_or_else(|| {
        format!(
            "{} is not named hidden-<prompt id>.safetensors",
            reference.display()
        )
    })?;
    let (manifest, prompts) = torclm_oracle::read_dir(oracle_dir).map_err(text)?;
    let prompt = prompts
        .iter()
        .find(|p| p.id == id)
        .ok_or_else(|| format!("no prompt {id} in the oracle folder"))?;
    let tokens = &prompt.input_ids;
    let bytes = std::fs::read(reference).map_err(|e| format!("{}: {e}", reference.display()))?;
    let dump = SafeTensors::deserialize(&bytes).map_err(text)?;

    // The references' configuration: a YaRN set's dump is made with its `--hf-overrides`.
    let overrides = crate::oracle_match::overrides_of(&manifest)?;
    if let Some(yarn) = overrides.yarn {
        println!(
            "INFO hidden {id}: with the references' --hf-overrides: YaRN factor {}, {} original \
             positions",
            yarn.factor, yarn.original_positions
        );
    }
    let family = torclm_families::open_with(model_dir, &overrides).map_err(text)?;
    let precision = crate::precision();
    println!("INFO hidden {id}: {}", precision.line());
    let options = SessionOptions {
        precision,
        launch: crate::launch_options(),
        ..SessionOptions::single_request(tokens.len(), DEFAULT_HOST_RESERVE_BYTES)
    };
    let mut session = Session::open(gpu, model_dir, family, &options).map_err(text)?;
    let (hidden, layers) = (session.shape().hidden, session.shape().layers);
    let rows: Vec<Row> = tokens
        .iter()
        .zip(0u32..)
        .map(|(&token, position)| Row {
            request: RequestId(0),
            position,
            token,
            kind: RowKind::Prompt,
        })
        .collect();
    let batch = StepBatch::new(rows, Vec::new()).map_err(text)?;

    let names = std::iter::once(("embeddings".to_string(), 0..0))
        .chain((0..layers).map(|i| (format!("layer.{i}"), i..i + 1)));
    for (name, range) in names {
        session.forward_layers(&batch, range).map_err(text)?;
        let got = session.hidden_to_host(tokens.len()).map_err(text)?;
        let want = tensor(&dump, &name, tokens.len(), hidden)?;
        let (ratio, row, column) = worst_relative(&got, &want, hidden);
        let at = row * hidden + column;
        let differ = got.iter().zip(&want).filter(|(a, b)| a != b).count();
        println!(
            "INFO hidden {id} {name}: max |diff| / row RMS {ratio:.4e} (row {row}, column {column}: \
             engine {}, transformers {}); {differ} of {} values differ",
            got[at],
            want[at],
            got.len()
        );
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn the_prompt_id_comes_from_the_file_name() {
        assert_eq!(
            prompt_id(Path::new("/x/hidden-01-one-line.safetensors")),
            Some("01-one-line")
        );
        assert_eq!(prompt_id(Path::new("/x/hidden-.safetensors")), None);
        assert_eq!(prompt_id(Path::new("/x/01-one-line.safetensors")), None);
    }

    #[test]
    fn worst_relative_is_measured_against_the_row_rms() {
        // Row 1 has RMS 2; its column 1 is off by 1: ratio 0.5. Row 0 is off by 0.1 at RMS 1.
        let want = [1.0, -1.0, 2.0, 2.0];
        let got = [1.1, -1.0, 2.0, 3.0];
        let (ratio, row, column) = worst_relative(&got, &want, 2);
        assert!((ratio - 0.5).abs() < 1e-12);
        assert_eq!((row, column), (1, 1));
    }
}
