//! `torclm inspect <model-dir>`: what a checkpoint holds and whether it fits in memory.

use std::collections::BTreeMap;
use std::fmt::Write as _;
use std::path::Path;

use torclm_gpu::{ALIGNMENT, MemoryRequest, mem_available_bytes, plan};
use torclm_model::Checkpoint;

use crate::config::Config;
use crate::error::CliError;
use crate::fmt::size;

/// What loading the weights asks of memory. The runtime of this milestone keeps no cache and
/// no activations, so the weights (each tensor padded to the arena's alignment) are the request.
pub fn memory_request(ckpt: &Checkpoint) -> MemoryRequest {
    MemoryRequest {
        weights: ckpt.device_bytes(),
        state: 0,
        workspace: 0,
    }
}

/// The report for `ckpt` given the memory `available` and the `reserve` kept for the system,
/// and whether the weights fit. One fact a line.
pub fn report(ckpt: &Checkpoint, available: u64, reserve: u64) -> (String, bool) {
    let mut by_dtype: BTreeMap<String, (u64, u64)> = BTreeMap::new();
    for tensor in ckpt.tensors.values() {
        let entry = by_dtype.entry(format!("{:?}", tensor.dtype)).or_default();
        entry.0 += 1;
        entry.1 += tensor.bytes;
    }
    let request = memory_request(ckpt);
    let mut text = String::new();
    let mut line = |s: String| {
        text.push_str(&s);
        text.push('\n');
    };
    line(format!("tensors: {}", ckpt.tensors.len()));
    for (dtype, (count, bytes)) in &by_dtype {
        line(format!("dtype {dtype}: {count} tensors, {}", size(*bytes)));
    }
    line(format!("total: {}", size(ckpt.total_bytes())));
    line(format!(
        "device size, each tensor padded to {ALIGNMENT} bytes: {}",
        size(request.weights)
    ));
    line(format!("MemAvailable: {}", size(available)));
    line(format!("kept for the system: {}", size(reserve)));
    line(format!(
        "usable: {}",
        size(available.saturating_sub(reserve))
    ));
    let fits = match plan(available, reserve, request) {
        Ok(_) => {
            line("plan: fits".to_string());
            true
        }
        Err(e) => {
            let _ = writeln!(text, "plan: does not fit: {e}");
            false
        }
    };
    (text, fits)
}

/// Runs the command: prints the report; fails with exit code 2 if the weights do not fit.
pub fn run(dir: &Path, config: &Config) -> Result<(), CliError> {
    let ckpt = Checkpoint::open(dir)?;
    let available = mem_available_bytes()?;
    let (text, fits) = report(&ckpt, available, config.host_reserve_bytes);
    print!("{text}");
    if fits {
        Ok(())
    } else {
        // The plan line above already says why; the exit code carries the verdict.
        Err(CliError::DoesNotFit(
            "the model does not fit in memory".to_string(),
        ))
    }
}

#[cfg(test)]
mod tests {
    use std::path::PathBuf;

    use torclm_model::{Dtype, TensorInfo};

    use super::*;

    const MIB: u64 = 1 << 20;

    /// Two tensors of 1 MiB each, 2 MiB in all.
    fn checkpoint() -> Checkpoint {
        let tensor = |name: &str, dtype| TensorInfo {
            name: name.to_string(),
            dtype,
            shape: vec![MIB / 2],
            file: PathBuf::from("model.safetensors"),
            offset: 0,
            bytes: MIB,
        };
        Checkpoint {
            dir: PathBuf::from("."),
            tensors: [
                ("a".to_string(), tensor("a", Dtype::BF16)),
                ("b".to_string(), tensor("b", Dtype::F32)),
            ]
            .into(),
        }
    }

    #[test]
    fn inspect_reports_and_refuses() {
        let ckpt = checkpoint();
        let (text, fits) = report(&ckpt, 10 * MIB, 9 * MIB);
        assert!(!fits);
        assert!(text.contains("does not fit"), "{text}");
        assert!(text.contains("tensors: 2"), "{text}");
        assert!(text.contains("dtype BF16: 1 tensors"), "{text}");

        let (text, fits) = report(&ckpt, 20 * MIB, 9 * MIB);
        assert!(fits);
        assert!(text.contains("plan: fits"), "{text}");
    }
}
