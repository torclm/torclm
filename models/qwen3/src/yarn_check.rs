//! The YaRN RoPE table against the reference implementation's own (design note of 5 December,
//! §3.2; the owner's rules of 6 December: §10.2.3 and "RoPE frequencies stay correctly
//! rounded").
//!
//! `oracle/rope_table.py` dumps the `cos` and `sin` that `transformers`' Qwen3 computes and uses
//! with YaRN (BF16, positions 0 to 131,071, factors 2 and 4). The check reads them through
//! [`RopeDump`] (a committed manifest, files with the manifest's SHA-256).
//!
//! The rule, general to any base and head size:
//!
//! 1. **Frequencies.** Each pair's table derives from one FP32 `pow`, `theta^(2i / head_dim)`.
//!    The reference's is found from its tables, all together ([`reference_pos_freqs`]). It must be ours, or one
//!    FP32 step from ours: such a frequency is accepted and listed, with every table value
//!    derived from it that differs. Anything further fails.
//! 2. **Values.** With the reference's frequencies, a value that differs may be an exact BF16
//!    halfway tie: our FP32 value exactly between two BF16 values, where the last bit of the
//!    FP32 `cos` or `sin` decides the rounding. Ties are listed.
//! 3. **`cos` and `sin`** (the owner's decision of 6 December, "a documented cos/sin bound"):
//!    the reference computed them with CUDA's `cosf` and `sinf`, which NVIDIA documents to 2
//!    FP32 steps. A value is accepted and listed when an FP32 `cos` or `sin` within 2 steps of
//!    ours, times the attention factor and rounded as the engine rounds, gives the reference's
//!    BF16 value. Anything else fails.

use std::collections::BTreeMap;
use std::path::Path;

use torclm_gpu::Gpu;
use torclm_model::rope::{rope_table, upload_rope_table};
use torclm_model::{HfOverrides, read_config};
use torclm_oracle::RopeDump;
use torclm_reference::ops::rope_inv_freq_of;
use torclm_reference::ops::{rope_values, rope_values_from};
use torclm_reference::rope_match::{
    CUDA_COS_SIN_STEPS, OtherTable, bf16_bits, reference_pos_freqs, steps_to_reach,
};

use crate::Qwen3Config;

fn text(e: impl std::fmt::Display) -> String {
    e.to_string()
}

/// How far from ours a reference frequency is searched for (in FP32 steps); only one step is
/// accepted, the search reaches further so a larger distance is named, not missed.
const SEARCH: i32 = 3;

/// One value of a table that differs from the reference's.
struct Value {
    part: &'static str,
    position: usize,
    pair: usize,
    ours: f32,
    theirs: u16,
}

impl Value {
    fn line(&self) -> String {
        let ours_bf16 = bf16_bits(self.ours);
        let bf = |b: u16| f32::from_bits(u32::from(b) << 16);
        format!(
            "{} position {} pair {}: ours {:e} ({ours_bf16:#06x}), transformers {:e} ({:#06x}); \
             our FP32 {:e} ({:#010x})",
            self.part,
            self.position,
            self.pair,
            bf(ours_bf16),
            bf(self.theirs),
            self.theirs,
            self.ours,
            self.ours.to_bits()
        )
    }

    /// FP32 steps from our value to the halfway point between two BF16 values (0: a tie).
    fn steps_from_halfway(&self) -> i64 {
        i64::from(self.ours.to_bits() & 0xffff) - 0x8000
    }
}

/// The values of `values` (laid out as the engine's table) that differ from the dump.
fn differing(
    values: &[f32],
    cos: &[u16],
    sin: &[u16],
    positions: usize,
    head_dim: usize,
) -> Vec<Value> {
    let half = head_dim / 2;
    let mut out = Vec::new();
    for p in 0..positions {
        let row = &values[p * head_dim..][..head_dim];
        for i in 0..half {
            for (part, ours, theirs) in [
                ("cos", row[i], cos[p * head_dim + i]),
                ("sin", row[half + i], sin[p * head_dim + i]),
            ] {
                if bf16_bits(ours) != theirs {
                    out.push(Value {
                        part,
                        position: p,
                        pair: i,
                        ours,
                        theirs,
                    });
                }
            }
        }
    }
    out
}

/// The engine's YaRN RoPE table against the dump in `reference`, for the checkpoint in
/// `model_dir`. Prints the accepted frequencies, the values they explain and every tie; `Err`
/// when anything else differs.
pub fn yarn_table_matches_transformers(
    gpu: &Gpu,
    model_dir: &Path,
    reference: &Path,
) -> Result<(), String> {
    let dump = RopeDump::open(reference)?;
    if model_dir.file_name().and_then(|n| n.to_str()) != Some(dump.revision()) {
        return Err(format!(
            "the dump was made for revision {}, not for the model folder given",
            dump.revision()
        ));
    }
    let positions = dump.positions;
    println!(
        "INFO yarn rope table: the dump's manifest is {}; {} tables of {positions} positions",
        dump.committed.display(),
        dump.entries().len()
    );
    let json = read_config(model_dir).map_err(text)?;
    let mut failures = Vec::new();
    // Every table first: the reference's frequencies are found over all of them together.
    let mut loaded = Vec::new();
    for entry in dump.entries() {
        let overrides = HfOverrides::parse(&entry["hf_overrides"].to_string())?;
        let c = Qwen3Config::parse_with(&json, &overrides).map_err(text)?;
        let yarn = c.yarn().ok_or("the table's overrides give no YaRN")?;
        let table = dump.read(entry, c.head_dim)?;
        let (hd, half) = (c.head_dim, c.head_dim / 2);
        // transformers repeats the frequencies (`cat(freqs, freqs)`): both halves agree.
        let halves_differ = (0..positions * hd).any(|k| {
            let (p, col) = (k / hd, k % hd);
            col >= half
                && (table.cos[k] != table.cos[p * hd + col - half]
                    || table.sin[k] != table.sin[p * hd + col - half])
        });
        if halves_differ {
            return Err(format!("{}: the two halves differ", table.file));
        }
        // The device copy the engine reads is the host table, bit for bit, over the positions
        // it serves.
        let served = c.positions();
        let device = upload_rope_table(gpu, c.rope_theta, hd, Some(&yarn), None, served)
            .map_err(text)?
            .to_host_vec(gpu.stream())
            .map_err(text)?;
        let host = rope_table(c.rope_theta, hd, Some(&yarn), None, served);
        if device.len() != host.len()
            || device
                .iter()
                .zip(&host)
                .any(|(d, h)| d.to_bits() != h.to_bits())
        {
            return Err(format!(
                "factor {}: the device table differs from the host's",
                yarn.factor
            ));
        }
        loaded.push((c, yarn, table));
    }
    let Some((first, ..)) = loaded.first() else {
        return Err("the dump holds no table".to_string());
    };
    let (hd, theta, half) = (first.head_dim, first.rope_theta, first.head_dim / 2);
    let others: Vec<OtherTable<'_>> = loaded
        .iter()
        .map(|(_, yarn, t)| OtherTable {
            yarn: Some(yarn),
            cos: &t.cos,
            sin: &t.sin,
            positions,
        })
        .collect();

    // 1. The reference's frequencies, one per pair for every table.
    let matches = reference_pos_freqs(hd, theta, &others, SEARCH);
    let reference_freqs: Vec<f32> = matches.iter().map(|m| m.reference).collect();
    for m in &matches {
        match m.steps.abs() {
            0 => {}
            1 => println!(
                "INFO yarn rope table accepted frequency: pair {}: the reference's theta^(2i/d) \
                 is {:e} ({:#010x}), {:+} FP32 step from the correctly rounded {:e} ({:#010x}); \
                 over the {} tables, {} of the pair's values differ with ours, {} with the \
                 reference's",
                m.pair,
                m.reference,
                m.reference.to_bits(),
                m.steps,
                m.ours,
                m.ours.to_bits(),
                loaded.len(),
                m.differ_with_ours,
                m.differ_with_reference
            ),
            _ => failures.push(format!(
                "pair {}: the reference's frequency is {} FP32 steps from the correctly rounded \
                 one",
                m.pair, m.steps
            )),
        }
    }
    let accepted: Vec<usize> = matches
        .iter()
        .filter(|m| m.steps.abs() == 1)
        .map(|m| m.pair)
        .collect();

    // 2. Every value of every table, with the reference's frequencies.
    let all: Vec<usize> = (0..positions).collect();
    for ((c, yarn, _), other) in loaded.iter().zip(&others) {
        let (f, served) = (yarn.factor, c.positions());
        let (cos, sin) = (other.cos, other.sin);
        let engine = differing(
            &rope_values(hd, theta, Some(yarn), &all),
            cos,
            sin,
            positions,
            hd,
        );
        for v in engine.iter().filter(|v| accepted.contains(&v.pair)) {
            println!(
                "INFO yarn rope table factor {f} derived from the accepted frequency of pair {}: {}",
                v.pair,
                v.line()
            );
        }
        let values = rope_values_from(hd, theta, Some(yarn), &reference_freqs, &all);
        let left = differing(&values, cos, sin, positions, hd);
        let (ties, rest): (Vec<&Value>, Vec<&Value>) = left.iter().partition(|v| {
            v.steps_from_halfway() == 0 && bf16_bits(v.ours).abs_diff(v.theirs) == 1
        });
        // 3. The rest: within CUDA's documented `cosf`/`sinf` error of a value that gives the
        // reference's BF16 value, or a failure.
        let m = Some(yarn.attention_factor() as f32);
        let raw = |v: &Value| {
            let inv = rope_inv_freq_of(v.pair, hd, theta, Some(yarn), reference_freqs[v.pair]);
            let angle = v.position as f32 * inv;
            if v.part == "cos" {
                angle.cos()
            } else {
                angle.sin()
            }
        };
        let (mut within, mut others) = (Vec::new(), Vec::new());
        for v in rest {
            match steps_to_reach(raw(v), m, v.theirs, CUDA_COS_SIN_STEPS) {
                Some(k) => within.push((v, k)),
                None => others.push(v),
            }
        }
        println!(
            "INFO yarn rope table factor {f}: {served} positions served (the device copy is the \
             host table); against transformers over {positions} positions x {half} pairs x cos, \
             sin: {} values differ with our frequencies; with the reference's, {} differ: {} at \
             exact BF16 halfway ties, {} within {CUDA_COS_SIN_STEPS} FP32 steps of the \
             reference's cos or sin, {} otherwise",
            engine.len(),
            left.len(),
            ties.len(),
            within.len(),
            others.len()
        );
        for v in &ties {
            println!(
                "INFO yarn rope table factor {f} tie: {} is exactly halfway between them: \
                 rounded to even here, the other way there",
                v.line()
            );
        }
        for (v, k) in &within {
            println!(
                "INFO yarn rope table factor {f} accepted cos/sin: {}: an FP32 cos or sin {k} \
                 step(s) from ours gives the reference's BF16 value (CUDA documents cosf and \
                 sinf to {CUDA_COS_SIN_STEPS} FP32 steps)",
                v.line()
            );
        }
        if !others.is_empty() {
            let mut by_pair: BTreeMap<usize, usize> = BTreeMap::new();
            for v in &others {
                *by_pair.entry(v.pair).or_default() += 1;
                println!(
                    "INFO yarn rope table factor {f} differs: {}, more than \
                     {CUDA_COS_SIN_STEPS} FP32 steps of cos or sin from the reference's value",
                    v.line()
                );
            }
            failures.push(format!(
                "factor {f}: {} values differ beyond the ties and CUDA's cos/sin bound (by pair: \
                 {by_pair:?})",
                others.len()
            ));
        }
    }
    if failures.is_empty() {
        Ok(())
    } else {
        Err(failures.join("; "))
    }
}
