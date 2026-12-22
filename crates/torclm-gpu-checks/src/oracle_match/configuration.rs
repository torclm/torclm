//! Which precision configuration the references were made for, against the run's: the default
//! mode (`attention_p=bf16`) and `--exact` each have their references, and so does each of
//! 0.4.0's lossy configurations (`kv`, `gemm_a`: `oracle/generate.py --kv-cache-dtype`,
//! `--gemm-a`, recorded in the manifest). References of another configuration would pass or fail
//! for the wrong reason, so they are refused, naming both. `--cross-precision-info` lifts the
//! `kv` and `gemm_a` refusal for an informative comparison (for example the long prompts run on
//! an FP8 KV cache against the BF16-cache references), and the verdicts against those references
//! become `INFO` lines, as `--cross-checkpoint-info` makes them for another checkpoint's.
//! Pure functions, tested on the CPU.

use std::path::Path;

use torclm_model::PrecisionConfig;
use torclm_oracle::Manifest;

/// The flag that runs the verdicts against references of another `kv` or `gemm_a`, for
/// information.
pub const CROSS_PRECISION_INFO: &str = "--cross-precision-info";

/// Refuses references made for another configuration than `precision`. The default mode is held
/// to references made with `torclm_bf16p` attention, `--exact` to the others: a refusal `cross`
/// never lifts. The manifest's `kv_cache_dtype` and `gemm_a` (absent: `bf16`) must then be the
/// run's `kv` and `gemm_a`; the refusal names both configurations. With `cross`
/// ([`CROSS_PRECISION_INFO`]) that one is lifted: `Ok(Some(line))` says what is compared with
/// what, and the verdicts against these references are information. `Ok(None)`: the same
/// configuration. The flag with the configuration's own references is refused: it would turn
/// blocking verdicts into information for nothing.
pub fn references_match_precision(
    manifest: &Manifest,
    folder: &Path,
    precision: &PrecisionConfig,
    cross: bool,
) -> Result<Option<String>, String> {
    // The default mode's references, and their third reference (`torclm_gemm_bf16p`: the same
    // attention with the projections computed as the GPU's GEMM route), accepted so that the
    // direct comparison of W4A4 with it (0.6.0 N2's review ruling) can be added. It is not run
    // yet: the W4A4 tolerances file names another folder, and none exists for this one.
    let bf16p = matches!(
        manifest.attention.as_str(),
        "torclm_bf16p" | "torclm_gemm_bf16p"
    );
    if bf16p == precision.is_exact() {
        return Err(format!(
            "{} holds references made with `{}` attention, which are not the references of \
             `{}`: give the {} references",
            folder.display(),
            manifest.attention,
            precision.line(),
            if precision.is_exact() {
                "--exact (eager, sdpa)"
            } else {
                "default mode's (torclm_bf16p)"
            }
        ));
    }
    let theirs = format!(
        "kv={} gemm_a={}",
        manifest.kv_cache_dtype(),
        manifest.gemm_a()
    );
    let ours = format!(
        "kv={} gemm_a={}",
        precision.kv.as_str(),
        precision.gemm_a.as_str()
    );
    if theirs == ours {
        if cross {
            return Err(format!(
                "{CROSS_PRECISION_INFO} given, but the references in {} are `{ours}`'s own: \
                 their verdicts block; drop the flag",
                folder.display()
            ));
        }
        return Ok(None);
    }
    let what = format!(
        "the references in {} were made for `{theirs}`, the run is `{ours}`",
        folder.display()
    );
    if cross {
        Ok(Some(format!(
            "{what}: a cross-precision run ({CROSS_PRECISION_INFO}), every verdict is information"
        )))
    } else {
        Err(format!(
            "{what}: give that configuration's references, or {CROSS_PRECISION_INFO} for an \
             informative comparison"
        ))
    }
}

/// The label of an informative verdict from the two lifted refusals (`Some` when either was
/// lifted): `cross-checkpoint`, `cross-precision`, or both.
pub fn informative(checkpoint: &Option<String>, precision: &Option<String>) -> Option<String> {
    match (checkpoint.is_some(), precision.is_some()) {
        (false, false) => None,
        (true, false) => Some("cross-checkpoint".into()),
        (false, true) => Some("cross-precision".into()),
        (true, true) => Some("cross-checkpoint, cross-precision".into()),
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use torclm_model::{GemmInput, KvDtype, Projection};

    fn manifest(attention: &str, kv: Option<&str>, gemm_a: Option<&str>) -> Manifest {
        Manifest {
            model: "o/m".into(),
            revision: "r".into(),
            eos_token_ids: vec![2],
            new_tokens: 1,
            attention: attention.into(),
            hf_overrides: None,
            weights: None,
            nudge: None,
            kv_cache_dtype: kv.map(Into::into),
            gemm_a: gemm_a.map(Into::into),
        }
    }

    fn config(kv: KvDtype, gemm_a: GemmInput) -> PrecisionConfig {
        PrecisionConfig {
            kv,
            gemm_a,
            ..PrecisionConfig::default()
        }
    }

    const FP8: GemmInput = GemmInput::Fp8 { keep_bf16: None };

    #[test]
    fn references_of_another_configuration_are_refused() {
        let folder = Path::new("oracles/m/r-bf16p-kv8");
        let kv8 = manifest("torclm_bf16p", Some("fp8"), None);
        let a8 = manifest("torclm_bf16p", None, Some("fp8"));
        let kv8a8 = manifest("torclm_bf16p", Some("fp8"), Some("fp8"));
        let plain = manifest("torclm_bf16p", None, None);
        let default = PrecisionConfig::default();
        let run_kv8 = config(KvDtype::Fp8E4m3, GemmInput::Bf16);
        let run_a8 = config(KvDtype::Bf16, FP8);
        let run_kv8a8 = config(KvDtype::Fp8E4m3, FP8);
        // Each configuration's own references pass.
        for (m, run) in [
            (&plain, &default),
            (&kv8, &run_kv8),
            (&a8, &run_a8),
            (&kv8a8, &run_kv8a8),
        ] {
            assert_eq!(references_match_precision(m, folder, run, false), Ok(None));
        }
        // Every other pairing is refused, naming both configurations.
        let all = [
            (&plain, &default),
            (&kv8, &run_kv8),
            (&a8, &run_a8),
            (&kv8a8, &run_kv8a8),
        ];
        for (i, (m, _)) in all.iter().enumerate() {
            for (j, (_, run)) in all.iter().enumerate() {
                if i == j {
                    continue;
                }
                let err = references_match_precision(m, folder, run, false).unwrap_err();
                assert!(
                    err.contains(&format!(
                        "made for `kv={} gemm_a={}`",
                        m.kv_cache_dtype(),
                        m.gemm_a()
                    )) && err.contains(&format!(
                        "the run is `kv={} gemm_a={}`",
                        run.kv.as_str(),
                        run.gemm_a.as_str()
                    )),
                    "{err}"
                );
            }
        }
        // A kept projection is another configuration.
        let keep_down = config(
            KvDtype::Bf16,
            GemmInput::Fp8 {
                keep_bf16: Some(Projection::Down),
            },
        );
        assert!(references_match_precision(&a8, folder, &keep_down, false).is_err());
        let a8_keep = manifest("torclm_bf16p", None, Some("fp8-except-down"));
        assert_eq!(
            references_match_precision(&a8_keep, folder, &keep_down, false),
            Ok(None)
        );
        // The attention refusal still speaks first, and the flag never lifts it.
        let exact = manifest("eager", None, None);
        for cross in [false, true] {
            let err = references_match_precision(&exact, folder, &default, cross).unwrap_err();
            assert!(err.contains("`eager` attention"), "{err}");
            let err = references_match_precision(&plain, folder, &PrecisionConfig::EXACT, cross)
                .unwrap_err();
            assert!(err.contains("`torclm_bf16p` attention"), "{err}");
        }
        assert_eq!(
            references_match_precision(&exact, folder, &PrecisionConfig::EXACT, false),
            Ok(None)
        );
        // A default-mode third reference (W4A4's, 0.6.0) is the default mode's.
        let third = manifest("torclm_gemm_bf16p", Some("fp8"), Some("fp4"));
        let run_kv8a4 = config(KvDtype::Fp8E4m3, GemmInput::Fp4);
        assert_eq!(
            references_match_precision(&third, folder, &run_kv8a4, false),
            Ok(None)
        );
        assert!(references_match_precision(&third, folder, &run_kv8, false).is_err());
        assert!(
            references_match_precision(&third, folder, &PrecisionConfig::EXACT, false).is_err()
        );
    }

    #[test]
    fn cross_precision_info_never_fails() {
        let folder = Path::new("oracles/m/r-bf16p-yarn4-long");
        let plain = manifest("torclm_bf16p", None, None);
        let run_kv8 = config(KvDtype::Fp8E4m3, GemmInput::Bf16);
        let line = references_match_precision(&plain, folder, &run_kv8, true)
            .unwrap()
            .expect("an informative run");
        assert!(
            line.contains("made for `kv=bf16 gemm_a=bf16`")
                && line.contains("the run is `kv=fp8 gemm_a=bf16`")
                && line.contains("every verdict is information"),
            "{line}"
        );
        // The flag with the configuration's own references is refused.
        let err = references_match_precision(&plain, folder, &PrecisionConfig::default(), true)
            .unwrap_err();
        assert!(err.contains("drop the flag"), "{err}");
        // The label of the verdict lines.
        assert_eq!(informative(&None, &None), None);
        assert_eq!(
            informative(&None, &Some(line.clone())).as_deref(),
            Some("cross-precision")
        );
        assert_eq!(
            informative(&Some("x".into()), &Some(line)).as_deref(),
            Some("cross-checkpoint, cross-precision")
        );
        let (said, fails) = super::super::informative_line(
            "long_oracle_yarn4",
            "cross-precision",
            &Err("corpus: over".into()),
        );
        assert!(!fails);
        assert_eq!(
            said,
            "INFO long_oracle_yarn4 (cross-precision, informative): OVER LIMIT: corpus: over"
        );
    }
}
