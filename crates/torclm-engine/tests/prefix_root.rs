//! The prefix cache's chain root: every part that changes a token's K and V changes it.

use torclm_cache::{BLOCK_SIZE, chain_hashes};
use torclm_engine::{ROPE_AS_CONFIGURED, checkpoint_name, prefix_root};
use torclm_model::{PrecisionConfig, WeightFormat};

/// The checkpoints' weights: NVFP4, so `D` (nothing on) is an opt-in configuration of theirs.
const W: WeightFormat = WeightFormat::Nvfp4;

/// The default precision configuration.
const D: PrecisionConfig = PrecisionConfig {
    attention_p: torclm_model::AttentionP::Bf16,
    kv: torclm_model::KvDtype::Bf16,
    gemm_a: torclm_model::GemmInput::Bf16,
};

#[test]
fn the_root_names_the_checkpoint_its_config_and_the_mode() {
    let dir = tempfile::tempdir().unwrap();
    std::fs::write(dir.path().join("config.json"), br#"{"a": 1}"#).unwrap();
    let first = checkpoint_name(dir.path()).unwrap();
    assert!(first.contains("config.json sha256 "));
    let root = prefix_root(&first, W, ROPE_AS_CONFIGURED, D, false);
    assert_eq!(root, prefix_root(&first, W, ROPE_AS_CONFIGURED, D, false));
    assert_ne!(root, prefix_root(&first, W, ROPE_AS_CONFIGURED, D, true));
    assert_ne!(root, prefix_root(&first, W, "yarn factor 4", D, false));
    // Another configuration in the same folder is another checkpoint.
    std::fs::write(dir.path().join("config.json"), br#"{"a": 2}"#).unwrap();
    let second = checkpoint_name(dir.path()).unwrap();
    assert_ne!(first, second);
    assert_ne!(root, prefix_root(&second, W, ROPE_AS_CONFIGURED, D, false));
    // Another folder with the same configuration too.
    let other = tempfile::tempdir().unwrap();
    std::fs::write(other.path().join("config.json"), br#"{"a": 2}"#).unwrap();
    assert_ne!(second, checkpoint_name(other.path()).unwrap());
    // A folder without one is refused.
    let empty = tempfile::tempdir().unwrap();
    assert!(checkpoint_name(empty.path()).is_err());
}

#[test]
fn yarn_settings_change_the_root() {
    use torclm_engine::rope_settings;
    use torclm_model::{HfOverrides, Yarn};
    let checkpoint = "folder m; config.json sha256 0";
    let plain = prefix_root(checkpoint, W, &rope_settings(None), D, false);
    assert_eq!(rope_settings(None), ROPE_AS_CONFIGURED);
    assert_eq!(
        plain,
        prefix_root(checkpoint, W, ROPE_AS_CONFIGURED, D, false)
    );
    // vLLM's recipe, as `--hf-overrides` parses it.
    let recipe = HfOverrides::parse(
        r#"{"rope_parameters":{"rope_type":"yarn","factor":4.0,"original_max_position_embeddings":32768},"max_position_embeddings":131072}"#,
    )
    .unwrap();
    let four = recipe.yarn.unwrap();
    let yarn4 = prefix_root(checkpoint, W, &rope_settings(Some(&four)), D, false);
    assert_ne!(yarn4, plain, "YaRN and the plain RoPE share no block");
    assert_eq!(
        yarn4,
        prefix_root(checkpoint, W, &rope_settings(Some(&four)), D, false),
        "the same settings name the same root"
    );
    let two = Yarn {
        factor: 2.0,
        ..four
    };
    let yarn2 = prefix_root(checkpoint, W, &rope_settings(Some(&two)), D, false);
    assert_ne!(yarn2, yarn4, "two factors share no block");
    assert_ne!(yarn2, plain);
    let other_original = Yarn {
        original_positions: 16_384,
        ..four
    };
    assert_ne!(
        prefix_root(
            checkpoint,
            W,
            &rope_settings(Some(&other_original)),
            D,
            false
        ),
        yarn4
    );
}

#[test]
fn the_precision_configuration_changes_the_root_and_every_block_name() {
    // Review focus 3 of the M4a plan: blocks computed under `--exact` are never served to the
    // default configuration, nor the other way round, in either mode.
    let checkpoint = "folder m; config.json sha256 0";
    assert_eq!(D, PrecisionConfig::default());
    let tokens: Vec<u32> = (0..(4 * BLOCK_SIZE) as u32).collect();
    for reproducible in [false, true] {
        let default = prefix_root(checkpoint, W, ROPE_AS_CONFIGURED, D, reproducible);
        let exact = prefix_root(
            checkpoint,
            W,
            ROPE_AS_CONFIGURED,
            PrecisionConfig::EXACT,
            reproducible,
        );
        assert_ne!(default, exact, "reproducible {reproducible}");
        let (a, b) = (chain_hashes(default, &tokens), chain_hashes(exact, &tokens));
        assert_eq!(a.len(), 4);
        assert!(a.iter().zip(&b).all(|(x, y)| x != y));
        // And the configuration is not confused with the mode.
        assert_ne!(
            exact,
            prefix_root(checkpoint, W, ROPE_AS_CONFIGURED, D, !reproducible)
        );
    }
}

#[test]
fn fp8_and_bf16_configs_have_different_roots() {
    // The `config.json` of Qwen/Qwen3-8B and of Qwen/Qwen3-8B-FP8 (the same model; the second
    // adds `quantization_config`): in the same folder, the same mode and precision, their blocks
    // never mix.
    let bf16 = include_str!("../../../models/qwen3/tests/fixtures/config.json");
    let fp8 = include_str!("../../../models/qwen3/tests/fixtures/config-fp8-qwen.json");
    let dir = tempfile::tempdir().unwrap();
    let root = |config: &str| {
        std::fs::write(dir.path().join("config.json"), config).unwrap();
        let name = checkpoint_name(dir.path()).unwrap();
        prefix_root(&name, W, ROPE_AS_CONFIGURED, D, false)
    };
    let (bf16_root, fp8_root) = (root(bf16), root(fp8));
    assert_ne!(bf16_root, fp8_root);
    assert_eq!(
        fp8_root,
        root(fp8),
        "the same configuration names the same root"
    );
}

#[test]
fn prefix_root_differs_for_nvfp4() {
    // The `config.json` of nvidia/Qwen3-8B-NVFP4 and of nvidia/Qwen3-8B-FP8 (the same model,
    // another `quantization_config`) and of Qwen/Qwen3-8B: in the same folder, mode and precision,
    // the NVFP4 checkpoint's blocks mix with neither.
    let configs = [
        include_str!("../../../models/qwen3/tests/fixtures/config.json"),
        include_str!("../../../models/qwen3/tests/fixtures/config-fp8-nvidia.json"),
        include_str!("../../../models/qwen3/tests/fixtures/config-nvfp4-nvidia.json"),
    ];
    let dir = tempfile::tempdir().unwrap();
    let root = |config: &str| {
        std::fs::write(dir.path().join("config.json"), config).unwrap();
        let name = checkpoint_name(dir.path()).unwrap();
        prefix_root(&name, W, ROPE_AS_CONFIGURED, D, false)
    };
    let [bf16, fp8, nvfp4] = configs.map(root);
    assert_ne!(nvfp4, bf16);
    assert_ne!(nvfp4, fp8);
    assert_eq!(nvfp4, root(configs[2]));
}

#[test]
fn kv_and_gemm_a_change_the_root() {
    // Review focus 4 of the 0.4.0 plan: blocks computed under one KV cache type or one GEMM
    // activation type are never served under another, in either mode.
    use torclm_model::{GemmInput, KvDtype, Projection};
    let checkpoint = "folder m; config.json sha256 0";
    let tokens: Vec<u32> = (0..(4 * BLOCK_SIZE) as u32).collect();
    let mut roots = Vec::new();
    let mut names = Vec::new();
    for kv in [KvDtype::Bf16, KvDtype::Fp8E4m3] {
        for gemm_a in [
            GemmInput::Bf16,
            GemmInput::Fp8 { keep_bf16: None },
            GemmInput::Fp8 {
                keep_bf16: Some(Projection::Down),
            },
            GemmInput::Fp8 {
                keep_bf16: Some(Projection::Qkv),
            },
        ] {
            let precision = PrecisionConfig { kv, gemm_a, ..D };
            for reproducible in [false, true] {
                let root = prefix_root(checkpoint, W, ROPE_AS_CONFIGURED, precision, reproducible);
                roots.push(root);
                names.extend(chain_hashes(root, &tokens));
            }
        }
    }
    let distinct = |all: &[torclm_cache::BlockHash]| {
        all.iter().collect::<std::collections::HashSet<_>>().len()
    };
    assert_eq!(roots.len(), 16);
    assert_eq!(
        distinct(&roots),
        16,
        "every configuration and mode has its own root"
    );
    assert_eq!(names.len(), 64);
    assert_eq!(distinct(&names), 64, "and every block name is its own");
}

#[test]
fn prefix_root_names_the_gemm_a_mode() {
    // Review focus 4 of the 0.6.0 plan: KV blocks written under W4A4 (`gemm_a=fp4`) are never
    // served to a W4A16 session of the same NVFP4 checkpoint, nor the other way, in either mode;
    // the root spells the mode as the start-up line does.
    use torclm_model::{GemmInput, KvDtype};
    let checkpoint = "folder m; config.json sha256 nvfp4";
    let tokens: Vec<u32> = (0..(2 * BLOCK_SIZE) as u32).collect();
    let at = |gemm_a, reproducible| {
        let precision = PrecisionConfig {
            kv: KvDtype::Fp8E4m3,
            gemm_a,
            ..D
        };
        assert!(
            precision
                .to_string()
                .ends_with(&format!("gemm_a={}", gemm_a.as_str()))
        );
        prefix_root(checkpoint, W, ROPE_AS_CONFIGURED, precision, reproducible)
    };
    assert_eq!(GemmInput::Fp4.as_str(), "fp4");
    for reproducible in [false, true] {
        let (w4a16, w4a4) = (
            at(GemmInput::Bf16, reproducible),
            at(GemmInput::Fp4, reproducible),
        );
        assert_ne!(w4a16, w4a4);
        let (a, b) = (chain_hashes(w4a16, &tokens), chain_hashes(w4a4, &tokens));
        assert!(a.iter().all(|h| !b.contains(h)), "no block name is shared");
        assert_eq!(w4a4, at(GemmInput::Fp4, reproducible), "one mode, one root");
    }
}

#[test]
fn prefix_root_names_route() {
    // 0.7.0 V4: the linear route is a part of the root, spelled as the start-up line spells it,
    // so blocks computed with decode rows on the tc kernel never meet blocks of 0.6.0's GEMV
    // route, or of the reproducible GEMM route, of the same checkpoint.
    use torclm_cache::{BlockHash, RootParts};
    use torclm_kernels::registry::LinearRoute;
    let checkpoint = "folder m; config.json sha256 nvfp4";
    let parts = |precision: PrecisionConfig, route: &str, reproducible| {
        BlockHash::root(&RootParts {
            checkpoint,
            rope: ROPE_AS_CONFIGURED,
            dtype: precision.kv.as_str(),
            precision: &precision.to_string(),
            route,
            reproducible,
        })
    };
    // `D` (nothing on) is an NVFP4 opt-in configuration: only NVFP4 decode rows on the tc kernel;
    // for BF16 weights it is the default, whose route names every tc format (0.7.0 V12). The
    // root names the formats the checkpoint can use (0.7.0 V13): BF16 takes no tc kernel, FP8 and
    // NVFP4 name their own.
    use torclm_model::blocks::route_label;
    assert_eq!(D.route(false, W).as_str(), "tc (nvfp4)");
    assert_eq!(
        D.route(false, WeightFormat::Bf16).as_str(),
        "tc (nvfp4, fp8)"
    );
    let label = |weights: WeightFormat, route| route_label(route, weights.linear_format());
    assert_eq!(label(W, D.route(false, W)), "tc (nvfp4)");
    assert_eq!(
        label(WeightFormat::Bf16, D.route(false, WeightFormat::Bf16)),
        "gemv"
    );
    let fp8 = WeightFormat::Fp8PerTensor;
    let auto = PrecisionConfig::auto_for(fp8);
    let fp8_default = PrecisionConfig {
        kv: auto.kv,
        gemm_a: auto.gemm_a,
        ..D
    };
    assert_eq!(label(fp8, fp8_default.route(false, fp8)), "tc (fp8)");
    // An FP8 checkpoint in an opt-in configuration decodes on the GEMV, and names it so.
    assert_eq!(label(fp8, D.route(false, fp8)), "gemv");
    assert_eq!(PrecisionConfig::EXACT.route(false, W).as_str(), "gemv");
    assert_eq!(D.route(true, W).as_str(), "gemm");
    // W4A4 (opt-in) sends its decode rows to the tc kernel on references of their own (0.8.0
    // W3; 0.7.0 kept 0.6.0's GEMV), and names it apart from W4A16's route.
    let a4 = PrecisionConfig {
        gemm_a: torclm_model::GemmInput::Fp4,
        ..D
    };
    assert_eq!(a4.route(false, W).as_str(), "tc (nvfp4, w4a4)");
    assert_eq!(label(W, a4.route(false, W)), "tc (nvfp4, w4a4)");
    assert_eq!(a4.route(true, W), LinearRoute::MmaAlways);
    for (precision, reproducible) in [
        (D, false),
        (D, true),
        (PrecisionConfig::EXACT, false),
        (PrecisionConfig::EXACT, true),
    ] {
        let root = prefix_root(checkpoint, W, ROPE_AS_CONFIGURED, precision, reproducible);
        let route = label(W, precision.route(reproducible, W));
        assert_eq!(root, parts(precision, &route, reproducible), "{route}");
        for other in ["tc (nvfp4)", "tc (fp8)", "gemv", "gemm"] {
            if other != route {
                assert_ne!(
                    root,
                    parts(precision, other, reproducible),
                    "{route} vs {other}"
                );
            }
        }
    }
}
