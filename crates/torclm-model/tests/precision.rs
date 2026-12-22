//! The precision configuration: what the command line asks, what `auto` chooses for each weight
//! format, the refusals, and the line that names it.

use torclm_model::{
    AttentionP, GemmInput, GemmInputChoice, KvCacheChoice, KvDtype, ModelError, PrecisionConfig,
    PrecisionRequest, Projection, WeightFormat,
};

const FORMATS: [WeightFormat; 3] = [
    WeightFormat::Bf16,
    WeightFormat::Fp8Block128,
    WeightFormat::Fp8PerTensor,
];

fn request(exact: bool, kv: &str, gemm_a: &str) -> PrecisionRequest {
    PrecisionRequest {
        exact,
        kv: kv.parse().unwrap(),
        gemm_a: gemm_a.parse().unwrap(),
    }
}

#[test]
fn auto_follows_the_weight_format() {
    // Review focus 3, after K6's verdicts: `auto` follows the weight format, never a checkpoint
    // name. BF16 weights keep BF16 activations; 128 x 128 block-scaled FP8 (Qwen's) takes FP8
    // activations on every projection; per-tensor FP8 (NVIDIA's ModelOpt) keeps `qkv` on BF16
    // activations, the projection its fallback references were made for. After K7's verdict,
    // both FP8 formats take an FP8 KV cache too; BF16 weights keep a BF16 one.
    let want = [
        (WeightFormat::Bf16, KvDtype::Bf16, GemmInput::Bf16, "bf16"),
        (
            WeightFormat::Fp8Block128,
            KvDtype::Fp8E4m3,
            GemmInput::Fp8 { keep_bf16: None },
            "fp8",
        ),
        (
            WeightFormat::Fp8PerTensor,
            KvDtype::Fp8E4m3,
            GemmInput::Fp8 {
                keep_bf16: Some(Projection::Qkv),
            },
            "fp8-except-qkv",
        ),
    ];
    assert_eq!(PrecisionRequest::default(), request(false, "auto", "auto"));
    for (weights, kv, gemm_a, name) in want {
        let auto = PrecisionConfig::auto_for(weights);
        assert_eq!(auto.kv, kv, "{weights:?}");
        assert_eq!(auto.gemm_a, gemm_a, "{weights:?}");
        let config = PrecisionConfig::resolve(PrecisionRequest::default(), weights).unwrap();
        assert_eq!(
            config.to_string(),
            format!("attention_p=bf16 kv={} gemm_a={name}", kv.as_str()),
            "{weights:?}"
        );
        let line = PrecisionConfig::auto_line(PrecisionRequest::default(), weights).unwrap();
        assert!(
            line.starts_with(&format!("auto chose kv={} gemm_a={name} (", kv.as_str())),
            "{line}"
        );
        // The configurations that turn nothing on are one configuration, whatever the format.
        let off = PrecisionConfig::resolve(request(false, "bf16", "bf16"), weights).unwrap();
        assert_eq!(off, PrecisionConfig::default(), "{weights:?}");
        assert_eq!(
            PrecisionConfig::resolve(request(false, "auto", "bf16"), weights)
                .unwrap()
                .gemm_a,
            GemmInput::Bf16,
            "{weights:?}"
        );
        // `--exact` keeps BF16 activations and says nothing about `auto`.
        let exact = PrecisionConfig::resolve(request(true, "auto", "auto"), weights).unwrap();
        assert_eq!(exact, PrecisionConfig::EXACT, "{weights:?}");
        assert_eq!(
            PrecisionConfig::auto_line(request(true, "auto", "auto"), weights),
            None
        );
    }
    for weights in [WeightFormat::Fp8Block128, WeightFormat::Fp8PerTensor] {
        let line = PrecisionConfig::auto_line(PrecisionRequest::default(), weights).unwrap();
        assert!(line.contains("passed their references"), "{line}");
        // Block-scaled FP8's combined default passed with one diagnosed exception, and says so.
        assert_eq!(
            line.contains("one diagnosed exception"),
            weights == WeightFormat::Fp8Block128,
            "{line}"
        );
        // A forced `--gemm-a`: only the KV cache is credited, and the exception is named only
        // when the run is the excepted configuration.
        let kv_only = PrecisionConfig::auto_line(request(false, "auto", "bf16"), weights).unwrap();
        assert!(
            kv_only.contains("(FP8 weights: the FP8 KV cache passed"),
            "{kv_only}"
        );
        assert!(!kv_only.contains("activations"), "{kv_only}");
        assert!(!kv_only.contains("exception"), "{kv_only}");
        let forced = PrecisionConfig::auto_line(request(false, "auto", "fp8"), weights).unwrap();
        assert_eq!(
            forced.contains("one diagnosed exception"),
            weights == WeightFormat::Fp8Block128,
            "{forced}"
        );
    }
    // Nothing left to `auto`, nothing said.
    assert_eq!(
        PrecisionConfig::auto_line(request(false, "bf16", "bf16"), WeightFormat::Bf16),
        None
    );
    assert_eq!(
        PrecisionConfig::auto_line(request(false, "fp8", "auto"), WeightFormat::Bf16).unwrap(),
        "auto chose gemm_a=bf16 (BF16 weights: an FP8 KV cache is an opt-in, --kv-cache-dtype \
         fp8)"
    );
}

#[test]
fn forced_choices_resolve() {
    // FP8 KV is an opt-in on BF16 weights, and forced either way on FP8 weights.
    for weights in FORMATS {
        let fp8_kv = PrecisionConfig::resolve(request(false, "fp8", "auto"), weights).unwrap();
        assert_eq!(fp8_kv.kv, KvDtype::Fp8E4m3, "{weights:?}");
        assert_eq!(fp8_kv.attention_p, AttentionP::Bf16);
        // `--gemm-a` left to `auto` follows the weight format.
        assert_eq!(fp8_kv.gemm_a, PrecisionConfig::auto_for(weights).gemm_a);
    }
    for weights in [WeightFormat::Fp8Block128, WeightFormat::Fp8PerTensor] {
        let both = PrecisionConfig::resolve(request(false, "fp8", "fp8"), weights).unwrap();
        assert_eq!(both.kv, KvDtype::Fp8E4m3);
        assert_eq!(both.gemm_a, GemmInput::Fp8 { keep_bf16: None });
        assert!(!both.is_exact());
    }
    // `--exact` alone is every field exact, whatever the weights.
    for weights in FORMATS {
        for (kv, gemm_a) in [("auto", "auto"), ("bf16", "bf16"), ("auto", "bf16")] {
            let exact = PrecisionConfig::resolve(request(true, kv, gemm_a), weights).unwrap();
            assert_eq!(exact, PrecisionConfig::EXACT);
            assert!(exact.is_exact());
        }
    }
    assert_eq!(
        PrecisionConfig::EXACT.to_string(),
        "attention_p=f32 kv=bf16 gemm_a=bf16"
    );
    // The options' values, and the refusal of any other.
    assert_eq!("bf16".parse::<KvCacheChoice>(), Ok(KvCacheChoice::Bf16));
    assert_eq!("auto".parse::<GemmInputChoice>(), Ok(GemmInputChoice::Auto));
    let fp16 = "fp16".parse::<KvCacheChoice>().unwrap_err();
    assert!(
        fp16.contains("--kv-cache-dtype") && fp16.contains("`fp16`"),
        "{fp16}"
    );
    assert!(
        "FP8"
            .parse::<GemmInputChoice>()
            .unwrap_err()
            .contains("--gemm-a")
    );
}

#[test]
fn precision_conflicts_are_refused() {
    // Review focus 4: each refusal names the flag, before anything is allocated.
    let refusal = |req: PrecisionRequest, weights| match PrecisionConfig::resolve(req, weights) {
        Err(ModelError::Precision(text)) => text,
        other => panic!("{req:?} on {weights:?}: {other:?}"),
    };
    for weights in FORMATS {
        let text = refusal(request(true, "fp8", "auto"), weights);
        assert!(
            text.contains("`--exact` keeps the KV cache and the activations BF16"),
            "{text}"
        );
        assert!(text.contains("--kv-cache-dtype"), "{text}");
        let text = refusal(request(true, "auto", "fp8"), weights);
        assert!(text.contains("`--exact` keeps"), "{text}");
        assert!(text.contains("--gemm-a"), "{text}");
    }
    let text = refusal(request(false, "auto", "fp8"), WeightFormat::Bf16);
    assert!(text.contains("FP8 activations need FP8 weights"), "{text}");
    assert!(text.contains("--gemm-a"), "{text}");
    // The weight-free conflicts are refused before the weights are known.
    assert!(request(true, "fp8", "auto").check().is_err());
    assert!(request(false, "auto", "fp8").check().is_ok());
}

#[test]
fn the_line_names_every_field() {
    assert_eq!(
        PrecisionConfig::default().line(),
        "precision attention_p=bf16 kv=bf16 gemm_a=bf16"
    );
    let all = PrecisionConfig {
        attention_p: AttentionP::Bf16,
        kv: KvDtype::Fp8E4m3,
        gemm_a: GemmInput::Fp8 {
            keep_bf16: Some(Projection::Down),
        },
    };
    assert_eq!(
        all.line(),
        "precision attention_p=bf16 kv=fp8 gemm_a=fp8-except-down"
    );
    // The GEMM activations' spellings and which projections they reach.
    let fp8 = GemmInput::Fp8 { keep_bf16: None };
    let projections = [
        Projection::Qkv,
        Projection::O,
        Projection::GateUp,
        Projection::Down,
    ];
    let names: Vec<&str> = projections.iter().map(|p| p.as_str()).collect();
    assert_eq!(names, ["qkv", "o", "gate_up", "down"]);
    for p in projections {
        assert!(fp8.applies_to(p));
        assert!(!GemmInput::Bf16.applies_to(p));
        let keep = GemmInput::Fp8 { keep_bf16: Some(p) };
        assert_eq!(keep.as_str(), format!("fp8-except-{}", p.as_str()));
        assert!(!keep.applies_to(p));
        assert_eq!(
            projections.iter().filter(|&&q| keep.applies_to(q)).count(),
            3
        );
    }
    assert_eq!(fp8.as_str(), "fp8");
    assert_eq!(GemmInput::default(), GemmInput::Bf16);
}

#[test]
fn fp8_keep_names_one_projection() {
    // `--gemm-a fp8:keep=<projection>`: the plan's fallback, the engine's `fp8-except-<p>`.
    for (name, p) in [
        ("qkv", Projection::Qkv),
        ("o", Projection::O),
        ("gate_up", Projection::GateUp),
        ("down", Projection::Down),
    ] {
        let text = format!("fp8:keep={name}");
        assert_eq!(
            text.parse::<GemmInputChoice>(),
            Ok(GemmInputChoice::Fp8 { keep_bf16: Some(p) }),
            "{text}"
        );
        for weights in [WeightFormat::Fp8Block128, WeightFormat::Fp8PerTensor] {
            let config = PrecisionConfig::resolve(request(false, "auto", &text), weights).unwrap();
            assert_eq!(config.gemm_a, GemmInput::Fp8 { keep_bf16: Some(p) });
            assert_eq!(
                config.line(),
                format!("precision attention_p=bf16 kv=fp8 gemm_a=fp8-except-{name}")
            );
            // `--gemm-a` was forced: `auto` chose only the KV cache.
            let line = PrecisionConfig::auto_line(request(false, "auto", &text), weights).unwrap();
            assert!(line.starts_with("auto chose kv=fp8 ("), "{line}");
        }
    }
    assert_eq!(
        "fp8".parse::<GemmInputChoice>(),
        Ok(GemmInputChoice::Fp8 { keep_bf16: None })
    );
    // Refused spellings name the flag and what it accepts.
    for text in [
        "fp8:keep=",
        "fp8:keep=gate",
        "fp8:keep=QKV",
        "fp8:keep=qkv,o",
        "fp8:qkv",
        "bf16:keep=qkv",
        "fp8:keep=qkv ",
    ] {
        let refusal = text.parse::<GemmInputChoice>().unwrap_err();
        assert!(
            refusal.contains("--gemm-a") && refusal.contains(&format!("`{text}`")),
            "{text}: {refusal}"
        );
        assert!(refusal.contains("gate_up"), "{text}: {refusal}");
    }
    // Refused like `fp8`: with `--exact`, and on BF16 weights.
    let keep = request(true, "auto", "fp8:keep=qkv");
    let text = keep.check().unwrap_err().to_string();
    assert!(
        text.contains("`--exact` keeps") && text.contains("--gemm-a"),
        "{text}"
    );
    for weights in FORMATS {
        assert!(
            PrecisionConfig::resolve(keep, weights).is_err(),
            "{weights:?}"
        );
    }
    let text =
        match PrecisionConfig::resolve(request(false, "auto", "fp8:keep=down"), WeightFormat::Bf16)
        {
            Err(ModelError::Precision(text)) => text,
            other => panic!("{other:?}"),
        };
    assert!(text.contains("FP8 activations need FP8 weights"), "{text}");
}

#[test]
fn gemm_a_resolution_table() {
    // Review focus 5 (0.6.0): what each `--gemm-a` gives on each weight format, and what is
    // refused, with the reason (N1's W4A16 rows, N6's W4A4 rows).
    let nvfp4 = WeightFormat::Nvfp4;
    let refusal = |req: PrecisionRequest, weights| match PrecisionConfig::resolve(req, weights) {
        Err(ModelError::Precision(text)) => text,
        other => panic!("{req:?} on {weights:?}: {other:?}"),
    };
    assert_eq!("fp4".parse::<GemmInputChoice>(), Ok(GemmInputChoice::Fp4));
    // `auto` on NVFP4: the ruled GEMM activations (`NVFP4_AUTO_GEMM_A`) and an FP8 KV cache;
    // the start-up line names the mode and the flag for the other.
    let ruled = torclm_model::NVFP4_AUTO_GEMM_A;
    assert!(matches!(ruled, GemmInput::Bf16 | GemmInput::Fp4));
    let auto = PrecisionConfig::resolve(PrecisionRequest::default(), nvfp4).unwrap();
    assert_eq!(auto.gemm_a, ruled);
    assert_eq!(auto.kv, KvDtype::Fp8E4m3);
    assert_eq!(
        auto.to_string(),
        format!("attention_p=bf16 kv=fp8 gemm_a={}", ruled.as_str())
    );
    let line = PrecisionConfig::auto_line(PrecisionRequest::default(), nvfp4).unwrap();
    let other = if ruled == GemmInput::Fp4 {
        "--gemm-a bf16"
    } else {
        "--gemm-a fp4"
    };
    assert!(
        line.starts_with(&format!(
            "auto chose kv=fp8 gemm_a={} (NVFP4 weights",
            ruled.as_str()
        )) && line.contains(other),
        "{line}"
    );
    assert_eq!(
        PrecisionConfig::resolve(request(false, "auto", "bf16"), nvfp4)
            .unwrap()
            .gemm_a,
        GemmInput::Bf16
    );
    // `--gemm-a fp4` on NVFP4: W4A4, the KV cache as asked.
    let fp4 = PrecisionConfig::resolve(request(false, "auto", "fp4"), nvfp4).unwrap();
    assert_eq!(fp4.gemm_a, GemmInput::Fp4);
    assert_eq!(fp4.to_string(), "attention_p=bf16 kv=fp8 gemm_a=fp4");
    assert_eq!(
        PrecisionConfig::resolve(request(false, "bf16", "fp4"), nvfp4)
            .unwrap()
            .kv,
        KvDtype::Bf16
    );
    // `--exact` gives W4A16 whatever `auto` was ruled.
    assert_eq!(
        PrecisionConfig::resolve(request(true, "auto", "auto"), nvfp4).unwrap(),
        PrecisionConfig::EXACT
    );
    // `fp8` on NVFP4: W8A8 needs FP8 weights.
    let text = refusal(request(false, "auto", "fp8"), nvfp4);
    assert!(
        text.contains("need FP8 weights") && text.contains("NVFP4"),
        "{text}"
    );
    // `fp4` on any other format: it needs NVFP4 weights.
    for weights in FORMATS {
        let text = refusal(request(false, "auto", "fp4"), weights);
        assert!(text.contains("need NVFP4 weights"), "{weights:?}: {text}");
    }
    // `--exact --gemm-a fp4`: refused before the weights are known, naming both.
    let text = refusal(request(true, "auto", "fp4"), nvfp4);
    assert!(
        text.contains("`--exact` keeps") && text.contains("--gemm-a fp4"),
        "{text}"
    );
    assert!(request(true, "auto", "fp4").check().is_err());
    assert!(request(false, "auto", "fp4").check().is_ok());
}
