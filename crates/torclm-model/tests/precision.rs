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
fn auto_keeps_bf16_until_the_verdict() {
    // Review focus 3: an FP8 checkpoint served with no flag keeps 0.3.0's configuration until
    // the verdict pull requests change `AUTO_FOR_FP8_WEIGHTS`, one field each.
    assert_eq!(
        PrecisionConfig::AUTO_FOR_FP8_WEIGHTS.kv,
        KvDtype::Bf16,
        "FP8 KV becomes auto's choice only with its receipts"
    );
    assert_eq!(
        PrecisionConfig::AUTO_FOR_FP8_WEIGHTS.gemm_a,
        GemmInput::Bf16
    );
    assert_eq!(PrecisionRequest::default(), request(false, "auto", "auto"));
    for weights in FORMATS {
        let config = PrecisionConfig::resolve(PrecisionRequest::default(), weights).unwrap();
        assert_eq!(config, PrecisionConfig::default(), "{weights:?}");
        assert_eq!(
            config.to_string(),
            "attention_p=bf16 kv=bf16 gemm_a=bf16",
            "{weights:?}"
        );
        // The configurations that turn nothing on are the same configuration.
        let off = PrecisionConfig::resolve(request(false, "bf16", "bf16"), weights).unwrap();
        assert_eq!(off, config, "{weights:?}");
        let line = PrecisionConfig::auto_line(PrecisionRequest::default(), weights).unwrap();
        assert!(
            line.starts_with("auto chose kv=bf16 gemm_a=bf16 ("),
            "{line}"
        );
    }
    let fp8 = PrecisionConfig::auto_line(PrecisionRequest::default(), WeightFormat::Fp8Block128);
    assert!(fp8.unwrap().contains("until their references pass"));
    // Nothing left to `auto`, nothing said.
    assert_eq!(
        PrecisionConfig::auto_line(request(false, "bf16", "bf16"), WeightFormat::Bf16),
        None
    );
    assert_eq!(
        PrecisionConfig::auto_line(request(true, "auto", "auto"), WeightFormat::Bf16),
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
        assert_eq!(fp8_kv.gemm_a, GemmInput::Bf16);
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
                format!("precision attention_p=bf16 kv=bf16 gemm_a=fp8-except-{name}")
            );
            // `--gemm-a` was forced: `auto` chose only the KV cache.
            let line = PrecisionConfig::auto_line(request(false, "auto", &text), weights).unwrap();
            assert!(line.starts_with("auto chose kv=bf16 ("), "{line}");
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
