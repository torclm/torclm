//! The KV pool's size: how `--kv-cache-memory-bytes`, `--gpu-memory-utilization` and the default
//! become bytes, and then whole blocks of token slots.

use torclm_cache::{BLOCK_SIZE, blocks_for};

use crate::error::CliError;
use crate::fmt::size;

/// The KV pool's default size: 18 GiB, which is 131,072 tokens of an 8B model with 147,456
/// bytes a token, the pool the engine had before `--kv-cache-memory-bytes`. Fixed, not a
/// fraction of memory as in vLLM: the memory is shared with the system.
pub const DEFAULT_KV_POOL_BYTES: u64 = 18 << 30;

/// The KV pool's size and what to say about how it was chosen.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Pool {
    /// Bytes of pool.
    pub bytes: u64,
    /// A start-up line, when the choice deserves one.
    pub note: Option<String>,
    /// Where the size came from, for a refusal that names it.
    pub source: PoolSource,
}

/// Where the KV pool's size came from.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum PoolSource {
    /// `--kv-cache-memory-bytes`.
    Bytes,
    /// `--gpu-memory-utilization`.
    Fraction,
    /// Neither: the default pool.
    Default,
}

impl PoolSource {
    /// How a refusal names the pool's source.
    pub fn describe(self) -> &'static str {
        match self {
            PoolSource::Bytes => "--kv-cache-memory-bytes",
            PoolSource::Fraction => "the pool left by --gpu-memory-utilization",
            PoolSource::Default => "the default KV pool (--kv-cache-memory-bytes not given)",
        }
    }

    /// The option to raise to get a bigger pool.
    pub fn raise(self) -> &'static str {
        match self {
            PoolSource::Fraction => "--gpu-memory-utilization",
            PoolSource::Bytes | PoolSource::Default => "--kv-cache-memory-bytes",
        }
    }
}

/// The KV pool's bytes. `bytes` (`--kv-cache-memory-bytes`) wins over `fraction`
/// (`--gpu-memory-utilization`), as in vLLM, and says so when both are given. A `fraction` of
/// `total` bytes of memory is the budget for everything the server holds: the pool is what is
/// left after `fixed` (weights and workspace), refused with the numbers when nothing is left.
/// With neither, [`DEFAULT_KV_POOL_BYTES`].
pub fn pool_bytes(
    bytes: Option<u64>,
    fraction: Option<f64>,
    total: u64,
    fixed: u64,
) -> Result<Pool, CliError> {
    match (bytes, fraction) {
        (Some(bytes), None) => Ok(Pool {
            bytes,
            note: None,
            source: PoolSource::Bytes,
        }),
        (Some(bytes), Some(_)) => Ok(Pool {
            bytes,
            note: Some(
                "--gpu-memory-utilization is ignored: --kv-cache-memory-bytes sets the KV pool"
                    .to_string(),
            ),
            source: PoolSource::Bytes,
        }),
        (None, None) => Ok(Pool {
            bytes: DEFAULT_KV_POOL_BYTES,
            note: None,
            source: PoolSource::Default,
        }),
        (None, Some(fraction)) => {
            // `f64` to `u64` saturates; the fraction is in (0, 1], so the budget is at most `total`.
            let budget = ((total as f64) * fraction) as u64;
            let budget = budget.min(total);
            match budget.checked_sub(fixed).filter(|left| *left > 0) {
                Some(left) => Ok(Pool {
                    bytes: left,
                    note: Some(format!(
                        "--gpu-memory-utilization {fraction}: {} of {} for weights and \
                         workspace ({}) and a KV pool of {}",
                        size(budget),
                        size(total),
                        size(fixed),
                        size(left)
                    )),
                    source: PoolSource::Fraction,
                }),
                None => Err(CliError::Usage(format!(
                    "--gpu-memory-utilization {fraction} allows {} of the {} of memory; the \
                     weights and workspace alone need {}, so no KV pool is left: raise the \
                     fraction",
                    size(budget),
                    size(total),
                    size(fixed)
                ))),
            }
        }
    }
}

/// The KV pool's token slots for `bytes` of pool at `bytes_per_token` a token: whole blocks of
/// [`BLOCK_SIZE`], rounded down. It must hold one request of `max_model_len` tokens at least.
pub fn kv_pool_tokens(
    bytes: u64,
    bytes_per_token: u64,
    max_model_len: usize,
    source: PoolSource,
) -> Result<usize, CliError> {
    let tokens = usize::try_from(bytes / bytes_per_token.max(1)).unwrap_or(usize::MAX);
    let tokens = tokens - tokens % BLOCK_SIZE;
    if tokens < max_model_len {
        let needed = blocks_for(max_model_len).saturating_mul(BLOCK_SIZE) as u64 * bytes_per_token;
        return Err(CliError::Usage(format!(
            "{}: a KV pool of {} holds {tokens} tokens ({} a token) but --max-model-len \
             {max_model_len} needs {} at least: raise {} or lower --max-model-len",
            source.describe(),
            size(bytes),
            size(bytes_per_token),
            size(needed),
            source.raise()
        )));
    }
    Ok(tokens)
}

#[cfg(test)]
mod tests {
    use super::*;

    const GIB: u64 = 1 << 30;

    /// An 8B model: 36 layers, 8 KV heads of 128, keys and values in BF16.
    const BYTES_PER_TOKEN_8B: u64 = 147_456;

    #[test]
    fn the_default_pool_holds_what_the_old_default_did() {
        let tokens =
            kv_pool_tokens(18 << 30, BYTES_PER_TOKEN_8B, 40_960, PoolSource::Default).unwrap();
        assert_eq!(tokens, 131_072);
    }

    #[test]
    fn an_fp8_pool_holds_254192_tokens_in_18_gib() {
        // An 8B model's FP8 pool: 36 layers x 8 KV heads x keys and values x (128 codes and a
        // 4-byte scale) = 76,032 bytes a token, against 147,456 in BF16.
        const FP8_BYTES_PER_TOKEN_8B: u64 = 36 * 8 * 2 * (128 + 4);
        assert_eq!(FP8_BYTES_PER_TOKEN_8B, 76_032);
        let pool = pool_bytes(None, None, 120 * GIB, 17 * GIB).unwrap();
        let tokens =
            kv_pool_tokens(pool.bytes, FP8_BYTES_PER_TOKEN_8B, 40_960, pool.source).unwrap();
        assert_eq!(tokens, 254_192);
        assert_eq!(tokens % BLOCK_SIZE, 0);
        // 131,072 positions with YaRN fit at once in the default pool, with room for a second.
        assert!(kv_pool_tokens(pool.bytes, FP8_BYTES_PER_TOKEN_8B, 131_072, pool.source).is_ok());
    }

    #[test]
    fn the_pool_is_whole_blocks_and_holds_one_full_request() {
        let tokens = kv_pool_tokens(10_000_000, 1000, 100, PoolSource::Bytes).unwrap();
        assert_eq!(tokens, 10_000);
        assert_eq!(tokens % BLOCK_SIZE, 0);
        let error =
            kv_pool_tokens(1 << 30, BYTES_PER_TOKEN_8B, 40_960, PoolSource::Bytes).unwrap_err();
        assert_eq!(error.exit_code(), 64);
        assert!(error.message().contains("--kv-cache-memory-bytes"));
        assert!(error.message().contains("--max-model-len 40960"));
    }

    /// The smaller pools the docs suggest (`CONTRIBUTING.md`, the family's notes) start at the
    /// default context of 40,960 tokens, and the pool given with a shorter context does too.
    #[test]
    fn the_documented_smaller_pools_hold_their_context() {
        // A 32B model: 64 layers, 8 key/value heads of 128, keys and values in BF16.
        const BYTES_PER_TOKEN_32B: u64 = 262_144;
        let tokens = kv_pool_tokens(6 * GIB, BYTES_PER_TOKEN_8B, 40_960, PoolSource::Bytes);
        assert_eq!(tokens.unwrap(), 43_680);
        let tokens = kv_pool_tokens(10 * GIB, BYTES_PER_TOKEN_32B, 40_960, PoolSource::Bytes);
        assert_eq!(tokens.unwrap(), 40_960);
        let tokens = kv_pool_tokens(4 * GIB, BYTES_PER_TOKEN_32B, 16_384, PoolSource::Bytes);
        assert_eq!(tokens.unwrap(), 16_384);
        // The values the docs gave before: refused at the default context.
        assert!(kv_pool_tokens(5 * GIB, BYTES_PER_TOKEN_8B, 40_960, PoolSource::Bytes).is_err());
        assert!(kv_pool_tokens(4 * GIB, BYTES_PER_TOKEN_32B, 40_960, PoolSource::Bytes).is_err());
    }

    #[test]
    fn a_fraction_of_the_memory_less_weights_and_workspace_is_the_pool() {
        // 120 GiB total, 0.5: a 60 GiB budget; 16 GiB of weights and 1 GiB of workspace.
        let pool = pool_bytes(None, Some(0.5), 120 * GIB, 17 * GIB).unwrap();
        assert_eq!(pool.bytes, 43 * GIB);
        assert!(pool.note.unwrap().contains("--gpu-memory-utilization 0.5"));
        // The whole machine.
        assert_eq!(
            pool_bytes(None, Some(1.0), 120 * GIB, 17 * GIB)
                .unwrap()
                .bytes,
            103 * GIB
        );
    }

    #[test]
    fn a_fraction_too_small_for_the_weights_is_refused_with_the_numbers() {
        for fraction in [0.1, 0.14] {
            let error = pool_bytes(None, Some(fraction), 120 * GIB, 17 * GIB).unwrap_err();
            assert_eq!(error.exit_code(), 64, "{fraction}");
            let message = error.message();
            assert!(message.contains("--gpu-memory-utilization"), "{message}");
            assert!(message.contains("no KV pool is left"), "{message}");
            assert!(message.contains("GiB"), "{message}");
        }
    }

    #[test]
    fn the_bytes_win_over_the_fraction_and_say_so() {
        let both = pool_bytes(Some(5 * GIB), Some(0.9), 120 * GIB, 17 * GIB).unwrap();
        assert_eq!(both.bytes, 5 * GIB);
        assert!(both.note.unwrap().contains("is ignored"));
        let bytes = pool_bytes(Some(5 * GIB), None, 120 * GIB, 17 * GIB).unwrap();
        assert_eq!((bytes.bytes, bytes.note), (5 * GIB, None));
    }

    #[test]
    fn with_neither_the_pool_is_18_gib() {
        let pool = pool_bytes(None, None, 120 * GIB, 17 * GIB).unwrap();
        assert_eq!((pool.bytes, pool.note), (18 * GIB, None));
        assert_eq!(
            kv_pool_tokens(pool.bytes, BYTES_PER_TOKEN_8B, 40_960, pool.source).unwrap(),
            131_072
        );
    }

    #[test]
    fn a_pool_from_a_fraction_too_small_for_the_context_is_refused() {
        let pool = pool_bytes(None, Some(0.2), 120 * GIB, 17 * GIB).unwrap();
        assert_eq!(pool.bytes, 7 * GIB);
        let error =
            kv_pool_tokens(pool.bytes, BYTES_PER_TOKEN_8B, 131_072, pool.source).unwrap_err();
        assert!(error.message().contains("--max-model-len 131072"));
    }

    #[test]
    fn a_pool_refusal_names_where_the_pool_came_from() {
        let refused = |pool: Pool| {
            kv_pool_tokens(pool.bytes, BYTES_PER_TOKEN_8B, 40_960, pool.source)
                .unwrap_err()
                .message()
                .to_string()
        };
        let bytes = refused(pool_bytes(Some(GIB), None, 0, 0).unwrap());
        assert!(bytes.starts_with("--kv-cache-memory-bytes:"), "{bytes}");
        assert!(bytes.contains("raise --kv-cache-memory-bytes"), "{bytes}");
        let fraction = kv_pool_tokens(7 * GIB, BYTES_PER_TOKEN_8B, 131_072, PoolSource::Fraction)
            .unwrap_err()
            .message()
            .to_string();
        assert!(fraction.contains("--gpu-memory-utilization"), "{fraction}");
        assert!(
            fraction.contains("raise --gpu-memory-utilization"),
            "{fraction}"
        );
        // The default pool of 18 GiB is too small for a length of 200,000 tokens.
        let default = kv_pool_tokens(
            DEFAULT_KV_POOL_BYTES,
            BYTES_PER_TOKEN_8B,
            200_000,
            PoolSource::Default,
        )
        .unwrap_err();
        assert!(
            default.message().contains("the default KV pool"),
            "{}",
            default.message()
        );
        assert!(default.message().contains("--kv-cache-memory-bytes"));
    }

    /// The two padding blocks of 0.5.0 sit beside the pool: the printed pool (254,192 tokens at
    /// the FP8 default, 131,072 in BF16) is what v0.4.0 printed, and the plan counts exactly two
    /// blocks more.
    #[test]
    fn the_printed_pool_is_unchanged() {
        use torclm_model::plan::serve_request;
        use torclm_model::{KvDtype, LayerState, ModelShape, PADDING_BLOCKS, StateSpec};
        let shape = ModelShape {
            hidden: 4096,
            layers: 36,
            heads: 32,
            kv_heads: 8,
            head_dim: 128,
            intermediate: 12288,
            vocab: 151_936,
            max_positions: 40_960,
        };
        let bf16 = StateSpec {
            layers: vec![
                LayerState::FullAttentionKv {
                    kv_heads: 8,
                    head_dim: 128,
                    dtype: KvDtype::Bf16,
                };
                36
            ],
        };
        let steps = torclm_model::StepGeometry {
            rows: 2048,
            sequences: 8,
            max_model_len: 40_960,
        };
        for (spec, printed) in [
            (bf16.clone().with_kv(KvDtype::Fp8E4m3), 254_192),
            (bf16, 131_072),
        ] {
            let per_token = spec.bytes_per_token();
            let tokens = kv_pool_tokens(
                DEFAULT_KV_POOL_BYTES,
                per_token,
                40_960,
                PoolSource::Default,
            )
            .unwrap();
            assert_eq!(tokens, printed);
            let state = serve_request(0, &spec, &shape, tokens, steps, 0).state;
            assert_eq!(
                state,
                (tokens + PADDING_BLOCKS * BLOCK_SIZE) as u64 * per_token
            );
        }
    }
}

/// What an EAGLE-3 drafter adds to `--gpu-memory-utilization`'s sizing of the pool: its fixed
/// bytes (weights, aux rows, pass buffers, RoPE table) and a token's bytes over the target's
/// state `spec` and the drafter's layer (the draft pool holds the target pool's slots).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct DrafterCost {
    /// Bytes beside the pool.
    pub fixed: u64,
    /// A token's bytes in both pools.
    pub bytes_per_token: u64,
}

pub fn drafter_cost(
    d: &torclm_model::eagle3::Eagle3Checkpoint,
    spec: &torclm_model::StateSpec,
    shape: &torclm_model::ModelShape,
    step_rows: usize,
    sequences: usize,
) -> DrafterCost {
    layout_cost(
        &d.layout,
        d.device_bytes(),
        spec,
        shape,
        (step_rows, sequences),
    )
}

fn layout_cost(
    layout: &torclm_model::eagle3::Eagle3Layout,
    weights: u64,
    spec: &torclm_model::StateSpec,
    shape: &torclm_model::ModelShape,
    (step_rows, sequences): (usize, usize),
) -> DrafterCost {
    let buffers =
        torclm_model::draft::DraftHead::workspace_bytes(layout, shape, step_rows, sequences, false);
    DrafterCost {
        fixed: weights.saturating_add(buffers),
        bytes_per_token: spec.clone().with_draft_layer(layout).bytes_per_token(),
    }
}

#[cfg(test)]
mod drafter_tests {
    use super::*;

    #[test]
    fn gpu_memory_utilization_counts_the_drafter() {
        use torclm_model::{KvDtype, LayerState, ModelShape, StateSpec};
        let shape = ModelShape {
            hidden: 4096,
            layers: 36,
            heads: 32,
            kv_heads: 8,
            head_dim: 128,
            intermediate: 12288,
            vocab: 151_936,
            max_positions: 40_960,
        };
        let config = include_str!("../../torclm-model/tests/fixtures/eagle3/config.json");
        let layout = torclm_model::eagle3::Eagle3Layout::from_config(config, &shape).unwrap();
        for kv in [KvDtype::Bf16, KvDtype::Fp8E4m3] {
            let spec = StateSpec {
                layers: vec![
                    LayerState::FullAttentionKv {
                        kv_heads: 8,
                        head_dim: 128,
                        dtype: kv,
                    };
                    36
                ],
            };
            let c = layout_cost(&layout, 799_303_680, &spec, &shape, (8192, 8));
            // A token holds the draft layer's BF16 keys and values too.
            assert_eq!(c.bytes_per_token, spec.bytes_per_token() + 2 * 8 * 128 * 2);
            // Weights, aux rows (3 x 8,192 x 4,096 BF16) and the pass buffers come off the share.
            assert!(c.fixed > 799_303_680 + 3 * 8192 * 4096 * 2);
            assert_eq!(
                c.fixed - 799_303_680,
                torclm_model::draft::DraftHead::workspace_bytes(&layout, &shape, 8192, 8, false)
            );
        }
    }
}
