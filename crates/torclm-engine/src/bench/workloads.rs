//! The fixed workloads of `torclm bench`, and the `--workloads` list that selects them.

use std::ops::RangeInclusive;

use super::stats::Repeats;

/// Decode steps a decode window times.
pub const DECODE_STEPS: usize = 128;

/// The most ids a reply workload generates (it ends earlier at an end-of-sequence id).
pub const REPLY_TOKENS: usize = 512;

/// A prompt the workloads use.
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub enum PromptSize {
    /// A one-line question as the chat template renders it (19 tokens for the 8B checkpoint).
    Short,
    /// 1,000 to 1,050 tokens.
    K1,
    /// 4,000 to 4,050 tokens.
    K4,
    /// 32,000 to 32,050 tokens.
    K32,
    /// 120,000 to 120,050 tokens: past the 40,960 positions the model is served at without
    /// YaRN.
    K120,
    /// Rewrite a 30-line Python function with two small changes, the whole function out: the
    /// reply copies its prompt (speculative decoding's best case).
    CodeEdit,
    /// Six supplier records to a JSON array, values copied.
    JsonExtract,
    /// A 350-word story: nothing to copy.
    FreeText,
    /// A trip-planning question, answered in prose.
    Chat,
}

impl PromptSize {
    /// Every prompt: the sizes, shortest first, then the reply prompts.
    pub const ALL: [PromptSize; 9] = [
        PromptSize::Short,
        PromptSize::K1,
        PromptSize::K4,
        PromptSize::K32,
        PromptSize::K120,
        PromptSize::CodeEdit,
        PromptSize::JsonExtract,
        PromptSize::FreeText,
        PromptSize::Chat,
    ];

    /// The name in a workload's name.
    pub fn label(self) -> &'static str {
        match self {
            PromptSize::Short => "short",
            PromptSize::K1 => "1k",
            PromptSize::K4 => "4k",
            PromptSize::K32 => "32k",
            PromptSize::K120 => "120k",
            PromptSize::CodeEdit => "code-edit",
            PromptSize::JsonExtract => "json-extract",
            PromptSize::FreeText => "free-text",
            PromptSize::Chat => "chat",
        }
    }

    /// The token counts a sized prompt must fall in; `None` for [`PromptSize::Short`] and the
    /// reply prompts, each a conversation as rendered, whatever its length.
    pub fn tokens(self) -> Option<RangeInclusive<usize>> {
        match self {
            PromptSize::Short
            | PromptSize::CodeEdit
            | PromptSize::JsonExtract
            | PromptSize::FreeText
            | PromptSize::Chat => None,
            PromptSize::K1 => Some(1000..=1050),
            PromptSize::K4 => Some(4000..=4050),
            PromptSize::K32 => Some(32_000..=32_050),
            PromptSize::K120 => Some(120_000..=120_050),
        }
    }
}

/// One workload.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum Workload {
    /// `batch` copies of the prompt (seeds 0 to `batch - 1`); once each has its first id,
    /// [`DECODE_STEPS`] decode steps are timed.
    Decode {
        /// Requests decoding together.
        batch: usize,
        /// Their prompt.
        prompt: PromptSize,
    },
    /// Greedy requests of the same prompt (one alone, or `batch` together: `code-edit-b4`),
    /// from the first id to the last end (an end-of-sequence id, or [`REPLY_TOKENS`] ids): their
    /// ids after each one's first, per second. With `--speculative-config`, they speculate; the
    /// replies are the same. `sampled` (`chat-sampled`, 0.7.0 V8): one request sampled with the
    /// checkpoint's defaults and seed 0, so every run gives the same reply; 0.8.0 W4 adds every
    /// reply prompt sampled with seeds 0 and 1 (`<prompt>-sampled`, `<prompt>-sampled-s1`);
    /// 0.9.0 W7 adds `chat-sampled-b4`, four requests sampled together with seed 0.
    Reply {
        /// Requests together.
        batch: usize,
        /// Their prompt (a reply prompt).
        prompt: PromptSize,
        /// Sampled with the checkpoint's defaults and this seed instead of greedy.
        sampled: Option<u64>,
    },
    /// One request alone, submit to its first id.
    Ttft {
        /// Its prompt.
        prompt: PromptSize,
        /// `false`: nothing cached (the prefix cache off). `true`: the same prompt was computed
        /// just before with the prefix cache on, so only the rows past the last whole cached
        /// block are computed.
        warm: bool,
    },
    /// `mixed-load` (0.9.0 W2): [`MIXED_DECODERS`] requests of the short prompt decode, then a
    /// 32K prompt arrives: its submit to its first id while they keep decoding (its chunks are
    /// capped at `prefill_cap` beside them).
    Mixed,
}

/// The requests decoding while `mixed-load`'s 32K prompt prefills.
pub const MIXED_DECODERS: usize = 4;

/// Every workload, in the order they run (the 120K one only when the model is served with
/// YaRN): the prompts first, so a long decode never warms the GPU before a compute-bound prompt
/// (M4a S1 measured a 4K prompt 3 % slower right after `decode-b8-4k`).
pub const ALL: [Workload; 30] = {
    use PromptSize::{Chat, CodeEdit, FreeText, JsonExtract, K1, K4, K32, K120, Short};
    const fn d(batch: usize, prompt: PromptSize) -> Workload {
        Workload::Decode { batch, prompt }
    }
    const fn t(prompt: PromptSize, warm: bool) -> Workload {
        Workload::Ttft { prompt, warm }
    }
    const fn s(prompt: PromptSize, seed: u64) -> Workload {
        Workload::Reply {
            batch: 1,
            prompt,
            sampled: Some(seed),
        }
    }
    const fn r(prompt: PromptSize) -> Workload {
        Workload::Reply {
            batch: 1,
            prompt,
            sampled: None,
        }
    }
    [
        t(K4, false),
        t(K4, true),
        t(K32, false),
        t(K32, true),
        t(K120, false),
        d(1, Short),
        d(1, K1),
        d(1, K4),
        d(1, K32),
        d(4, Short),
        d(4, K1),
        d(4, K4),
        d(8, Short),
        d(8, K1),
        d(8, K4),
        r(CodeEdit),
        r(JsonExtract),
        r(FreeText),
        r(Chat),
        Workload::Reply {
            batch: 4,
            prompt: CodeEdit,
            sampled: None,
        },
        s(Chat, 0),
        s(Chat, 1),
        s(CodeEdit, 0),
        s(CodeEdit, 1),
        s(JsonExtract, 0),
        s(JsonExtract, 1),
        s(FreeText, 0),
        s(FreeText, 1),
        Workload::Reply {
            batch: 4,
            prompt: Chat,
            sampled: Some(0),
        },
        Workload::Mixed,
    ]
};

impl Workload {
    /// Its name on the command line and in the output: `decode-b4-1k`, `ttft-32k-warm`.
    pub fn name(&self) -> String {
        match *self {
            Workload::Decode { batch, prompt } => format!("decode-b{batch}-{}", prompt.label()),
            Workload::Ttft { prompt, warm } => format!(
                "ttft-{}-{}",
                prompt.label(),
                if warm { "warm" } else { "cold" }
            ),
            Workload::Reply {
                batch: 1,
                prompt,
                sampled,
            } => match sampled {
                None => prompt.label().to_string(),
                Some(0) => format!("{}-sampled", prompt.label()),
                Some(seed) => format!("{}-sampled-s{seed}", prompt.label()),
            },
            Workload::Reply {
                batch,
                prompt,
                sampled: None,
            } => format!("{}-b{batch}", prompt.label()),
            Workload::Reply { batch, prompt, .. } => format!("{}-sampled-b{batch}", prompt.label()),
            Workload::Mixed => "mixed-load".to_string(),
        }
    }

    /// Its prompt.
    pub fn prompt(&self) -> PromptSize {
        match *self {
            Workload::Decode { prompt, .. }
            | Workload::Ttft { prompt, .. }
            | Workload::Reply { prompt, .. } => prompt,
            Workload::Mixed => PromptSize::K32,
        }
    }

    /// Whether it needs the prompt of `size` made: its own, and `mixed-load`'s short one.
    pub fn uses(&self, size: PromptSize) -> bool {
        self.prompt() == size || (*self == Workload::Mixed && size == PromptSize::Short)
    }

    /// Requests at once.
    pub fn batch(&self) -> usize {
        match *self {
            Workload::Decode { batch, .. } | Workload::Reply { batch, .. } => batch,
            Workload::Ttft { .. } => 1,
            Workload::Mixed => MIXED_DECODERS + 1,
        }
    }

    /// Its runs: decode up to 4K and the 4K prompt, the median of 5 after 1 warm-up; the 32K
    /// prompt and decode after it, of 3 after 1 (45 s a cold run); the 120K prompt, one run
    /// (about 9 minutes). A warm
    /// prompt's warm-up is the run that fills the cache.
    pub fn repeats(&self) -> Repeats {
        if let Workload::Reply { .. } = self {
            // A reply of up to 512 ids: the median of 3 after 1 warm-up.
            return Repeats {
                warmups: 1,
                runs: 3,
            };
        }
        let (warmups, runs) = match self.prompt() {
            PromptSize::K32 => (1, 3),
            PromptSize::K120 => (0, 1),
            _ => (1, 5),
        };
        Repeats { warmups, runs }
    }
}

/// The workloads a `--workloads` value selects, in the order of [`ALL`]: a comma-separated list
/// of names ([`Workload::name`]) and groups (`all`, `decode`, `ttft`, `replies`); `None` is
/// `all`, which holds no reply workload (they measure speculative decoding: name them) and not
/// `mixed-load` (name it). The
/// groups hold the 120K prompt only when `long_context` (the model is served with YaRN at a
/// context that holds it); naming it without is refused, as is an unknown name.
pub fn parse_workloads(text: Option<&str>, long_context: bool) -> Result<Vec<Workload>, String> {
    let long = |w: &Workload| w.prompt() == PromptSize::K120;
    let mut chosen = [false; ALL.len()];
    for item in text.unwrap_or("all").split(',').map(str::trim) {
        let in_group = |w: &Workload| {
            (long_context || !long(w))
                && match item {
                    "all" => !matches!(w, Workload::Reply { .. } | Workload::Mixed),
                    "decode" => matches!(w, Workload::Decode { .. }),
                    "ttft" => matches!(w, Workload::Ttft { .. }),
                    "replies" => matches!(
                        w,
                        Workload::Reply {
                            batch: 1,
                            sampled: None,
                            ..
                        }
                    ),
                    _ => false,
                }
        };
        let mut matched = false;
        for (i, w) in ALL.iter().enumerate() {
            if w.name() == item {
                if long(w) && !long_context {
                    return Err(format!(
                        "`{item}` needs the model served with YaRN at a context of more than \
                         {} tokens (--hf-overrides, see docs/serving.md)",
                        PromptSize::K120.tokens().map_or(0, |r| *r.end())
                    ));
                }
                chosen[i] = true;
                matched = true;
            } else if in_group(w) {
                chosen[i] = true;
                matched = true;
            }
        }
        let group = matches!(item, "all" | "decode" | "ttft" | "replies");
        if !matched && !group {
            let names: Vec<String> = ALL.iter().map(Workload::name).collect();
            return Err(format!(
                "`{item}` is not a workload; give a comma-separated list of all, decode, ttft, \
                 replies or {}",
                names.join(", ")
            ));
        }
    }
    Ok(ALL
        .iter()
        .zip(chosen)
        .filter(|(_, on)| *on)
        .map(|(w, _)| *w)
        .collect())
}

#[cfg(test)]
mod tests {
    use super::*;

    fn names(list: &[Workload]) -> Vec<String> {
        list.iter().map(Workload::name).collect()
    }

    #[test]
    fn all_is_the_default_and_holds_the_long_prompt_only_with_yarn() {
        let all = parse_workloads(None, false).unwrap();
        assert_eq!(all.len(), 14);
        // Prompts first, then decode.
        assert_eq!(all[0].name(), "ttft-4k-cold");
        assert_eq!(all[3].name(), "ttft-32k-warm");
        assert_eq!(all[4].name(), "decode-b1-short");
        assert_eq!(all[7].name(), "decode-b1-32k");
        assert_eq!(all[13].name(), "decode-b8-4k");
        let with_yarn = parse_workloads(Some("all"), true).unwrap();
        assert_eq!(with_yarn.len(), 15);
        assert_eq!(with_yarn[4].name(), "ttft-120k-cold");
        assert_eq!(with_yarn[5].name(), "decode-b1-short");
    }

    #[test]
    fn names_and_groups_in_a_fixed_order_without_duplicates() {
        let picked = parse_workloads(Some(" ttft-4k-warm, decode-b8-4k,ttft-4k-warm "), false);
        assert_eq!(names(&picked.unwrap()), ["ttft-4k-warm", "decode-b8-4k"]);
        let ttft = parse_workloads(Some("ttft"), false).unwrap();
        assert_eq!(
            names(&ttft),
            [
                "ttft-4k-cold",
                "ttft-4k-warm",
                "ttft-32k-cold",
                "ttft-32k-warm"
            ]
        );
        let decode = parse_workloads(Some("decode,decode-b1-1k"), true).unwrap();
        assert_eq!(decode.len(), 10);
        assert!(decode.iter().all(|w| matches!(w, Workload::Decode { .. })));
    }

    #[test]
    fn unknown_names_and_the_long_prompt_without_yarn_are_refused() {
        let error = parse_workloads(Some("decode-b2-1k"), false).unwrap_err();
        assert!(
            error.contains("`decode-b2-1k` is not a workload"),
            "{error}"
        );
        assert!(error.contains("ttft-32k-cold"), "{error}");
        assert!(parse_workloads(Some(""), false).is_err());
        let error = parse_workloads(Some("ttft-120k-cold"), false).unwrap_err();
        assert!(error.contains("YaRN"), "{error}");
        assert_eq!(
            names(&parse_workloads(Some("ttft-120k-cold"), true).unwrap()),
            ["ttft-120k-cold"]
        );
    }

    #[test]
    fn the_reply_workloads_are_named_or_grouped_never_in_all() {
        let replies = parse_workloads(Some("replies"), false).unwrap();
        assert_eq!(
            names(&replies),
            ["code-edit", "json-extract", "free-text", "chat"]
        );
        assert!(replies.iter().all(|w| w.batch() == 1));
        assert_eq!(
            names(&parse_workloads(Some("free-text,decode-b1-short"), false).unwrap()),
            ["decode-b1-short", "free-text"]
        );
        let r = replies[0].repeats();
        assert_eq!((r.warmups, r.runs), (1, 3));
        assert_eq!(PromptSize::CodeEdit.tokens(), None);
        // Four replies together: named only.
        let b4 = parse_workloads(Some("code-edit-b4"), false).unwrap();
        assert_eq!(names(&b4), ["code-edit-b4"]);
        assert_eq!(b4[0].batch(), 4);
        assert_eq!(b4[0].prompt(), PromptSize::CodeEdit);
        // The sampled chat reply: named only.
        let sampled = parse_workloads(Some("chat-sampled"), false).unwrap();
        assert_eq!(names(&sampled), ["chat-sampled"]);
        assert!(matches!(
            sampled[0],
            Workload::Reply {
                sampled: Some(0),
                ..
            }
        ));
        // Four sampled chat replies together (0.9.0 W7): named only.
        let sb4 = parse_workloads(Some("chat-sampled-b4"), false).unwrap();
        assert_eq!(names(&sb4), ["chat-sampled-b4"]);
        assert_eq!((sb4[0].batch(), sb4[0].prompt()), (4, PromptSize::Chat));
        let s1 = parse_workloads(Some("free-text-sampled-s1"), false).unwrap();
        assert!(matches!(
            s1[0],
            Workload::Reply {
                sampled: Some(1),
                ..
            }
        ));
    }

    #[test]
    fn runs_per_workload() {
        let r = |w: Workload| (w.repeats().warmups, w.repeats().runs);
        assert_eq!(r(ALL[0]), (1, 5));
        assert_eq!(r(ALL[2]), (1, 3));
        assert_eq!(r(ALL[4]), (0, 1));
        assert_eq!(r(ALL[5]), (1, 5));
        // One request decoding at 32K (0.4.0 K7: where an FP8 KV cache halves the bytes read).
        assert_eq!(ALL[8].name(), "decode-b1-32k");
        assert_eq!(r(ALL[8]), (1, 3));
    }

    #[test]
    fn mixed_load_is_named_not_grouped() {
        let mixed = parse_workloads(Some("mixed-load"), false).unwrap();
        assert_eq!(mixed, [Workload::Mixed]);
        assert_eq!(mixed[0].prompt(), PromptSize::K32);
        assert!(mixed[0].uses(PromptSize::Short) && mixed[0].uses(PromptSize::K32));
        assert!(!mixed[0].uses(PromptSize::K4));
        assert_eq!(mixed[0].repeats().runs, 3);
        let all = parse_workloads(None, true).unwrap();
        assert!(!all.contains(&Workload::Mixed));
    }
}
