//! `oracle_prompts_are_one_step` (CPU, 0.4.0 K6): its own file, `oracle_match.rs` being at the
//! line cap.

use std::path::Path;

use torclm_oracle::read_dir;

use super::Geometry;

/// Review Focus 6 (0.4.0 K6): the W8A8 references apply the FP8 activations to a forward
/// call of more than 16 rows only, as the engine does to a step; they hold only if every
/// standard and YaRN prompt is one prefill step in this check's geometry (the whole prompt in
/// one step, and room for its new tokens). Every committed standard and YaRN reference folder
/// of every checkpoint (the long sets have their own geometry, `Geometry::long`).
#[test]
fn oracle_prompts_are_one_step() {
    let root = Path::new(env!("CARGO_MANIFEST_DIR")).join("../../oracles");
    let standard = |name: &str| {
        let (revision, rest) = name.split_at(name.len().min(40));
        revision.len() == 40
            && revision.bytes().all(|b| b.is_ascii_hexdigit())
            && [
                "",
                "-bf16p",
                "-fp32r",
                "-bf16p-a8",
                "-bf16p-kv8",
                "-bf16p-kv8a8",
            ]
            .iter()
            .any(|kind| rest == *kind || rest == format!("{kind}-yarn4"))
    };
    let (mut folders, mut prompts, mut a8) = (0, 0, 0);
    let mut checkpoints: Vec<_> = std::fs::read_dir(&root).unwrap().flatten().collect();
    checkpoints.sort_by_key(|e| e.file_name());
    for checkpoint in checkpoints {
        for folder in std::fs::read_dir(checkpoint.path()).unwrap().flatten() {
            let name = folder.file_name().to_string_lossy().into_owned();
            if !folder.path().is_dir() || !standard(&name) {
                continue;
            }
            let (manifest, references) = read_dir(&folder.path()).unwrap();
            let g = Geometry::STANDARD;
            for r in &references {
                let n = r.input_ids.len();
                assert!(
                    n <= g.step_rows && n + manifest.new_tokens <= g.context,
                    "{name}/{}: {n} prompt ids and {} new tokens; one step holds {} rows of \
                     a context of {}",
                    r.id,
                    manifest.new_tokens,
                    g.step_rows,
                    g.context
                );
            }
            folders += 1;
            prompts += references.len();
            a8 += usize::from(name.contains("a8"));
        }
    }
    assert!(
        folders >= 20 && prompts >= 8 * 20,
        "{folders} folders, {prompts} prompts"
    );
    // The W8A8 sets of both FP8 checkpoints, standard and YaRN, with and without FP8 KV.
    assert!(a8 >= 8, "{a8} W8A8 folders");
}
