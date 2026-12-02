# Checks

Two kinds: the rules a script can enforce on the source (`xtask rules`), and the checks that need a real GPU (`torclm-gpu-checks`, started by `xtask gpu-checks`). CPU tests run in CI for every pull request; GPU checks run on a maintainer's hardware, on a commit that has been reviewed.

## The rules (`cargo xtask rules`)

Crate: `xtask`, file `src/rules.rs`. It scans the `.rs` files of the repository (not `target/`, `oracles/` or hidden folders) line by line and prints `path:line: rule: detail` for each break.

| Rule | What it forbids |
| --- | --- |
| `ModelName` | A model family name (`qwen`, `inkling`, `gemma`, `bonsai`, `llama`, `deepseek`, `mistral`, `nemotron`, any case) outside `models/`. The core must not know models. Test files and fixtures are exempt. |
| `Unsafe` | The `unsafe` keyword outside `torclm-kernels` and `torclm-gpu`. |
| `EnvRead` | Reading an environment variable outside `crates/torclm-cli/src/config.rs`. One place reads the environment, so settings are findable. Tests are exempt. |
| `FileTooLong` | A `.rs` file over 600 lines (tests and generated files exempt). A person must be able to read a file. |
| `KernelPrefix` | A `#[kernel]` function in `crates/torclm-kernels/src/<module>.rs` not named `<module>_...`. Every spelling is seen: `#[kernel]`, `#[kernel(...)]`, `#[cuda_device::kernel]`, followed by `fn`, `pub fn` or `pub(crate) fn`, with doc lines and other attributes between. |
| `Unreadable` | A `.rs` file or folder that cannot be read. The rules fail closed: what cannot be read cannot be vouched for. |

The tests for each rule, including the edge cases, are in `xtask/tests/rules.rs`. Fix the code rather than the rule.

## The GPU checks (`crates/torclm-gpu-checks`)

A program that prints `PASS name` or `FAIL name: detail` for each check, `INFO` lines for measurements and for what ran (device, driver library in use), and exits 1 if any check fails.

- Copy: a 600 MiB file copied from an unaligned offset into an arena region at offset 256 and read back byte for byte; a file shorter than the range is refused; an offset plus length that overflows is refused; an arena of 4 TiB is refused with the right error, and a small one still works afterwards.
- Load: a checkpoint written on the spot, with tensors of odd sizes and one straddling the 256 MiB chunk boundary, loaded and compared with its files. With `--model-dir`, a real checkpoint is loaded, three tensors are compared, and file-read and device-copy times are printed separately.
- Kit: data uploaded as BF16 and downloaded comes back bit for bit, a planted one-step fault is caught by the comparator at exactly its element, and the benchmark helper prints an `INFO bench` line for a probe kernel against the day's measured ceiling. See [kernels](kernels.md).
- Views: a region viewed as words and as BF16 is read by a kernel and through the view and equals the bytes written; a region that is not a whole number of elements, or lies outside the arena, is refused; thousands of views made and dropped leave the arena the only holder of its allocation, and it frees once.
- Contexts: a staging buffer or an arena made for one GPU handle is refused with another (when two handles on device 0 share a context, the check says so and has nothing to refuse).
- Kernels: each probe kernel gives the CPU's result over the same data; a planted bit flip must change exactly the expected slot (so the comparison can fail); and the registers, local memory and shared memory `ptxas` gave each kernel of every registered module equal the pins in `crates/torclm-kernels/resources.toml` (the resource gate, which always runs). A CPU test checks that every `#[kernel]` function is registered and pinned. The read bandwidth of each probe is printed as information only.

- Model families: each family under `models/` contributes its own checks through the registry (`torclm_families::self_checks()`), printed as `family_<name>`, so `--only family` runs them all. Qwen3 has two. `family_qwen3_tiny_forward_matches_cpu` writes a random two-layer model with the real structure (hidden 512, 4 query and 2 key/value heads of 128, vocabulary 1024) as a real `model.safetensors` and `config.json`, loads it the way a real checkpoint is loaded, runs 7 prompt rows (the GEMM path) then 2 decode steps (the GEMV path), and compares each step's logits with the float64 forward of the whole sequence. `family_qwen3_layer_matches_cpu` (with `--model-dir` and `--oracle-dir`, else skipped) runs the 19 tokens of the oracle prompt `01-one-line` through the real weights and checks layer 0 (from the GPU's embedding) and layer 35 (from the GPU's hidden state after layers 0 to 34) against a float64 CPU layer from the same input, with that layer's weights read from the files. Both bounds were fixed before the first run: every value within `2^-5` of its reference row's RMS (plus one BF16 step for logits). Both print the largest ratio to the bound and how many values are more than one BF16 step away, and both run their reference again with every position moved by one, which must fail the same comparison (the moved rows attend to an empty cache slot, as the engine's would).

Every check that touches memory uses the same synchronized copies as the engine, so the GB10 copy rule is exercised by the real code.

## How `cargo xtask gpu-checks` runs them safely

The GPU machine is a shared, private machine, so the task is built to do as little as possible there. Its address comes from `--host` (never written in the repository), and nothing reads the environment.

1. **Manifest.** The laptop lists every file git keeps (tracked, or untracked and not ignored) as `sha256  path`, sorted. The digest of that list is the receipt of what runs; it is printed before and after the run.
2. **Locks first.** One long-lived ssh session takes, before anything touches the remote folder: a lock that belongs to the folder (`<remote-dir>.torclm-lock`, a sibling file outside the copied tree, always taken, first), then the `--lock` files (opened for append, never truncated), in the order given; it holds them until the last run ends. The copy, the verification, the build and the runs all happen under them, so another run cannot change the tree between the verification and the run; a second run on the same folder waits at the first lock. The machine locks must be passed in the same order by everyone, or two runs can deadlock; the folder lock is always first. Without a folder lock, a second user's copy could land after the first user's verification and the first user would build the second's code. The folder's parent is made before the folder lock (harmless), and a `--remote-dir` below a folder carrying the marker is refused, since its lock would sit inside the outer copy target. Time bounds: the session has no terminal, so a dropped connection sends the remote shell no signal; a watchdog in the shell looks every 5 seconds whether the sshd session is still there and, when it is not, ends the shell, which kills the containers of the run (named after it) and frees the locks. Before the copy, the machine also waits at most 15 minutes for the laptop's go line, and the laptop stops `rsync` when the session ends. After the go line, every container step runs under `timeout` (fetch 20 minutes, build 60, each run 30), in the background with the shell waiting, so a signal interrupts the wait at once; a step that fails or times out has its own container killed before the next step starts (the containers run with `--init`, so a TERM reaches the program). A session that is alive but silent is bounded only by the time limits; a machine-side sshd `ClientAliveInterval`, a host setting outside the repository, would shorten that. Each concurrent user should still use their own `--remote-dir` (and a run from a checkout older than this change copies outside the locks).
3. **A folder that may be wiped.** The copy uses `rsync --delete`, so the remote folder (`--remote-dir`, a plain relative path) must be missing, empty, or carry the marker `.torclm-sync`. Any other folder is refused. The marker is written on the first sync and protected from `--delete`.
4. **Verified copy.** After the copy, the machine runs `sha256sum -c` over the manifest and aborts on any difference, before running any code from the tree.
5. **Container, in two steps.** Everything runs in the pinned toolchain image through `toolchain/run.sh`, never with the machine's own toolchain. Dependencies are fetched in the `ci` image with network and no GPU (`cargo fetch --locked`). The build then runs in the same image with no network and no GPU (`CARGO_NET_OFFLINE=true`, `--locked`): build scripts and macros run at build time, so the build gets neither.
6. **Run.** `--only <prefix>` runs just the checks whose name starts with it (the device line and the resource gate always run); a prefix that matches no check fails with `no check matches <prefix>`. `--oracle-dir <folder>` names an oracle folder of the repository, relative to its root (checked: no absolute path, no `..`), for the checks that read one; it is part of the tree that was sent and verified. The checks run twice in the `full` image with no network: as they are, and with `CUDA_DISABLE_PTX_JIT=1`, which proves the precompiled cubins work without JIT. The container sees the repository and a cargo cache volume, plus the folders given with `--mount-ro`, mounted read-only at the same path. `toolchain/run.sh` resolves each such folder and refuses the root, the home folder and its parents, and any folder with a component starting with `.` except inside `~/.cache/huggingface`. No home folder is visible.

Code from outside is never run this way before a maintainer has read it.

## The oracle comparison rule (`crates/torclm-oracle`)

TorcLM's output is compared with Hugging Face `transformers` (the oracles in `oracles/`, made by `oracle/generate.py`). Two correct implementations of a BF16 model do not give identical numbers, so the rule says how much they may differ, and the amount is **measured, not guessed**: a second reference (`sdpa` attention, the first reference's greedy ids fed back one at a time with the KV cache, so both have the same shape) is compared with the first, and each tolerance is twice the largest difference seen. The tolerances are in `oracles/qwen3-8b/tolerances-b968826d.json`, were committed before TorcLM ran any forward pass, and are never loosened: a change is a new file that says why. `cargo xtask oracle-tolerances` derives them and refuses to overwrite.

- gap(i): the reference's top-1 log-probability minus its top-2 at generated position i. A **near-tie** is gap(i) < δ; its tied set is the reference's top-20 ids within δ of the top-1.
- **Uncertain position**: reference gap < 1.0 nat. **Plausible token**: a reference top-20 id with log-probability > −10. Both thresholds were fixed by the owner before any measurement. BF16 logits are coarse at large magnitude, so the gap of a confident position and the tail of the top-20 move by whole steps without meaning anything; only uncertain positions say how close two ids must be to be tied, and only plausible tokens say how far a distribution moved.
- **Free run**: ids equal exactly from position 0, except at a near-tie: there the candidate may pick the reference's own id (the comparison goes on) or another id of the tied set (the comparison stops there, a pass); an id outside the tied set fails. A candidate that stops early or goes on is a failure (`LengthMismatch`).
- **Teacher-forced**, at every position: (a) the same top-1, or at a near-tie a top-1 in the tied set; (b) the reference's top-1 is in the candidate's top-20 and the candidate's top-1 is in the reference's top-20; (c) |reference top-1 log-probability − the candidate's log-probability of that id| ≤ ε. Per prompt: (d) the mean over positions and plausible tokens of |difference| ≤ ε̄_mean; (e) |NLL_ref − NLL_cand| ≤ ε̄_nll, NLL being the mean of −log-probability of the reference's greedy id. Over the whole corpus: (f) the same NLL difference over all positions of all prompts together ≤ ε_nll_corpus.
- **Spreads** (second reference against the first): `gap_shift` = max |gap_ref − gap_second| over uncertain positions; `top1` = max of (c); `mean_abs` = max over prompts of (d); `nll` = max over prompts of (e); `nll_corpus` = the (f) value. δ, ε, ε̄_mean, ε̄_nll, ε_nll_corpus are twice those; a spread of zero is refused.
- The rule's full text is the doc comment of `crates/torclm-oracle/src/rule.rs`. The top-k overlap idea is credited in `CREDITS.md`.

## Where the code is

`xtask/src/rules.rs`, `xtask/src/gpu.rs`, `xtask/src/tolerances.rs`, `crates/torclm-oracle/src/`, `toolchain/run.sh`, `toolchain/Dockerfile`; the GPU checks in `crates/torclm-gpu-checks/src/` (`checks.rs`, `probe.rs`, `load_check.rs`), and each family's in `models/<family>/src/checks.rs`. Tests of the task's arguments, scripts, manifest and verification are in `xtask/tests/gpu.rs`.

## Not done yet

- No kernel beyond the two probe kernels exists, so there is no float64-reference parity test of a real operation yet; the kit (`crates/torclm-reference`, `kit.rs`) is in place for it.
- No compute-sanitizer run, no graph capture tests, no engine tests (batching, caches).
- Extra files on the machine that git ignores are not removed by the sync (`target/` is kept on purpose, as the build cache).
- The GPU machine is checked by a maintainer on request; nothing starts the GPU checks automatically.
