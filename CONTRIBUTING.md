# Contributing

Thank you for looking. TorcLM is pre-alpha and moves in milestones (see the [roadmap](docs/roadmap.md)). Before a large change, open an issue and say what you have in mind.

## Sign-off

Contributions are under Apache-2.0 and follow the [Developer Certificate of Origin](https://developercertificate.org/). Sign every commit:

```
git commit -s
```

That adds a `Signed-off-by:` line with your name and email address. A CI check (`dco`) fails a pull request if any of its commits lacks it.

## Set up

1. Install [gitleaks](https://github.com/gitleaks/gitleaks) (macOS: `brew install gitleaks`; Linux: a release binary).
2. Turn on the repository hooks:

   ```
   git config core.hooksPath .githooks
   ```

The hooks run gitleaks on what you commit and on what you push. They refuse to run without it. **Never bypass them with `--no-verify`.** If you do, CI scans the whole history anyway and GitHub push protection blocks known secret formats. If a real secret ever lands in a commit, rotate it first, then tell us.

## Build and test

Everything builds inside the pinned toolchain image, so your result matches CI. There is no CUDA on most laptops and none is needed for the CPU checks.

```
docker build --target ci -t torclm-toolchain:ci toolchain/
toolchain/run.sh cargo fmt --all --check
toolchain/run.sh cargo clippy --workspace --all-targets -- -D warnings
toolchain/run.sh cargo clippy -p torclm-cli --all-targets --features kernels -- -D warnings
toolchain/run.sh cargo xtask rules
toolchain/run.sh cargo test --workspace --exclude torclm-kernels
toolchain/run.sh cargo test -p torclm-kernels --lib --locked
toolchain/run.sh cargo deny check
toolchain/run.sh cargo oxide build --arch sm_121a --materialize-cubin -- --release -p torclm-gpu-checks -p torclm-cli --features kernels
```

The last line compiles the kernels to cubins, which needs no GPU: it is how CI proves they compile for `sm_121a`.

`toolchain/run.sh` runs its command in the image with the repository mounted. On a GB10 machine, build the `full` image once (`docker build --target full -t torclm-toolchain:full toolchain/`); `toolchain/run.sh --gpu …` uses it and the GPU. The Rust compiler runs with `RUSTC_BOOTSTRAP=1` (see the README).

**The toolchain image is `linux/arm64` only**: it holds aarch64 builds of LLVM, rustup and cargo-deny, because the machines TorcLM targets are arm64 and so is CI. On an Apple Silicon Mac or another arm64 machine it runs natively. On x86_64, Docker runs it under emulation: set `DOCKER_DEFAULT_PLATFORM=linux/arm64` (or pass `--platform linux/arm64` to `docker build`) and expect the build and every command to be slow.

## The rules checks

`cargo xtask rules` enforces what a script can enforce:

- no model-family name outside `models/` (tests and `oracles/` excepted);
- no `unsafe` outside `torclm-kernels` and `torclm-gpu`;
- no environment-variable reads outside `crates/torclm-cli/src/config.rs` (tests excepted);
- no `.rs` file over 600 lines (tests and generated files excepted);
- every `#[kernel]` function in `crates/torclm-kernels/src/<module>.rs` is named `<module>_…`;
- every `.rs` file and folder can be read (an unreadable one is a violation, not a skip).

Fix the code rather than the rule. If a rule is wrong, change it in its own pull request and say why.

## What every change must include

- **A kernel** (new or changed):
  - a parity test against a float64 reference (`crates/torclm-reference`, the kit in [docs/kernels.md](docs/kernels.md)), over the shapes the engine serves and the edge sizes, with a planted failing case that proves the test can fail;
  - a micro-benchmark in microseconds and GB/s or FLOP/s, set against the kernel's roofline;
  - an entry in the registry (`crates/torclm-kernels/src/registry.rs`) and in the resource gate (registers, spills, local memory; `local_bytes` is 0);
  - a short note in plain words saying what it does and why.
- **An engine change**: tests. Behaviour that matters (batching, caching, preemption, sampling) gets a test that would fail without it.
- **A lossy option** (anything that trades output quality for speed or memory): the measured gain, the measured quality change, and the command that produced both. It stays off by default until it passes the published quality test.

Never loosen a tolerance to make a test pass. If a number looks odd, report it with your suspected cause.

## One concern per pull request

Keep a pull request to one thing. Write the title and description for a reader who was not there. If AI helped, say so; a human is still answerable for every line. Do not copy code from other engines: read it, then write your own, and credit the idea in [CREDITS.md](CREDITS.md) as `repo@sha:path`.

## Where GPU tests run

CPU checks run on GitHub for every pull request, with no secrets. GPU tests need a GB10 machine and run on the maintainers' hardware, started by a maintainer on a commit that has been reviewed. Code from outside is never built or run on that hardware before review: Rust build scripts and macros run at build time, so a build is a run. There is no self-hosted runner on this repository.

On the GPU machine, a maintainer runs `cargo xtask gpu-checks --host <ssh target> [--lock <file>]... [--oracle-dir <folder>] [--tolerances <file>] [--hidden-reference <file>] [--rope-reference <folder>] [--only <prefix>]` from a laptop. It does this, in order:

1. Lists every file git keeps (tracked, or untracked and not ignored) with its SHA-256: the manifest. It prints the manifest's digest, which is the receipt of exactly what was sent.
2. Takes the locks, in this order: first a lock that belongs to the remote folder itself (`<remote-dir>.torclm-lock`, a sibling file outside the copied tree, always taken, whatever `--lock` says; the folder's parent is made just before, which is harmless), then the lock files given with `--lock`, in the order given (opened for append, never truncated). It waits for them if another run holds them. They are held, by one ssh session, until the last run ends: the copy, the verification, the build and the runs all happen under them, so no other run of this task on the same folder can change it in between. A `--remote-dir` inside a folder that carries the `.torclm-sync` marker is refused. What bounds the time they are held: the session has no terminal, so a dropped connection sends the machine no signal; a watchdog in the remote shell notices within about 5 seconds that the sshd session is gone, ends the shell, kills the containers of the run and frees the locks (the watchdog fires when the machine's sshd session ends, that is when the laptop's ssh exits or the connection resets; a connection that dies silently counts as the silent case below, bounded by the step time limits). Before the copy, the machine gives up if the laptop sends no go line within 15 minutes, and the laptop stops `rsync` when the session ends. After the go line, a run that is alive but silent is bounded by the time limits (fetch 20 minutes, build 60, each run 30), after which the step's container is killed before the next step starts; a machine-side sshd `ClientAliveInterval` (a host setting, not part of this repository) would shorten that case.
3. Prepares the remote folder (`--remote-dir`, default `torclm`, a relative path of letters, digits, `.`, `_`, `-` and `/`). Because the copy uses `rsync --delete`, the folder must not exist, or be empty, or hold the marker file `.torclm-sync` that an earlier sync wrote there; any other folder is refused, so a mistyped `--remote-dir` cannot wipe a folder that matters. The marker is written on the first sync.
4. Copies the files, then checks every one against the manifest with `sha256sum -c` on the machine and aborts on any difference.
5. Fetches the dependencies in the `ci` image (`cargo fetch --locked`, with network, no GPU), then builds `torclm-gpu-checks` in the same image with no network and no GPU (`CARGO_NET_OFFLINE=true`, `--locked`).
6. Runs the checks twice in the `full` image with no network (once as they are, once with `CUDA_DISABLE_PTX_JIT=1`; the image holds no compatibility libraries, so the machine's own driver is used).

**Each concurrent user should pass their own `--remote-dir`** (for example `torclm-<branch>`). The folder lock makes two runs on the same folder take turns, so neither builds the other's tree, but a shared folder still means one run wipes the other's `target` build cache, and a run from a checkout older than this change copies outside the locks and can still change the folder under a newer run. **Every user must pass the same `--lock` files in the same order** (the maintainers' order for the machine), or two runs can each hold one lock and wait for the other's. The folder lock is always first, so it never takes part in such a cycle.

So the `ci` and `full` images must both exist on the machine. To load a real checkpoint too, pass `--mount-ro <folder>` (the folder holding the model, mounted read-only at the same path in the container; repeatable) and `--model-dir <folder>` (the checkpoint, inside a mounted folder; both are plain absolute paths, checked): the `load_checkpoint_round_trip` check then loads it, compares three tensors with the file bytes and prints the file-read and device-copy times separately. Without `--model-dir` that check is skipped. `--oracle-dir <folder>` (an oracle folder of the repository, relative to its root) adds what the families' layer checks compare against: with `--model-dir` too, `family_qwen3_layer_matches_cpu` runs. With `--tolerances <file>` (the oracle tolerances, relative to the repository root) as well, `oracle_match` compares the engine with the references. `--hidden-reference <file>` (a hidden-state dump made by `oracle/generate.py --dump-hidden`, inside a `--mount-ro` folder) adds the layer-by-layer `hidden_states_report`. `--rope-reference <folder>` (the RoPE tables dumped by `oracle/rope_table.py`, with their manifest, inside a `--mount-ro` folder) adds, with `--model-dir`, the YaRN table check `family_qwen3_yarn_rope_table_matches_transformers`. With `--oracle-dir` and `--tolerances`, `yarn_oracle_match` compares the engine with YaRN against the references beside the standard folder, and `--only long_oracle_yarn4` (judged on the reference's RoPE frequencies, so it needs `--rope-reference` too) or `--only long_oracle_30k` runs the long prompts (tens of minutes each, more than one run's time limit: see [docs/checks.md](docs/checks.md#long-contexts-and-yarn)). The machine's address is passed on the command line, never written in the repository. [docs/checks.md](docs/checks.md) explains the design.

The maintainers merge changes to kernels, architecture, public interfaces, dependencies and CI.

The checks include the kernels: each is compared with a CPU result (and a planted fault must fail the comparison), and the registers, local memory and shared memory `ptxas` gives it are pinned in `crates/torclm-kernels/resources.toml`. A change that moves a pinned value fails with the old and new values; update the pin in the same change and say why. The run also prints, as information only, the read bandwidth each probe kernel reaches.

### The `torclm` command

`torclm check` (device, driver, memory, streaming ceiling), `torclm inspect <model> [--max-model-len <tokens>]` (weights, and KV cache and workspace at the context when the model's family is known), `torclm load <model>`, `torclm tokenize <model> --messages <file>`, `torclm chat <model>`, `torclm serve <model>` and `torclm bench <model>` (speed on fixed workloads with receipts, see [measuring speed](docs/bench.md)) (a model is a folder or a Hugging Face hub id such as `Qwen/Qwen3-8B`, given as an argument or with `--model`, see [serving](docs/serving.md#the-model-a-folder-or-a-hub-id); the options follow vLLM's names where the meaning is the same, see [serving](docs/serving.md#options)) print plain text, one fact a line, and exit 0 when done, 1 on failure, 2 when the model does not fit in memory, 3 on unsupported hardware or driver, 64 on a wrong command line. `TORCLM_HOST_RESERVE_GIB` (whole GiB, default 8; 0 is accepted with a warning) changes the memory kept for the system. With no NVIDIA driver or no supported GPU, `check`, `load` exit 3 with a message saying so.

The commands that read a model (`inspect`, `load`, `tokenize`) need the model folder visible to the container: add `--mount-ro <folder holding the model>` to the `toolchain/run.sh` line. `check` reads no model and needs no mount. `--mount-ro` refuses any folder with a component starting with `.` (`~/.ssh`, `~/.config`, ...), except inside the Hugging Face cache, `~/.cache/huggingface`. If the model's files are links (the Hugging Face cache links snapshots into `blobs/`), mount the folder that also holds the link targets, for example the cache's `hub` folder, and pass the snapshot path as the model folder.

The streaming probe of `check` links the GPU kernels, which only `cargo oxide` can link, so it is behind the `kernels` feature, off for plain `cargo build` and `cargo test`. On the GPU machine:

```
toolchain/run.sh cargo fetch --locked
toolchain/run.sh --no-network env CARGO_NET_OFFLINE=true cargo oxide build --arch sm_121a --materialize-cubin -- --release --locked -p torclm-cli --features kernels
toolchain/run.sh --gpu --no-network target/release/torclm check
```

### Trying `torclm chat`

`torclm chat --model <folder>` talks with the model in the folder. It needs the GPU, the `kernels` build above and the model folder mounted read-only. It prints the memory plan (weights, KV cache and workspace at `--max-model-len`, 4096 tokens by default), refuses with the numbers when it does not fit (exit 2), loads the model, then reads one turn a line from standard input; `/reset` starts a new conversation and the end of input ends. Each turn prefills the whole conversation again, through the same engine thread `torclm serve` uses, and the timings go to standard error. Replies follow the checkpoint's sampling settings (`generation_config.json`) unless `--temperature` says otherwise: `--temperature 0` is greedy, the reply M2 checked against the oracle; `--seed` makes a sampled reply repeatable. On the GPU machine, with `<hub>` the folder holding the model's cache and `<snapshot>` the model folder inside it:

```
printf 'What is the capital of France?\nAnd of Italy?\n' | \
  toolchain/run.sh --stdin --gpu --no-network --mount-ro <hub> target/release/torclm chat --model <snapshot> --no-think
```

Check `MemAvailable` first (the model needs about 18 GB beside whatever else runs), and take the machine's usual locks and coordination before a GPU run. Without the `kernels` build, `chat` says so and exits 3.

### Trying `torclm serve`

`torclm serve --model <folder>` loads the model once and answers OpenAI's Chat Completions on `http://127.0.0.1:8000/v1/chat/completions` (streamed or not), with `/v1/models` and `/health`. It listens on the loopback address unless `--host` gives another; with `TORCLM_API_KEY` set (better than `--api-key`, which shows in the process list; both set to different keys is refused) every `/v1/` request needs `Authorization: Bearer <key>`; use a long random key (for example 32 hex digits from `/dev/urandom`). Every request's `Host` header must be a loopback name or address (`localhost`, `127.0.0.1`, `[::1]`), the `--host` address (any IP address when `--host` is `0.0.0.0` or `::`), or a name given with `--allowed-host` (repeatable); anything else is refused with 403, so a web page that rebinds its own name to this machine cannot use the server from a browser. A POST must be `Content-Type: application/json` (415 otherwise), and there is no CORS. Its defaults (a context of the model's served positions per request, 40,960 tokens for Qwen3; a KV pool of 18 GiB, which is 131,072 tokens for Qwen3-8B; 8 requests running) need about 36 GB: check `MemAvailable` first, or pass a smaller pool that still holds one request of the context, such as `--kv-cache-memory-bytes 6Gi` (43,680 tokens for Qwen3-8B, about 23 GB in all; 5.625 GiB is the least for 40,960 tokens), or lower `--max-model-len` with it. SIGINT or SIGTERM stop it (exit 0); an engine failure ends it with exit 1. Without the `kernels` build, `serve` says so and exits 3.

In the container with no network, the server's loopback address is the container's own, so a client reaches it from inside the same container. On the GPU machine, holding the machine's usual locks, with `<hub>` and `<snapshot>` as for `chat`:

```
toolchain/run.sh --gpu --no-network --name torclm-serve --mount-ro <hub> \
  target/release/torclm serve --model <snapshot> --kv-cache-memory-bytes 6Gi
```

wait for `listening on http://127.0.0.1:8000`, then, from another terminal:

```
docker exec torclm-serve curl -sN http://127.0.0.1:8000/v1/chat/completions \
  -H 'Content-Type: application/json' \
  -d '{"messages":[{"role":"user","content":"What is the capital of France?"}],"stream":true}'
```

The reply streams as server-sent events (`data: {...}` lines, then `data: [DONE]`). Ctrl-C on `curl` cancels the request; the server's log line says `cancelled (client gone)`. How a request travels through the server and the engine is in [docs/serving.md](docs/serving.md).

### Profiling

Nsight Systems needs one more capability in the container, so it has its own flag: `mkdir -p target/nsys && toolchain/run.sh --gpu --profile --no-network nsys profile --trace=cuda-sw -o target/nsys/run <binary>`. Keep `--trace=cuda-sw`: on a GB10 the default hardware tracing has been seen to drop kernels launched after the program had been idle on the GPU for several seconds (`Number of incomplete CUPTI events dropped` in the report's diagnostics), and software tracing did not. Profile files stay under `target/`.

## Making a release

A release is a signed tag on `main`, its notes (the version's entry in `CHANGELOG.md`, in the [Keep a Changelog](https://keepachangelog.com/en/1.1.0/) format) and one archive, `torclm-<version>-aarch64-linux-sm_121a.tar.gz`, with its `SHA256SUMS`. The archive holds the `torclm` binary (its kernels compiled in), `LICENSE`, `NOTICE`, `CHANGELOG.md` and `THIRD-PARTY-LICENSES.html`. Before it, on the release's code: the full GPU checks with the model, the oracles and the tolerances, the speed checks, compute-sanitizer over every kernel module ([checks](docs/checks.md#compute-sanitizer)), `cargo deny check`, and gitleaks over the whole history. Then, on the GPU machine, in the tree `cargo xtask gpu-checks` has just sent and verified (it has no `.git`, so the commit is passed in: `torclm --version` prints it; a build without `TORCLM_COMMIT`, or with it empty, such as a plain `cargo build` or a build from a source archive, prints "commit unknown" by design):

```
toolchain/run.sh cargo fetch --locked
toolchain/run.sh --no-network env CARGO_NET_OFFLINE=true TORCLM_COMMIT=<full commit id> \
  cargo oxide build --arch sm_121a --materialize-cubin -- --release --locked -p torclm-cli --features kernels
TORCLM_TOOLCHAIN_IMAGE=torclm-toolchain:full toolchain/run.sh --no-network cargo about generate --frozen --fail \
  -m crates/torclm-cli/Cargo.toml --features kernels -o target/THIRD-PARTY-LICENSES.html about.hbs
```

`cargo about` (pinned in the `full` image) lists the licence of every crate linked into the binary from the crates' own files (`about.toml` accepts the same licences as `deny.toml`, and clarifies crates that compile C code under another licence, such as `onig_sys`'s Oniguruma). The archive is put together so that the same inputs give the same bytes, with `<dir>` named `torclm-<version>-aarch64-linux-sm_121a` and holding the five files:

```
tar --sort=name --owner=0 --group=0 --numeric-owner --mode=go-w --mtime=@<commit time> -cf - <dir> \
  | gzip -n -9 > <dir>.tar.gz
sha256sum <dir>.tar.gz > SHA256SUMS
```

with `<commit time>` from `git log -1 --format=%ct <commit>`. The archive is then smoke-tested in a fresh container with no network: `torclm --version`, `torclm check`, and `torclm serve` answering one streamed and one plain request. Nothing is published before the maintainer's go.
