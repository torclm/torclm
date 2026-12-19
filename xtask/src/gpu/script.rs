//! The scripts `cargo xtask gpu-checks` sends to the machine: the locks and the folder (before
//! the copy), then the verification, the build and the two runs (after it).

use super::{
    BUILD_LIMIT, FETCH_LIMIT, GO, GO_TIMEOUT_SECONDS, LOCKS_HELD, MARKER, Manifest, Options,
    RUN_LIMIT,
};

/// Quotes `path` for the remote shell; a leading `~/` becomes `"$HOME"/`.
fn quote(path: &str) -> String {
    let single = |s: &str| format!("'{}'", s.replace('\'', r"'\''"));
    match path.strip_prefix("~/") {
        Some(rest) => format!("\"$HOME\"/{}", single(rest)),
        None => single(path),
    }
}

/// The script that runs on the machine before the copy: refuse a folder that is not ours, make it
/// and mark it. Exit code 3 means refused.
pub fn prepare_script(options: &Options) -> String {
    let marker = MARKER;
    format!(
        "set -eu\n\
         d={dir}\n\
         if [ -e \"$d\" ]; then\n\
         \x20 if [ ! -d \"$d\" ]; then echo \"gpu-checks: the remote path exists and is not a folder\" >&2; exit 3; fi\n\
         \x20 if [ ! -f \"$d/{marker}\" ] && [ -n \"$(ls -A \"$d\")\" ]; then\n\
         \x20   echo \"gpu-checks: the remote folder exists, is not empty and has no {marker} marker, so it is not wiped\" >&2\n\
         \x20   exit 3\n\
         \x20 fi\n\
         fi\n\
         mkdir -p \"$d\"\n\
         touch \"$d/{marker}\"\n",
        dir = quote(&options.remote_dir)
    )
}

/// The first part of the session, run before the copy: take the folder's own lock, then every
/// machine lock, then prepare the folder (see [`prepare_script`]), print [`LOCKS_HELD`] and wait
/// for [`GO`].
///
/// The folder lock (`<remote-dir>.torclm-lock`, a sibling file outside the rsync target, descriptor
/// 7) is always taken, first and whatever `--lock` says, so two runs on one folder take turns even
/// if no machine lock is given. The machine locks use descriptors from 8 up, each locked in the
/// order given, opened for append so a lock file is never truncated. Every user must pass the
/// machine locks in the same order, or two runs can wait for each other.
pub fn lock_script(options: &Options) -> String {
    let mut script = String::from("set -euo pipefail\n");
    script += &format!("d={}\n", quote(&options.remote_dir));
    script += "echo 'gpu-checks: waiting for the locks'\n";
    // Before anything is made: a folder below another one that carries the marker would put its
    // lock inside that folder's copy target, where `rsync --delete` can remove it.
    script += &format!(
        "p=\"$d\"\n\
         while p=\"$(dirname -- \"$p\")\"; [ \"$p\" != . ] && [ \"$p\" != / ]; do\n\
         \x20 if [ -e \"$p/{MARKER}\" ]; then echo \"gpu-checks: $p holds a {MARKER} marker, so it is itself a synced folder; the remote folder must not be inside it\" >&2; exit 3; fi\n\
         done\n"
    );
    script += "mkdir -p \"$(dirname -- \"$d\")\"\n";
    script += "exec 7>>\"$d.torclm-lock\"\nflock 7\n";
    if !options.locks.is_empty() {
        let opens: Vec<String> = options
            .locks
            .iter()
            .enumerate()
            .map(|(i, lock)| format!("{}>>{}", 8 + i, quote(lock)))
            .collect();
        script += &format!("exec {}\n", opens.join(" "));
        for i in 0..options.locks.len() {
            script += &format!("flock {}\n", 8 + i);
        }
    }
    script += &prepare_script(options);
    script += &format!("echo '{LOCKS_HELD}'\n");
    script += &format!(
        "IFS= read -r -t {GO_TIMEOUT_SECONDS} go && [ \"$go\" = '{GO}' ] || \
         {{ echo 'gpu-checks: no go from the laptop' >&2; exit 1; }}\n"
    );
    script
}

/// Seconds between two looks of the watchdog at the session (see [`prelude`]).
pub const WATCHDOG_SECONDS: u32 = 5;

/// [`prelude_with`] at the normal watchdog interval; `lock_fds` is the number of lock descriptors
/// (the folder lock and the machine locks).
pub fn prelude(lock_fds: usize) -> String {
    prelude_with(WATCHDOG_SECONDS, lock_fds)
}

/// Shell definitions for the second part: the run's name, its cleanup, a watchdog and the `step`
/// function.
///
/// Every container is named after the run and killed when the shell ends for any reason, so a dead
/// laptop cannot leave a GPU container running after the locks are released.
///
/// The session is `ssh ... bash -s` without a terminal, so a dropped connection delivers no HUP,
/// and a PIPE only at the next write. A watchdog therefore looks every `interval` seconds whether
/// the shell's parent (the sshd session) is still there, and sends the shell a HUP when it is not.
///
/// `step <name> <limit> <container> <command>...` runs the command under `timeout` in the
/// background and waits for it: bash runs traps only between foreground commands, but a trapped
/// signal interrupts `wait` at once. A timeout is reported as such. When the step fails or times
/// out, its own container (`<run>-<container>`) is killed before the function returns: stopping
/// the client does not stop the container, and the next step must not start beside it.
pub fn prelude_with(interval: u32, lock_fds: usize) -> String {
    // The watchdog must not inherit the lock descriptors (7 and up): it would keep the locks after
    // the run ends, until its sleep returns.
    let close: String = (7..7 + lock_fds).map(|fd| format!(" {fd}>&-")).collect();
    r#"run_id="torclm-gpu-checks-$$-$(date +%s)"
manifest="$(mktemp)"
cleanup() { rm -f "$manifest"; kill $(jobs -p) 2>/dev/null || true; docker ps -q 2>/dev/null --filter "name=^$run_id-" | xargs -r docker kill >/dev/null 2>&1 || true; }
trap cleanup EXIT
trap 'exit 129' HUP PIPE INT TERM
shell=$$ parent=$PPID
( while sleep INTERVAL; do
    if ! kill -0 "$parent" 2>/dev/null || [ "$(ps -o ppid= -p "$shell" 2>/dev/null | tr -d ' ')" != "$parent" ]; then kill -HUP "$shell" 2>/dev/null; exit 0; fi
  done ) >/dev/null 2>&1 </dev/null CLOSE &
step() {
  local name="$1" limit="$2" container="$3" rc=0
  shift 3
  timeout -k 30 "$limit" "$@" &
  wait $! || rc=$?
  if [ "$rc" -ne 0 ]; then docker kill "$run_id-$container" >/dev/null 2>&1 || true; fi
  if [ "$rc" -eq 124 ] || [ "$rc" -eq 137 ]; then echo "gpu-checks: $name timed out after $limit s" >&2; fi
  return "$rc"
}
"#
    .replace("INTERVAL", &interval.to_string())
    .replace(" CLOSE", &close)
}

/// The second part of the session, sent after the copy while the locks are still held: verify the
/// copy, fetch, build, list the SASS of the built cubins, run twice in the image.
pub fn remote_script(options: &Options, manifest: &Manifest) -> String {
    let mut script = String::from("set -euo pipefail\n");
    script += &format!("cd {}\n", quote(&options.remote_dir));
    // The copy must be exactly what the laptop listed, before anything is built or run.
    script += &prelude(1 + options.locks.len());
    script += &format!(
        "cat > \"$manifest\" <<'TORCLM_MANIFEST'\n{}TORCLM_MANIFEST\n",
        manifest.text
    );
    script += &format!(
        "if [ \"$(sha256sum < \"$manifest\" | cut -d' ' -f1)\" != '{}' ]; then \
         echo 'gpu-checks: the manifest arrived changed' >&2; exit 1; fi\n",
        manifest.digest
    );
    script += "sha256sum --strict --quiet -c \"$manifest\" || { echo 'gpu-checks: the copy on the machine differs from the sent tree' >&2; exit 1; }\n";
    script += &format!(
        "echo 'sync verified: {} files, manifest sha256 {}'\n",
        manifest.files, manifest.digest
    );
    // Fetch with the network and no GPU; build with neither.
    script += &format!(
        "step fetch {FETCH_LIMIT} fetch toolchain/run.sh --name \"$run_id-fetch\" cargo fetch --locked\n\
         step build {BUILD_LIMIT} build toolchain/run.sh --name \"$run_id-build\" --no-network \
         env CARGO_NET_OFFLINE=true cargo oxide build --arch sm_121a --materialize-cubin -- \
         --release --locked -p torclm-gpu-checks\n"
    );
    // The SASS of every embedded cubin, for the PDL gate (`pdl_sass_gate` reads target/sass):
    // the cubins written by the checks binary, then `cuobjdump -sass` (in the `full` image).
    script += &format!(
        "step sass {BUILD_LIMIT} sass env TORCLM_TOOLCHAIN_IMAGE=torclm-toolchain:full \
         toolchain/run.sh --name \"$run_id-sass\" --no-network sh -c 'rm -rf target/sass && \
         target/release/torclm-gpu-checks --dump-cubins target/sass && \
         for f in target/sass/*.cubin; do cuobjdump -sass \"$f\" > \"${{f%.cubin}}.sass\" || exit 1; done'\n"
    );
    // Both passes run whatever happens to the first, and the script fails if either does.
    script += "status=0\n";
    let mounts: String = options
        .mounts
        .iter()
        .map(|m| format!("--mount-ro {} ", quote(m)))
        .collect();
    let model = options
        .model_dir
        .as_ref()
        .map_or(String::new(), |d| format!(" --model-dir {}", quote(d)));
    let mut model = model;
    for (flag, value) in [
        ("--oracle-dir", &options.oracle_dir),
        ("--tolerances", &options.tolerances),
        ("--hidden-reference", &options.hidden_reference),
        ("--rope-reference", &options.rope_reference),
    ] {
        if let Some(value) = value {
            model += &format!(" {flag} {}", quote(value));
        }
    }
    let mut model = match &options.only {
        Some(prefix) => format!("{model} --only {}", quote(prefix)),
        None => model,
    };
    if options.exact {
        model += " --exact";
    }
    if options.cross_checkpoint_info {
        model += " --cross-checkpoint-info";
    }
    for (flag, value) in [
        ("--kv-cache-dtype", &options.kv_cache_dtype),
        ("--gemm-a", &options.gemm_a),
    ] {
        if let Some(value) = value {
            model += &format!(" {flag} {}", quote(value));
        }
    }
    if options.cross_precision_info {
        model += " --cross-precision-info";
    }
    if options.enforce_eager {
        model += " --enforce-eager";
    }
    if options.no_pdl {
        model += " --no-pdl";
    }
    script += "echo '== in the toolchain image, no network =='\n";
    script += &format!(
        "step run {RUN_LIMIT} run toolchain/run.sh --gpu --name \"$run_id-run\" --no-network {mounts}\
         target/release/torclm-gpu-checks --scratch-dir target{model} || status=1\n"
    );
    script += "echo '== in the toolchain image, no network, PTX JIT disabled =='\n";
    script += &format!(
        "step run-without-jit {RUN_LIMIT} nojit toolchain/run.sh --gpu --name \"$run_id-nojit\" \
         --no-network {mounts}env CUDA_DISABLE_PTX_JIT=1 \
         target/release/torclm-gpu-checks --scratch-dir target{model} || status=1\n"
    );
    script += &format!(
        "echo 'receipt: tree manifest sha256 {} ({} files)'\n",
        manifest.digest, manifest.files
    );
    script += "exit $status\n";
    script
}
