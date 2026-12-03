#!/usr/bin/env bash
# Run a command inside the TorcLM toolchain image with the repository mounted at /work.
#
#   toolchain/run.sh cargo xtask rules
#   toolchain/run.sh --gpu cargo oxide run ...        # needs the `full` image and an NVIDIA machine
#   toolchain/run.sh --gpu --no-network target/release/torclm-gpu-checks   # run built code with no network
#   toolchain/run.sh --gpu --profile nsys profile ...  # a profiler run (see below)
#   toolchain/run.sh --name <name> ...                 # name the container, so a caller can `docker kill` it
#   printf 'hello\n' | toolchain/run.sh --stdin --gpu --no-network target/release/torclm chat --model-dir ...
#   toolchain/run.sh --gpu --no-network --mount-ro /abs/dir target/release/torclm-gpu-checks --model-dir /abs/dir/x
#
# `--stdin` passes the caller's standard input to the command (docker drops it otherwise), for a
# program that reads piped lines, such as `torclm chat`. Off by default so a build never waits on it.
#
# `--profile` adds the SYS_ADMIN capability, which Nsight Systems needs to collect GPU data. It
# widens what the container may do, so it is for profiler runs only, never for builds or checks.
#
# `--mount-ro <dir>` (repeatable) makes one more folder visible, read-only, at the same absolute
# path inside the container: for data the run reads, such as a model folder. The folder is
# resolved first (links, `.`, `..`) and its real path is mounted, so pass the real path to the
# program too. It must exist, hold no `:` or `,`, and must not be the root, the home folder or a parent of it, nor
# have a component starting with `.` (`~/.ssh`, `~/.config`, ...), except inside `$HOME/.cache/huggingface`.
#
# Only the repository (and a cargo download cache volume) is mounted, plus what `--mount-ro` adds.
# Fetch with network, then build and run without: `--no-network` is for building and running code, not for `cargo` fetches.
#
# TORCLM_TOOLCHAIN_IMAGE selects the image (default: torclm-toolchain:ci, or :full with --gpu).
set -euo pipefail

gpu=0
profile=0
stdin=0
network=()
name=()
mounts=()
while [[ "${1:-}" == --* ]]; do
  case "$1" in
    --gpu) gpu=1 ;;
    --profile) profile=1 ;;
    --stdin) stdin=1 ;;
    --no-network) network=(--network none) ;;
    --name)
      if [[ ! "${2:-}" =~ ^[A-Za-z0-9][A-Za-z0-9_.-]*$ ]]; then
        echo "toolchain/run.sh: --name needs a plain container name, not '${2:-}'" >&2
        exit 2
      fi
      name=(--name "$2")
      shift
      ;;
    --mount-ro)
      # Resolve links and `.`/`..` first, then judge the real folder: it must exist, and must be
      # neither the root, nor the home folder, nor any folder that contains the home folder.
      unset CDPATH # with it set, `cd` prints the target and the resolved value doubles
      if [[ "${2:-}" != /* ]]; then
        echo "toolchain/run.sh: --mount-ro needs an absolute folder, not '${2:-}'" >&2
        exit 2
      fi
      dir="$(cd -P -- "$2" 2>/dev/null && pwd -P)" || {
        echo "toolchain/run.sh: --mount-ro: no such folder: '${2:-}'" >&2
        exit 2
      }
      home="$(cd -P -- "${HOME}" && pwd -P)"
      if [[ "${dir}" != /* || "${dir}" == *[:,]* || "${home}/" == "${dir%/}/"* ]]; then
        echo "toolchain/run.sh: --mount-ro refuses the root, the home folder, its parents and paths with ':' or ',': '${2:-}' is '${dir}'" >&2
        exit 2
      fi
      # Hidden folders hold credentials and settings: refused, except inside the Hugging Face cache
      # (both sides resolved physically, like the home checks).
      hf="$(cd -P -- "${home}/.cache/huggingface" 2>/dev/null && pwd -P)" || hf=""
      if [[ "${dir}/" == */.* && ( -z "${hf}" || ( "${dir}" != "${hf}" && "${dir}" != "${hf}/"* ) ) ]]; then
        echo "toolchain/run.sh: --mount-ro refuses hidden folders (a component starting with '.') except inside ~/.cache/huggingface: '${2:-}' is '${dir}'" >&2
        exit 2
      fi
      mounts+=(--mount "type=bind,src=${dir},dst=${dir},readonly")
      shift
      ;;
    *) break ;;
  esac
  shift
done
if [[ $# -eq 0 ]]; then
  echo "usage: toolchain/run.sh [--gpu [--profile]] [--no-network] [--name <name>] [--mount-ro <dir>]... <command> [args...]" >&2
  exit 2
fi

root="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
if ((profile && !gpu)); then
  echo "toolchain/run.sh: --profile needs --gpu" >&2
  exit 2
fi
if ((gpu)); then
  image="${TORCLM_TOOLCHAIN_IMAGE:-torclm-toolchain:full}"
  extra=(--gpus all)
  if ((profile)); then
    extra+=(--cap-add SYS_ADMIN)
  fi
else
  image="${TORCLM_TOOLCHAIN_IMAGE:-torclm-toolchain:ci}"
  extra=()
fi

tty=()
if [[ -t 0 && -t 1 ]]; then
  tty=(-it)
elif [[ "${stdin}" == 1 ]]; then
  tty=(-i)
fi

# Run as the caller so files in the repository stay theirs; the cargo download cache is a
# named volume (the image's own CARGO_HOME holds only the pinned tools).
# --init: a small init is process 1, so a TERM sent to the container reaches the program as an
# ordinary process (a program that is process 1 ignores signals it does not handle itself).
exec docker run --rm --init ${tty[@]+"${tty[@]}"} ${extra[@]+"${extra[@]}"} ${network[@]+"${network[@]}"} ${name[@]+"${name[@]}"} ${mounts[@]+"${mounts[@]}"} \
  --user "$(id -u):$(id -g)" \
  -e HOME=/tmp/home \
  -e CARGO_HOME=/cargo-cache \
  -v torclm-cargo-cache:/cargo-cache \
  -v "${root}:/work" \
  -w /work \
  "${image}" "$@"
