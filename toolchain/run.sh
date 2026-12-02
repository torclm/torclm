#!/usr/bin/env bash
# Run a command inside the TorcLM toolchain image with the repository mounted at /work.
#
#   toolchain/run.sh cargo xtask rules
#   toolchain/run.sh --gpu cargo oxide run ...        # needs the `full` image and an NVIDIA machine
#   toolchain/run.sh --gpu --no-network target/release/torclm-gpu-checks   # run built code with no network
#   toolchain/run.sh --gpu --profile nsys profile ...  # a profiler run (see below)
#   toolchain/run.sh --gpu --no-network --mount-ro /abs/dir target/release/torclm-gpu-checks --model-dir /abs/dir/x
#
# `--profile` adds the SYS_ADMIN capability, which Nsight Systems needs to collect GPU data. It
# widens what the container may do, so it is for profiler runs only, never for builds or checks.
#
# `--mount-ro <dir>` (repeatable) makes one more folder visible, read-only, at the same absolute
# path inside the container: for data the run reads, such as a model folder. The folder must be an
# existing absolute path without `:` or `,`, and never a home folder itself.
#
# Only the repository (and a cargo download cache volume) is mounted, plus what `--mount-ro` adds.
# Build with network, run without: `--no-network` is for running code, not for `cargo` fetches.
#
# TORCLM_TOOLCHAIN_IMAGE selects the image (default: torclm-toolchain:ci, or :full with --gpu).
set -euo pipefail

gpu=0
profile=0
network=()
mounts=()
while [[ "${1:-}" == --* ]]; do
  case "$1" in
    --gpu) gpu=1 ;;
    --profile) profile=1 ;;
    --no-network) network=(--network none) ;;
    --mount-ro)
      dir="${2:-}"
      if [[ "${dir}" != /* || "${dir}" == *[:,]* || ! -d "${dir}" || "${dir}" == "${HOME}" ]]; then
        echo "toolchain/run.sh: --mount-ro needs an existing absolute folder (no ':' or ','), not a home folder: '${dir}'" >&2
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
  echo "usage: toolchain/run.sh [--gpu [--profile]] [--no-network] [--mount-ro <dir>]... <command> [args...]" >&2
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
fi

# Run as the caller so files in the repository stay theirs; the cargo download cache is a
# named volume (the image's own CARGO_HOME holds only the pinned tools).
exec docker run --rm ${tty[@]+"${tty[@]}"} ${extra[@]+"${extra[@]}"} ${network[@]+"${network[@]}"} ${mounts[@]+"${mounts[@]}"} \
  --user "$(id -u):$(id -g)" \
  -e HOME=/tmp/home \
  -e CARGO_HOME=/cargo-cache \
  -v torclm-cargo-cache:/cargo-cache \
  -v "${root}:/work" \
  -w /work \
  "${image}" "$@"
