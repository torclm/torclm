#!/usr/bin/env bash
# Run a command inside the TorcLM toolchain image with the repository mounted at /work.
#
#   toolchain/run.sh cargo xtask rules
#   toolchain/run.sh --gpu cargo oxide run ...        # needs the `full` image and an NVIDIA machine
#
# TORCLM_TOOLCHAIN_IMAGE selects the image (default: torclm-toolchain:ci, or :full with --gpu).
set -euo pipefail

gpu=0
if [[ "${1:-}" == "--gpu" ]]; then
  gpu=1
  shift
fi
if [[ $# -eq 0 ]]; then
  echo "usage: toolchain/run.sh [--gpu] <command> [args...]" >&2
  exit 2
fi

root="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
if ((gpu)); then
  image="${TORCLM_TOOLCHAIN_IMAGE:-torclm-toolchain:full}"
  extra=(--gpus all --cap-add SYS_ADMIN)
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
exec docker run --rm ${tty[@]+"${tty[@]}"} ${extra[@]+"${extra[@]}"} \
  --user "$(id -u):$(id -g)" \
  -e HOME=/tmp/home \
  -e CARGO_HOME=/cargo-cache \
  -v torclm-cargo-cache:/cargo-cache \
  -v "${root}:/work" \
  -w /work \
  "${image}" "$@"
