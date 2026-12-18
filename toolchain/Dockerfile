# TorcLM toolchain: CUDA 13.5, Rust 1.99.1, LLVM 21.1.8, cargo-oxide, pinned.
#
#   docker build --target ci   -t torclm-toolchain:ci   toolchain/   # fmt, clippy, tests, deny, kernel compile
#   docker build --target full -t torclm-toolchain:full toolchain/   # ci + Nsight Systems, compute-sanitizer, cargo-about (GPU machine, releases)
#
# Downloads outside apt are pinned and checked by SHA-256; apt packages come from signed repositories,
# the CUDA ones at pinned versions. Nothing unchecked is piped to a shell.
# Every RUN stops at the first failure (pipefail, errexit).
# The image is linux/arm64 only (the LLVM, rustup, cargo-deny and cargo-about downloads are aarch64 builds).
# Base: ubuntu:24.04 (multi-arch index, pinned by digest) plus the few CUDA 13.5 packages the
# compile needs, from NVIDIA's apt repository (its signing keyring is pinned and checked below).
ARG BASE=ubuntu@sha256:261d8cb462e9e7dba34577fd5e443220b1d9cc650157958bbab4523a5c5124e2

FROM ${BASE} AS ci
SHELL ["/bin/bash", "-euo", "pipefail", "-c"]
ARG DEBIAN_FRONTEND=noninteractive

# Build essentials; libclang comes from the LLVM release below, not from apt.
RUN apt-get update \
    && apt-get install -y --no-install-recommends ca-certificates curl git build-essential pkg-config xz-utils \
    && rm -rf /var/lib/apt/lists/*

# CUDA 13.5.0 compile pieces: nvcc (ptxas, libNVVM, libdevice), nvJitLink, driver and runtime headers,
# cuRAND headers (cuda-bindings parses them; nothing links cuRAND at run time).
ARG CUDA_KEYRING_SHA256=6ea7d2737648936820e85677177957a0f6521b840d98eb0bbae0a4f003fa7249
RUN curl -fsSL --retry 3 -o /tmp/cuda-keyring.deb \
         https://developer.download.nvidia.com/compute/cuda/repos/ubuntu2404/sbsa/cuda-keyring_1.1-1_all.deb \
    && echo "${CUDA_KEYRING_SHA256}  /tmp/cuda-keyring.deb" | sha256sum -c - \
    && dpkg -i /tmp/cuda-keyring.deb && rm /tmp/cuda-keyring.deb \
    && apt-get update \
    && apt-get install -y --no-install-recommends cuda-nvcc-13-5=13.5.37-1 cuda-cudart-dev-13-5=13.5.37-1 \
         cuda-driver-dev-13-5=13.5.37-1 libnvjitlink-13-5=13.5.37-1 libcurand-dev-13-5=10.4.5.25-1 \
    && rm -rf /var/lib/apt/lists/*

# LLVM 21.1.8 release: `llc` (the NVPTX backend cuda-oxide uses), libclang (bindgen) and its headers.
ARG LLVM_URL=https://github.com/llvm/llvm-project/releases/download/llvmorg-21.1.8/LLVM-21.1.8-Linux-ARM64.tar.xz
ARG LLVM_SHA256=65ce0b329514e5643407db2d02a5bd34bf33d159055dafa82825c8385bd01993
RUN curl -fsSL --retry 3 -o /tmp/llvm.tar.xz "${LLVM_URL}" \
    && echo "${LLVM_SHA256}  /tmp/llvm.tar.xz" | sha256sum -c - \
    && mkdir -p /opt/llvm-21 \
    && tar -xJf /tmp/llvm.tar.xz -C /opt/llvm-21 --strip-components=1 \
         --wildcards 'LLVM-21.1.8-Linux-ARM64/bin/llc' 'LLVM-21.1.8-Linux-ARM64/lib/libclang.so*' 'LLVM-21.1.8-Linux-ARM64/lib/clang' \
    && rm /tmp/llvm.tar.xz \
    && /opt/llvm-21/bin/llc --version | head -3

# Rust 1.99.1: rustup-init pinned (rustup 1.29.0, aarch64 GNU/Linux) and checked.
ENV RUSTUP_HOME=/opt/rustup CARGO_HOME=/opt/cargo RUSTUP_TOOLCHAIN=1.99.1 \
    PATH=/opt/cargo/bin:/usr/local/cuda/bin:$PATH
ARG RUSTUP_VERSION=1.29.0
ARG RUSTUP_SHA256=9732d6c5e2a098d3521fca8145d826ae0aaa067ef2385ead08e6feac88fa5792
RUN curl -fsSL --retry 3 -o /tmp/rustup-init \
         "https://static.rust-lang.org/rustup/archive/${RUSTUP_VERSION}/aarch64-unknown-linux-gnu/rustup-init" \
    && echo "${RUSTUP_SHA256}  /tmp/rustup-init" | sha256sum -c - \
    && chmod +x /tmp/rustup-init \
    && /tmp/rustup-init -y --no-modify-path --profile minimal --default-toolchain 1.99.1 \
    && rm /tmp/rustup-init \
    && rustup component add rust-src rustc-dev llvm-tools clippy rustfmt --toolchain 1.99.1

# cargo-oxide at the pinned cuda-rust revision (cuda-oxide v0.5.0).
ARG CUDA_RUST_REV=32b93c104dc6e6445a9884f8e16f4862f2da951f
RUN cargo install --locked --git https://github.com/NVIDIA/cuda-rust.git --rev "${CUDA_RUST_REV}" cargo-oxide \
    && rm -rf /opt/cargo/registry /opt/cargo/git

# cargo-deny 0.22.2: official release binary (aarch64 musl), checked.
ARG DENY_VERSION=0.22.2
ARG DENY_SHA256=e35a08517fd126a360361b316af76fbbbb55e608ce765010a9b5a537851b80fd
RUN curl -fsSL --retry 3 -o /tmp/deny.tar.gz \
         "https://github.com/EmbarkStudios/cargo-deny/releases/download/${DENY_VERSION}/cargo-deny-${DENY_VERSION}-aarch64-unknown-linux-musl.tar.gz" \
    && echo "${DENY_SHA256}  /tmp/deny.tar.gz" | sha256sum -c - \
    && tar -xzf /tmp/deny.tar.gz -C /tmp \
    && install -m 0755 "/tmp/cargo-deny-${DENY_VERSION}-aarch64-unknown-linux-musl/cargo-deny" /opt/cargo/bin/cargo-deny \
    && rm -rf /tmp/deny.tar.gz "/tmp/cargo-deny-${DENY_VERSION}-aarch64-unknown-linux-musl" \
    && cargo-deny --version

# Writable places for a non-root caller (toolchain/run.sh): cargo's download cache and a home.
RUN mkdir -m 1777 /cargo-cache /tmp/home

# cuda-oxide wants libNVVM and nvJitLink as exact files (it fingerprints them for --materialize-cubin);
# bindgen finds clang's headers through the explicit include path (no clang binary is shipped).
ENV CUDA_TOOLKIT_PATH=/usr/local/cuda \
    LIBNVVM_PATH=/usr/local/cuda/nvvm/lib64/libnvvm.so.4 \
    LIBNVJITLINK_PATH=/usr/local/cuda/lib64/libnvJitLink.so.13 \
    CUDA_OXIDE_LLC=/opt/llvm-21/bin/llc \
    LIBCLANG_PATH=/opt/llvm-21/lib \
    BINDGEN_EXTRA_CLANG_ARGS="-isystem /opt/llvm-21/lib/clang/21/include"
WORKDIR /work

# The GPU machine adds the timeline profiler, compute-sanitizer (memcheck, racecheck, synccheck
# of kernels with shared memory or cp.async), rust-analyzer, cargo-about for
# a release's third-party licence notices, and cuobjdump; CI does not need them.
FROM ci AS full
RUN apt-get update \
    && apt-get install -y --no-install-recommends cuda-nsight-systems-13-5=13.5.0-1 \
         cuda-sanitizer-13-5=13.5.25-1 \
    && rm -rf /var/lib/apt/lists/* \
    && rustup component add rust-analyzer --toolchain 1.99.1

# cargo-about 0.9.3: official release binary (aarch64 musl), checked. It writes
# THIRD-PARTY-LICENSES.html for a release archive (about.toml, about.hbs).
ARG ABOUT_VERSION=0.9.3
ARG ABOUT_SHA256=eb4d9ff6ebd2518152a8308729431a04b3836e71d2bd5ead7aea69f91a71162e
RUN curl -fsSL --retry 3 -o /tmp/about.tar.gz \
         "https://github.com/EmbarkStudios/cargo-about/releases/download/${ABOUT_VERSION}/cargo-about-${ABOUT_VERSION}-aarch64-unknown-linux-musl.tar.gz" \
    && echo "${ABOUT_SHA256}  /tmp/about.tar.gz" | sha256sum -c - \
    && tar -xzf /tmp/about.tar.gz -C /tmp \
    && install -m 0755 "/tmp/cargo-about-${ABOUT_VERSION}-aarch64-unknown-linux-musl/cargo-about" /opt/cargo/bin/cargo-about \
    && rm -rf /tmp/about.tar.gz "/tmp/cargo-about-${ABOUT_VERSION}-aarch64-unknown-linux-musl" \
    && cargo-about --version

# cuobjdump (and nvdisasm, which it runs for `-sass`), for the SASS gate of programmatic dependent
# launch (0.5.0): `cargo xtask gpu-checks` lists the SASS of the built cubins and checks what each
# PDL kernel does before its wait.
RUN apt-get update \
    && apt-get install -y --no-install-recommends cuda-cuobjdump-13-5=13.5.37-1 \
         cuda-nvdisasm-13-5=13.5.37-1 \
    && rm -rf /var/lib/apt/lists/*
