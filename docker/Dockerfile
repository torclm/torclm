# The TorcLM image, built from a published release archive, never from source.
#
# The build context is a folder that holds the archive, torclm-<version>-aarch64-linux-sm_121a.tar.gz,
# and nothing else is read from it. The archive's SHA-256 is checked again here, so the image can
# only be built from the archive that was checked against the release's SHA256SUMS:
#
#   docker build -f docker/Dockerfile \
#     --build-arg FLAVOUR=distroless \
#     --build-arg VERSION=0.1.0 \
#     --build-arg ARCHIVE_SHA256=<sha256 from SHA256SUMS> \
#     --build-arg REVISION=<the release tag's commit> \
#     <folder holding the archive>
#
# FLAVOUR picks the base: `distroless` (gcr.io/distroless/cc-debian13, no shell, the default) or
# `ubuntu24.04` (Ubuntu 24.04, with a shell). Both run as uid 65532 and hold the binary only: no
# CUDA toolkit, since the binary loads libcuda.so.1 from the host driver at run time, through the
# NVIDIA Container Toolkit (`docker run --gpus all`). Nothing is downloaded but the two base
# images, each pinned by digest (the multi-architecture index). The bases are ARGs used in
# `FROM ${...}`, which Dependabot's docker updater does not follow: their digests are bumped by hand.

ARG DISTROLESS_IMAGE=gcr.io/distroless/cc-debian13:nonroot@sha256:46bae1955087b0be4992274c775bbc94896c664fad4a45c0ab0cbbb6d4cf47ea
ARG UBUNTU_IMAGE=ubuntu:24.04@sha256:168a88cc61bdd95c8f871e3903d4e0a525e340c2b28a70dadd6d1503ecc7c391
ARG FLAVOUR=distroless
# hadolint's DL3006 (untagged image) is ignored on each FROM below: the images come from the ARGs
# above, pinned by digest, or from a stage of this file.

# Check the archive and lay its files out as they sit in the image.
# hadolint ignore=DL3006
FROM ${UBUNTU_IMAGE} AS unpack
ARG VERSION
ARG ARCHIVE_SHA256
COPY torclm-${VERSION}-aarch64-linux-sm_121a.tar.gz /tmp/archive.tar.gz
SHELL ["/bin/bash", "-o", "pipefail", "-c"]
RUN test -n "${VERSION}" && test -n "${ARCHIVE_SHA256}" \
 && echo "${ARCHIVE_SHA256}  /tmp/archive.tar.gz" | sha256sum --strict -c - \
 && mkdir -p /tmp/archive /out/usr/local/bin /out/usr/share/doc/torclm \
 && tar -xzf /tmp/archive.tar.gz -C /tmp/archive \
 && src="/tmp/archive/torclm-${VERSION}-aarch64-linux-sm_121a" \
 && install -m 0755 "${src}/torclm" /out/usr/local/bin/torclm \
 && install -m 0644 "${src}/LICENSE" "${src}/NOTICE" "${src}/THIRD-PARTY-LICENSES.html" /out/usr/share/doc/torclm/

# hadolint ignore=DL3006
FROM ${DISTROLESS_IMAGE} AS distroless

# hadolint ignore=DL3006
FROM ${UBUNTU_IMAGE} AS ubuntu24.04
# The same user as distroless's `nonroot`, so a mounted cache reads the same way on both flavours.
RUN groupadd --gid 65532 nonroot \
 && useradd --uid 65532 --gid 65532 --create-home --home-dir /home/nonroot --shell /bin/bash nonroot
# The base has no CA certificates, and the hub client (rustls) reads the system's: take the bundle
# of the pinned distroless base, so both flavours trust the same roots, with no package download.
COPY --from=distroless /etc/ssl/certs/ca-certificates.crt /etc/ssl/certs/ca-certificates.crt

# The flavour's stage above.
# hadolint ignore=DL3006
FROM ${FLAVOUR}
ARG VERSION
ARG REVISION
COPY --from=unpack /out/ /
USER 65532:65532
WORKDIR /home/nonroot
LABEL org.opencontainers.image.title="TorcLM" \
      org.opencontainers.image.description="Rust and CUDA LLM inference engine for DGX Spark (GB10, sm_121a)" \
      org.opencontainers.image.source="https://github.com/torclm/torclm" \
      org.opencontainers.image.url="https://torclm.dev" \
      org.opencontainers.image.licenses="Apache-2.0" \
      org.opencontainers.image.version="${VERSION}" \
      org.opencontainers.image.revision="${REVISION}"
ENTRYPOINT ["torclm"]
