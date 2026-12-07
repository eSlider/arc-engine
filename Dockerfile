# Runtime image for ghcr.io/eslider/arc-engine
#
# Expects a packed tree at /opt/arc-engine (bin/, lib/) produced by
# scripts/package-release.sh and staged into docker/rootfs/ by CI
# (or locally: scripts/docker-stage.sh).
#
# Base matches GitHub Actions ubuntu-latest (24.04 / glibc 2.39). Bookworm's
# glibc 2.36 cannot load the CI-built binary (needs GLIBC_2.38 + GLIBCXX_3.4.32).
# Alpine/musl cannot load oneAPI SYCL .so files either.

FROM ubuntu:24.04

RUN apt-get update \
  && DEBIAN_FRONTEND=noninteractive apt-get install -y --no-install-recommends \
       ca-certificates curl \
  && rm -rf /var/lib/apt/lists/*

COPY docker/rootfs/opt/arc-engine /opt/arc-engine
COPY docker/entrypoint.sh /usr/local/bin/arc-engine-entry
RUN chmod 755 /usr/local/bin/arc-engine-entry \
  && chmod 755 /opt/arc-engine/bin/b70_engine \
  && if [ -f /opt/arc-engine/bin/arc-engine ]; then chmod 755 /opt/arc-engine/bin/arc-engine; fi \
  && mkdir -p /models

ENV ARC_ENGINE_ROOT=/opt/arc-engine \
    ARC_ENGINE_MODELS_DIR=/models \
    LD_LIBRARY_PATH=/opt/arc-engine/lib \
    PATH=/opt/arc-engine/bin:/usr/local/sbin:/usr/local/bin:/usr/sbin:/usr/bin:/sbin:/bin

VOLUME ["/models"]
WORKDIR /models
ENTRYPOINT ["/usr/local/bin/arc-engine-entry"]
# Default: download a small GGUF if needed and --serve
CMD []
