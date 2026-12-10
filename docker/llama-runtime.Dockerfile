# Runtime image for llama-server (Vulkan) — no toolchain, no oneAPI, no host
# build dir. Copy a finished build's bin/ next to this file and build:
#
#   scripts/package-image.sh            # builds arc-llama:<stack>-<sha>
#
# Only the Vulkan runtime is needed: the shaders are compiled into the binary
# at build time, so glslc, oneAPI and Level Zero are all absent here. Mesa's
# ANV driver is what exposes KHR_coopmat on DG2; do not pin it back to an
# older release or the coopmat path silently disappears (logs "matrix cores:
# none" instead of "KHR_coopmat").
FROM ubuntu:26.04

ENV DEBIAN_FRONTEND=noninteractive \
    LD_LIBRARY_PATH=/llama/bin

RUN apt-get update \
 && apt-get install -y --no-install-recommends \
      libvulkan1 mesa-vulkan-drivers libgomp1 ca-certificates curl vulkan-tools \
 && rm -rf /var/lib/apt/lists/*

COPY bin/ /llama/bin/
COPY llama-runtime-entrypoint.sh /usr/local/bin/llama-entrypoint

RUN chmod +x /llama/bin/* /usr/local/bin/llama-entrypoint

WORKDIR /llama
ENTRYPOINT ["/usr/local/bin/llama-entrypoint"]
CMD ["--help"]
