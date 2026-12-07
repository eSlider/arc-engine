# syntax=docker/dockerfile:1
#
# arc-engine build/run image.
#
#   base : ubuntu:26.04 (current ubuntu:latest, "resolute")
#   tools: Intel oneAPI 2026.2.1-990 (distro-independent apt repo)
#   gpu  : Ubuntu 26.04 universe packages — libze-intel-gpu1 26.05.37020.3
#          matches the host driver exactly; no Intel GPU apt repo / PPA needed.
#
# The engine is built with --spirv (JIT) so no ocloc/AOT target is required.
# libze_intel_gpu dlopens libigc.so.2 / libigdfcl.so.2 (IGC 2.x) for SPIR-V JIT;
# the 1.x packages do not satisfy it. Intel's docs call this "libigc2".

FROM ubuntu:26.04

ARG ONEAPI_PKG_VERSION=2026.2.1-990
ENV DEBIAN_FRONTEND=noninteractive

# Intel oneAPI apt repo (contains the whole toolkit under 'all main').
RUN apt-get update \
 && apt-get install -y --no-install-recommends ca-certificates curl gnupg \
 && curl -fsSL https://apt.repos.intel.com/intel-gpg-keys/GPG-PUB-KEY-INTEL-SW-PRODUCTS.PUB \
      | gpg --dearmor -o /usr/share/keyrings/oneapi.gpg \
 && echo "deb [signed-by=/usr/share/keyrings/oneapi.gpg] https://apt.repos.intel.com/oneapi all main" \
      > /etc/apt/sources.list.d/oneAPI.list \
 && apt-get update \
 && apt-get install -y --no-install-recommends \
      build-essential \
      "intel-oneapi-compiler-dpcpp-cpp-2026.2=${ONEAPI_PKG_VERSION}" \
      intel-oneapi-dnnl-devel intel-oneapi-mkl-devel \
      libze1 libze-intel-gpu1 libigc2 libigdfcl2 \
      python3 python3-jinja2 \
 && rm -rf /var/lib/apt/lists/*

# Ubuntu images already own UID/GID 1000 (the `ubuntu` user). Reuse that numeric
# identity so bind-mounted build output stays owned by the host user, and give it a
# writable HOME for the SPIR-V JIT cache.
RUN mkdir -p /src /models /build /home/app \
 && chown 1000:1000 /src /build /home/app

ENV HOME=/home/app
USER 1000:1000
WORKDIR /src
