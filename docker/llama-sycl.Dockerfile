# llama.cpp SYCL build/run image for Intel Arc / DG2 (A770M).
#
#   base : ubuntu:26.04 (resolute)
#   tools: Intel oneAPI 2026.2.1-990 (apt.repos.intel.com)
#   gpu  : Ubuntu 26.04 universe — libze-intel-gpu1 26.05.37020.3 + libigc2/libigdfcl2
#          (libze_intel_gpu dlopens libigc.so.2 for SPIR-V JIT; the 1.x IGC does not work)
#
# llama.cpp is built JIT (spir64), so the same image runs on DG2 and Xe2.

FROM ubuntu:26.04

ARG ONEAPI_PKG_VERSION=2026.2.1-990
ENV DEBIAN_FRONTEND=noninteractive

RUN apt-get update \
 && apt-get install -y --no-install-recommends ca-certificates curl gnupg git \
      cmake ninja-build build-essential pkg-config python3 python3-jinja2 \
 && curl -fsSL https://apt.repos.intel.com/intel-gpg-keys/GPG-PUB-KEY-INTEL-SW-PRODUCTS.PUB \
      | gpg --dearmor -o /usr/share/keyrings/oneapi.gpg \
 && echo "deb [signed-by=/usr/share/keyrings/oneapi.gpg] https://apt.repos.intel.com/oneapi all main" \
      > /etc/apt/sources.list.d/oneAPI.list \
 && apt-get update \
 && apt-get install -y --no-install-recommends \
      "intel-oneapi-compiler-dpcpp-cpp-2026.2=${ONEAPI_PKG_VERSION}" \
      intel-oneapi-dnnl-devel \
      intel-oneapi-mkl-devel \
      intel-ocloc \
      mesa-vulkan-drivers libvulkan1 vulkan-tools libvulkan-dev glslc spirv-headers \
      libze1 libze-intel-gpu1 libigc2 libigdfcl2 \
 && rm -rf /var/lib/apt/lists/*

# Ubuntu images own UID/GID 1000; reuse it so bind-mounted build output stays host-owned.
RUN mkdir -p /src /home/app && chown 1000:1000 /src /home/app

ENV HOME=/home/app
USER 1000:1000
WORKDIR /src
