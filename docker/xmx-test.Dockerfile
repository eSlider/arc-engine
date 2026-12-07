# Minimal XMX test image: oneAPI runtime + IGC 2.x + L0, one DPAS bench binary.
# Built on the ops host (no compiler needed there; the binary is compiled here).
FROM ubuntu:26.04
ARG ONEAPI_PKG_VERSION=2026.2.1-990
ENV DEBIAN_FRONTEND=noninteractive
RUN apt-get update \
 && apt-get install -y --no-install-recommends ca-certificates curl gnupg \
 && curl -fsSL https://apt.repos.intel.com/intel-gpg-keys/GPG-PUB-KEY-INTEL-SW-PRODUCTS.PUB \
      | gpg --dearmor -o /usr/share/keyrings/oneapi.gpg \
 && echo "deb [signed-by=/usr/share/keyrings/oneapi.gpg] https://apt.repos.intel.com/oneapi all main" \
      > /etc/apt/sources.list.d/oneAPI.list \
 && apt-get update \
 && apt-get install -y --no-install-recommends \
      "intel-oneapi-compiler-dpcpp-cpp-runtime-2026.2=${ONEAPI_PKG_VERSION}" \
      libze1 libze-intel-gpu1 libigc2 libigdfcl2 libstdc++6 \
 && rm -rf /var/lib/apt/lists/*
COPY xmx_test /usr/local/bin/xmx_test
ENTRYPOINT ["/usr/local/bin/xmx_test"]
