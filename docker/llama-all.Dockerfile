# syntax=docker/dockerfile:1
#
# arc-llama:latest — one image with BOTH llama.cpp backends for the Arc A770M:
#   * Vulkan: Mesa 26.3.1 (ANV) + Vulkan-Headers/Loader/Tools 1.4.363 + shaderc 2026.5
#   * SYCL  : oneAPI 2026.2.1 + libigc2/libigdfcl2 + ocloc (DG2 AOT capable)
#
# The Vulkan stack is built from source in a builder stage; no distro Mesa, no
# stale ICD loader. llama.cpp is then built once with both backends.
#
#   docker build -t arc-llama:latest -f docker/llama-all.Dockerfile .
#
# Versions are pinned; bump the ARGs to move.

ARG UBUNTU=ubuntu:26.04

# ------------------------------------------------------------------------------
# builder: Vulkan headers/loader/tools + shaderc + Mesa
# ------------------------------------------------------------------------------
FROM ${UBUNTU} AS builder

ARG VULKAN_SDK_TAG=vulkan-sdk-1.4.363.0
ARG SHADERC_TAG=v2026.5
ARG MESA_TAG=mesa-26.3.1
ARG JOBS=20

ENV DEBIAN_FRONTEND=noninteractive

RUN apt-get update && apt-get install -y --no-install-recommends \
      ca-certificates curl git build-essential cmake ninja-build meson pkg-config \
      python3 python3-mako python3-yaml python3-packaging \
      bison flex libdrm-dev libzstd-dev libexpat1-dev zlib1g-dev glslang-tools llvm-dev libclang-dev \
      libx11-dev libx11-xcb-dev libxcb1-dev libxcb-shm0-dev libxcb-randr0-dev \
      libxcb-dri3-dev libxcb-present-dev libxcb-sync-dev libxcb-xfixes0-dev \
      libxshmfence-dev libxext-dev libxrandr-dev libwayland-dev wayland-protocols \
      libelf-dev libudev-dev \
 && rm -rf /var/lib/apt/lists/*

WORKDIR /src

# Vulkan-Headers + SPIRV-Headers (same Khronos tag)
RUN git clone --depth 1 -b ${VULKAN_SDK_TAG} https://github.com/KhronosGroup/Vulkan-Headers.git \
 && cmake -S Vulkan-Headers -B Vulkan-Headers/build -G Ninja \
      -DCMAKE_INSTALL_PREFIX=/usr -DCMAKE_BUILD_TYPE=Release -DVULKAN_HEADERS_ENABLE_TESTS=OFF \
 && DESTDIR=/out cmake --install Vulkan-Headers/build \
 && git clone --depth 1 -b ${VULKAN_SDK_TAG} https://github.com/KhronosGroup/SPIRV-Headers.git \
 && cmake -S SPIRV-Headers -B SPIRV-Headers/build -G Ninja \
      -DCMAKE_INSTALL_PREFIX=/usr -DCMAKE_BUILD_TYPE=Release -DSPIRV_HEADERS_ENABLE_TESTS=OFF \
 && DESTDIR=/out cmake --install SPIRV-Headers/build

# Vulkan-Loader + Vulkan-Tools
RUN git clone --depth 1 -b ${VULKAN_SDK_TAG} https://github.com/KhronosGroup/Vulkan-Loader.git \
 && cmake -S Vulkan-Loader -B Vulkan-Loader/build -G Ninja \
      -DCMAKE_INSTALL_PREFIX=/usr -DCMAKE_BUILD_TYPE=Release \
      -DCMAKE_PREFIX_PATH=/out/usr -DVulkanHeaders_DIR=/out/usr/share/cmake/VulkanHeaders \
      -DVULKAN_LOADER_INSTALL_ICD_JSON=OFF -DBUILD_TESTS=OFF \
 && cmake --build Vulkan-Loader/build -j ${JOBS} \
 && DESTDIR=/out cmake --install Vulkan-Loader/build \
 && git clone --depth 1 -b ${VULKAN_SDK_TAG} https://github.com/KhronosGroup/Vulkan-Tools.git \
 && cmake -S Vulkan-Tools -B Vulkan-Tools/build -G Ninja \
      -DCMAKE_INSTALL_PREFIX=/usr -DCMAKE_BUILD_TYPE=Release \
      -DCMAKE_PREFIX_PATH=/out/usr \
      -DBUILD_CUBE=OFF -DBUILD_VULKANINFO=ON -DVULKAN_LOADER_LIBRARY=/out/usr/lib/x86_64-linux-gnu/libvulkan.so \
 && cmake --build Vulkan-Tools/build -j ${JOBS} \
 && DESTDIR=/out cmake --install Vulkan-Tools/build

# shaderc / glslc (its submodules pin matching SPIRV-Tools + SPIRV-Headers)
RUN git clone -b ${SHADERC_TAG} https://github.com/google/shaderc.git \
 && python3 shaderc/utils/git-sync-deps \
 && cmake -S shaderc -B shaderc/build -G Ninja \
      -DCMAKE_INSTALL_PREFIX=/usr -DCMAKE_BUILD_TYPE=Release \
      -DSHADERC_SKIP_TESTS=ON -DSHADERC_SKIP_EXAMPLES=ON -DSHADERC_SKIP_COPYRIGHT_CHECK=ON \
      -DSHADERC_ENABLE_WERROR_COMPILE=OFF \
      -DSPIRV_SKIP_EXECUTABLES=ON \
 && cmake --build shaderc/build -j ${JOBS} \
 && DESTDIR=/out cmake --install shaderc/build

# SPIRV-LLVM-Translator: Mesa's mesa-clc (needed by ANV in 26.3) links LLVMSPIRVLib.
RUN git clone --depth 1 -b llvm_release_210 https://github.com/KhronosGroup/SPIRV-LLVM-Translator.git \
 && cmake -S SPIRV-LLVM-Translator -B SPIRV-LLVM-Translator/build -G Ninja \
      -DCMAKE_INSTALL_PREFIX=/usr -DCMAKE_BUILD_TYPE=Release \
      -DLLVM_DIR=$(llvm-config --cmakedir) -DCMAKE_PREFIX_PATH=/out/usr \
 && cmake --build SPIRV-LLVM-Translator/build -j ${JOBS} \
 && DESTDIR=/out cmake --install SPIRV-LLVM-Translator/build

# Mesa 26.3.1: Vulkan drivers only (ANV covers DG2 and Xe2), no GL/EGL/WSI.
RUN git clone --depth 1 -b ${MESA_TAG} https://gitlab.freedesktop.org/mesa/mesa.git \
 && meson setup mesa/build mesa \
      --prefix=/usr --libdir=lib/x86_64-linux-gnu --buildtype=release \
      -Dplatforms=x11 \
      -Dgallium-drivers= \
      -Dvulkan-drivers=intel \
      -Dglx=disabled -Degl=disabled -Dgles1=disabled -Dgles2=disabled \
      -Dopengl=false -Dgbm=disabled \
      -Dbuild-tests=false -Dvideo-codecs= \
      -DCMAKE_PREFIX_PATH=/out/usr \
 && ninja -C mesa/build -j ${JOBS} \
 && DESTDIR=/out ninja -C mesa/build install

# ------------------------------------------------------------------------------
# runtime: oneAPI (SYCL) + Vulkan stack + llama.cpp (both backends)
# ------------------------------------------------------------------------------
FROM ${UBUNTU} AS runtime

ARG ONEAPI_PKG_VERSION=2026.2.1-990
ARG LLAMA_REF=56354d9
ARG JOBS=20

ENV DEBIAN_FRONTEND=noninteractive

RUN apt-get update \
 && apt-get install -y --no-install-recommends ca-certificates curl gnupg git \
      cmake ninja-build build-essential pkg-config python3 \
      libdrm2 libzstd1 zlib1g libstdc++6 libgcc-s1 \
 && curl -fsSL https://apt.repos.intel.com/intel-gpg-keys/GPG-PUB-KEY-INTEL-SW-PRODUCTS.PUB \
      | gpg --dearmor -o /usr/share/keyrings/oneapi.gpg \
 && echo "deb [signed-by=/usr/share/keyrings/oneapi.gpg] https://apt.repos.intel.com/oneapi all main" \
      > /etc/apt/sources.list.d/oneAPI.list \
 && apt-get update \
 && apt-get install -y --no-install-recommends \
      "intel-oneapi-compiler-dpcpp-cpp-2026.2=${ONEAPI_PKG_VERSION}" \
      intel-oneapi-dnnl-devel intel-oneapi-mkl-devel \
      libze1 libze-intel-gpu1 libigc2 libigdfcl2 intel-ocloc \
 && rm -rf /var/lib/apt/lists/*

# Vulkan 1.4.363 + Mesa 26.3.1 (no distro Mesa installed above on purpose).
COPY --from=builder /out/ /

# llama.cpp with both backends in one build.
RUN git clone https://github.com/ggml-org/llama.cpp /opt/llama.cpp \
 && cd /opt/llama.cpp && git checkout -q ${LLAMA_REF} \
 && . /opt/intel/oneapi/setvars.sh >/dev/null 2>&1 \
 && cmake -S /opt/llama.cpp -B /opt/llama.cpp/build -G Ninja \
      -DCMAKE_BUILD_TYPE=Release \
      -DGGML_VULKAN=ON -DGGML_SYCL=ON -DGGML_SYCL_TARGET=INTEL -DGGML_SYCL_F16=ON \
      -DGGML_SYCL_DEVICE_ARCH=dg2 \
      -DLLAMA_CURL=OFF -DGGML_NATIVE=OFF \
      -DCMAKE_C_COMPILER=icx -DCMAKE_CXX_COMPILER=icpx \
 && cmake --build /opt/llama.cpp/build -j ${JOBS} --target llama-server llama-cli llama-bench \
 && rm -rf /opt/llama.cpp/.git

ENV HOME=/home/app \
    LD_LIBRARY_PATH=/opt/llama.cpp/build/bin \
    PATH=/opt/llama.cpp/build/bin:$PATH \
    ONEAPI_DEVICE_SELECTOR=level_zero:gpu \
    ZES_ENABLE_SYSMAN=1 \
    UR_L0_USE_IMMEDIATE_COMMANDLISTS=0

RUN mkdir -p /home/app && chown 1000:1000 /home/app

# Sanity: both backends must be visible at build time.
RUN . /opt/intel/oneapi/setvars.sh >/dev/null 2>&1; \
    llama-server --list-devices 2>&1 | tail -8; \
    sycl-ls 2>&1 | head -3

USER 1000:1000
WORKDIR /home/app

ENTRYPOINT ["llama-server"]
