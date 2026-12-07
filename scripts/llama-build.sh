#!/usr/bin/env bash
# llama-build.sh — clone/update llama.cpp and build it with the SYCL backend
# inside Docker (JIT SPIR-V, runs on DG2 A770M and Xe2).
#
#   scripts/llama-build.sh              # clone/update + build
#   LLAMA_REF=master scripts/llama-build.sh
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
IMAGE="${LLAMA_IMAGE:-llama-sycl:oneapi2026.2}"
SRC="${LLAMA_SRC:-/media/ano/3TB/ai/src/llama.cpp}"
REF="${LLAMA_REF:-master}"
JOBS="${LLAMA_JOBS:-$(nproc)}"
AOT="${LLAMA_AOT:-}"                 # e.g. dg2 or bmg-g21; empty = JIT spir64
VULKAN="${LLAMA_VULKAN:-0}"          # 1 = build the Vulkan backend instead of SYCL
BUILD_DIR="${LLAMA_BUILD_DIR:-$SRC/build$([ -n "$AOT" ] && echo "-$AOT")$([ "$VULKAN" = 1 ] && echo "-vk")}"

if [ ! -d "$SRC/.git" ]; then
  echo "==> cloning llama.cpp into $SRC"
  mkdir -p "$(dirname "$SRC")"
  git clone --depth 1 --branch "$REF" https://github.com/ggml-org/llama.cpp "$SRC"
else
  echo "==> updating $SRC ($REF)"
  git -C "$SRC" fetch --depth 1 origin "$REF"
  git -C "$SRC" checkout -q FETCH_HEAD
fi

echo "==> llama.cpp $(git -C "$SRC" rev-parse --short HEAD)"

if ! docker image inspect "$IMAGE" >/dev/null 2>&1; then
  echo "==> building image $IMAGE"
  docker build -t "$IMAGE" -f "$ROOT/docker/llama-sycl.Dockerfile" "$ROOT"
fi

DEV=()
if [ -d /dev/dri ]; then
  DEV+=(--device /dev/dri)
  gid=$(getent group render | cut -d: -f3 || true)
  [ -n "$gid" ] && DEV+=(--group-add "$gid")
  gid=$(getent group video | cut -d: -f3 || true)
  [ -n "$gid" ] && DEV+=(--group-add "$gid")
fi

echo "==> configuring + building llama.cpp (jobs=$JOBS, aot=${AOT:-jit})"
AOT_FLAGS=""
[ -n "$AOT" ] && AOT_FLAGS="-DGGML_SYCL_DEVICE_ARCH=$AOT"
if [ "$VULKAN" = 1 ]; then
  BACKEND_FLAGS="-DGGML_VULKAN=ON -DGGML_SYCL=OFF"
  COMPILER_FLAGS="-DCMAKE_C_COMPILER=icx -DCMAKE_CXX_COMPILER=icpx"
else
  BACKEND_FLAGS="-DGGML_SYCL=ON -DGGML_SYCL_TARGET=INTEL -DGGML_SYCL_F16=ON $AOT_FLAGS"
  COMPILER_FLAGS="-DCMAKE_C_COMPILER=icx -DCMAKE_CXX_COMPILER=icpx"
fi

docker run --rm \
  "${DEV[@]}" \
  -v "$SRC":/llama \
  -e B70_DEVICE_NAME=A770M \
  -e ONEAPI_DEVICE_SELECTOR=level_zero:gpu \
  "$IMAGE" \
  bash -lc "source /opt/intel/oneapi/setvars.sh >/dev/null 2>&1
    cmake -S /llama -B /llama/$(basename "$BUILD_DIR") -G Ninja \
      -DCMAKE_BUILD_TYPE=Release \
      $BACKEND_FLAGS \
      -DLLAMA_CURL=OFF -DGGML_NATIVE=OFF \
      $COMPILER_FLAGS
    cmake --build /llama/$(basename "$BUILD_DIR") -j $JOBS"

ls -lh "$BUILD_DIR/bin/" 2>/dev/null | sed -n '1,12p' || true
