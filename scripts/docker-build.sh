#!/usr/bin/env bash
# docker-build.sh — build b70_engine (SPIR-V/JIT) entirely inside Docker.
#
# The host is only used for the git checkout and as the build output directory
# (build-spirv/, gitignored). Toolchain, oneAPI 2026.2 and the GPU userspace all
# come from the image.
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
IMAGE="${ARC_IMAGE:-arc-engine:oneapi2026.2}"
MODELS_DIR="${ARC_MODELS_DIR:-/media/ano/3TB/ai/models}"
JOBS="${B70_LINK_JOBS:-$(nproc)}"

# Keep the system disk (docker root) from filling up: image + layers need ~12 GiB.
avail_gib=$(df -Pk /var/lib/docker 2>/dev/null | awk 'NR==2 {print int($4/1048576)}')
if [ -n "${avail_gib:-}" ] && [ "$avail_gib" -lt 12 ]; then
  echo "docker-build: only ${avail_gib} GiB free on the docker root; need >=12 GiB." >&2
  echo "              free space or run: docker builder prune -f" >&2
  exit 3
fi

if ! docker image inspect "$IMAGE" >/dev/null 2>&1; then
  echo "==> building image $IMAGE (ubuntu:26.04 + oneAPI 2026.2.1)"
  docker build -t "$IMAGE" -f "$ROOT/docker/Dockerfile" "$ROOT"
fi

DEV=()
if [ -d /dev/dri ]; then
  DEV+=(--device /dev/dri)
  gid=$(getent group render | cut -d: -f3 || true)
  [ -n "$gid" ] && DEV+=(--group-add "$gid")
  gid=$(getent group video | cut -d: -f3 || true)
  [ -n "$gid" ] && DEV+=(--group-add "$gid")
fi

echo "==> compiling build-spirv/b70_engine (jobs=$JOBS, image=$IMAGE)"
exec docker run --rm \
  "${DEV[@]}" \
  -v "$ROOT":/src \
  -v "$MODELS_DIR":/models:ro \
  -e B70_LINK_JOBS="$JOBS" \
  -e B70_DEVICE_NAME=A770M \
  -e ONEAPI_DEVICE_SELECTOR=level_zero:gpu \
  "$IMAGE" \
  bash -lc 'source /opt/intel/oneapi/setvars.sh >/dev/null 2>&1 && exec scripts/build.sh --spirv --out build-spirv/b70_engine'
