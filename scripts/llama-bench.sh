#!/usr/bin/env bash
# Run llama-bench with exclusive use of the dGPU.
#
# Rule: one serving slot and no parallel GPU work. The 128K server holds ~14 GiB
# of the 16 GiB card, so a benchmark that runs beside it competes for VRAM (and
# has silently produced both inflated timings and a hung test-backend-ops run).
# This wrapper stops the serve stack, runs the bench, then restores the server.
#
# usage: scripts/llama-bench.sh [--no-restore] -- <llama-bench args...>
set -euo pipefail

ROOT="$(cd "$(dirname "$0")/.." && pwd)"
RESTORE=1
if [ "${1:-}" = "--no-restore" ]; then RESTORE=0; shift; fi
[ "${1:-}" = "--" ] && shift

IMAGE="${ARC_IMAGE:-llama-sycl:oneapi2026.2}"
BIN_DIR="${LLAMA_BIN_DIR:-$ROOT/../src/llama.cpp/build-iqmmq/bin}"
MODELS="${ARC_MODELS_DIR:-/media/ano/3TB/ai/models}"

# refuse to run if anything else already has the GPU busy
if pgrep -x llama-bench >/dev/null || pgrep -x test-backend-ops >/dev/null; then
  echo "another bench/test is already running; refusing to share the GPU" >&2
  exit 3
fi

"$ROOT/scripts/llama-serve.sh" --stop >/dev/null 2>&1 || true
sleep 2

DEV=(--device /dev/dri)
for g in render video; do
  gid=$(getent group "$g" | cut -d: -f3 || true)
  [ -n "$gid" ] && DEV+=(--group-add "$gid")
done

# Never touch the Iris Xe iGPU: Vulkan0 is the integrated ADL GPU, Vulkan1 is
# the A770M. Callers may still override with their own -dev in "$@" (last wins).
DEVARG="-dev ${ARC_DEVICE:-Vulkan1}"

ENVS=()
for kv in ${ARC_DOCKER_ENV:-}; do ENVS+=(-e "$kv"); done

status=0
docker run --rm "${DEV[@]}" \
  -e ONEAPI_DEVICE_SELECTOR=level_zero:gpu \
  "${ENVS[@]}" \
  -v "$BIN_DIR":/llama/bin:ro \
  -v "$MODELS":/models:ro \
  "$IMAGE" \
  bash -lc "source /opt/intel/oneapi/setvars.sh >/dev/null 2>&1; export LD_LIBRARY_PATH=/llama/bin:\$LD_LIBRARY_PATH; /llama/bin/llama-bench ${DEVARG} $*" || status=$?

if [ "$RESTORE" = 1 ]; then
  "$ROOT/scripts/llama-serve.sh" > /tmp/opencode/serve-restore.log 2>&1 &
  for _ in $(seq 1 90); do
    curl -s --max-time 2 http://127.0.0.1:18080/health 2>/dev/null | grep -q '"status":"ok"' && break
    sleep 2
  done
  echo "==> serve restored: $(curl -s --max-time 3 http://127.0.0.1:18080/health)"
fi

exit "$status"
