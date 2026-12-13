#!/usr/bin/env bash
# llama-serve.sh — llama.cpp on the Arc A770M (DG2) plus the Go OpenAI gateway
# on 127.0.0.1:18080 (the address opencode2 is configured with).
#
# Vulkan is the default backend: on this DG2 setup it decodes ~6–8x faster than
# the SYCL backend (~26–31 vs ~3.8–4.3 tok/s) because command buffers amortise
# the kernel submission cost that dominates SYCL on Arc.
#
#   scripts/llama-serve.sh                 # start both, follow gateway logs
#   scripts/llama-serve.sh --stop          # stop both
#   ARC_BACKEND=sycl scripts/llama-serve.sh
#
# Tunables (env): ARC_BACKEND, ARC_DEVICE, ARC_CTX, ARC_KV, ARC_EFFORT, ARC_SPEC,
#                 ARC_NGL, ARC_UB, ARC_UPSTREAM_PORT, ARC_PORT, ARC_MODEL, ARC_PLE.
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
IMAGE="${LLAMA_IMAGE:-llama-sycl:oneapi2026.2}"
GW_IMAGE="${ARC_GATEWAY_IMAGE:-arc-gateway:local}"
MODELS_HOST="${ARC_MODELS_DIR:-/media/ano/3TB/ai/models}"
DEFAULT_LLAMA_SRC="/media/ano/3TB/ai/src/llama.cpp"
BACKEND="${ARC_BACKEND:-vulkan}"

if [ -z "${LLAMA_BIN_DIR:-}" ]; then
  case "$BACKEND" in
    # build-iqmmq-coop = IQ-MMQ patch + coopmat on Alchemist (fastest measured);
    # fall back to the stock Vulkan build if the patched one is not present.
    vulkan) LLAMA_BIN_DIR="$DEFAULT_LLAMA_SRC/build-iqmmq-coop/bin"
            [ -x "$LLAMA_BIN_DIR/llama-server" ] || LLAMA_BIN_DIR="$DEFAULT_LLAMA_SRC/build-vk/bin" ;;
    *)      LLAMA_BIN_DIR="$DEFAULT_LLAMA_SRC/build-dg2/bin" ;;
  esac
  [ -x "$LLAMA_BIN_DIR/llama-server" ] || LLAMA_BIN_DIR="$DEFAULT_LLAMA_SRC/build/bin"
fi
LLAMA_BIN="${LLAMA_BIN_DIR}"

if [ -z "${ARC_DEVICE:-}" ]; then
  case "$BACKEND" in
    vulkan) ARC_DEVICE="Vulkan1" ;;   # Vulkan0 is the Iris Xe iGPU
    *)      ARC_DEVICE="SYCL0" ;;
  esac
fi

MODEL_HOST="${ARC_MODEL:-$MODELS_HOST/qwen4-gsq/Qwen4-35B-A3B-GSQ-RCO-IQ2_S-00001-of-00002.gguf}"
PLE_HOST="${ARC_PLE:-$MODELS_HOST/qwen4-gsq/ngram/Qwen4-35B-A3B-ngram-IQ4_NL.gguf}"

UPSTREAM_PORT="${ARC_UPSTREAM_PORT:-18081}"
PORT="${ARC_PORT:-18080}"
CTX="${ARC_CTX:-262144}"   # 256K: -6% prefill vs 128K, see docs/llama-perf-summary.md
KV="${ARC_KV:-q8_0}"
EFFORT="${ARC_EFFORT:-off}"
POLL="${ARC_POLL:-50}"
# n-gram speculative decoding is free when it misses (no drafts, identical output)
# and ~2.2x on decode when the model copies text it has already seen (file rewrites).
# MTP draft models are slower here; see docs/llama-sycl-dg2.md.
SPEC="${ARC_SPEC:-ngram-simple}"
SPEC_N="${ARC_SPEC_N:-8}"
NGL="${ARC_NGL:-99}"
UB="${ARC_UB:-1024}"       # 1024 is what makes 256K fit; 2048 caps at 192K
BATCH="${ARC_BATCH:-2048}"
PARALLEL="${ARC_PARALLEL:-1}"
MODEL_ID="${ARC_MODEL_ID:-qwen4-35b-a3b}"

if [ "${1:-}" = "--stop" ]; then
  docker rm -f arc-gateway arc-llama >/dev/null 2>&1 || true
  echo "stopped arc-llama, arc-gateway"
  exit 0
fi

[ -x "$LLAMA_BIN/llama-server" ] || { echo "missing $LLAMA_BIN/llama-server (run scripts/llama-build.sh)" >&2; exit 2; }
[ -f "$MODEL_HOST" ] || { echo "missing model: $MODEL_HOST" >&2; exit 2; }
[ -f "$PLE_HOST" ]   || { echo "missing PLE table: $PLE_HOST" >&2; exit 2; }

MODEL_C="/models/${MODEL_HOST#"$MODELS_HOST"/}"
PLE_C="/models/${PLE_HOST#"$MODELS_HOST"/}"

if ! docker image inspect "$GW_IMAGE" >/dev/null 2>&1; then
  echo "==> building $GW_IMAGE"
  docker build -t "$GW_IMAGE" -f "$ROOT/docker/gateway.Dockerfile" "$ROOT"
fi

DEV=()
if [ -d /dev/dri ]; then
  DEV+=(--device /dev/dri)
  gid=$(getent group render | cut -d: -f3 || true)
  [ -n "$gid" ] && DEV+=(--group-add "$gid")
  gid=$(getent group video | cut -d: -f3 || true)
  [ -n "$gid" ] && DEV+=(--group-add "$gid")
fi

docker rm -f arc-llama arc-gateway >/dev/null 2>&1 || true

LLAMA_ARGS=(
  --model "$MODEL_C" --ple "$PLE_C"
  --device "$ARC_DEVICE"
  -ngl "$NGL" -c "$CTX"
  --cache-type-k "$KV" --cache-type-v "$KV"
  -fa on -b "$BATCH" -ub "$UB" --parallel "$PARALLEL"
  --jinja --reasoning-effort "$EFFORT"
  --cache-ram "${ARC_CACHE_RAM:-16384}" --ctx-checkpoints "${ARC_CHECKPOINTS:-16}"
  --checkpoint-min-step "${ARC_CHECKPOINT_STEP:-2048}"
  --spec-type "$SPEC" --spec-draft-n-max "$SPEC_N"
  --poll "$POLL"
  ${ARC_SPEC_EXTRA:-}
  --alias "$MODEL_ID"
  --host 127.0.0.1 --port "$UPSTREAM_PORT"
  --metrics
)

echo "==> llama-server ($BACKEND, $ARC_DEVICE) $MODEL_C ctx=$CTX kv=$KV spec=$SPEC/$SPEC_N effort=$EFFORT"
DOCKER_ENV=()
for kv in ${ARC_DOCKER_ENV:-}; do DOCKER_ENV+=(-e "$kv"); done
docker run -d --name arc-llama --network host \
  "${DEV[@]}" \
  -v "$LLAMA_BIN":/llama/bin:ro \
  -v "$MODELS_HOST":/models:ro \
  -e ONEAPI_DEVICE_SELECTOR=level_zero:gpu \
  -e ZES_ENABLE_SYSMAN=1 \
  -e UR_L0_USE_IMMEDIATE_COMMANDLISTS=0 \
  "${DOCKER_ENV[@]}" \
  "$IMAGE" \
  bash -lc "source /opt/intel/oneapi/setvars.sh >/dev/null 2>&1; export LD_LIBRARY_PATH=/llama/bin:\$LD_LIBRARY_PATH; exec /llama/bin/llama-server ${LLAMA_ARGS[*]}" >/dev/null

echo "==> arc-gateway 127.0.0.1:$PORT -> 127.0.0.1:$UPSTREAM_PORT"
GW_ARGS=(-listen "127.0.0.1:$PORT" -upstream "http://127.0.0.1:$UPSTREAM_PORT" -model "$MODEL_ID" -ctx "$CTX")
[ "$EFFORT" = "off" ] && GW_ARGS+=(-no-think)
docker run -d --name arc-gateway --network host \
  "$GW_IMAGE" \
  "${GW_ARGS[@]}" >/dev/null

echo "==> logs: docker logs -f arc-llama | docker logs -f arc-gateway"
docker logs -f arc-gateway
