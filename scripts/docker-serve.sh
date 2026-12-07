#!/usr/bin/env bash
# docker-serve.sh — run b70_engine + the OpenAI-compatible server in Docker,
# pinned to the Arc A770M, with models mounted read-only.
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
IMAGE="${ARC_IMAGE:-arc-engine:oneapi2026.2}"
MODELS_HOST="${ARC_MODELS_DIR:-/media/ano/3TB/ai/models}"

MODEL_HOST="${ARC_MODEL:-$MODELS_HOST/qwen4-gsq/Qwen4-35B-A3B-GSQ-RCO-IQ2_S-00001-of-00002.gguf}"
PLE_HOST="${ARC_PLE:-$MODELS_HOST/qwen4-gsq/ngram/Qwen4-35B-A3B-ngram-IQ4_NL.gguf}"

PORT="${ARC_PORT:-18080}"
CTX="${ARC_CTX:-131072}"
KV="${ARC_KV:-q8_0}"
MTP="${ARC_MTP:-1}"
EFFORT="${ARC_EFFORT:-off}"
RESERVE="${B70_MEM_RESERVE_MB:-256}"
PREFIX_CACHE="${ARC_PREFIX_CACHE:-0}"

[ -x "$ROOT/build-spirv/b70_engine" ] || { echo "missing $ROOT/build-spirv/b70_engine (run scripts/docker-build.sh)" >&2; exit 2; }
[ -f "$MODEL_HOST" ] || { echo "missing model: $MODEL_HOST" >&2; exit 2; }
[ -f "$PLE_HOST" ]   || { echo "missing PLE table: $PLE_HOST" >&2; exit 2; }

MODEL_C="/models/${MODEL_HOST#"$MODELS_HOST"/}"
PLE_C="/models/${PLE_HOST#"$MODELS_HOST"/}"

DEV=()
if [ -d /dev/dri ]; then
  DEV+=(--device /dev/dri)
  gid=$(getent group render | cut -d: -f3 || true)
  [ -n "$gid" ] && DEV+=(--group-add "$gid")
  gid=$(getent group video | cut -d: -f3 || true)
  [ -n "$gid" ] && DEV+=(--group-add "$gid")
fi

EXTRA=()
if [ "$PREFIX_CACHE" = "1" ]; then EXTRA+=(--prefix-cache); fi
ENVARGS=()
if [ -n "${ARC_PREFILL_CHUNK:-}" ]; then
  ENVARGS+=(-e "B70_PREFILL_CHUNK=$ARC_PREFILL_CHUNK")
fi
if [ -n "${ARC_MTP_SHORTLIST:-}" ]; then
  ENVARGS+=(-e "B70_MTP_SHORTLIST=$ARC_MTP_SHORTLIST")
fi

echo "==> serving $MODEL_C ctx=$CTX kv=$KV mtp=$MTP on 127.0.0.1:$PORT"
CMD="python3 /src/scripts/serve_openai.py --engine /src/build-spirv/b70_engine"
CMD+=" --model $MODEL_C --ple $PLE_C --port $PORT --ctx $CTX --kv $KV --mtp $MTP --effort $EFFORT"
for a in "${EXTRA[@]}"; do CMD+=" $a"; done
for a in "$@"; do CMD+=" $a"; done

exec docker run --rm \
  "${DEV[@]}" \
  "${ENVARGS[@]}" \
  -v "$ROOT":/src:ro \
  -v "$MODELS_HOST":/models:ro \
  -p "127.0.0.1:${PORT}:${PORT}" \
  -e B70_DEVICE_NAME=A770M \
  -e ONEAPI_DEVICE_SELECTOR=level_zero:gpu \
  -e B70_MEM_RESERVE_MB="$RESERVE" \
  "$IMAGE" \
  bash -lc "source /opt/intel/oneapi/setvars.sh >/dev/null 2>&1; exec $CMD"
