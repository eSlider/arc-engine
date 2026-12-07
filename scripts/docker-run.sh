#!/usr/bin/env bash
# docker-run.sh — run build-spirv/b70_engine inside the image with the A770M
# exposed and the models mounted read-only.
#
#   scripts/docker-run.sh --print-dispatch          # uses the default model
#   scripts/docker-run.sh --chat "hello" --gen 32
#   ARC_MODEL=/models/... scripts/docker-run.sh --prompt-ids 1,2,3 --gen 8
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
IMAGE="${ARC_IMAGE:-arc-engine:oneapi2026.2}"
MODELS_HOST="${ARC_MODELS_DIR:-/media/ano/3TB/ai/models}"

MODEL_HOST="${ARC_MODEL:-$MODELS_HOST/qwen4-gsq/Qwen4-35B-A3B-GSQ-RCO-IQ2_S-00001-of-00002.gguf}"
PLE_HOST="${ARC_PLE:-$MODELS_HOST/qwen4-gsq/ngram/Qwen4-35B-A3B-ngram-IQ4_NL.gguf}"
CTX="${ARC_CTX:-131072}"
KV="${ARC_KV:-q8_0}"
MTP="${ARC_MTP:-1}"
RESERVE="${B70_MEM_RESERVE_MB:-256}"

[ -x "$ROOT/build-spirv/b70_engine" ] || { echo "missing build-spirv/b70_engine" >&2; exit 2; }
[ -f "$MODEL_HOST" ] || { echo "missing model: $MODEL_HOST" >&2; exit 2; }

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

CMD="/src/build-spirv/b70_engine --model $MODEL_C --ple $PLE_C --ctx $CTX --kv $KV --mtp $MTP"
for a in "$@"; do CMD+=" $a"; done

# Forward engine knobs (B70_*) and SYCL/oneAPI diagnostics from the caller's env.
PASS=()
while IFS= read -r kv; do PASS+=(-e "$kv"); done < <(env | grep -E '^(B70|SYCL|UR|ZE|IGC|ONEAPI)_[A-Za-z0-9_]+=' || true)

exec docker run --rm \
  "${DEV[@]}" \
  "${PASS[@]}" \
  -v "$ROOT":/src:ro \
  -v "$MODELS_HOST":/models:ro \
  -e B70_DEVICE_NAME=A770M \
  -e ONEAPI_DEVICE_SELECTOR=level_zero:gpu \
  -e B70_MEM_RESERVE_MB="$RESERVE" \
  --network none \
  "$IMAGE" \
  bash -lc "source /opt/intel/oneapi/setvars.sh >/dev/null 2>&1; exec $CMD"
