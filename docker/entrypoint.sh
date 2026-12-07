#!/usr/bin/env bash
# Container entrypoint: ensure a GGUF exists, then exec b70_engine --serve.
set -euo pipefail

ROOT="${ARC_ENGINE_ROOT:-/opt/arc-engine}"
MODELS="${ARC_ENGINE_MODELS_DIR:-/models}"
ENGINE="${ROOT}/bin/arc-engine"
[ -x "$ENGINE" ] || ENGINE="${ROOT}/bin/b70_engine"

export LD_LIBRARY_PATH="${ROOT}/lib${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"

CARDS="${ARC_ENGINE_CARDS:-0}"
CTX="${ARC_ENGINE_CTX:-4096}"
KV="${ARC_ENGINE_KV:-q8_0}"
MODEL_URL="${ARC_ENGINE_MODEL_URL:-https://huggingface.co/ggml-org/Qwen2.5-3B-Instruct-GGUF/resolve/main/Qwen2.5-3B-Instruct-Q4_K_M.gguf}"

MODEL="${ARC_ENGINE_MODEL:-}"
if [ -z "$MODEL" ]; then
  # Prefer any existing *.gguf under /models
  if compgen -G "${MODELS}/*.gguf" >/dev/null 2>&1; then
    MODEL="$(ls -1 "${MODELS}"/*.gguf | head -n1)"
  else
    MODEL="${MODELS}/$(basename "${MODEL_URL%%\?*}")"
  fi
fi

if [ ! -s "$MODEL" ]; then
  echo "arc-engine: model missing → ${MODEL_URL}"
  mkdir -p "$(dirname "$MODEL")"
  tmp="${MODEL}.part"
  curl -fL --retry 3 -o "$tmp" "$MODEL_URL"
  mv "$tmp" "$MODEL"
fi

card_args=()
case "$CARDS" in
  *,*) card_args=(--cards "$CARDS") ;;
  *)   card_args=(--card "$CARDS") ;;
esac

extra_args=()
if [ -n "${ARC_ENGINE_EXTRA:-}" ]; then
  # shellcheck disable=SC2206
  extra_args=( ${ARC_ENGINE_EXTRA} )
fi

if [ "$#" -gt 0 ]; then
  exec "$ENGINE" "$@"
fi

echo "arc-engine: --serve model=${MODEL} cards=${CARDS} ctx=${CTX} kv=${KV}"
exec "$ENGINE" --model "$MODEL" "${card_args[@]}" --ctx "$CTX" --kv "$KV" \
  ${extra_args[@]+"${extra_args[@]}"} --serve
