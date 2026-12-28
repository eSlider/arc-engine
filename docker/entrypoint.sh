#!/usr/bin/env bash
# Container entrypoint: ensure the model exists (auto-downloading when configured),
# then exec arc-engine --serve.
set -euo pipefail

ROOT="${ARC_ENGINE_ROOT:-/opt/arc-engine}"
MODELS="${ARC_ENGINE_MODELS_DIR:-/models}"
ENGINE="${ROOT}/bin/arc-engine"
[ -x "$ENGINE" ] || { echo "arc-engine: missing $ENGINE" >&2; exit 2; }

export LD_LIBRARY_PATH="${ROOT}/lib${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"

CARDS="${ARC_ENGINE_CARDS:-0}"
CTX="${ARC_ENGINE_CTX:-4096}"
KV="${ARC_ENGINE_KV:-q8_0}"
MODEL_URL="${ARC_ENGINE_MODEL_URL:-https://huggingface.co/ggml-org/Qwen2.5-3B-Instruct-GGUF/resolve/main/Qwen2.5-3B-Instruct-Q4_K_M.gguf}"
HF_REPO="${ARC_ENGINE_HF_REPO:-}"
HF_ENDPOINT="${ARC_ENGINE_HF_ENDPOINT:-https://huggingface.co}"
PLE="${ARC_ENGINE_PLE:-}"
PLE_URL="${ARC_ENGINE_PLE_URL:-}"

# Download one file atomically (resume a partial .part when present).
fetch_file() {
  local url="$1" dest="$2"
  if [ -s "$dest" ]; then
    echo "arc-engine: model file present: $dest"
    return 0
  fi
  mkdir -p "$(dirname "$dest")"
  local tmp="${dest}.part"
  echo "arc-engine: downloading $url -> $dest"
  if [ -s "$tmp" ]; then
    curl -fL --retry 3 --retry-delay 5 -C - -o "$tmp" "$url"
  else
    curl -fL --retry 3 --retry-delay 5 -o "$tmp" "$url"
  fi
  mv "$tmp" "$dest"
}

# Download missing files of a Hugging Face model repo into <dest_dir>.
fetch_hf_repo() {
  local repo="$1" dest="$2"
  mkdir -p "$dest"
  local api="${HF_ENDPOINT}/api/models/${repo}/tree/main?recursive=true"
  local tree paths
  echo "arc-engine: listing Hugging Face repo $repo"
  tree="$(curl -fsSL --retry 3 --retry-delay 5 "$api")"
  paths="$(printf '%s' "$tree" | grep -o '"path":"[^"]*"' | sed 's/^"path":"//; s/"$//')" || true
  if [ -z "$paths" ]; then
    echo "arc-engine: ERROR: no files listed for $repo ($api)" >&2
    return 1
  fi
  local path url
  while IFS= read -r path; do
    [ -n "$path" ] || continue
    case "$path" in
      .gitattributes|*..*|/*) continue ;;
    esac
    url="${HF_ENDPOINT}/${repo}/resolve/main/${path}"
    fetch_file "$url" "${dest}/${path}"
  done <<<"$paths"
}

# Resolve the model path. HF_REPO takes precedence for multi-file directories.
MODEL="${ARC_ENGINE_MODEL:-}"
if [ -n "$HF_REPO" ]; then
  if [ -z "$MODEL" ]; then
    MODEL="${MODELS}/${HF_REPO##*/}"
  fi
  fetch_hf_repo "$HF_REPO" "$MODEL"
else
  if [ -z "$MODEL" ]; then
    # Prefer any existing *.gguf under /models; otherwise download the default/override URL.
    if compgen -G "${MODELS}/*.gguf" >/dev/null 2>&1; then
      MODEL="$(ls -1 "${MODELS}"/*.gguf | head -n1)"
    else
      MODEL="${MODELS}/$(basename "${MODEL_URL%%\?*}")"
    fi
  fi
  if [ ! -d "$MODEL" ] && [ ! -s "$MODEL" ]; then
    fetch_file "$MODEL_URL" "$MODEL"
  fi
fi

# Optional PLE sidecar (skipped when the model directory already contains one).
if [ -n "$PLE" ]; then
  if [ ! -s "$PLE" ]; then
    if [ -n "$PLE_URL" ]; then
      fetch_file "$PLE_URL" "$PLE"
    else
      echo "arc-engine: ERROR: PLE file missing and ARC_ENGINE_PLE_URL is empty: $PLE" >&2
      exit 1
    fi
  fi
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

ple_args=()
if [ -n "$PLE" ]; then
  case " ${ARC_ENGINE_EXTRA:-} " in
    *" --ple "*) ;;
    *) ple_args=(--ple "$PLE") ;;
  esac
fi

echo "arc-engine: --serve model=${MODEL} cards=${CARDS} ctx=${CTX} kv=${KV}"
exec "$ENGINE" --model "$MODEL" "${card_args[@]}" --ctx "$CTX" --kv "$KV" \
  ${ple_args[@]+"${ple_args[@]}"} ${extra_args[@]+"${extra_args[@]}"} --serve
