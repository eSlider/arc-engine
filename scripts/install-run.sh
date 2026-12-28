#!/usr/bin/env bash
# install-run.sh — curl-install latest arc-engine release, fetch a GGUF if needed, start --serve.
#
# One-liner:
#   curl -fsSL https://raw.githubusercontent.com/eSlider/arc-engine/main/scripts/install-run.sh | bash
#
# Env:
#   ARC_ENGINE_HOME     install root (default: ~/.local/share/arc-engine)
#   ARC_ENGINE_REPO     GitHub repo (default: eSlider/arc-engine)
#   ARC_ENGINE_VERSION  release tag (default: latest)
#   ARC_ENGINE_MODEL    path to an existing .gguf (skips download)
#   ARC_ENGINE_MODEL_URL  direct URL to a .gguf (default: small Qwen2.5-3B Q4_K_M)
#   ARC_ENGINE_CARDS    --card / --cards value (default: 0)
#   ARC_ENGINE_CTX      context length (default: 4096)
#   ARC_ENGINE_KV        f16|q8_0|q4v (default: q8_0; q4v is qwen4exp-only)
#   ARC_ENGINE_EXTRA    extra CLI args appended before --serve
#   ARC_ENGINE_SKIP_RUN set to 1 to install/download only
set -euo pipefail

REPO="${ARC_ENGINE_REPO:-eSlider/arc-engine}"
HOME_DIR="${ARC_ENGINE_HOME:-${HOME:-/tmp}/.local/share/arc-engine}"
VERSION="${ARC_ENGINE_VERSION:-latest}"
CARDS="${ARC_ENGINE_CARDS:-0}"
CTX="${ARC_ENGINE_CTX:-4096}"
KV="${ARC_ENGINE_KV:-q8_0}"
MODEL_URL="${ARC_ENGINE_MODEL_URL:-https://huggingface.co/ggml-org/Qwen2.5-3B-Instruct-GGUF/resolve/main/Qwen2.5-3B-Instruct-Q4_K_M.gguf}"

need() { command -v "$1" >/dev/null 2>&1 || { echo "install-run: need '$1' on PATH" >&2; exit 2; }; }
need curl
need tar
need sha256sum
need uname

ARCH="$(uname -m)"
case "$ARCH" in
  x86_64|amd64) ARCH=x86_64 ;;
  *) echo "install-run: unsupported arch $ARCH (need x86_64)" >&2; exit 2 ;;
esac

mkdir -p "$HOME_DIR/bin" "$HOME_DIR/lib" "$HOME_DIR/models" "$HOME_DIR/releases"
cd "$HOME_DIR"

api="https://api.github.com/repos/${REPO}/releases"
if [ "$VERSION" = "latest" ]; then
  rel_json="$(curl -fsSL "${api}/latest")"
else
  rel_json="$(curl -fsSL "${api}/tags/${VERSION}")"
fi

tag="$(printf '%s' "$rel_json" | sed -n 's/.*"tag_name"[[:space:]]*:[[:space:]]*"\([^"]*\)".*/\1/p' | head -n1)"
[ -n "$tag" ] || { echo "install-run: could not resolve release tag" >&2; exit 1; }
ver_num="${tag#v}"
asset="arc-engine-${ver_num}-linux-x86_64.tar.gz"

asset_url="$(printf '%s' "$rel_json" | tr ',' '\n' | sed -n "s/.*\"browser_download_url\"[[:space:]]*:[[:space:]]*\"\\([^\"]*${asset}\\)\".*/\\1/p" | head -n1)"
if [ -z "$asset_url" ]; then
  # Fallback: construct the canonical upload URL
  asset_url="https://github.com/${REPO}/releases/download/${tag}/${asset}"
fi

echo "install-run: release ${tag}"
echo "install-run: fetching ${asset_url}"
curl -fL --retry 3 -o "releases/${asset}" "$asset_url"
sum_url="${asset_url}.sha256"
if curl -fsSL -o "releases/${asset}.sha256" "$sum_url"; then
  ( cd releases && sha256sum -c "${asset}.sha256" )
else
  echo "install-run: WARN: no .sha256 alongside asset; skipping checksum" >&2
fi

rm -rf "releases/extract"
mkdir -p "releases/extract"
tar -xzf "releases/${asset}" -C "releases/extract"
# Tarball top-level dir: arc-engine-<ver>-linux-x86_64/
top="$(find releases/extract -mindepth 1 -maxdepth 1 -type d | head -n1)"
[ -n "$top" ] || { echo "install-run: empty archive" >&2; exit 1; }
cp -a "$top/bin/." bin/
cp -a "$top/lib/." lib/ 2>/dev/null || true
cp -a "$top/share" . 2>/dev/null || true
cp -a "$top/libexec" . 2>/dev/null || true
chmod 755 bin/arc-engine libexec/arc-engine 2>/dev/null || chmod 755 bin/arc-engine

ENGINE=bin/arc-engine
[ -x "$ENGINE" ] || { echo "install-run: missing bin/arc-engine" >&2; exit 1; }
export LD_LIBRARY_PATH="${HOME_DIR}/lib${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"

# --- model ---
MODEL="${ARC_ENGINE_MODEL:-}"
if [ -z "$MODEL" ]; then
  MODEL="$HOME_DIR/models/$(basename "${MODEL_URL%%\?*}")"
fi
if [ ! -s "$MODEL" ]; then
  echo "install-run: model missing → downloading"
  echo "install-run: $MODEL_URL"
  mkdir -p "$(dirname "$MODEL")"
  tmp="${MODEL}.part"
  curl -fL --retry 3 -o "$tmp" "$MODEL_URL"
  mv "$tmp" "$MODEL"
else
  echo "install-run: using model $MODEL"
fi

# cards flag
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

echo "install-run: binary ready under $HOME_DIR"
if [ "${ARC_ENGINE_SKIP_RUN:-0}" = "1" ]; then
  echo "install-run: skip run (ARC_ENGINE_SKIP_RUN=1)"
  echo "install-run: $ENGINE --model $MODEL ${card_args[*]} --ctx $CTX --kv $KV --serve"
  exit 0
fi

echo "install-run: starting --serve on cards=${CARDS} ctx=${CTX} kv=${KV}"
exec "$ENGINE" --model "$MODEL" "${card_args[@]}" --ctx "$CTX" --kv "$KV" \
  ${extra_args[@]+"${extra_args[@]}"} --serve
