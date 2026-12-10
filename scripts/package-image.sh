#!/usr/bin/env bash
# Package a finished llama.cpp build as a runtime image.
#
#   scripts/package-image.sh                       # arc-llama:<stack>-<sha>
#   scripts/package-image.sh --push registry/name  # build + push
#   scripts/package-image.sh --context DIR         # only prepare a build context
#
# The image is a thin runtime (ubuntu:26.04 + Mesa ANV + libvulkan, see
# docker/llama-runtime.Dockerfile): shaders are already compiled into the
# binary, so no oneAPI, no glslc, no host build tree. `--context` writes the
# Dockerfile, the entrypoint and a bin/ tarball-ready copy so a remote host can
# build the same image from a ~70 MB upload instead of a multi-GB `docker save`.
set -euo pipefail

ROOT="$(cd "$(dirname "$0")/.." && pwd)"
LLAMA_SRC="${LLAMA_SRC:-$ROOT/../src/llama.cpp}"
BIN_DIR="${LLAMA_BIN_DIR:-$LLAMA_SRC/build-iqmmq-coop/bin}"

PUSH=""
CONTEXT=""
while [ $# -gt 0 ]; do
  case "$1" in
    --push) PUSH="$2"; shift 2 ;;
    --context) CONTEXT="$2"; shift 2 ;;
    -h|--help) sed -n '2,12p' "$0"; exit 0 ;;
    *) echo "unknown argument: $1" >&2; exit 2 ;;
  esac
done

[ -x "$BIN_DIR/llama-server" ] || { echo "no llama-server in $BIN_DIR" >&2; exit 1; }

SHA="$(git -C "$LLAMA_SRC" rev-parse --short HEAD 2>/dev/null || echo unknown)"
STACK="$(basename "$(dirname "$BIN_DIR")" | sed 's/^build-//')"
TAG="${ARC_IMAGE_TAG:-arc-llama:${STACK}-${SHA}}"

ctx="${CONTEXT:-$(mktemp -d)}"
mkdir -p "$ctx/bin"
cp "$ROOT/docker/llama-runtime.Dockerfile" "$ctx/Dockerfile"
cp "$ROOT/docker/llama-runtime-entrypoint.sh" "$ctx/llama-runtime-entrypoint.sh"
# copy the binaries and their soname symlinks, not the build tree
cp -a "$BIN_DIR"/. "$ctx/bin/"
# keep the context small: only what llama-server needs at runtime
find "$ctx/bin" -maxdepth 1 -type f ! -name 'llama-*' ! -name 'lib*.so*' -delete

echo "==> context $ctx ($(du -sh "$ctx" | cut -f1)) from $BIN_DIR (llama.cpp $SHA)"

if [ -n "$CONTEXT" ]; then
  echo "==> context ready, build it with: docker build -t $TAG $ctx"
  exit 0
fi

docker build -q -t "$TAG" "$ctx" >/dev/null
rm -rf "$ctx"
echo "==> built $TAG ($(docker image inspect "$TAG" --format '{{.Size}}' | awk '{printf "%.0f MB", $1/1e6}'))"

if [ -n "$PUSH" ]; then
  docker tag "$TAG" "$PUSH"
  docker push -q "$PUSH"
  echo "==> pushed $PUSH"
fi

cat <<EOF

Run it (models stay outside the image):

  docker run -d --name arc-llama --network host \\
    --device /dev/dri --group-add \$(getent group render | cut -d: -f3) \\
    --group-add \$(getent group video | cut -d: -f3) \\
    -v /path/to/models:/models:ro -v /path/to/spec.json:/tmp/spec.json:ro \\
    $TAG -m /models/<model>-00001-of-00002.gguf --device Vulkan1 ...
EOF
