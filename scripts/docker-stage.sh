#!/usr/bin/env bash
# docker-stage.sh — unpack a release tarball into docker/rootfs for Dockerfile COPY.
#
# Usage:
#   scripts/docker-stage.sh dist/arc-engine-0.3.0-linux-x86_64.tar.gz
#   scripts/docker-stage.sh --from-dir dist/arc-engine-0.3.0-linux-x86_64
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
DEST="$ROOT/docker/rootfs/opt/arc-engine"
SRC="${1:?usage: docker-stage.sh <tarball|/path/to/unpacked>}"

rm -rf "$ROOT/docker/rootfs"
mkdir -p "$DEST"

if [ -d "$SRC" ]; then
  cp -a "$SRC"/. "$DEST"/
elif [ -f "$SRC" ]; then
  tmp="$(mktemp -d)"
  tar -xzf "$SRC" -C "$tmp"
  top="$(find "$tmp" -mindepth 1 -maxdepth 1 -type d | head -n1)"
  [ -n "$top" ] || { echo "docker-stage: empty archive" >&2; exit 1; }
  cp -a "$top"/. "$DEST"/
  rm -rf "$tmp"
else
  echo "docker-stage: not found: $SRC" >&2
  exit 2
fi

[ -x "$DEST/bin/arc-engine" ] || { echo "docker-stage: missing bin/arc-engine" >&2; exit 1; }
[ -x "$DEST/libexec/arc-engine" ] || { echo "docker-stage: missing libexec/arc-engine" >&2; exit 1; }
echo "docker-stage: ready at $DEST"
