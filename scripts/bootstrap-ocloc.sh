#!/usr/bin/env bash
# bootstrap-ocloc.sh — fetch the pinned Intel ocloc package into .ocloc/.
#
# oneAPI 2026.2 does not ship ocloc, but icpx needs it for AOT compilation
# (the default intel_gpu_bmg_g21 target). This script downloads the exact
# Ubuntu package used by E0, verifies its SHA-256, unpacks it under .ocloc/
# and prints export lines. Nothing is installed system-wide.
#
# Usage:
#   eval "$(scripts/bootstrap-ocloc.sh)"
#   scripts/bootstrap-ocloc.sh --check     # exit 0 if already usable
#
# Override the destination with OCLOC_DIR (default: <repo>/.ocloc).
set -euo pipefail

OCLOC_VERSION="26.05.37020.3-1"
OCLOC_BASE_URL="https://archive.ubuntu.com/ubuntu/pool/universe/i/intel-compute-runtime"
OCLOC_DEB="intel-ocloc_${OCLOC_VERSION}_amd64.deb"
OCLOC_DEV_DEB="intel-ocloc-dev_${OCLOC_VERSION}_amd64.deb"
OCLOC_DEB_SHA256="c4055dff5c2c7e76ce91f0f252441c22c59eabc07b5e4de73929c0e9e69edcef"
OCLOC_DEV_DEB_SHA256="e671fcc21e9eeb03ce2f26f16d0e249735566cd5fdc5d203ad9093831ace5b4e"

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
DEST="${OCLOC_DIR:-$ROOT/.ocloc}"
BIN="$DEST/bin/ocloc"
LIBDIR="$DEST/root/usr/lib/x86_64-linux-gnu"

log() { echo "bootstrap-ocloc: $*" >&2; }

env_lines() {
  printf 'export PATH="%s:%s"\n' "$DEST/bin" "${PATH:-/usr/local/bin:/usr/bin:/bin}"
  printf 'export LD_LIBRARY_PATH="%s:%s"\n' "$LIBDIR" "${LD_LIBRARY_PATH:-}"
}

if [ "${1:-}" = "--check" ]; then
  [ -x "$BIN" ] && [ -f "$LIBDIR/libocloc.so" ] && \
    LD_LIBRARY_PATH="$LIBDIR" "$BIN" >/dev/null 2>&1
  exit
fi

if [ -x "$BIN" ] && [ -f "$LIBDIR/libocloc.so" ]; then
  log "already bootstrapped at $DEST"
  env_lines
  exit 0
fi

command -v curl >/dev/null 2>&1 || { log "curl is required" >&2; exit 1; }
command -v sha256sum >/dev/null 2>&1 || { log "sha256sum is required" >&2; exit 1; }
command -v dpkg-deb >/dev/null 2>&1 || { log "dpkg-deb is required" >&2; exit 1; }

mkdir -p "$DEST/pkg" "$DEST/root" "$DEST/bin"

fetch() {
  local name="$1" sha="$2" file="$DEST/pkg/$1"
  if [ -f "$file" ] && echo "$sha  $file" | sha256sum -c --status; then
    log "$name already present"
    return 0
  fi
  log "downloading $OCLOC_BASE_URL/$name"
  curl -fL --retry 3 --connect-timeout 20 -o "$file.tmp" "$OCLOC_BASE_URL/$name"
  echo "$sha  $file.tmp" | sha256sum -c --status || {
    log "SHA-256 mismatch for $name (expected $sha)" >&2
    rm -f "$file.tmp"
    exit 1
  }
  mv "$file.tmp" "$file"
}

fetch "$OCLOC_DEB" "$OCLOC_DEB_SHA256"
fetch "$OCLOC_DEV_DEB" "$OCLOC_DEV_DEB_SHA256"

rm -rf "$DEST/root"
mkdir -p "$DEST/root"
dpkg-deb -x "$DEST/pkg/$OCLOC_DEB" "$DEST/root"
dpkg-deb -x "$DEST/pkg/$OCLOC_DEV_DEB" "$DEST/root"

OCLOC_REAL="$(find "$DEST/root/usr/bin" -maxdepth 1 -name 'ocloc-*' -type f | head -n 1)"
[ -n "$OCLOC_REAL" ] || { log "ocloc binary missing from package" >&2; exit 1; }
ln -sfn "$OCLOC_REAL" "$BIN"
chmod +x "$OCLOC_REAL"

if ! LD_LIBRARY_PATH="$LIBDIR" "$BIN" >/dev/null 2>&1; then
  log "ocloc does not run; check $LIBDIR/libocloc.so" >&2
  exit 1
fi
log "installed $(basename "$OCLOC_REAL") into $DEST"
env_lines
