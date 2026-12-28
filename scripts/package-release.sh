#!/usr/bin/env bash
# package-release.sh — pack build/arc-engine + redistributable .so into a tarball.
#
# Usage:
#   scripts/package-release.sh v0.3.0
#   scripts/package-release.sh v0.3.0 --bin build/arc-engine
#
# Output: dist/arc-engine-<ver>-linux-x86_64.tar.gz + .sha256
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$ROOT"

VERSION="${1:?usage: package-release.sh vX.Y.Z [--bin PATH]}"
shift || true
BIN="$ROOT/build/arc-engine"
while [ $# -gt 0 ]; do
  case "$1" in
    --bin) BIN="${2:?}"; shift 2 ;;
    *) echo "unknown arg: $1" >&2; exit 2 ;;
  esac
done

[ -x "$BIN" ] || { echo "package: missing executable $BIN" >&2; exit 2; }

# Release tarballs must be AOT G21 — never ship a SPIR-V/JIT fallback build.
"$ROOT/scripts/verify-aot.sh" "$BIN"

VER_NUM="${VERSION#v}"
NAME="arc-engine-${VER_NUM}-linux-x86_64"
STAGE="$ROOT/dist/$NAME"
OUT_TGZ="$ROOT/dist/${NAME}.tar.gz"
OUT_SUM="$OUT_TGZ.sha256"

rm -rf "$STAGE"
mkdir -p "$STAGE/bin" "$STAGE/libexec" "$STAGE/lib" "$STAGE/share"

cp -a "$BIN" "$STAGE/libexec/arc-engine"
chmod 755 "$STAGE/libexec/arc-engine"

mapfile -t LIBS < <(ldd "$BIN" | awk '/=>/ && $3 ~ /^\// {print $3}' | LC_ALL=C sort -u)
for lib in "${LIBS[@]}"; do
  case "$lib" in
    /lib/*|/lib64/*|/usr/lib/*|/usr/lib64/*) continue ;;
  esac
  cp -aL "$lib" "$STAGE/lib/" 2>/dev/null || cp -a "$lib" "$STAGE/lib/"
done

cat >"$STAGE/bin/arc-engine" <<'EOF'
#!/usr/bin/env bash
set -euo pipefail
HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
export LD_LIBRARY_PATH="${HERE}/../lib${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"
exec "${HERE}/../libexec/arc-engine" "$@"
EOF
chmod 755 "$STAGE/bin/arc-engine"

cp -a "$ROOT/LICENSE" "$STAGE/share/LICENSE"
printf '%s\n' "$VERSION" >"$STAGE/share/VERSION"
uname -m >"$STAGE/share/ARCH"
{
  echo "arc-engine $VERSION (linux-x86_64)"
  echo "Run:  bin/arc-engine --help"
  echo "Serve: bin/arc-engine --model <file.gguf> --card 0 --serve"
} >"$STAGE/README.txt"

mkdir -p "$ROOT/dist"
tar -C "$ROOT/dist" -czf "$OUT_TGZ" "$NAME"
( cd "$ROOT/dist" && sha256sum "$(basename "$OUT_TGZ")" >"$(basename "$OUT_SUM")" )

echo "package: $OUT_TGZ"
echo "package: $OUT_SUM"
