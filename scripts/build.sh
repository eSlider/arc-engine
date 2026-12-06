#!/usr/bin/env bash
# build.sh — reproducible arc-engine build.
#
# Default: AOT for Intel Arc B580 (Xe2, intel_gpu_bmg_g21), output build/b70_engine.
# --spirv: JIT SPIR-V fallback (no AOT/ocloc, best for a quick syntax/runtime check).
#
# Toolchain: Intel oneAPI 2026.2 (icpx) from /opt/intel/oneapi; ocloc is absent
# there and is bootstrapped into .ocloc/ by scripts/bootstrap-ocloc.sh.
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
TARGET="${B70_SYCL_TARGETS:-intel_gpu_bmg_g21}"
OUT="$ROOT/build/b70_engine"
JOBS="${B70_LINK_JOBS:-2}"
NO_INKLING="${B70_NO_INKLING:-}"

usage() {
  sed -n '2,8p' "$0" | sed 's/^# \{0,1\}//'
  cat <<'EOF'

Usage: scripts/build.sh [options]
  --out PATH        output binary (default: build/b70_engine)
  --spirv           JIT SPIR-V fallback instead of AOT intel_gpu_bmg_g21
  --target TARGET   explicit -fsycl-targets value
  --jobs N          parallel AOT link jobs (default: 2)
  --with-inkling    compile the Inkling-2 backend (needs ../inkling2, not vendored)
  --no-inkling      omit the Inkling-2 backend (default when ../inkling2 is absent)
  -h, --help        this help

Environment: B70_SYCL_TARGETS, B70_LINK_JOBS, B70_NO_INKLING, B70_MIN_FREE_GIB.
EOF
}

while [ $# -gt 0 ]; do
  case "$1" in
    --out) OUT="${2:?--out needs a path}"; shift 2 ;;
    --spirv) TARGET="spir64"; shift ;;
    --target) TARGET="${2:?--target needs a value}"; shift 2 ;;
    --jobs) JOBS="${2:?--jobs needs a number}"; shift 2 ;;
    --with-inkling) NO_INKLING=0; shift ;;
    --no-inkling) NO_INKLING=1; shift ;;
    -h|--help) usage; exit 0 ;;
    *) echo "build: unknown argument: $1" >&2; usage >&2; exit 2 ;;
  esac
done

if [ -z "$NO_INKLING" ]; then
  if [ -d "$ROOT/inkling2" ]; then NO_INKLING=0; else NO_INKLING=1; fi
fi
if [ "$NO_INKLING" = "0" ] && [ ! -d "$ROOT/inkling2" ]; then
  echo "build: --with-inkling needs $ROOT/inkling2 (not vendored)" >&2
  exit 2
fi

if [ "${SETVARS_COMPLETED:-0}" != "1" ]; then
  if [ ! -f /opt/intel/oneapi/setvars.sh ]; then
    echo "build: Intel oneAPI not found (/opt/intel/oneapi/setvars.sh)" >&2
    exit 2
  fi
  # shellcheck disable=SC1091
  source /opt/intel/oneapi/setvars.sh >/dev/null 2>&1
fi
command -v icpx >/dev/null 2>&1 || { echo "build: icpx not on PATH after setvars.sh" >&2; exit 2; }

if [ "$TARGET" != "spir64" ] && [ "$TARGET" != "spir64_x86_64" ]; then
  if ! { command -v ocloc >/dev/null 2>&1 && ocloc >/dev/null 2>&1; }; then
    echo "build: ocloc not available, bootstrapping pinned intel-ocloc into .ocloc/" >&2
    eval "$("$ROOT/scripts/bootstrap-ocloc.sh")"
    ocloc >/dev/null 2>&1 || { echo "build: bootstrapped ocloc still not runnable" >&2; exit 2; }
  fi
fi

echo "build: target=$TARGET no_inkling=$NO_INKLING out=$OUT jobs=$JOBS"
B70_SYCL_TARGETS="$TARGET" \
B70_NO_INKLING="$NO_INKLING" \
B70_LINK_JOBS="$JOBS" \
  bash "$ROOT/b70-engine/scripts/build.sh" "$OUT"
