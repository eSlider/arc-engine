#!/usr/bin/env bash
# verify-aot.sh <binary> — fail unless <binary> is an AOT intel_gpu_bmg_g21 build.
#
# AOT device code embeds the target triple in the SYCL offload bundle, so the
# string "intel_gpu_bmg_g21" is present exactly for precompiled binaries. A
# SPIR-V/JIT-only binary has no such string: it JIT-compiles every kernel on
# first use (slow first token). Releases must be AOT — the 0.3.1/0.3.2
# tarballs silently shipped SPIR-V after the CI fallback kicked in.
#
# The less specific "bmg_g21" check is not enough: it also appears in JIT
# builds as the device selector.
#
# Usage: scripts/verify-aot.sh build/b70_engine
set -euo pipefail

BIN="${1:?usage: verify-aot.sh <binary>}"
MARKER="intel_gpu_bmg_g21"

[ -f "$BIN" ] || { echo "verify-aot: $BIN does not exist" >&2; exit 1; }
if ! grep -a -q -- "$MARKER" "$BIN"; then
  echo "verify-aot: $BIN is not an AOT G21 build (SPIR-V/JIT only)" >&2
  exit 1
fi
echo "verify-aot: $BIN contains $MARKER (AOT G21)"
