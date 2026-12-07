#!/usr/bin/env bash
# parity-cvec.sh — control-vector (--cvec) parity and determinism harness for b70_engine.
#
# E19 #601. For every fixture prompt this checks:
#   1. cvec OFF is deterministic: two runs of the binary without --cvec agree on TOKENS.
#   2. cvec ON is deterministic: two runs with --cvec agree on TOKENS.
#   3. cvec OFF matches a reference binary (--ref-bin, e.g. the previous release) when one is given,
#      proving the default path stays bit-for-bit the current engine.
# It never stops a running engine and never kills a process; run it inside the operator's GPU window.
#
# usage: b70-engine/scripts/parity-cvec.sh --model <gguf> --cvec <cvec.gguf> [options]
#   --bin PATH       b70_engine binary            (default: <repo>/build/b70_engine)
#   --ref-bin PATH   previous binary for off parity (default: none, off determinism only)
#   --model PATH     target GGUF                  (default: $B70_MODEL)
#   --cvec PATH      control-vector GGUF          (default: $B70_CVEC)
#   --layers A B     --cvec-layers values         (default: 1 39)
#   --coef F         --cvec <file>:<F>            (default: 1.0)
#   --cards 0,1      visible cards                (default: 0,1)
#   --ctx N          context size                 (default: 4096)
#   --gen N          generated tokens             (default: 128)
#   --prompts LIST   comma-separated fixture names or file paths (default: rep,nat,short)
#   --out DIR        log directory                (default: <repo>/build/parity-cvec)
set -euo pipefail

HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
ROOT="$(cd "$HERE/.." && pwd)"
BIN="$ROOT/build/b70_engine"
REF_BIN=""
MODEL="${B70_MODEL:-}"
CVEC="${B70_CVEC:-}"
LAYERS="1 39"
COEF="1.0"
CARDS="0,1"
CTX=4096
GEN=128
PROMPTS="rep,nat,short"
OUT="$ROOT/build/parity-cvec"

while [ $# -gt 0 ]; do
  case "$1" in
    --bin)     BIN="$2"; shift 2 ;;
    --ref-bin) REF_BIN="$2"; shift 2 ;;
    --model)   MODEL="$2"; shift 2 ;;
    --cvec)    CVEC="$2"; shift 2 ;;
    --layers)  LAYERS="$2 $3"; shift 3 ;;
    --coef)    COEF="$2"; shift 2 ;;
    --cards)   CARDS="$2"; shift 2 ;;
    --ctx)     CTX="$2"; shift 2 ;;
    --gen)     GEN="$2"; shift 2 ;;
    --prompts) PROMPTS="$2"; shift 2 ;;
    --out)     OUT="$2"; shift 2 ;;
    -h|--help) sed -n '2,22p' "$0"; exit 0 ;;
    *) echo "parity-cvec: unknown option $1" >&2; exit 2 ;;
  esac
done

[ -x "$BIN" ]   || { echo "parity-cvec: no b70_engine at $BIN" >&2; exit 2; }
[ -n "$MODEL" ] || { echo "parity-cvec: pass --model or set B70_MODEL" >&2; exit 2; }
[ -n "$CVEC" ]  || { echo "parity-cvec: pass --cvec or set B70_CVEC" >&2; exit 2; }
if [ -n "$REF_BIN" ] && [ ! -x "$REF_BIN" ]; then
  echo "parity-cvec: --ref-bin $REF_BIN is not executable" >&2
  exit 2
fi

mkdir -p "$OUT"
if [ "${SETVARS_COMPLETED:-0}" != "1" ] && [ -f /opt/intel/oneapi/setvars.sh ]; then
  source /opt/intel/oneapi/setvars.sh >/dev/null 2>&1 || true
fi

# shellcheck disable=SC2206
read -r -a LAYER_ARGS <<< "$LAYERS"

# run_one <tag> <prompt_file> <bin> [cvec]
run_one() {
  local tag="$1" prompt="$2" bin="$3" cvec="${4:-}"
  local -a extra=()
  if [ -n "$cvec" ]; then
    extra=(--cvec "$CVEC:$COEF" --cvec-layers "${LAYER_ARGS[@]}")
  fi
  "$bin" --model "$MODEL" --cards "$CARDS" --ctx "$CTX" --gen "$GEN" \
         --prompt "$(cat "$prompt")" "${extra[@]}" > "$OUT/$tag.log" 2>&1
}

stream() { grep -m1 '^TOKENS ' "$1" || true; }

fail=0
for name in ${PROMPTS//,/ }; do
  case "$name" in
    rep|nat|short) prompt="$HERE/scripts/parity/$name.txt" ;;
    *)             prompt="$name" ;;
  esac
  [ -f "$prompt" ] || { echo "parity-cvec: missing prompt fixture $prompt" >&2; exit 2; }
  tag=$(basename "$prompt"); tag="${tag%.txt}"

  run_one "$tag-off1" "$prompt" "$BIN"
  run_one "$tag-off2" "$prompt" "$BIN"
  run_one "$tag-on1"  "$prompt" "$BIN" cvec
  run_one "$tag-on2"  "$prompt" "$BIN" cvec
  off1=$(stream "$OUT/$tag-off1.log")
  off2=$(stream "$OUT/$tag-off2.log")
  on1=$(stream "$OUT/$tag-on1.log")
  on2=$(stream "$OUT/$tag-on2.log")

  status="ok"
  [ -n "$off1" ] || { echo "parity-cvec: $tag: OFF produced no TOKENS" >&2; fail=1; status="fail"; }
  [ -n "$on1" ]  || { echo "parity-cvec: $tag: ON produced no TOKENS"  >&2; fail=1; status="fail"; }
  if [ "$off1" != "$off2" ]; then
    echo "parity-cvec: $tag: cvec OFF is not deterministic" >&2; fail=1; status="fail"
  fi
  if [ "$on1" != "$on2" ]; then
    echo "parity-cvec: $tag: cvec ON is not deterministic" >&2; fail=1; status="fail"
  fi
  if [ -n "$REF_BIN" ]; then
    run_one "$tag-ref" "$prompt" "$REF_BIN"
    ref=$(stream "$OUT/$tag-ref.log")
    if [ "$off1" != "$ref" ]; then
      echo "parity-cvec: $tag: cvec OFF differs from the reference binary" >&2; fail=1; status="fail"
    fi
  fi
  ntok=$(printf '%s\n' "$off1" | sed 's/^TOKENS //' | awk -F, '{print NF}')
  printf '%-10s %-4s OFF/ON %s tokens, %s\n' "$tag" "$status" "$ntok" \
    "$([ "$off1" = "$on1" ] && echo 'stream unchanged by the vector' || echo 'stream steered')"
done

if [ "$fail" -ne 0 ]; then
  echo "parity-cvec: FAILED (logs in $OUT)" >&2
  exit 1
fi
echo "parity-cvec: all checks passed (logs in $OUT)"
