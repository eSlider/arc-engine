#!/usr/bin/env bash
# parity-df2.sh — greedy token parity of DFlash-2 speculative decode against plain prefill+decode.
#
# The drafter may only change speed, never the sampled tokens: for every fixture prompt this runs
#   b70_engine ... --mtp 0                        (plain single-sequence trunk)
#   b70_engine ... --dflash <dir> --spec <k>      (same trunk + DFlash-2 verify)
# and fails when the TOKENS (or TEXT) lines differ. Both sides must additionally stick to their own
# token stream across --runs, so a nondeterministic path is caught too.
#
# usage: b70-engine/scripts/parity-df2.sh [options]
#   --bin PATH      b70_engine binary          (default: <repo>/build/b70_engine)
#   --model PATH    target GGUF                (default: $B70_MODEL)
#   --drafter DIR   DFlash-2 drafter directory (default: $B70_DF2_DIR)
#   --cards 0,1     visible cards              (default: 0,1)
#   --ctx N         context size               (default: 4096)
#   --gen N         generated tokens           (default: 128)
#   --spec K        draft depth                (default: 7)
#   --runs N        runs per side              (default: 1)
#   --prompts LIST  comma-separated fixture names or file paths (default: rep,nat,short)
#   --out DIR       log directory              (default: <repo>/build/parity-df2)
set -euo pipefail

HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
ROOT="$(cd "$HERE/.." && pwd)"
BIN="$ROOT/build/b70_engine"
MODEL="${B70_MODEL:-}"
DRAFTER="${B70_DF2_DIR:-}"
CARDS="0,1"
CTX=4096
GEN=128
SPEC=7
RUNS=1
PROMPTS="rep,nat,short"
OUT="$ROOT/build/parity-df2"

while [ $# -gt 0 ]; do
  case "$1" in
    --bin)     BIN="$2"; shift 2 ;;
    --model)   MODEL="$2"; shift 2 ;;
    --drafter) DRAFTER="$2"; shift 2 ;;
    --cards)   CARDS="$2"; shift 2 ;;
    --ctx)     CTX="$2"; shift 2 ;;
    --gen)     GEN="$2"; shift 2 ;;
    --spec)    SPEC="$2"; shift 2 ;;
    --runs)    RUNS="$2"; shift 2 ;;
    --prompts) PROMPTS="$2"; shift 2 ;;
    --out)     OUT="$2"; shift 2 ;;
    -h|--help) sed -n '2,20p' "$0"; exit 0 ;;
    *) echo "parity-df2: unknown option $1" >&2; exit 2 ;;
  esac
done

[ -x "$BIN" ]      || { echo "parity-df2: no b70_engine at $BIN (build first, or pass --bin)" >&2; exit 2; }
[ -n "$MODEL" ]    || { echo "parity-df2: pass --model or set B70_MODEL" >&2; exit 2; }
[ -n "$DRAFTER" ]  || { echo "parity-df2: pass --drafter or set B70_DF2_DIR" >&2; exit 2; }

mkdir -p "$OUT"
if [ "${SETVARS_COMPLETED:-0}" != "1" ] && [ -f /opt/intel/oneapi/setvars.sh ]; then
  # oneAPI runtimes for the SYCL backend (PATH/LD_LIBRARY_PATH only).
  source /opt/intel/oneapi/setvars.sh >/dev/null 2>&1 || true
fi

# run_one <tag> <prompt_file> <extra args...> — one engine invocation, logs to $OUT/<tag>.log
run_one() {
  local tag="$1" prompt="$2"; shift 2
  "$BIN" --model "$MODEL" --cards "$CARDS" --ctx "$CTX" --gen "$GEN" \
         --prompt "$(cat "$prompt")" "$@" > "$OUT/$tag.log" 2>&1
}

# stream <log> — the sampled TOKENS line, or a TEXT digest when the build prints no TOKENS.
stream() {
  local line
  line=$(grep -m1 '^TOKENS ' "$1" || true)
  if [ -n "$line" ]; then
    printf '%s\n' "$line"
  else
    grep -m1 '^TEXT ' "$1" | md5sum | cut -d' ' -f1
  fi
}

fail=0
printf '%-10s %-6s %-18s %-18s %s\n' prompt run "plain head" "dflash2 head" "dflash2 decode"
for name in ${PROMPTS//,/ }; do
  case "$name" in
    rep|nat|short) prompt="$HERE/scripts/parity/$name.txt" ;;
    *)             prompt="$name" ;;
  esac
  [ -f "$prompt" ] || { echo "parity-df2: missing prompt fixture $prompt" >&2; exit 2; }

  base_ref="" df2_ref=""
  for r in $(seq 1 "$RUNS"); do
    run_one "base-$name-$r" "$prompt" --mtp 0
    run_one "df2-$name-$r"  "$prompt" --mtp 0 --dflash "$DRAFTER" --spec "$SPEC"
    b=$(stream "$OUT/base-$name-$r.log")
    d=$(stream "$OUT/df2-$name-$r.log")
    [ -n "$base_ref" ] || base_ref="$b"
    [ -n "$df2_ref" ]  || df2_ref="$d"
    if [ "$b" != "$base_ref" ]; then
      echo "parity-df2: $name plain run $r differs from run 1 (nondeterministic)" >&2; fail=1
    fi
    if [ "$d" != "$df2_ref" ]; then
      echo "parity-df2: $name dflash2 run $r differs from run 1 (nondeterministic)" >&2; fail=1
    fi
    printf '%-10s %-6s %-18s %-18s %s\n' "$name" "run$r" \
      "$(printf '%s' "$b" | cut -c8-25)" \
      "$(printf '%s' "$d" | cut -c8-25)" \
      "$(grep -m1 '^DECODE ' "$OUT/df2-$name-$r.log" | sed 's/.*(\([0-9.]*\) tok\/s).*/\1 tok\/s/' || true)"
  done
  if [ "$base_ref" = "$df2_ref" ]; then
    ntok=$(printf '%s\n' "$base_ref" | sed 's/^TOKENS //' | awk -F, '{print NF}')
    printf '%-10s PARITY OK — %s greedy tokens identical (logs: %s)\n' "$name" "$ntok" "$OUT"
  else
    printf '%-10s PARITY FAIL — plain and dflash2 token streams differ\n' "$name"
    fail=1
  fi
done

exit "$fail"
