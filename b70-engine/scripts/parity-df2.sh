#!/usr/bin/env bash
# parity-df2.sh — greedy token parity of DFlash-2 speculative decode against plain prefill+decode.
#
# The drafter may only change speed, never the sampled tokens: for every fixture prompt this runs
#   b70_engine ... --mtp 0                        (plain single-sequence trunk)
#   b70_engine ... --dflash <dir> --spec <k>      (same trunk + DFlash-2 verify)
# and fails when the TOKENS (or TEXT) lines differ. Both sides must additionally stick to their own
# token stream across --runs and across every --specs depth, so a nondeterministic path or a depth-
# dependent verify is caught too.
#
# usage: b70-engine/scripts/parity-df2.sh [options]
#   --bin PATH      b70_engine binary          (default: <repo>/build/b70_engine)
#   --model PATH    target GGUF                (default: $B70_MODEL)
#   --drafter DIR   DFlash-2 drafter directory (default: $B70_DF2_DIR)
#   --cards 0,1     visible cards              (default: 0,1)
#   --ctx N         context size               (default: 4096)
#   --gen N         generated tokens           (default: 128)
#   --spec K        draft depth                (default: 7; same as --specs K)
#   --specs K1,K2   draft depths to run        (each must match plain and the others)
#   --env K=V,K=V   extra engine env           (e.g. B70_DF2_DEPTH_WINDOW=8,B70_DF2_DEPTH_HYST=0.35)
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
SPECS="7"
ENV_LIST=""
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
    --spec)    SPECS="$2"; shift 2 ;;
    --specs)   SPECS="$2"; shift 2 ;;
    --env)     ENV_LIST="$2"; shift 2 ;;
    --runs)    RUNS="$2"; shift 2 ;;
    --prompts) PROMPTS="$2"; shift 2 ;;
    --out)     OUT="$2"; shift 2 ;;
    -h|--help) sed -n '2,23p' "$0"; exit 0 ;;
    *) echo "parity-df2: unknown option $1" >&2; exit 2 ;;
  esac
done

# --env K=V,K=V -> the array handed to `env` for every engine run (both sides; the plain trunk has no drafter).
ENVS=()
if [ -n "$ENV_LIST" ]; then
  IFS=',' read -r -a _pairs <<< "$ENV_LIST"
  for kv in "${_pairs[@]}"; do
    case "$kv" in
      *=*) ENVS+=("$kv") ;;
      *) echo "parity-df2: --env expects KEY=VAL (got '$kv')" >&2; exit 2 ;;
    esac
  done
fi
[ -n "${SPECS//,/}" ] || { echo "parity-df2: empty --specs" >&2; exit 2; }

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
  env "${ENVS[@]}" "$BIN" --model "$MODEL" --cards "$CARDS" --ctx "$CTX" --gen "$GEN" \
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
printf '%-10s %-6s %-5s %-18s %-18s %s\n' prompt run depth "plain head" "dflash2 head" "dflash2 decode"
for name in ${PROMPTS//,/ }; do
  case "$name" in
    rep|nat|short) prompt="$HERE/scripts/parity/$name.txt" ;;
    *)             prompt="$name" ;;
  esac
  [ -f "$prompt" ] || { echo "parity-df2: missing prompt fixture $prompt" >&2; exit 2; }
  tag=$(basename "$prompt"); tag="${tag%.txt}"   # log tag: a prompt path must not leak slashes into the log names

  # The plain trunk defines the token stream; every dflash2 depth (and every run of it) must reproduce it.
  base_ref=""
  for r in $(seq 1 "$RUNS"); do
    run_one "base-$tag-$r" "$prompt" --mtp 0
    b=$(stream "$OUT/base-$tag-$r.log")
    [ -n "$base_ref" ] || base_ref="$b"
    if [ "$b" != "$base_ref" ]; then
      echo "parity-df2: $tag plain run $r differs from run 1 (nondeterministic)" >&2; fail=1
    fi
  done
  df2_ref="" depth_ok=1
  for d in ${SPECS//,/ }; do
    for r in $(seq 1 "$RUNS"); do
      run_one "df2-$tag-d$d-$r" "$prompt" --mtp 0 --dflash "$DRAFTER" --spec "$d"
      t=$(stream "$OUT/df2-$tag-d$d-$r.log")
      [ -n "$df2_ref" ] || df2_ref="$t"
      if [ "$t" != "$df2_ref" ]; then
        echo "parity-df2: $tag dflash2 depth $d run $r differs from the first dflash2 run" >&2; fail=1; depth_ok=0
      fi
      printf '%-10s %-6s %-5s %-18s %-18s %s\n' "$tag" "run$r" "$d" \
        "$(printf '%s' "$base_ref" | cut -c8-25)" \
        "$(printf '%s' "$t" | cut -c8-25)" \
        "$(grep -m1 '^DECODE ' "$OUT/df2-$tag-d$d-$r.log" | sed 's/.*(\([0-9.]*\) tok\/s).*/\1 tok\/s/' || true)"
    done
  done
  if [ "$base_ref" = "$df2_ref" ] && [ "$depth_ok" = 1 ]; then
    ntok=$(printf '%s\n' "$base_ref" | sed 's/^TOKENS //' | awk -F, '{print NF}')
    printf '%-10s PARITY OK — %s greedy tokens identical at depth(s) %s (logs: %s)\n' "$tag" "$ntok" "$SPECS" "$OUT"
  else
    printf '%-10s PARITY FAIL — plain and dflash2 token streams differ\n' "$tag"
    fail=1
  fi
done

exit "$fail"
