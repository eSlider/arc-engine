#!/usr/bin/env bash
# parity-lossless.sh — strict --mode lossless parity against the exact FP32 allreduce path (#579).
#
# For every fixture prompt this checks:
#   1. exact FP32 reference: --mode balanced --kv f16 --decode-wire f32 with
#      B70_ESIMD_HC_UP=0 B70_TP_PREFILL_Q16=0 (same TP schedule, explicit exact FP32 wire)
#   2. --mode lossless --mtp 0                         (forced FP32 prefill allreduce)
#   3. B70_TP_PREFILL_Q16=2 --mode lossless --mtp 0    (env override ignored in lossless)
#   4. --mode lossless --mtp 1 / --mtp 2               (MTP parity)
#   5. --mode lossless --dflash <dir> --spec <k>       (DFlash-2 parity, when --drafter is given)
# All of 2..5 must produce the same TOKENS as (1). The non-pipelined flat path
# (B70_TP_PIPELINED_PREFILL=0, 256-row chunks) is also measured and reported:
# its chunk schedule differs from the pipeline's micro-batches, so a long prompt
# can diverge on low-order arithmetic; --strict-flat turns those diffs into failure.
#
# usage: b70-engine/scripts/parity-lossless.sh [options]
#   --bin PATH      b70_engine binary          (default: <repo>/build/b70_engine)
#   --model PATH    target GGUF or XeBit dir   (default: $B70_MODEL)
#   --ple PATH      PLE shard / ngram file     (default: $B70_PLE, optional)
#   --drafter DIR   DFlash-2 drafter dir       (default: $B70_DF2_DIR, optional)
#   --cards 0,1     visible cards              (default: 0,1)
#   --ctx N         context size               (default: 4096)
#   --gen N         generated tokens           (default: 128)
#   --spec K        DFlash-2 draft depth       (default: 7)
#   --env K=V,K=V   extra engine env for all runs (e.g. B70_XEBIT3=1)
#   --prompts LIST  comma-separated fixture names or paths (default: rep,nat,short)
#   --flat-prompts  LIST fixtures where the non-pipelined flat path must match (default: rep,short)
#   --strict-flat   fail when the non-pipelined flat path differs on any fixture
#   --out DIR       log directory              (default: <repo>/build/parity-lossless)
set -euo pipefail

HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
ROOT="$(cd "$HERE/.." && pwd)"
BIN="$ROOT/build/b70_engine"
MODEL="${B70_MODEL:-}"
PLE="${B70_PLE:-}"
DRAFTER="${B70_DF2_DIR:-}"
CARDS="0,1"
CTX=4096
GEN=128
SPEC=7
ENV_LIST=""
PROMPTS="rep,nat,short"
FLAT_PROMPTS="rep,short"
STRICT_FLAT=0
OUT="$ROOT/build/parity-lossless"

while [ $# -gt 0 ]; do
  case "$1" in
    --bin)          BIN="$2"; shift 2 ;;
    --model)        MODEL="$2"; shift 2 ;;
    --ple)          PLE="$2"; shift 2 ;;
    --drafter)      DRAFTER="$2"; shift 2 ;;
    --cards)        CARDS="$2"; shift 2 ;;
    --ctx)          CTX="$2"; shift 2 ;;
    --gen)          GEN="$2"; shift 2 ;;
    --spec)         SPEC="$2"; shift 2 ;;
    --env)          ENV_LIST="$2"; shift 2 ;;
    --prompts)      PROMPTS="$2"; shift 2 ;;
    --flat-prompts) FLAT_PROMPTS="$2"; shift 2 ;;
    --strict-flat)  STRICT_FLAT=1; shift ;;
    --out)          OUT="$2"; shift 2 ;;
    -h|--help)      sed -n '2,31p' "$0"; exit 0 ;;
    *) echo "parity-lossless: unknown option $1" >&2; exit 2 ;;
  esac
done

ENVS=()
if [ -n "$ENV_LIST" ]; then
  IFS=',' read -r -a _pairs <<< "$ENV_LIST"
  for kv in "${_pairs[@]}"; do
    case "$kv" in
      *=*) ENVS+=("$kv") ;;
      *) echo "parity-lossless: --env expects KEY=VAL (got '$kv')" >&2; exit 2 ;;
    esac
  done
fi
[ -x "$BIN" ]   || { echo "parity-lossless: no b70_engine at $BIN (build first, or pass --bin)" >&2; exit 2; }
[ -n "$MODEL" ] || { echo "parity-lossless: pass --model or set B70_MODEL" >&2; exit 2; }

mkdir -p "$OUT"
if [ "${SETVARS_COMPLETED:-0}" != "1" ] && [ -f /opt/intel/oneapi/setvars.sh ]; then
  source /opt/intel/oneapi/setvars.sh >/dev/null 2>&1 || true
fi

# exact_ref_env: explicit exact FP32 wire + same pipeline schedule as lossless.
EXACT_ENVS=(B70_ESIMD_HC_UP=0 B70_TP_PREFILL_Q16=0)

# run_one <tag> <prompt_file> <env...> -- <args...>
run_one() {
  local tag="$1" prompt="$2"; shift 2
  local -a envs=()
  while [ $# -gt 0 ] && [ "$1" != "--" ]; do envs+=("$1"); shift; done
  shift || true
  local -a ple_args=()
  [ -z "$PLE" ] || ple_args=(--ple "$PLE")
  env "${ENVS[@]}" "${envs[@]}" "$BIN" --model "$MODEL" "${ple_args[@]}" --cards "$CARDS" \
      --ctx "$CTX" --gen "$GEN" --prompt "$(cat "$prompt")" "$@" > "$OUT/$tag.log" 2>&1
}

stream() {
  local line
  line=$(grep -m1 '^TOKENS ' "$1" || true)
  if [ -n "$line" ]; then
    printf '%s\n' "$line"
  else
    grep -m1 '^TEXT ' "$1" | md5sum | cut -d' ' -f1
  fi
}

in_list() { # value csv
  case ",$2," in *",$1,"*) return 0 ;; *) return 1 ;; esac
}

fail=0
printf '%-8s %-12s %-6s %-18s %-18s %s\n' prompt variant ref exact ref lossless result
for name in ${PROMPTS//,/ }; do
  case "$name" in
    rep|nat|short) prompt="$HERE/scripts/parity/$name.txt" ;;
    *)             prompt="$name" ;;
  esac
  [ -f "$prompt" ] || { echo "parity-lossless: missing prompt fixture $prompt" >&2; exit 2; }
  tag=$(basename "$prompt"); tag="${tag%.txt}"

  # 1. exact FP32 allreduce reference (same TP schedule as lossless, explicit q16=0).
  run_one "ref-$tag" "$prompt" "${EXACT_ENVS[@]}" -- \
          --mode balanced --kv f16 --decode-wire f32 --mtp 0
  exact=$(stream "$OUT/ref-$tag.log")
  ref_ok=1
  grep -q 'mode=balanced' "$OUT/ref-$tag.log" || { echo "parity-lossless: ref-$tag did not run balanced" >&2; ref_ok=0; }

  # Non-pipelined flat path (reported; required only for --flat-prompts or --strict-flat).
  run_one "flat-$tag" "$prompt" B70_TP_PIPELINED_PREFILL=0 B70_TP_PREFILL_Q16=0 -- \
          --mode lossless --mtp 0
  flat=$(stream "$OUT/flat-$tag.log")

  variants=(
    "pipeline|--|--mode lossless --mtp 0"
    "env-q16=2|B70_TP_PREFILL_Q16=2|--mode lossless --mtp 0"
    "mtp1|--|--mode lossless --mtp 1"
    "mtp2|--|--mode lossless --mtp 2"
  )
  if [ -n "$DRAFTER" ]; then
    variants+=("df2-k$SPEC|--|--mode lossless --mtp 0 --dflash $DRAFTER --spec $SPEC")
  fi

  for v in "${variants[@]}"; do
    IFS='|' read -r label venv vargs <<< "$v"
    vtag="$tag-${label//[^A-Za-z0-9_.-]/_}"
    envs=()
    [ "$venv" = "--" ] || envs=("$venv")
    # shellcheck disable=SC2086
    run_one "$vtag" "$prompt" ${envs[@]+"${envs[@]}"} -- $vargs
    got=$(stream "$OUT/$vtag.log")
    if [ "$got" = "$exact" ] && [ "$ref_ok" = 1 ]; then
      res="OK"
    else
      res="DIFF"
      fail=1
    fi
    printf '%-8s %-12s %-6s %-18s %-18s %s\n' "$tag" "$label" \
      "$(printf '%s' "$exact" | cut -c8-25)" "$(printf '%s' "$got" | cut -c8-25)" "$res"
  done

  if [ "$flat" = "$exact" ]; then
    printf '%-8s %-12s %-6s %-18s %-18s %s\n' "$tag" "flat-256" "-" \
      "$(printf '%s' "$exact" | cut -c8-25)" "$(printf '%s' "$flat" | cut -c8-25)" "OK"
  else
    printf '%-8s %-12s %-6s %-18s %-18s %s\n' "$tag" "flat-256" "-" \
      "$(printf '%s' "$exact" | cut -c8-25)" "$(printf '%s' "$flat" | cut -c8-25)" "DIFF(schedule)"
    if [ "$STRICT_FLAT" = 1 ] || in_list "$tag" "$FLAT_PROMPTS"; then
      echo "parity-lossless: flat path differs on $tag (non-pipelined 256-row schedule)" >&2
      fail=1
    fi
  fi
done

exit "$fail"
