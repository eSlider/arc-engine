#!/usr/bin/env bash
# bench-df2-depth.sh — E16 A/B stand for the adaptive spec depth: one prefill + decode run per depth policy,
# one table row per run, greedy-TOKENS parity across the policies, and a per-config median at the end.
#
# A "config" is a label plus the engine env that selects the policy, e.g.
#   legacy:                                   (no env: the Wave-8C EWMA, the default)
#   window8:B70_DF2_DEPTH_WINDOW=8            (Wave-8K sliding window, default hysteresis)
#   window8:B70_DF2_DEPTH_WINDOW=8,B70_DF2_DEPTH_HYST=0.5
#
# The policies only change speed, so every run of a prompt must print the same TOKENS line; the script fails
# otherwise, and also when a config is internally nondeterministic. Cross-policy TOKENS parity is checked only
# in lossless f16: under q8_0 KV the verify is not batch-invariant across M trajectories, so only per-config
# determinism is checked there.
#
# usage: b70-engine/scripts/bench-df2-depth.sh [options]
#   --bin PATH       b70_engine binary           (default: <repo>/build/b70_engine)
#   --model PATH     target GGUF                 (default: $B70_MODEL)
#   --drafter DIR    DFlash-2 drafter directory  (default: $B70_DF2_DIR)
#   --prompts LIST   prompt files, comma-separated (required)
#   --configs LIST   semicolon-separated label:ENV,ENV policies
#                    (default: legacy:;window4:B70_DF2_DEPTH_WINDOW=4;window8:B70_DF2_DEPTH_WINDOW=8)
#   --cards 0,1      visible cards               (default: 0,1)
#   --ctx N          context size                (default: 32768)
#   --gen N          generated tokens            (default: 256)
#   --runs N         runs per config per prompt   (default: 2)
#   --kv TYPE        KV type                     (default: q8_0)
#   --mode NAME      quality mode                (default: balanced)
#   --spec K         max draft depth             (default: 7)
#   --out DIR        log + tsv directory         (default: <repo>/build/bench-df2-depth)
set -euo pipefail

HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
ROOT="$(cd "$HERE/.." && pwd)"
BIN="$ROOT/build/b70_engine"
MODEL="${B70_MODEL:-}"
DRAFTER="${B70_DF2_DIR:-}"
PROMPTS=""
CONFIGS="legacy:;window4:B70_DF2_DEPTH_WINDOW=4;window8:B70_DF2_DEPTH_WINDOW=8"
CARDS="0,1"
CTX=32768
GEN=256
RUNS=2
KV=q8_0
MODE=balanced
SPEC=7
OUT="$ROOT/build/bench-df2-depth"

while [ $# -gt 0 ]; do
  case "$1" in
    --bin)     BIN="$2"; shift 2 ;;
    --model)   MODEL="$2"; shift 2 ;;
    --drafter) DRAFTER="$2"; shift 2 ;;
    --prompts) PROMPTS="$2"; shift 2 ;;
    --configs) CONFIGS="$2"; shift 2 ;;
    --cards)   CARDS="$2"; shift 2 ;;
    --ctx)     CTX="$2"; shift 2 ;;
    --gen)     GEN="$2"; shift 2 ;;
    --runs)    RUNS="$2"; shift 2 ;;
    --kv)      KV="$2"; shift 2 ;;
    --mode)    MODE="$2"; shift 2 ;;
    --spec)    SPEC="$2"; shift 2 ;;
    --out)     OUT="$2"; shift 2 ;;
    -h|--help) sed -n '2,27p' "$0"; exit 0 ;;
    *) echo "bench-df2-depth: unknown option $1" >&2; exit 2 ;;
  esac
done

[ -x "$BIN" ]     || { echo "bench-df2-depth: no b70_engine at $BIN (build first, or pass --bin)" >&2; exit 2; }
[ -n "$MODEL" ]   || { echo "bench-df2-depth: pass --model or set B70_MODEL" >&2; exit 2; }
[ -n "$DRAFTER" ] || { echo "bench-df2-depth: pass --drafter or set B70_DF2_DIR" >&2; exit 2; }
[ -n "$PROMPTS" ] || { echo "bench-df2-depth: pass --prompts (comma-separated prompt files)" >&2; exit 2; }

mkdir -p "$OUT"
if [ "${SETVARS_COMPLETED:-0}" != "1" ] && [ -f /opt/intel/oneapi/setvars.sh ]; then
  source /opt/intel/oneapi/setvars.sh >/dev/null 2>&1 || true
fi

# The cards are exclusive: another --serve / bench on the same cards invalidates the numbers.
if pgrep -f 'b70_engine .*--serve' >/dev/null 2>&1; then
  echo "bench-df2-depth: WARNING a b70_engine --serve is running; the cards must be free for valid numbers" >&2
fi

# B70_DF2_STATS=1: the request stats line carries avg_drafted (the depth actually used) — the table's avg_nd.
STATS_ENVS=(B70_DF2_STATS=1)

# field <log> <regex> — the first capture group of the first match (empty when absent).
field() { grep -m1 -oE "$2" "$1" 2>/dev/null | sed -E "s|$2|\\1|" || true; }

: > "$OUT/runs.tsv"
fail=0
printf '%-8s %-16s %-4s %10s %10s %8s %8s %-10s\n' config prompt run "prefill" "decode" accept avg_nd tokens

for spec_cfg in ${CONFIGS//;/ }; do
  label="${spec_cfg%%:*}"
  env_csv="${spec_cfg#*:}"
  envs=()
  if [ -n "$env_csv" ]; then
    IFS=',' read -r -a _pairs <<< "$env_csv"
    for kv in "${_pairs[@]}"; do
      case "$kv" in
        *=*) envs+=("$kv") ;;
        *) echo "bench-df2-depth: bad config '$spec_cfg' (expected label:KEY=VAL,KEY=VAL)" >&2; exit 2 ;;
      esac
    done
  fi
  for pf in ${PROMPTS//,/ }; do
    [ -f "$pf" ] || { echo "bench-df2-depth: missing prompt $pf" >&2; exit 2; }
    pname=$(basename "$pf"); pname="${pname%.txt}"
    ref=""
    for r in $(seq 1 "$RUNS"); do
      log="$OUT/$label-$pname-$r.log"
      env "${STATS_ENVS[@]}" "${envs[@]}" "$BIN" --model "$MODEL" --cards "$CARDS" --ctx "$CTX" --gen "$GEN" --kv "$KV" \
          --mode "$MODE" --mtp 0 --dflash "$DRAFTER" --spec "$SPEC" \
          --prompt "$(cat "$pf")" > "$log" 2>&1 || { echo "bench-df2-depth: engine failed ($log)" >&2; exit 1; }
      ptps=$(field "$log" 'PREFILL [0-9]+ tok in [0-9.]+ ms \(([0-9.]+) tok/s\)')
      dtps=$(field "$log" 'DECODE  [0-9]+ tok in [0-9.]+ ms \(([0-9.]+) tok/s\)')
      acc=$(field "$log" 'accept=[0-9]+/[0-9]+ \(([0-9.]+)%\)')
      nd=$(field "$log" 'avg_drafted=([0-9.]+)')
      tok=$(grep -m1 '^TOKENS ' "$log" || true)
      digest=$(printf '%s' "$tok" | md5sum | cut -c1-10)
      [ -n "$ref" ] || ref="$tok"
      if [ "$tok" != "$ref" ]; then
        echo "bench-df2-depth: $label/$pname run $r TOKENS differ from run 1 (nondeterministic)" >&2; fail=1
      fi
      printf '%s\t%s\t%s\t%s\t%s\t%s\t%s\t%s\n' "$label" "$pname" "$r" "$ptps" "$dtps" "$acc" "$nd" "$digest" \
        >> "$OUT/runs.tsv"
      printf '%-8s %-16s %-4s %10s %10s %8s %8s %-10s\n' "$label" "$pname" "$r" "$ptps" "$dtps" "$acc" "$nd" "$digest"
    done
  done
done

# Cross-policy parity: one TOKENS digest per (prompt, run); a different digest is a parity break.
# Only meaningful in lossless f16: under q8_0 KV the verify is not batch-invariant across M trajectories
# (E16 prose diverged at generated token 63), so there we check internal determinism per policy only.
cross_parity=1
if [ "$MODE" != "lossless" ] || [ "$KV" != "f16" ]; then
  cross_parity=0
  echo "bench-df2-depth: cross-policy TOKENS parity skipped (mode=$MODE kv=$KV is not lossless f16; per-policy determinism above)"
fi
if [ "$cross_parity" = 1 ] && ! awk -F'\t' '{ key = $2 "\t" $3
    if (!(key in first)) first[key] = $8
    else if (first[key] != $8) bad[key] = 1 }
    END { for (k in bad) print "PARITY FAIL " k " -> " first[k] " vs another digest"
          exit (length(bad) > 0 ? 1 : 0) }' "$OUT/runs.tsv"; then
  fail=1
fi

printf '\nmedian decode tok/s (per config x prompt)\n'
# One awk pass over the tsv (no sort pipe: keep the harness free of SIGPIPE races); insertion sort per key.
awk -F'\t' '{ k = $1 "\t" $2
    if (!(k in seen)) { order[++cnt] = k; seen[k] = 1 }
    vals[k, ++n[k]] = $5 }
  END {
    for (j = 1; j <= cnt; ++j) {
      k = order[j]; c = n[k]
      for (a = 2; a <= c; ++a) {           # numeric insertion sort of the per-key tok/s list
        x = vals[k, a]; b = a - 1
        while (b >= 1 && vals[k, b] + 0 > x + 0) { vals[k, b + 1] = vals[k, b]; --b }
        vals[k, b + 1] = x
      }
      med = (c % 2) ? vals[k, (c + 1) / 2] : (vals[k, c / 2] + vals[k, c / 2 + 1]) / 2
      list = ""
      for (i = 1; i <= c; ++i) list = list (i > 1 ? " " : "") vals[k, i]
      split(k, kk, "\t")
      printf "%-8s %-16s %8.2f  (%s)\n", kk[1], kk[2], med, list
    }
  }' "$OUT/runs.tsv"

if [ "$fail" = 0 ]; then
  echo "bench-df2-depth: parity OK (logs: $OUT)"
else
  echo "bench-df2-depth: FAILURES (logs: $OUT)" >&2
fi
exit "$fail"
