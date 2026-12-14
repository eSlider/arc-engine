#!/usr/bin/env bash
# bench-prefill-grf256.sh — A/B the 256-GRF prefill instances (B70_PREFILL_GRF256=1)
# against the 128-GRF default on 4K and 60K prompts, engine-direct via stdin --serve.
#
# Checks:
#   - prefill tok/s and decode tok/s per config/prompt/run (A/B/A/B);
#   - md5 of the exact output (prefill next token + greedy generated tokens) across A/B;
#   - decode median must not regress beyond --decode-tol (default 2%).
# Does NOT take gpu.lock or touch systemd; run it inside the operator's GPU window.
set -euo pipefail

HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
ROOT="$(cd "$HERE/.." && pwd)"
BIN="$ROOT/build/b70_engine"
MODEL="${B70_MODEL:-}"
PLE="${B70_PLE:-}"
CARDS="0,1"
CTX=262144
KV=q8_0
MODE=balanced
MTP=0
GEN=64
RUNS=2
DECODE_TOL=0.02
PROMPT_4K=""
PROMPT_60K=""
OUT="$ROOT/build/bench-prefill-grf256"

while [ $# -gt 0 ]; do
  case "$1" in
    --bin)          BIN="$2"; shift 2 ;;
    --model)        MODEL="$2"; shift 2 ;;
    --ple)          PLE="$2"; shift 2 ;;
    --cards)        CARDS="$2"; shift 2 ;;
    --ctx)          CTX="$2"; shift 2 ;;
    --kv)           KV="$2"; shift 2 ;;
    --mode)         MODE="$2"; shift 2 ;;
    --mtp)          MTP="$2"; shift 2 ;;
    --gen)          GEN="$2"; shift 2 ;;
    --runs)         RUNS="$2"; shift 2 ;;
    --decode-tol)   DECODE_TOL="$2"; shift 2 ;;
    --prompt-4k)    PROMPT_4K="$2"; shift 2 ;;
    --prompt-60k)   PROMPT_60K="$2"; shift 2 ;;
    --out)          OUT="$2"; shift 2 ;;
    -h|--help)      sed -n '2,13p' "$0"; exit 0 ;;
    *) echo "bench-prefill-grf256: unknown option $1" >&2; exit 2 ;;
  esac
done

[ -x "$BIN" ]   || { echo "bench-prefill-grf256: no executable at $BIN" >&2; exit 2; }
[ -n "$MODEL" ] || { echo "bench-prefill-grf256: pass --model or set B70_MODEL" >&2; exit 2; }
mkdir -p "$OUT"

if [ "${SETVARS_COMPLETED:-0}" != "1" ] && [ -f /opt/intel/oneapi/setvars.sh ]; then
  # shellcheck disable=SC1091
  source /opt/intel/oneapi/setvars.sh >/dev/null 2>&1 || true
fi

make_prompt() {
  local target_bytes="$1" out="$2"
  local src="$OUT/_prompt_src.txt"
  if [ ! -s "$src" ]; then
    : > "$src"
    for f in "$ROOT"/README.md "$ROOT"/docs/*.md "$ROOT"/b70-engine/README.md; do
      [ -f "$f" ] && cat "$f" >> "$src"
    done
  fi
  : > "$out"
  while [ "$(wc -c < "$out")" -lt "$target_bytes" ]; do
    cat "$src" >> "$out"
  done
  head -c "$target_bytes" "$out" > "$out.tmp"
  mv "$out.tmp" "$out"
}

if [ -z "$PROMPT_4K" ]; then
  PROMPT_4K="$OUT/prompt4k.txt"
  make_prompt 16000 "$PROMPT_4K"
fi
if [ -z "$PROMPT_60K" ]; then
  PROMPT_60K="$OUT/prompt60k.txt"
  make_prompt 240000 "$PROMPT_60K"
fi
[ -s "$PROMPT_4K" ]  || { echo "bench-prefill-grf256: missing 4K prompt $PROMPT_4K" >&2; exit 2; }
[ -s "$PROMPT_60K" ] || { echo "bench-prefill-grf256: missing 60K prompt $PROMPT_60K" >&2; exit 2; }

COMMON_ARGS=(--model "$MODEL" --cards "$CARDS" --ctx "$CTX" --kv "$KV" --mode "$MODE")
[ -n "$PLE" ] && COMMON_ARGS+=(--ple "$PLE")
if [ "$MTP" -gt 0 ]; then
  MTP_ARGS=(--mtp "$MTP" --mtp-adaptive --mtp-depth-decay 0.95 --mtp-tau-cum 0.10 --mtp-tau 0.8)
else
  MTP_ARGS=(--mtp 0)
fi

run_case() {
  local config="$1" grf="$2" pname="$3" pfile="$4" run="$5"
  local tag="$config-$pname-$run"
  local fifo="$OUT/$tag.in.fifo" log="$OUT/$tag.stdout.log" err="$OUT/$tag.stderr.log"
  rm -f "$fifo"; mkfifo "$fifo"
  env LD_LIBRARY_PATH="${LD_LIBRARY_PATH:-}" \
      B70_XEBIT3="${B70_XEBIT3:-1}" \
      B70_MEM_RESERVE_MB="${B70_MEM_RESERVE_MB:-64}" \
      B70_IQ_SIGN_XOR="${B70_IQ_SIGN_XOR:-1}" \
      B70_IQ3_MOE_DPAS="${B70_IQ3_MOE_DPAS:-1}" \
      B70_MOE_PREFETCH="${B70_MOE_PREFETCH:-1}" \
      B70_PREFILL_MODE="${B70_PREFILL_MODE:-chunked}" \
      B70_PREFILL_GRF256="$grf" \
      "$BIN" "${COMMON_ARGS[@]}" "${MTP_ARGS[@]}" --serve < "$fifo" > "$log" 2> "$err" &
  local pid=$!
  exec 3>"$fifo"
  local ready=0
  for _ in $(seq 1 900); do
    if grep -q '^@@READY' "$log" 2>/dev/null; then ready=1; break; fi
    if ! kill -0 "$pid" 2>/dev/null; then
      echo "bench-prefill-grf256: engine exited before @@READY ($tag)" >&2
      tail -20 "$err" >&2 || true
      exit 1
    fi
    sleep 0.2
  done
  if [ "$ready" != 1 ]; then
    kill "$pid" 2>/dev/null || true
    echo "bench-prefill-grf256: timeout waiting for @@READY ($tag)" >&2
    exit 1
  fi
  local hex
  hex=$(od -An -tx1 -v "$pfile" | tr -d ' \n')
  printf 'E %s\n' "$hex" >&3
  local ids_line=""
  for _ in $(seq 1 600); do
    ids_line=$(grep -m1 '^@@IDS' "$log" 2>/dev/null || true)
    [ -n "$ids_line" ] && break
    if ! kill -0 "$pid" 2>/dev/null; then break; fi
    sleep 0.1
  done
  if [ -z "$ids_line" ]; then
    kill "$pid" 2>/dev/null || true
    echo "bench-prefill-grf256: no @@IDS for $tag" >&2
    tail -20 "$err" >&2 || true
    exit 1
  fi
  local ids="${ids_line#@@IDS}"
  ids="${ids# }"
  local ntok
  ntok=$(printf '%s\n' "$ids" | wc -w)
  printf 'F %s\nG %s\nQ\n' "$ids" "$GEN" >&3
  exec 3>&-
  if ! wait "$pid"; then
    echo "bench-prefill-grf256: engine failed ($tag)" >&2
    tail -20 "$err" >&2 || true
    exit 1
  fi
  rm -f "$fifo"

  local fed_ms done_ms fed_tok gen_n
  fed_ms=$(grep -m1 '^@@FED' "$log" | awk '{print $4}')
  gen_n=$(grep -m1 '^@@DONE' "$log" | awk '{print $2}')
  done_ms=$(grep -m1 '^@@DONE' "$log" | awk '{print $3}')
  [ -n "$fed_ms" ] && [ -n "$done_ms" ] || {
    echo "bench-prefill-grf256: missing @@FED/@@DONE ($tag)" >&2
    tail -20 "$err" >&2 || true
    exit 1
  }
  local md5
  md5=$({ grep -m1 '^@@FED' "$log" | awk '{print "FED", $3}'; grep '^@@TOK ' "$log" | awk '{print $2}'; } | md5sum | cut -d' ' -f1)
  local ptps dtps
  ptps=$(awk -v n="$ntok" -v ms="$fed_ms" 'BEGIN { printf "%.2f", n * 1000.0 / (ms > 0 ? ms : 1e-3) }')
  dtps=$(awk -v n="$gen_n" -v ms="$done_ms" 'BEGIN { printf "%.2f", n * 1000.0 / (ms > 0 ? ms : 1e-3) }')
  printf '%s\t%s\t%s\t%s\t%s\t%s\t%s\t%s\n' \
    "$pname" "$config" "$run" "$ntok" "$fed_ms" "$ptps" "$dtps" "$md5" >> "$OUT/runs.tsv"
  printf '%-8s %-4s %-3s ntok=%-6s prefill=%-9s ms/step=%-9s tok/s  decode=%-7s tok/s  md5=%s\n' \
    "$pname" "$config" "$run" "$ntok" "$fed_ms" "$ptps" "$dtps" "${md5:0:12}"
}

: > "$OUT/runs.tsv"
printf 'prompt config run ntok prefill_ms prefill_tps decode_tps md5\n'
for pname in 4k 60k; do
  pfile="$PROMPT_4K"; [ "$pname" = 60k ] && pfile="$PROMPT_60K"
  for run in $(seq 1 "$RUNS"); do
    run_case A 0 "$pname" "$pfile" "$run"
    run_case B 1 "$pname" "$pfile" "$run"
  done
done

fail=0
# Exact-output parity: every run of a prompt must produce the same md5.
if ! awk -F'\t' '{ k=$1
    if (!(k in ref)) ref[k]=$8
    else if (ref[k] != $8) { print "PARITY FAIL " k ": " ref[k] " vs " $8 > "/dev/stderr"; bad=1 } }
    END { exit bad ? 1 : 0 }' "$OUT/runs.tsv"; then
  fail=1
fi

printf '\nmedian summary\n'
printf '%-8s %-4s %12s %12s %s\n' prompt config prefill_tps decode_tps md5
awk -F'\t' '
  { k = $1 SUBSEP $2
    if (!(k in seen)) { order[++n] = k; seen[k] = 1 }
    pv[k, ++np[k]] = $6; dv[k, ++nd[k]] = $7; md[k] = $8
  }
  function sort_med(arr, key, cnt,   i, j, x) {
    for (i = 2; i <= cnt; ++i) {
      x = arr[key, i]; j = i - 1
      while (j >= 1 && arr[key, j] + 0 > x + 0) { arr[key, j + 1] = arr[key, j]; --j }
      arr[key, j + 1] = x
    }
    return (cnt % 2) ? arr[key, (cnt + 1) / 2] : (arr[key, cnt / 2] + arr[key, cnt / 2 + 1]) / 2
  }
  END {
    for (i = 1; i <= n; ++i) {
      k = order[i]; split(k, kk, SUBSEP)
      pm = sort_med(pv, k, np[k]); dm = sort_med(dv, k, nd[k])
      pmed[kk[1] SUBSEP kk[2]] = pm; dmed[kk[1] SUBSEP kk[2]] = dm
      printf "%-8s %-4s %12.2f %12.2f %s\n", kk[1], kk[2], pm, dm, substr(md[k], 1, 12)
    }
    for (i = 1; i <= 2; ++i) {
      pr = (i == 1) ? "4k" : "60k"
      if (!((pr SUBSEP "A") in pmed) || !((pr SUBSEP "B") in pmed)) continue
      pd = (pmed[pr SUBSEP "B"] / pmed[pr SUBSEP "A"] - 1.0) * 100.0
      dd = (dmed[pr SUBSEP "B"] / dmed[pr SUBSEP "A"] - 1.0) * 100.0
      printf "%-8s prefill A=%.2f B=%.2f (%+.2f%%) | decode A=%.2f B=%.2f (%+.2f%%)\n",
        pr, pmed[pr SUBSEP "A"], pmed[pr SUBSEP "B"], pd, dmed[pr SUBSEP "A"], dmed[pr SUBSEP "B"], dd
    }
  }' "$OUT/runs.tsv"

# Per-prompt decode non-regression gate (median B vs median A).
awk -F'\t' -v tol="$DECODE_TOL" '
  { k = $1 SUBSEP $2
    if (!(k in seen)) { order[++n] = k; seen[k] = 1 }
    dv[k, ++nd[k]] = $7
  }
  function sort_med(arr, key, cnt,   i, j, x) {
    for (i = 2; i <= cnt; ++i) {
      x = arr[key, i]; j = i - 1
      while (j >= 1 && arr[key, j] + 0 > x + 0) { arr[key, j + 1] = arr[key, j]; --j }
      arr[key, j + 1] = x
    }
    return (cnt % 2) ? arr[key, (cnt + 1) / 2] : (arr[key, cnt / 2] + arr[key, cnt / 2 + 1]) / 2
  }
  END {
    bad = 0
    for (i = 1; i <= n; ++i) {
      k = order[i]; split(k, kk, SUBSEP)
      if (kk[2] != "B") continue
      ka = kk[1] SUBSEP "A"
      if (!(ka in nd)) continue
      am = sort_med(dv, ka, nd[ka]); bm = sort_med(dv, k, nd[k])
      if (bm < am * (1.0 - tol)) {
        printf "DECODE REGRESSION %s %s: A=%.2f B=%.2f (> %.1f%% slower)\n",
          kk[1], kk[2], am, bm, tol * 100.0 > "/dev/stderr"
        bad = 1
      }
    }
    exit bad ? 1 : 0
  }' "$OUT/runs.tsv" || fail=1

if [ "$fail" = 0 ]; then
  echo "bench-prefill-grf256: parity OK, decode non-regression OK (logs: $OUT)"
else
  echo "bench-prefill-grf256: FAILURES (logs: $OUT)" >&2
fi
exit "$fail"
