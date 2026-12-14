#!/usr/bin/env bash
# prof-prefill.sh — B70_PROF=1 prefill profile for one engine-direct binary.
#
# Runs 4K and 60K prompts through the engine's stdin --serve protocol (F <ids>) so a
# long prompt never hits MAX_ARG_STRLEN(128 KB), collects the B70_PROF:prefill table,
# and prints additive phase buckets (MoE / attention / GDN / TP-allreduce / ...) plus
# the top individual prefill phases. Does NOT take gpu.lock or touch systemd; run it
# inside the operator's GPU window.
#
# Prompt files default to generated corpus text (16000 B ~ 4K tokens, 240000 B ~ 60K
# tokens); pass --prompt-4k/--prompt-60k to use fixed files.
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
MTP=7
PROMPT_4K=""
PROMPT_60K=""
OUT="$ROOT/build/prof-prefill"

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
    --prompt-4k)    PROMPT_4K="$2"; shift 2 ;;
    --prompt-60k)   PROMPT_60K="$2"; shift 2 ;;
    --out)          OUT="$2"; shift 2 ;;
    -h|--help)      sed -n '2,17p' "$0"; exit 0 ;;
    *) echo "prof-prefill: unknown option $1" >&2; exit 2 ;;
  esac
done

[ -x "$BIN" ]   || { echo "prof-prefill: no executable at $BIN" >&2; exit 2; }
[ -n "$MODEL" ] || { echo "prof-prefill: pass --model or set B70_MODEL" >&2; exit 2; }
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
[ -s "$PROMPT_4K" ]  || { echo "prof-prefill: missing 4K prompt $PROMPT_4K" >&2; exit 2; }
[ -s "$PROMPT_60K" ] || { echo "prof-prefill: missing 60K prompt $PROMPT_60K" >&2; exit 2; }

COMMON_ARGS=(--model "$MODEL" --cards "$CARDS" --ctx "$CTX" --kv "$KV" --mode "$MODE")
[ -n "$PLE" ] && COMMON_ARGS+=(--ple "$PLE")
MTP_ARGS=()
if [ "$MTP" -gt 0 ]; then
  MTP_ARGS=(--mtp "$MTP" --mtp-adaptive --mtp-depth-decay 0.95 --mtp-tau-cum 0.10 --mtp-tau 0.8)
else
  MTP_ARGS=(--mtp 0)
fi

parse_profile() {
  local err="$1" tag="$2" ntok="$3"
  awk -v tag="$tag" -v ntok="$ntok" '
    function bucket(l) {
      if (l ~ /^moe_/ || l ~ /^shexp_/) return "MoE"
      if (l ~ /^qsa_/) return "Attention (QSA)"
      if (l ~ /^gdn_/) return "GDN"
      if (l ~ /^hc_/) return "HC"
      if (l ~ /^tp_allreduce/) return "TP allreduce (sync, overlapped)"
      if (l ~ /^tp_/) return "TP wire/argmax"
      if (l ~ /^mtp_/) return "MTP"
      if (l ~ /^ple_/) return "PLE"
      return "Other"
    }
    function trim_num(s) { gsub(/[()+]/, "", s); return s }
    /^\[B70_PROF:prefill\] steps=/ {
      header = $0
      line = $0
      sub(/^\[B70_PROF:prefill\] /, "", line)
      n = split(line, f, " ")
      for (i = 1; i <= n; i++) {
        tok = trim_num(f[i])
        split(tok, kv, "=")
        key = kv[1]; val = kv[2]
        if (key == "steps") steps = val
        else if (key == "tokens") tokens = val
        else if (key == "wall") wall = val
        else if (key == "gpu_span") span = val
        else if (key == "gpu_busy") busy = val
        else if (key == "tp_sync") sync = val
        else if (key == "idle_gaps") idle = val
        else if (key == "host_outside_gpu") host_out = val
        else if (key == "launches") { sub(/\/step$/, "", val); launches = val }
      }
    }
    /^\[B70_PROF:prefill\] / {
      parts_n = split($0, p, " ")
      if (parts_n >= 8 && p[3] ~ /^[0-9]+(\.[0-9]+)?$/ && p[5] ~ /%$/) {
        lbl = p[2]
        ms = p[3] + 0
        mstok = p[4] + 0
        pct = p[5]; sub(/%$/, "", pct); pct += 0
        lnch = p[6] + 0
        gbs = p[8] + 0
        idx += 1
        labels[idx] = lbl; ms_a[idx] = ms; mstok_a[idx] = mstok
        pct_a[idx] = pct; lnch_a[idx] = lnch; gbs_a[idx] = gbs
        b = bucket(lbl)
        if (!(b in seen_b)) { seen_b[b] = 1; border[++bn] = b }
        bms[b] += ms; bpct[b] += pct; blnch[b] += lnch
      }
    }
    END {
      printf "\n## Prefill profile: %s (%s tok, steps=%s)\n", tag, ntok, (steps == "" ? "?" : steps)
      printf "wall=%s ms/step | gpu_span=%s | gpu_busy=%s ms/step | tp_sync=%s | idle_gaps=%s | host_outside_gpu=%s | launches=%s/step\n",
        (wall == "" ? "?" : wall), (span == "" ? "?" : span), (busy == "" ? "?" : busy),
        (sync == "" ? "?" : sync), (idle == "" ? "?" : idle),
        (host_out == "" ? "?" : host_out), (launches == "" ? "?" : launches)
      if (launches != "") {
        printf "launch floor (launches x 1.75 us) = %.3f ms/step (dispatch floor, not GPU idle)\n", launches * 1.75e-3
      }
      print "\n| bucket | ms/step | %wall | launches/step |"
      print "|---|---:|---:|---:|"
      fixed[1] = "MoE"; fixed[2] = "Attention (QSA)"; fixed[3] = "GDN"
      fixed[4] = "HC"; fixed[5] = "TP allreduce (sync, overlapped)"
      fixed[6] = "TP wire/argmax"; fixed[7] = "MTP"; fixed[8] = "PLE"; fixed[9] = "Other"
      for (i = 1; i <= 9; i++) {
        b = fixed[i]
        if (b in seen_b) printf "| %s | %.3f | %.1f%% | %.1f |\n", b, bms[b], bpct[b], blnch[b]
      }
      print "\nTop prefill phases (rows in report order, ms/step):"
      print "| phase | ms/step | ms/tok | %wall | launches/step | us/launch | GB/s |"
      print "|---|---:|---:|---:|---:|---:|---:|"
      limit = (idx < 16 ? idx : 16)
      for (i = 1; i <= limit; i++) {
        printf "| %s | %.3f | %.3f | %.2f%% | %.1f | %.2f | %.1f |\n",
          labels[i], ms_a[i], mstok_a[i], pct_a[i], lnch_a[i],
          (lnch_a[i] > 0 ? 1000.0 * ms_a[i] / lnch_a[i] : 0.0), gbs_a[i]
      }
    }
  ' "$err"
}

run_one() {
  local tag="$1" pfile="$2"
  local fifo="$OUT/$tag.in.fifo" log="$OUT/$tag.stdout.log" err="$OUT/$tag.stderr.log"
  rm -f "$fifo"; mkfifo "$fifo"
  env LD_LIBRARY_PATH="${LD_LIBRARY_PATH:-}" \
      B70_XEBIT3="${B70_XEBIT3:-1}" \
      B70_MEM_RESERVE_MB="${B70_MEM_RESERVE_MB:-64}" \
      B70_IQ_SIGN_XOR="${B70_IQ_SIGN_XOR:-1}" \
      B70_IQ3_MOE_DPAS="${B70_IQ3_MOE_DPAS:-1}" \
      B70_MOE_PREFETCH="${B70_MOE_PREFETCH:-1}" \
      B70_PROF=1 \
      "$BIN" "${COMMON_ARGS[@]}" "${MTP_ARGS[@]}" --serve < "$fifo" > "$log" 2> "$err" &
  local pid=$!
  exec 3>"$fifo"
  local ready=0
  for _ in $(seq 1 900); do
    if grep -q '^@@READY' "$log" 2>/dev/null; then ready=1; break; fi
    if ! kill -0 "$pid" 2>/dev/null; then
      echo "prof-prefill: engine exited before @@READY ($tag)" >&2
      tail -20 "$err" >&2 || true
      exit 1
    fi
    sleep 0.2
  done
  if [ "$ready" != 1 ]; then
    kill "$pid" 2>/dev/null || true
    echo "prof-prefill: timeout waiting for @@READY ($tag)" >&2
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
    echo "prof-prefill: no @@IDS for $tag" >&2
    tail -20 "$err" >&2 || true
    exit 1
  fi
  local ids="${ids_line#@@IDS}"
  ids="${ids# }"
  local ntok
  ntok=$(printf '%s\n' "$ids" | wc -w)
  printf 'F %s\nQ\n' "$ids" >&3
  exec 3>&-
  if ! wait "$pid"; then
    echo "prof-prefill: engine failed ($tag)" >&2
    tail -20 "$err" >&2 || true
    exit 1
  fi
  rm -f "$fifo"
  echo "prof-prefill: $tag prompt=$pfile tokens=$ntok" >&2
  parse_profile "$err" "$tag" "$ntok"
}

{
  echo "# Prefill phase profile ($(date -u +%Y-%m-%dT%H:%MZ))"
  echo "bin=$BIN model=$MODEL ple=${PLE:-none} cards=$CARDS ctx=$CTX kv=$KV mode=$MODE mtp=$MTP"
  echo "env: B70_PREFILL_MODE=${B70_PREFILL_MODE:-chunked} B70_PREFILL_GRF256=${B70_PREFILL_GRF256:-0}"
  run_one 4k "$PROMPT_4K"
  run_one 60k "$PROMPT_60K"
} | tee "$OUT/prof-prefill.md"
