#!/usr/bin/env bash
# gate-json-schema.sh — E32 GPU gate (run only when the GPU queue is free).
#
# Drives a live `b70_engine --serve`:
#   - J schema_hex for JSON-envelope tool calls (grep/read/run_shell): output
#     must be valid JSON for the schema, parse as a tool call, and report
#     json_complete=1.
#   - Unmasked path md5 of generated token ids on 3 fixed prompts (compare with
#     B70_GATE_BASELINE when set).
#   - Constrained vs unmasked decode ms/token ratio (B70_GATE_MAX_SLOWDOWN,
#     default 1.25).
#
# Required: B70_GATE_MODEL=/path/to/model.gguf-or-safetensors-dir
# Optional: B70_GATE_PLE (--ple PLE/n-gram file),
#           B70_GATE_ENGINE (default build/b70_engine),
#           B70_GATE_BASELINE (baseline engine for md5 parity),
#           B70_GATE_CARDS (default 0,1), B70_GATE_CTX (8192),
#           B70_GATE_KV (q8_0), B70_GATE_MODE (balanced), B70_GATE_MTP (0),
#           B70_GATE_MAX_TOKENS (256),
#           B70_GATE_MAX_SLOWDOWN (max constrained/unmasked ms/tok ratio, default 1.25),
#           B70_GATE_TIMEOUT (300s).
set -euo pipefail
ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
ENGINE="${B70_GATE_ENGINE:-$ROOT/build/b70_engine}"
BASELINE="${B70_GATE_BASELINE:-}"
MODEL="${B70_GATE_MODEL:?set B70_GATE_MODEL to the model path}"
PLE="${B70_GATE_PLE:-}"
CARDS="${B70_GATE_CARDS:-0,1}"
CTX="${B70_GATE_CTX:-8192}"
KV="${B70_GATE_KV:-q8_0}"
MODE="${B70_GATE_MODE:-balanced}"
MTP="${B70_GATE_MTP:-0}"
MAX_TOKENS="${B70_GATE_MAX_TOKENS:-256}"
MAX_SLOWDOWN="${B70_GATE_MAX_SLOWDOWN:-1.25}"
TIMEOUT="${B70_GATE_TIMEOUT:-300s}"

[ -x "$ENGINE" ] || { echo "gate: engine not executable: $ENGINE" >&2; exit 2; }
[ -e "$MODEL" ] || { echo "gate: model not found: $MODEL" >&2; exit 2; }
[ -z "$PLE" ] || [ -e "$PLE" ] || { echo "gate: PLE not found: $PLE" >&2; exit 2; }

ARGS=(-engine "$ENGINE" -model "$MODEL" -cards "$CARDS" -ctx "$CTX" -kv "$KV"
      -mode "$MODE" -mtp "$MTP" -max-tokens "$MAX_TOKENS"
      -max-slowdown "$MAX_SLOWDOWN" -timeout "$TIMEOUT")
[ -n "$PLE" ] && ARGS+=(-ple "$PLE")
[ -n "$BASELINE" ] && ARGS+=(-baseline-engine "$BASELINE")

cd "$ROOT/tools"
exec go run ./json-schema-gate "${ARGS[@]}" "$@"
