# #776 independent review/test — normal↔rag switch (#774) + feat/hybrid-detective @97300d9f

Date: 2026-12-16 UTC. Role: independent reviewer/tester (not author #774). Host: brainstation.
Prod untouched (read-only controls); GPU only via `bin/arc-window.sh`; isolated stands stopped after tests.

## Verdict

**READY to merge PR #775 into `feat/hybrid-detective` (and then `release/2.1` at PO decision) — no blocking defects.**
Code review: clean and matches #774; merge into `origin/feat/hybrid-detective` @ `97300d9f` is conflict-free and keeps both #773 fixes.
System tests: 31/31 scenarios PASS on combined binary with real `b70_engine`/LLM and isolated 2dph 1.1 (plus CLI config-error checks, row 32).
One documentation inaccuracy found (not blocking): fixed in separate pushed branch `review/fix-774` @ `b6b4b72f`; owner may cherry-pick or merge it with #775.
No PR merged, no deploy, no prod code/config/etc/DB changes.

## Integration / merge compatibility

- `origin/feat/hybrid-mode-switch` = `36d31f26` (2 commits on `de8c519b`: `fea40dbd` config, `36d31f26` server/tests/docs); PR #775 base `feat/hybrid-detective`, mergeable=yes.
- `origin/feat/hybrid-detective` = `97300d9f` (1 commit on `de8c519b`: #773 fixes).
- Integration worktree `/tmp/opencode/wt-review-776` from `97300d9f`, merged `36d31f26` -> merge commit `a823f6bc` (ort, no conflicts). #773 fixes preserved in merged tree:
  - `SetHybridEnabled(cfg.Serve.Hybrid.Enabled)` still gates `arc_serve_hybrid_*` (`internal/arcserve/server.go:43`, `internal/arcserve/metrics.go:312-318`);
  - `/resolve` results+claims combine in `internal/hybrid/client.go` still present;
  - `arc_serve_mode_requests_total` added alongside gated hybrid metrics.
- Feature branches were not modified (`ls-remote`: hybrid-detective `97300d9f`, hybrid-mode-switch `36d31f26`, 2dph hybrid-evidence-contract `dfa05ffb`).

## Code review summary (diff #775)

- Config: `serve.hybrid.mode` (`normal|rag`, flag `--serve-hybrid-mode`, env `DP_SERVE_HYBRID_MODE`, default `""`); `EffectiveMode()` (`internal/hybrid/config.go:50`): disabled -> normal, enabled+empty -> rag (PR #772 compatibility), enabled+mode -> mode; `Validate()` rejects unknown and `mode=rag` with `enabled=false`; example remains commented in `etc/arcserve/arcserve.yml`; no prod default/engine/docpipe changes.
- Per-request resolution (`internal/arcserve/server.go:286-327`): header `X-ArcServe-Mode` (trim + case-insensitive) > model `<alias>-rag` > server default. Unknown header -> 400 OpenAI envelope; disabled header rag / alias `-rag` -> 400; unknown model remains 404; disabled alias rejected even with header normal (alias is not a valid id while disabled) — tested/documented.
- `normal`: no hybrid call, no `evidence[]`/`hybrid` fields, normal JSON/SSE shape; `rag`: existing hybrid non-stream/stream/evidence/`GET /v1/evidence/{id}`/hybrid metrics. Tools/vision/tool-history in rag use normal path with `arcserve: hybrid bypass mode=rag` log and no hybrid metadata.
- `/v1/models`: base alias always; `<alias>-rag` only when `enabled=true`; both carry `context_length`/`max_model_len` from engine `ctx`.
- Logs/metrics: completion and hybrid-completion logs carry `mode=normal|rag`; `arc_serve_mode_requests_total{mode}` added; disabled mode exports no `arc_serve_hybrid_*` series (#773 fix verified).
- Security/PII: logs contain no prompt/claim/evidence text (scanned); error messages echo only metadata (header/alias); no secrets touched; prod-2dph 1.0 probe saved as sanitized metadata only.
- Tests added in #775 cover config/env/validation, header/alias/priority/case/invalid, disabled rollback, stream/non-stream, tools+vision bypass, `/v1/models`, legacy enabled+empty rag default, metrics/logs. On merged tree:
  - `go test -race -count=1 ./internal/hybrid ./internal/arcserve ./cmd/arc-engine-serve ./cmd/stack` — PASS
  - `go vet ./...`, `go build ./...`, `CGO_ENABLED=1 go build -tags onnx ./...` — PASS
  - `go run ./cmd/docpipe stack config check -etc etc` — PASS
  - CLI invalid configs (`--serve-hybrid-mode rag` with enabled=false, `--serve-hybrid-mode turbo`, `DP_SERVE_HYBRID_MODE=rag|turbo`) exit rc=2 with clear errors.

## Defects / risks

No blocking defects.

1. **Docs contradiction (fixed in `review/fix-774` @ `b6b4b72f`, non-blocking):**
   - `docs/arc-engine-serve.md:117-118` claimed logs/metrics unchanged when disabled, but #774 adds `mode` log field and `arc_serve_mode_requests_total` series;
   - `docs/arc-engine-serve.md:181-183`, `217-219` claimed base `<alias>` selects `normal`, while actual behavior (correct for #772 compatibility/default precedence) is: base alias follows server default, so with `enabled=true` and `mode` empty/`rag` base alias is RAG — verified by scenario `C_enabled_empty_defaults_rag`.
   - Fix branch `review/fix-774` (base `36d31f26`, docs-only, pushed to `git.produktor.io`, SHA `b6b4b72fa546bdf3d9334a010f795eeba42835a4`) clarifies both; docs-check/config-check/tests green on it.
2. **Low observation (non-blocking):** `internal/arcserve/metrics.go:378-385` emits `arc_serve_mode_requests_total{mode="rag"} 0` even with `enabled=false` (additive mode metric; `arc_serve_hybrid_*` correctly absent). If strict disabled metric-surface parity is required later, gate the rag series by enabled; current docs now state the additive metric.
3. **Low observation (non-blocking):** in `rag`, tools/vision/tool-history bypass executes normal path (`internal/arcserve/server.go:262-274`) but is counted/logged with resolved `mode=rag` (`ObserveMode` at `:211`); explicit `arcserve: hybrid bypass` log distinguishes it. Matches "resolved mode" semantics.
4. **Low behavior note:** `enabled=false` + model `<alias>-rag` returns 400 even if header `normal` is set (`resolveChatMode` validates alias before header). Consistent with `<alias>-rag` not existing while disabled; not a priority violation among valid modes.

## System test stand

- Combined arcserve binary `/tmp/opencode/review-774/arc-engine-serve` built from merged `a823f6bc` (sha256 `491a8c4a9ac76446abc0ca32117bba12ff61094e3c80cbb27bb76db309921597`).
- Isolated 2dph 1.1 from `/tmp/opencode/hybrid-systest/bin/brain-serve` (worktree `/tmp/opencode/wt-2dph-347` @ `dfa05ffb`) on `127.0.0.1:18631`, root `/tmp/opencode/review-774/2dph-root` (copy of prod-DB copy with #773 synthetic fixtures; prod DB never opened by stand).
- Counting reverse proxy `/tmp/opencode/review-774/brain-proxy` on `127.0.0.1:18630` forwarded to 2dph (counts every 2dph call; used to prove normal/disabled calls=0).
- GPU window: `bin/arc-window.sh --tag review-774-b --log /tmp/opencode/review-774/window-rerun.log -- bash /tmp/opencode/review-774/window-review774.sh` -> rc=0, 74s, prod restore 16s (first window `review-774` had only a harness `$(curl...)` capture bug; product results identical, see `results-run1-harnessbug.tsv`).
- Isolated serve on `127.0.0.1:18092` with prod `b70_engine` + real model, `--etc /tmp/opencode/wt-review-776/etc`, prod cache/NVMe disabled.

## Scenario matrix (all PASS)

| # | Scenario | Result | Evidence |
|---|---|---|---|
| 1 | `enabled=false` default: `/v1/models` one base id, ctx/max 262144, no `-rag` | PASS | A_models_disabled |
| 2 | `enabled=false` base normal non-stream: `OK`, no evidence/hybrid, 2dph calls=0 | PASS | A_normal_default |
| 3 | `enabled=false` base normal stream: `OK`, no meta, calls=0 | PASS | A_stream_normal |
| 4 | `enabled=false` header `rag` -> 400 disabled, calls=0 | PASS | A_header_rag_disabled_400 |
| 5 | `enabled=false` alias `-rag` -> 400 disabled, calls=0 | PASS | A_alias_rag_disabled_400 |
| 6 | `enabled=false` alias `-rag` + header `normal` -> 400, calls=0 | PASS | A_alias_rag_header_normal_disabled |
| 7 | header invalid `turbo` -> 400 mentioning header, calls=0 | PASS | A_header_invalid_400 |
| 8 | header `  RaG  ` disabled -> 400, calls=0 | PASS | A_header_rag_case_disabled |
| 9 | header `  NORMAL  ` -> 200 normal, calls=0 | PASS | A_header_normal_trim_case |
| 10 | tools normal -> 200, no meta, calls=0 | PASS | A_tools_normal |
| 11 | vision normal -> 200 `red`, no meta, calls=0 | PASS | A_vision_normal |
| 12 | `/v1/evidence/anything` disabled -> 404 | PASS | A_evidence_404 |
| 13 | disabled metrics: 0 `arc_serve_hybrid_*` lines (#773 fix); additive mode metric recorded | PASS | A_metrics_no_hybrid_series |
| 14 | `enabled=true, mode=normal`: `/v1/models` base + `-rag`, both ctx=262144 | PASS | B_models_two_ids_ctx |
| 15 | `enabled=true, mode=normal` default base -> normal `OK`, calls=0, no meta | PASS | B_mode_normal_default |
| 16 | `enabled=true, mode=normal` base stream -> `OK`, no meta, calls=0 | PASS | B_normal_stream |
| 17 | `mode=normal` + header `rag` -> deterministic RAG, `[E1] ... 47 minutes`, route verified, evidence=1, calls=1 | PASS | B_header_rag_deterministic |
| 18 | `GET /v1/evidence/{id}` -> 200 pack claims=1 | PASS | B_evidence_endpoint |
| 19 | `mode=normal` + alias `-rag` -> deterministic RAG verified | PASS | B_alias_rag |
| 20 | priority header `normal` > alias `-rag` -> normal `OK`, calls=0, no meta | PASS | B_priority_header_gt_alias |
| 21 | header `  RAG  ` trim/case -> deterministic RAG, calls=1 | PASS | B_header_case_trim_rag |
| 22 | header invalid in enabled mode -> 400, calls=0 | PASS | B_header_invalid_400 |
| 23 | tools + header `rag` bypass -> 200 tool_calls, no evidence/hybrid, calls=0 | PASS | B_tools_rag_bypass |
| 24 | vision + header `rag` bypass -> 200 `red`, no meta, calls=0 | PASS | B_vision_rag_bypass |
| 25 | RAG stream via alias `-rag` -> final chunk `evidence[]`+`hybrid`, calls=1 | PASS | B_rag_stream_alias |
| 26 | RAG stream via header + conflict fixture -> class `conflict` | PASS | B_rag_stream_header_conflict |
| 27 | enabled metrics: 32 hybrid lines, `mode_requests_total{normal}=3, {rag}=7`, `hybrid_requests_total=5` | PASS | B_metrics_hybrid_and_mode |
| 28 | `enabled=true`, `mode=""` -> base alias defaults to RAG (deterministic verified), calls=1 | PASS | C_enabled_empty_defaults_rag |
| 29 | `mode=""` default rag + header `normal` -> normal `OK`, calls=0 | PASS | C_header_normal_over_rag_default |
| 30 | explicit `mode=rag` + `/v1/models` base + `-rag` | PASS | D_mode_rag_explicit_models |
| 31 | prod 2dph `:8630` 1.0 read-only fallback: HTTP 200, `grounded-llm`/`unconfirmed`, loops=1, repairs=1, answer present (metadata only saved) | PASS | D_prod2dph_1_0_fallback |
| 32 | config errors: enabled=false+mode=rag / mode=turbo (CLI flag + env) -> rc=2 clear validation error | PASS | `logs/cfg-*.out` |

Logs scanned: no prompt/claim/evidence text in isolated serve logs; only route/class/counts/mode. Prod-2dph probe result stored only as sanitized summary (no corpus content).

## Prod controls / final state

Before and after tests (files `json/prod-*-before/after.*`):
- chat non-stream 200 `OK`, stream 200 ends `[DONE]`, vision 200 `red`, no `evidence`/`hybrid`; `/v1/models` base id only;
- `arc-engine.service` active, `/health` `status:ok`, `vision:true`, `restarts:0`, 1 `b70_engine`;
- prod 2dph `:8630` health ok, `contract_version 1.0`, `total 1416` unchanged; `kb.lbug`/`kb.lbug.wal` sha256+mtime identical to pre-test baseline;
- prod code/config/`/etc`/unit/`dist`/`docpipe.db` untouched; docpipe containers 0; main repo clean `release/2.1`, 2dph clean `main`;
- isolated serve/2dph/proxy stopped; ports 18092/18630/18631 free.

## SHAs / artifacts / rollback

- `review/fix-774` = `b6b4b72fa546bdf3d9334a010f795eeba42835a4` (docs-only, pushed to `git.produktor.io`; based on `36d31f26`).
- Integration merge `a823f6bc` exists only in temporary worktree (not pushed, feature branches unchanged).
- Feature branch SHAs unchanged: e2b `feat/hybrid-detective` `97300d9f`, `feat/hybrid-mode-switch` `36d31f26`; 2dph `feat/hybrid-evidence-contract` `dfa05ffb`.
- Rollback: `serve.hybrid.enabled=false` returns prod behavior (verified: RAG 400, no hybrid metrics, 0 2dph calls); code rollback `de8c519b`/`27b1b006`; docs fix optional.
- Artifacts: `/tmp/opencode/review-774/{REPORT.md,results.tsv,logs/,json/,window-rerun.log,window-review774.sh,prod-db-before.sha256}`; combined binary sha256 above.
