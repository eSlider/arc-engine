# #773 system/e2e test report — hybrid 2dph↔arcserve

Date: 2026-12-16 UTC. Host: brainstation. Prod untouched (read-only checks; GPU used only inside `arc-window.sh`).

## Stands and commands
- 2dph branch worktree `/tmp/opencode/wt-2dph-347` @ `dfa05ffb` (PR #351), built to `/tmp/opencode/hybrid-systest/bin/brain-serve` with `bin/cgo/zig go build -tags brain_serve,system_ladybug ./bin/brain/serve.go`.
- Isolated 2dph stand on `127.0.0.1:18630`, root `/tmp/opencode/hybrid-systest/2dph-root`, copied prod DB + WAL (`kb.lbug`, `kb.lbug.wal`) before start; copy-migration ALTER verified; prod DB never opened by the stand.
- e2b branch worktree `/tmp/opencode/wt-e2b-771` @ `97300d9f` (PR #772), built to `/tmp/opencode/hybrid-systest/bin/arc-engine-serve`.
- GPU windows (prod stopped/restored by owner script):
  - `bin/arc-window.sh --tag hybrid-systest -- bash /tmp/opencode/hybrid-systest/window-hybrid.sh` rc=0 (59s, prod restore 16s).
  - `bin/arc-window.sh --tag hybrid-systest-fix -- bash /tmp/opencode/hybrid-systest/window-fixcheck.sh` rc=0 (40s, prod restore 16s).
- Isolated serve used prod `b70_engine` binary + prod model in the window, `--etc /tmp/opencode/wt-e2b-771/etc`, `--serve-listen 127.0.0.1:18092`, `system_cache_bases=0`/NVMe disabled (prod cache not touched), `--serve-hybrid-enabled --serve-hybrid-brain-url http://127.0.0.1:18630 --serve-hybrid-brain-timeout 2s --serve-hybrid-max-loops 1 --serve-hybrid-max-repairs 1 --serve-hybrid-top-k 1`. Disabled-mode run used same args without hybrid flags.
- Stub 2dph 1.1 (`/tmp/opencode/hybrid-systest/stub/main.go`, built to `bin/stub`) on `18630` for ACL/timeout/unknown/repair crafted cases.
- Unit tests: 2dph `bin/cgo/zig go test -tags=system_ladybug ./internal/brain ./internal/contract` + `CGO_ENABLED=0 go test ./pkg/httpapi ./internal/contract` green; e2b `go test ./internal/hybrid ./internal/arcserve ./cmd/arc-engine-serve` green.

## 2dph contract 1.1 results (isolated copy)
- Migration/ALTER on copy OK (`kb.lbug` content unchanged; WAL updated); `/stats` and `/search` expose `contract_version 1.1`, `schema_version 1.1`, `graph_version`; `/get` exposes provenance (`source_rev/loc/how/observed_at/valid_from/valid_to/created_at/updated_at`, `evidence[]`, `status`), `graph_version`.
- Synthetic ingest: 2-source facts → `confirmed`, info → `unconfirmed`, expired → `expired`, hypothesis → `conflict`, explicit `/addedge type=conflict` → both sides `conflicts_with`, version chain by `(source, external_id)` → `supersedes`/`superseded_by`.
- `/evidence?ids=` preserves order, missing → `{found:false,status:"missing"}`, `as_of` expiry works, invalid/empty/65 ids → HTTP 400, method mismatch → 405.
- `/resolve` ids+claims, aggregate status precedence, `include_evidence:false`, missing claim → `missing`, invalid bodies → 400.
- MCP `/mcp`: `tools/list` has `evidence`/`resolve`; `tools/call` mirrors HTTP; invalid args are `isError:true`. OpenAPI version `1.1`, `/evidence` + `/resolve` paths present.
- `/ingest` validation rejects bad `valid_from`/`observed_at`/empty text/source with 400; repeat upsert keeps first `observed_at` and `created_at`, updates `updated_at`; `graph_version` changes after write.
- New hybrid client vs prod 2dph `:8630` (1.0 read-only): `/search` + `/get` work; `/evidence` + `/resolve` return `ErrUnsupported` (HTTP 404) → fallback shape works; `Process` degrades to `(not confirmed)`/abstain, no error.
- New hybrid client vs local 1.1: `/evidence` decode works (provenance/status/sources); `/resolve` mixed ids+claims fixed (see below).

## arcserve system results (real b70_engine + real LLM)
- Hybrid enabled against local 2dph: deterministic-only verified (facts 2-source, answer `[E1]`, evidence/status, `GET /v1/evidence/{id}` pack+trace, stream final chunk evidence+hybrid); grounded-llm info leaf → `(not confirmed)`, loop=1, stream+non-stream; conflict → deterministic conflict answer; expired → grounded-llm unconfirmed with expired evidence; metrics `arc_serve_hybrid_*` populated.
- Stub phase: ACL denied (no principal) → unknown abstain + `evidence_denied`; ACL allowed (`X-Hybrid-Principal: alice`) → deterministic verified; unknown → unknown abstain 200; stub conflict → conflict; 2dph timeout (~9s < overall) → HTTP 200 abstain, no 500; repair path real LLM: first answer forced unsupported `7`, `repair` call rewrote to evidence word `seven`, `repairs=1`, class `unconfirmed` because info source, answer has `(not confirmed)`.
- Hybrid disabled: `/v1/models` normal, chat + vision return normal `OK`/`red` without `evidence`/`hybrid`; `/v1/evidence/{id}` 404; metrics had no hybrid series (after fix; before fix 32 zero series).
- Normal prod `:8092` control before/after: `/v1/models`, chat, stream, vision (`red` on synthetic red PNG) all OK.
- Logs scan: isolated/arcserve/stub/window logs contain no prompt/claim text (only counts/route/class); artifacts sanitized (metadata-only for two real-corpus info runs).

## Bugs found and fixed (feature branch only)
- `vad/e2b-tiler` branch `feat/hybrid-detective`, commit `97300d9f`:
  1. `serve.hybrid.enabled=false` still exported zero-valued `arc_serve_hybrid_*` metrics despite docs saying metrics unchanged; now gated by enabled, regression test added.
  2. Hybrid client `/resolve` with both `ids` and `claims` returned only one list (actual 2dph 1.1 puts ids in `results[]` and claim verdicts in `claims[]`); now combines/dedups both, test added.
- `eSlider/2dph` branch `feat/hybrid-evidence-contract`: no source changes needed; SHA remains `dfa05ffb` (PR #351).
- Observations (not bugs): real 2dph vector search returns nearest neighbors for unknown queries, so hybrid may route to grounded-llm/(not confirmed) instead of `unknown`; 2dph 1.1 branch has no ACL column, so ACL filter verified via stub matching Claim ACL metadata.

## Push / SHAs
- `feat/hybrid-detective` pushed to `git.produktor.io`; `ls-remote` = `97300d9ff36ba33dd0d21a871aa4e66c25c1e7ad` (PR #772 updates).
- `feat/hybrid-evidence-contract` `ls-remote` = `dfa05ffb0f3dc1c7bef0d517a11d6c45edab5a8c` (PR #351 updates).
- No merge/deploy to main/release.

## Prod state after tests / rollback
- `arc-engine.service` active, `/health` status ok, vision true, restarts 0 (restored by arc-window after both windows); `/v1/models` qwen4-35b-a3b present.
- Prod 2dph `:8630` health ok, contract_version 1.0, total 1416 (facts 15, info 1401).
- Prod DB checksums+mtime identical to before (`prod-db-before.sha256` / `.stat`); isolated copy at `/tmp/opencode/hybrid-systest/2dph-root/var/kb.lbug`.
- Prod code/config/etc/dist untouched; `/root/projects/e2b-tiler` on `release/2.1` clean, `/root/projects/2dph` on `main` clean; no docpipe containers were running before/after.
- Isolated serve/stub/local-2dph stopped; ports 18092/18630 free; no stray `b70_engine`.
- Rollback of the only code change: `git revert 97300d9f` on `feat/hybrid-detective` (or return to `de8c519b`); no prod rollback needed.

Artifacts: `/tmp/opencode/hybrid-systest/{logs,json,REPORT.md,window.log,run.log,prod-db-before.sha256,prod-db-before.stat}`.
