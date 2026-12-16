# Review/merge report — vad/e2b-tiler#787 (2dph PR #90 + arcserve PR #785, #354/#786)

Date: 2026-12-16 UTC. Reviewer/merger: independent subagent (not author).
Verdict: **PASS — both PRs merged; no blocking defects.**

## 1. Code review (diff)

### 2dph PR #90 (`df484ed38fc85ea27c4df6e150a8bb8168d3aef7`, base `8da53c2`)
- `internal/brain/rank/relevance.go`: deterministic, cgo-free gate; EN/DE/RU stopwords; lexical tokens in text+source+loc+external_id; FTS coverage ≥ 0.30; vector cosine ≥ 0.45 OR coverage ≥ 0.30 + cosine ≥ 0.12 + ≥ 0.75× best facts cosine; stopword-only query drops facts; non-facts (info) pass unchanged.
- Applied in `searchHitsEmb` (covers CLI/HTTP/MCP search paths and `/search` filtered+unfiltered) and `resolveClaim` (`/resolve` claims via FTS). Contract 1.1 response shape unchanged.
- Config `relevance.*` defaults enabled=true, 0.45/0.12/0.30/0.75; `etc/brain/config.yml` documented; disable via `relevance.enabled: false`. Tests added (rank unit + `TestRelevanceGateFactsE2E`); `docs/brain/read-contract.md` updated.
- No secrets/PII/prod-data changes.

### arcserve PR #785 (`7446e0ef0c1f1589a7d4f8b32acfe157f46ef326`, base `b7c4551d`)
- `internal/hybrid/relevance.go`: same stopword/token/prefix rules and thresholds as 2dph; pre-search filter drops weak facts in both pre and deduction loop, counts `EvidenceRejected`, trace `rejected=N`.
- `chooseRoute`: deterministic-only only for conflict (with relevance) or all confirmed + two-source (`AllSupported`) + `packRelevant`; otherwise grounded-llm. `VerifyAnswer`/`verifyAnswerWithOptions` downgrades weakly supported citations to `unconfirmed` (+ WeakSupport warning, `(not confirmed)` finalization); inferred path uses supportedConfirmed corpus.
- `Claim.Score` additive `omitempty`; `EvidencePack.Merge` keeps max score; metric `arc_serve_hybrid_evidence_rejected_total` exported in Prometheus; config `serve.hybrid.min_score|min_lexical_score|min_coverage|top_factor` defaults 0.45/0.12/0.30/0.75 with validation; docs + etc updated. 1.1 client/CLI/OpenAPI unchanged.
- No secrets/PII/prod-data changes.

### Non-blocking notes / risks
1. arcserve gate has no dedicated `enabled` switch (thresholds configurable; rollback is `serve.hybrid.enabled=false` or revert). 2dph has `relevance.enabled`.
2. arcserve defensive filter detects FTS by `score > 1.0` and accepts `score == 0` when lexically supported; upstream fixed 2dph pre-filters and rejects score<0.12, so this only matters for old/partial responses. Safe enough for merge; possible follow-up alignment.
3. Thresholds calibrated on prod 15-fact corpus + potion-multilingual-128M; prefix/stem heuristic (4-rune prefix) can match related words.
4. GitHub Actions OCR job failed twice due external Docker Hub rate-limit/auth (runner infrastructure); `Test`, `Guard`, `Secret scan (gitleaks)` passed. Diff doesn't touch OCR.

## 2. Tests (all run by reviewer)

2dph (`/tmp/opencode/wt-2dph-354`):
- `go test -race ./... -count=1` — PASS (all packages).
- `./bin/cgo/zig go build -tags system_ladybug -o /tmp/... ./bin/brain/search.go` — PASS.
- `./bin/cgo/zig go test -tags system_ladybug ./internal/brain ./internal/contract -count=1` — PASS (includes `TestRelevanceGateFactsE2E`, 92s).
- `go test -race ./internal/brain/rank ./internal/config ./internal/contract ./pkg/httpapi ./pkg/brainclient` — PASS.

arcserve (`/tmp/opencode/wt-e2b-354`):
- `go test -race ./internal/hybrid ./internal/arcserve ./cmd/arc-engine-serve -count=1` — PASS.
- `go vet ./...`, `go build ./...`, `CGO_ENABLED=1 go build -tags onnx ./...` — PASS.
- `go run ./cmd/docpipe stack config check -etc etc` — PASS.
- `go run ./cmd/docpipe canon schema -docs-check docs/document-types.md` — PASS.

## 3. Isolated system verification (prod untouched)

2dph fixed serve on prod-DB copy `/tmp/opencode/review-354/` :18640 (`KBSEARCH_NO_DAEMON=1`), prod DB sha unchanged (`b5524f65…`):
- `Einfache Zinsen` / `What is the formula for simple interest?` / `Zinsformel` → 1 confirmed fact `49baeb75…`.
- `What does docpipe do?`, `What is gator used for?`, `What is the capital of France?`, `What is e2b-tiler?`, `Summarize the brainstation GPU setup.` → 0 facts.
- info search `What does docpipe do?` root=info → 10 info hits; unfiltered capital → info only/no facts.
- `/resolve`: `Einfache Zinsen` confirmed, `What is the capital of France?` missing; `/openapi.json` valid.

arcserve fixed on temp config :18092, brain_url `:18640`, real LLM via `bin/arc-window.sh --tag review-354` (window 20:48:29–20:49:29 UTC, prod restored active/health ok/vision:true/restarts:0/NRestarts=0):

| query | route/class | answer/evidence |
|---|---|---|
| What does docpipe do? | grounded-llm/unconfirmed | `(not confirmed)`, info only |
| What is gator used for? | grounded-llm/unconfirmed | `(not confirmed)`, info only |
| What is the capital of France? | grounded-llm/unconfirmed | `(not confirmed)`, info only |
| What is e2b-tiler? | grounded-llm/unconfirmed | `(not confirmed)`, info only |
| Summarize the brainstation GPU setup. | grounded-llm/unconfirmed | `(not confirmed)`, weak entity fact not verified |
| Einfache Zinsen | deterministic-only/verified | `[E1]` 1 confirmed fact |
| What is the formula for simple interest? | deterministic-only/verified | `[E1]` 1 confirmed fact |
| Zinsformel | deterministic-only/verified | `[E1]` 1 confirmed fact |
| formula stream | deterministic-only/verified | final chunk evidence 1, verified |

Metrics fixed run: requests 9, deterministic-only 4, grounded-llm 5, verified 4, unconfirmed 5, evidence_rejected_total 0 (2dph prefiltered). Counter pathway verified with temporary `Metrics.ObserveHybrid(EvidenceRejected:3)` test emitting `arc_serve_hybrid_evidence_rejected_total 3`; author's old-prod-1.1 phase showed rejected=82 (unit `TestRelevanceGateRejectsFalseVerifiedOnUnrelatedQueries` asserts EvidenceRejected>0).
Prod DB sha256 before/after: kb.lbug `b5524f654608824e97a3c531f0a3302908136f64a95f75d36f5b3e681dec961e`; no `/etc`, unit, `dist`, `docpipe.db` changes; isolated stands stopped.

## 4. Merge / sync

- 2dph PR https://github.com/eSlider/2dph/pull/90 merged (`--merge --delete-branch=false`) at 2026-12-16T20:51:01Z.
  - Merge SHA: `c288845ddfe477e2061d3596409df3a49c483e3d` (main before/after single merge; PR #89 still open).
  - GitHub main = `c288845…`; Gitea `eSlider/2dph` main fast-forwarded to `c288845…`; local `/root/projects/2dph` main fast-forwarded clean.
  - CI: Test pass (10m), Guard pass, gitleaks pass; OCR fail external Docker Hub 429/auth (both attempts).
- arcserve PR https://git.produktor.io/vad/e2b-tiler/pulls/785 merged via `po merge 785` into `release/2.1` (branch deleted).
  - Merge SHA: `a0deec45792967872223fd430ef2dcabf266bbaf`; remote `release/2.1` = same; local `/root/projects/e2b-tiler` release/2.1 fast-forwarded clean.
- Rollback: 2dph `8da53c2e7436eca5a127db8f9220271deeecb5c3`; e2b `b7c4551da97cce24edff9c3b9d7df06f47514f25`.
- No prod deploy/restart/build of prod binaries.
