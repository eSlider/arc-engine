# Independent review + GitHub merge — 2dph contract 1.1 (issue #352, PR #351)

Date: 2026-12-16 UTC. Role: independent reviewer/merger (not author of PR #351). Host: brainstation.
Verdict: **PASS — merged via GitHub PR eSlider/2dph#88, Gitea main synced, no blocking defects found.** Prod 2dph was not deployed/restarted and its DB is unchanged.

## Result / SHAs

| Item | Value |
|---|---|
| GitHub PR | https://github.com/eSlider/2dph/pull/88 (MERGED, base `main`, head `feat/hybrid-evidence-contract`) |
| GitHub merge commit | `8da53c2e7436eca5a127db8f9220271deeecb5c3` (`Merge pull request #88 from eSlider/feat/hybrid-evidence-contract`) |
| Feature branch (both remotes) | `5e9e42d2545dd09f384335fa6a0d691cca0ad8d2` |
| Gitea main sync | fast-forward `19912d9..8da53c2`; `git ls-remote` Gitea and GitHub both `8da53c2e7436eca5a127db8f9220271deeecb5c3` |
| Local `/root/projects/2dph` `main` | fast-forwarded to `8da53c2` (clean tree; no deploy) |
| GitHub Actions `Tests` | run `49840844705`: Guard PASS, OCR PASS, Secret scan PASS, **Test PASS (6m26s)**; release/retention jobs skipped |
| Feature commits integrated | `dfa05ff` contract 1.1; `c70caac` merge of GitHub `570c167`; `5e9e42d` review fix (CLI `get --json` evidence shape) |
| Gitea PR #351 | commented + closed with link to GitHub PR #88 (base main fast-forwarded) |
| Rollback | GitHub `main`: `570c167b622c5326a6768522143e5e968ed2ee92`; Gitea `main`: `19912d995208769bdc7a35dbcb356daff215660f` / tag `pre-hybrid-20261216` / branch `backup/pre-hybrid-20261216`; or `git revert 8da53c2` |

## Code review diff PR #351

No blocking defects. Contract 1.1 is additive over 1.0 (same MAJOR): existing fields/CLI/MCP stay; provenance/status/evidence/graph_version/schema_version added to `/search`, `/get` (HTTP+CLI), `/stats`; `/evidence` and `/resolve` added (HTTP + MCP + OpenAPI 1.1), docs/skills updated. `status` rules deterministic (`expired > conflict > confirmed > unconfirmed`); explicit conflicts via SYNAPTIC `conflict`/`conflicts_with`; version chain derived on read; `/ingest` uses `Leaf.Normalize/Validate` + 400 mapping, preserves legacy `external_id` empty and repeat-upsert first `observed_at`/`created_at`; `created_at/updated_at` are additive idempotent `ALTER TABLE` migrations; no destructive migration, no secrets/PII in added code/logs.

### Found & fixed (non-blocking, commit `5e9e42d`)

- **CLI `brain/get --json` broke the 1.1 contract shape for nested `evidence[]`:** `MainGet` copied a YAML-oriented `Dict` into JSON, serializing evidence entries as `[{"K":"source","V":"..."}]` instead of `{source, loc, source_rev, observed_at, kind}` (would fail `ValidateGetResponse`). Fixed in `internal/brain/read.go` by marshaling `contract.GetResponse` for JSON (same shape as HTTP `/get`); regression test `TestMainGetJSONMatchesContract` in `internal/brain/provenance_test.go`. Verified on local 1.1 copy: CLI `get --json` now returns proper evidence objects.

### Non-blocking observations / follow-ups

1. **ANN snapshot v2 rebuild needed after deploy:** GitHub main's filter-aware ANN uses v2 snapshot with filter metadata; local copy of prod `vector.ann` (v1) logs `ann snapshot: stale format ... (current v2) — rebuild the index` and falls back to linear scan. No DB/schema break; run `ann` rebuild when deploying.
2. **Merged retrieval changes hybrid facts-first behavior:** filter-aware vector search returns nearest eligible `facts` for unrelated queries (issue #3 behavior). In local RAG e2e, a query for an info-only leaf (`nectarineinfo...`) returned the nearest confirmed fact (deterministic-only/verified) instead of grounded-llm/unconfirmed; before merging GitHub main, filtering after top-k yielded empty facts search. Consider a similarity/relevance threshold before deploying 2dph 1.1 with hybrid RAG.
3. `contract.ValidDay` (pre-existing) accepts `YYYY-MM-DD` with day up to 31 (e.g. `2026-02-30`); malformed shape/month/day 13+ rejected 400. Low.
4. CLI `brain-get/stats/search` still open DB without `config.Load` (pre-existing): cwd/executable root used; opening while serve holds RW fails in-process (pre-existing single-writer). Local test ran CLI with serve stopped.

## Conflict resolution (GitHub `570c167` into feature branch)

Merge commit `c70caac` (merge, not rebase/force). All 7 conflicted files resolved preserving both sides:

- `internal/brain/rank/rank.go`: kept GitHub `Filter`/`FilterHits` usage; kept contract `Hit` provenance fields (contract import only); removed obsolete `facts` filter code now in `filter.go`.
- `internal/brain/rank/query.go` (semantic): extended GitHub `FTSStmtFiltered` with feature provenance columns so both filtered/unfiltered FTS return `external_id/source_rev/loc/how/observed_at`.
- `internal/brain/search.go`: kept GitHub filter-aware `searchHitsEmb`/`escalatedFTS`/`queryVector(emb,limit,filter)`/`annQueryVector(filter)`/`scanVector(filter)` and added feature provenance column extraction + `applyProvenanceToHits`/`toJSONOut` provenance/graph_version.
- `internal/brain/read.go`: kept feature `lookupLeafProvenance` + `provenanceKVs`/`stringsToAny` and GitHub `evalFilteredGate`/`corpusHasSlice`/`dictFromMap`; removed obsolete duplicate `lookupLeaf`.
- `internal/brain/http.go` (semantic): `resolveClaim` calls filter-aware `queryFTS(claim, 10, rank.Filter{Root: root})`.
- `internal/brain/annbridge.go` (auto-merge): GitHub filtered ANN + tombstones kept; feature `leafHitByID` provenance columns kept.
- `README.md`, `docs/brain/{contract,memory-adr,read-contract}.md`: kept GitHub English i18n/rewrite and translated/merged contract 1.1 sections (observed_at/created_at/updated_at, status rules, graph_version, evidence/resolve, MCP/OpenAPI).

## Verification table

| Check | Result | Evidence |
|---|---|---|
| Code review diff #351 (additivity, status, evidence/resolve, ingest, migrations, security) | PASS | report above; one CLI JSON fix `5e9e42d` |
| `CC=gcc ... go vet ./...` | PASS | `logs/go-test-root-final.log` |
| `CC=gcc ... go test ./... -count=1` | PASS | all packages ok |
| `bin/cgo/zig go test -tags system_ladybug ./internal/brain ./internal/contract -count=1` | PASS | 65.7s brain + contract; later `TestMainGetJSONMatchesContract` PASS |
| `bin/cgo/zig go test -tags system_ladybug ./internal/brain/...` locally | ENV-LIMIT (non-blocking) | `internal/brain`, `ann` PASS; `rank`/`bench` fail linking with local zig ubsan symbols (`__ubsan_handle_*`), reproduces on clean GitHub `570c167`; plain `go test ./internal/brain/rank` PASS; GitHub CI `Test` PASS |
| `go test -race ./internal/brain/rank ./internal/contract ./pkg/httpapi ./pkg/brainclient` | PASS | `logs/go-test-race-cgo-free.log` |
| CI builds search/index/add/eval/bench/ann/serve/get/stats/read-contract/brain_client/facts self | PASS | `CI_BUILDS_OK` |
| GitHub Actions `Tests` | PASS | Test 6m26s, Guard/OCR/gitleaks pass |
| Local 2dph 1.1 on prod-DB copy (`:18630`) | PASS | `local-run.sh check`: 32/32 PASS (health, stats 1.1/schema/graph_version, search confirmed+2 evidence, get provenance, evidence statuses confirmed/missing/unconfirmed/expired/conflict/conflict, resolve, 400/405, ingest 400, repeat upsert preserves observed_at/created_at, legacy ingest, OpenAPI 1.1, MCP tools/call) |
| CLI vs HTTP (`brain-get --json`, `brain-stats --json`, `brain-search --json`) | PASS | after fix; HTTP read-contract gate PASS (contract_version 1.1) |
| Local hybrid RAG e2e (real `b70_engine` + prod `arc-engine-serve` from `b7c4551d`, GPU via `arc-window.sh --tag review-2dph-352`) | PASS | confirmed -> `deterministic-only/verified`, evidence status `confirmed`, 2 sources (`reva351alpha`,`revb351beta`); conflict -> `deterministic-only/conflict`; unconfirmed -> `grounded-llm/unconfirmed`, `(not confirmed)` present, loops=1; expired -> `grounded-llm/unconfirmed`, statuses `expired`+`unconfirmed`, `(not confirmed)`; stream final chunk has `evidence[]`+`hybrid` (`verified`); `GET /v1/evidence/{id}` pack/trace; metrics 5 requests/3 deterministic/2 grounded-llm, classes verified 2/unconfirmed 2/conflict 1 |
| GitHub PR CI before merge | PASS | `logs/pr-checks-watch.log` |
| Gitea/GitHub main sync | PASS | both `ls-remote` main = `8da53c2e7436eca5a127db8f9220271deeecb5c3` |
| Product DB / service untouched | PASS | prod 2dph `/health` ok, contract 1.0, total 1416, facts 15/info 1401; DB sha256/mtime unchanged; prod arc-engine active, `/health ok`, vision true, restarts 0; test ports free, no test binaries |

## Local run instructions (owner)

Script: `/tmp/opencode/review-2dph-351/local-run.sh` (isolated stand; never writes prod DB/config/etc; prod 2dph `:8630` untouched).

```bash
cd /tmp/opencode/review-2dph-351
./local-run.sh all        # build (if needed) + copy prod DB -> 2dph-root + start :18630 + check + GPU RAG window + stop
# or step by step:
./local-run.sh build      # builds from WT (default ./wt, else /root/projects/2dph); copies prod arcserve binary only if missing
./local-run.sh copy-db    # fresh read-only copy of prod kb.lbug/.wal + vector.ann into ./2dph-root
./local-run.sh start      # isolated 2dph 1.1 on 127.0.0.1:18630 (KB_ROOT=./2dph-root)
./local-run.sh check      # 32 assertions: health/stats/search/get/evidence/resolve/ingest/MCP/OpenAPI
./local-run.sh rag        # GPU window via /root/projects/e2b-tiler/bin/arc-window.sh (stops/restores prod arc-engine)
./local-run.sh stop       # stop isolated 2dph/arcserve, free ports 18630/18092
./local-run.sh examples   # curl examples for :18630 and :18092
```

Notes: `rag` briefly pauses prod `arc-engine` through `arc-window.sh` (owner GPU-window protocol) and points local arcserve `:18092` to local 2dph `:18630`; it never touches prod 2dph `:8630`. `RAG_TAG=...` overrides window tag. Artifacts: `/tmp/opencode/review-2dph-351/{REPORT.md,local-run.sh,window-rag.sh,json/,logs/}`.

## Prod state (after tests)

- Prod 2dph `:8630`: `/health {"status":"ok"}`; `/stats` `contract_version=1.0`, `total=1416`, `by_root={facts:15,info:1401}`, `db=/data/var/kb.lbug`; no deploy/restart; DB `/root/projects/2dph/var/kb.lbug` sha256 `cfed282f...8754`, mtime unchanged, `.wal` sha256 `bcc446fc...2dd` unchanged (baseline `prod-db-before.*`).
- Prod arc-engine `:8092`: `status:ok`, `vision:true`, `mtp:4`, `ctx:262144`, `restarts:0`; systemd `active`, `NRestarts=0`; `/v1/models` has `qwen4-35b-a3b` and `qwen4-35b-a3b-rag`.
- Test stands stopped; ports 18630/18092/17830/18730 free; no test binaries; prod `b70_engine` only.
