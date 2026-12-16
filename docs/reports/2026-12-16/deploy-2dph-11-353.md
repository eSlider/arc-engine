# #353 — deploy 2dph contract 1.1 + controlled prod stress (backup/rollback)

Date: 2026-12-16 UTC. Host: brainstation. Role: SE/devops subagent.
Verdict: **DEPLOYED — prod 2dph contract 1.1 is healthy; no rollback triggered.** Stress passed with 0 HTTP errors/restarts/OOM. One important RAG risk found (false `verified` on unrelated questions due facts-first nearest-neighbour retrieval), plus tight 2g memory headroom; follow-ups below.

## 1. Image / source / baseline → final

| Item | Before | After |
|---|---|---|
| `2dph-brain-1` image | local id `771e871e17d8`; running container image `sha256:bafc6709935ec0a8ef1ebb88a5de5679c105fbccb1081a699ca2fa70361c913f` | local id `42a4d48330ca`; running image `sha256:42a4d48330ca5c6b7f8a78b2c135db34efb8c1e009f2c8f80d11f1626bb439d0` |
| Tags | `ghcr.io/eslider/2dph:api` (old) | `:api-contract11-8da53c2` and `:api` (new); old kept as `:api-pre-hybrid-20261216T191459Z` (`771e871e17d8`) |
| Source | old image | clean `main` `8da53c2e7436eca5a127db8f9220271deeecb5c3` (GitHub PR #88 merge; repo clean, unchanged) |
| Build | — | `git archive 8da53c2` + repo `Dockerfile` target `api`; temp build ctx pre-seeded only `var/cache/zig-0.14.1` + host `lib-ladybug` to avoid slow zig download; source identical to `8da53c2` |
| `/stats` contract | `1.0` | `1.1` (`schema_version 1.1`, `graph_version 6e29af6b8a47884f`) |
| `/stats` counts | total 1416, facts 15, info 1401 | total 1416, facts 15, info 1401 |
| ANN | `loaded:true, len:291`, v1 (old params) | `loaded:true, len:1416`, v2 (`dim=256 nlist=2000 nprobe=2000`) |
| Container | healthy, restarts 0 | healthy, restarts 0, OOM false (`StartedAt 19:22:52Z`) |

Baseline files (saved in `/tmp/opencode/deploy-2dph-11/baseline-files.{sha256,stat}`):
- `var/kb.lbug` 22478848 `cfed282f...8754`; `var/kb.lbug.wal` 152 `bcc446fc...2dd`; `var/state/vector.ann` 382496 `2b3735df...0493`; `etc/brain/config.yml` 7124 `9e089863...cea9`.

Final files (stress was read-only, WAL unchanged throughout stress):
- `var/kb.lbug` 22478848 `b5524f65...961e` (changed by contract-1.1 migration/checkpoint; size and counts unchanged);
- `var/kb.lbug.wal` 152 `bcc446fc...2dd` (unchanged final; briefly 412 bytes at migration start);
- `var/state/vector.ann` 1911169 `c4c2697e...4e1d` (ANN v2).

## 2. Quiesce + backup (single-writer)

- Stopped only `brain` (`docker compose stop brain`); `searxng` stayed up; no other writers (`index-sync` not running).
- Backup dir: `/tmp/opencode/deploy-2dph-11/backup-20261216T191459Z/` (26M): `kb.lbug`, `kb.lbug.wal`, `state/vector.ann`, `lbhome/`, `etc-brain/config.yml` + `sha256sums.txt` + `files.stat`. Pre-v1 ANN also copied to `/tmp/opencode/deploy-2dph-11/vector.ann.v1.bak`.
- Old image preserved with tag `ghcr.io/eslider/2dph:api-pre-hybrid-20261216T191459Z`.

## 3. Deploy / migration / ANN v2

- `docker tag api-contract11-8da53c2 api`; `docker compose up -d --no-build --force-recreate brain` at `19:19:43Z`; `/health` ok in ~2s, container became `healthy`; logs had no errors/panics; WAL grew 152→412 on startup (additive idempotent ALTER migration), total 1416 unchanged.
- ANN v1 produced expected `stale format ... current v2 — rebuild ... (fallback: linear scan)`, `/stats ann.loaded=false`.
- Rebuilt ANN v2 single-writer: stopped `brain` (~`19:20:33–37Z`), backed up old `vector.ann`, ran `docker compose run --rm --no-deps brain ann build` (new image `brain-ann`): `extracted 1416 vectors in 1.591s`, `built 1416 vectors in 212ms`, wrote 1911169 bytes. Started `brain`: log `index loaded (1416 live, 0 tombstoned (0.0%), dim=256 nlist=2000 nprobe=2000)`; `/stats ann.loaded=true len=1416`. The ANN build checkpointed the migration into `kb.lbug`; data count preserved.

## 4. Functional checks — 2dph 1.1 (read-only, no synthetic prod writes)

Saved under `/tmp/opencode/deploy-2dph-11/functional/`.
- `/health` ok; `/stats` → contract 1.1 / schema 1.1 / graph_version / total 1416 / facts 15 / info 1401 / ANN loaded 1416.
- `/search` info (`q=e2b-tiler`): 200, contract 1.1, graph_version, results with `id,root,confidence,source,source_rev,loc,evidence[],status,graph_version`; e.g. `8be05c04...` status `unconfirmed`, evidence 1. `/search` fact exact (`Einfache Zinsen`) → `49baeb75...` status `confirmed`, evidence 2, `how:"brain /ingest"`, `loc`, `external_id`.
- Legacy leaves omit empty `observed_at/created_at/updated_at/valid_from/valid_to/how` in JSON (actual observed); migration columns exist, new writes populate them (verified in prior local-copy tests; not injected into prod).
- `/get?id=8be05c04...&body=true` → 200, contract 1.1, `status:unconfirmed`, `source_rev`, `loc`, `evidence[]`; `/get?id=49baeb75...` → 200, `status:confirmed`, `how`, `evidence[2]`.
- `GET /evidence?ids=8be…,49ba…,missing-id-xyz&as_of=2026-08-15` → 200, order preserved, statuses `unconfirmed,confirmed,missing`; empty ids/bad date → 400.
- `POST /resolve` ids+claims `["Einfache Zinsen","What is the capital of France?"]` → 200, count 5, aggregate `unconfirmed`, items `unconfirmed/confirmed/missing`, claims `confirmed`/`missing`, no 500; empty body → 400. All 15 facts resolved as_of 2026-12-16: 14 `confirmed`, 1 `unconfirmed`, 0 missing; prod has no conflict/expired edges (conflict/expired tested earlier on local DB copy).
- OpenAPI: `openapi 3.0.3`, `info.version 1.1`, paths include `/evidence` and `/resolve`. MCP `tools/list` includes `evidence` and `resolve`; `tools/call` for both works (200, contract 1.1).
- **Relevance gate risk confirmed in brain:** `GET /search?q=What is the capital of France&root=facts&n=3` → 3 unrelated facts, top `Einfache Zinsen` status `confirmed` score `0.1297`; `q=What is e2b-tiler&root=facts` → top `Innenwinkelsumme` confirmed score `0.246`. Filter-aware facts retrieval returns nearest facts regardless of relevance.

## 5. arcserve (`:8092`) on 2dph 1.1

- `/health`: `status:ok`, `vision:true`, `restarts:0`, `ctx:262144`, systemd active, `NRestarts=0`, start unchanged `16:01:06Z`. `/v1/models` has `qwen4-35b-a3b` and `qwen4-35b-a3b-rag`.
- normal (`qwen4-35b-a3b` / header `X-ArcServe-Mode: normal`): 200, `pong`, no `evidence`/`hybrid`; invalid header → 400.
- RAG functional:
  - `What is e2b-tiler?` → `grounded-llm/unconfirmed`, evidence 5, abstains in text + `(not confirmed)`.
  - `What is the capital of France?` → `grounded-llm/unconfirmed`, evidence 5, abstains + `(not confirmed)`.
  - `What is the formula for simple interest?` → `deterministic-only/verified`, 5 confirmed evidence claims, citations E1–E5.
  - stream (formula) → 200 SSE, final chunk has `evidence` (5) + `hybrid` `deterministic-only/verified`; `GET /v1/evidence/{id}` → 200 (`pack` with 5 claims, `trace` 4 steps, top-level `route/class/graph_version`).
  - tools smoke in RAG mode → 200 `tool_calls` (ping_tool), no `evidence`/`hybrid` (bypass); vision WebP smoke normal → 200 `OK`, no evidence/hybrid.
- **False `verified` risk (important):**
  - `What does docpipe do?` → `deterministic-only/verified`, content is raw citations `[E1]..[E5]` of unrelated math facts (triangle/cylinder/etc).
  - `What is gator used for?` → `deterministic-only/verified`, 5 unrelated confirmed math facts.
  - `Summarize the brainstation GPU setup.` → `grounded-llm/verified` evidence pack mostly math facts + 1 ryzenadj fact.
  - Root cause: 2dph 1.1 filter-aware facts search returns nearest confirmed facts for any query; arcserve `chooseRoute` marks all-confirmed pack `deterministic-only/verified` without a relevance/score threshold. 9/12 RAG stress answers were `verified`. Contract 1.1 deploy itself is not broken; this is a hybrid RAG trust defect → follow-up relevance gate or rollback RAG mode to normal if false verified unacceptable.
- Metrics final (`metrics-final.prom`): `mode_requests_total{normal}=23`, `{rag}=21`; `hybrid_requests_total=20`; `route_total{deterministic-only}=10`, `{grounded-llm}=10`; `answer_class_total{verified}=14`, `{unconfirmed}=6`; `grounded_rate=0.7`; `citation_total=84`, `citation_valid_rate=1`; `evidence_hits_total=100`; `loops_total=0`, `repairs_total=0`, `unsupported_total=0`.
- Logs: 46 `arcserve:` lines since 19:19; regex scan for tokens/emails/secrets = 0 matches; no request/response text. 2dph logs: 3 startup lines only, 0 errors/panic/fatal.

## 6. Prod stress (Go harness `stress.go` / `stress-test`)

Harness: stdlib `net/http`, worker pool, per-request latency percentiles, status/error counters, JSON summary; watchdog checks docker health/restarts/OOM, `brain`/`arc` `/health`, severe logs, WAL growth, cgroup anon/current memory (0.25s fast guard). No Python. Each phase pre/post milestone checks `/stats`, known `/get`, control `/search`, docker health/restarts, arc health (`vision:true`, restarts 0), severe logs.

| Phase | Config | Requests | Errors / 5xx | Throughput | p50 | p95 | p99 | Max | Peak RSS / cgroup anon / cgroup current (limit 2048 MiB) | CPU peak |
|---|---|---|---|---|---|---|---|---|---|---|
| 2dph read-only | 8 workers × 30s | 3392 | 0 / 0 | 113.1 rps | 72.9 ms | 113.0 ms | 120.4 ms | 134.2 ms | 1825.8 / 1817.3 / 2037.2 MiB | 185.8% |
| 2dph read-only | 32 workers × 30s | 4028 | 0 / 0 | 134.3 rps | 237.5 ms | 311.0 ms | 338.3 ms | 376.6 ms | 1834.0 / 1825.2 / 2045.5 MiB | 184.5% |
| arcserve normal | c=2, 20 req, max_tokens 16 | 20 | 0 / 0 | 14.9 rps | 131.7 ms | 143.3 ms | 144.0 ms | 144.0 ms | 1832.0 / 1825.0 / 2043.7 MiB | 0%* |
| arcserve RAG | c=2, 12 req, max_tokens 128 | 12 | 0 / 0 | 2.26 rps | 26.0 ms | 1785.5 ms | 1785.5 ms | 1785.5 ms | 1831.9 / 1825.1 / 2044.5 MiB | 2.8% |

\* phase too short for docker-stats CPU sample; pre/post checks passed.

- 2dph 32-worker by kind: search 1622 (p50 262.6 / p95 324.0 / p99 347.0 ms), get 1185 (p50 210.3), evidence 755 (p50 227.3), resolve 214 (p50 262.9), stats 252 (p50 209.5); all HTTP 200.
- RAG stress classes: `unconfirmed` 3, `verified` 9; routes `deterministic-only` 6, `grounded-llm` 6 (all 200).
- Watchdog: health failures 0, restarts 0, OOM false, severe logs 0, WAL stayed 152 bytes, ANN loaded 1416 throughout, arc-engine restarts 0/vision true. No rollback triggers hit.
- **Memory headroom risk:** embedding model load pushed steady anon to ~1.82 GiB under 2 GiB limit (cgroup current peaked 2045/2048 MiB due reclaimable file cache); 32-worker memory guard (1960 MiB anon) was not hit. No OOM/restart, but headroom is thin; follow-up memory tuning (or limit review) recommended.
- Stress files: `phase-2dph-w8-clean.json`, `phase-2dph-w32.json`, `phase-normal.json`, `phase-rag-c2.json`, `mon-*.jsonl`.

## 7. Rollback (prepared; NOT executed)

```bash
cd /root/projects/2dph
docker compose stop brain
# old image -> :api
docker tag ghcr.io/eslider/2dph:api-pre-hybrid-20261216T191459Z ghcr.io/eslider/2dph:api
# only if DB/ANN data restore is needed:
# B=/tmp/opencode/deploy-2dph-11/backup-20261216T191459Z
# cp -p $B/kb.lbug var/kb.lbug; cp -p $B/kb.lbug.wal var/kb.lbug.wal; cp -p $B/state/vector.ann var/state/vector.ann
docker compose up -d --no-build --force-recreate brain
# verify: /health ok; /stats contract_version 1.0 total 1416; arc-engine /health ok vision:true restarts:0
```

Trigger thresholds were restart/OOM/health fail/5xx >1–5%/data corruption; none occurred, so no rollback.

## 8. Final state / repo

- Prod 2dph `:8630`: healthy/running, restarts 0, OOM false; image `42a4d48330ca`; contract 1.1/schema 1.1/graph_version `6e29af6b8a47884f`; total 1416 (facts 15, info 1401); ANN loaded 1416; WAL 152.
- Prod arc-engine `:8092`: active, systemd `NRestarts=0`, `/health ok`, `vision:true`, engine `restarts:0`.
- Repo `/root/projects/2dph`: clean, HEAD `8da53c2`; code/config/compose/etc not changed. `/root/projects/e2b-tiler`, `/etc`, unit, engine, `docpipe.db`, `etc/brain`, `/secret` untouched.
- Recommendations: (1) keep 2dph 1.1 deployed; (2) PO/owner decision on hybrid RAG false-verified risk — add relevance gate before relying on RAG `verified`/`deterministic-only`; (3) memory headroom follow-up for 2g container limit; (4) keep ANN v2 ensured by wave (`brain-ann ensure`).
