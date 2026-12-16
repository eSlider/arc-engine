# #788 — deploy relevance gate (2dph c288845 + arcserve a0deec45) to prod

Date: 2026-12-16 UTC. Host: brainstation. Role: SE/devops subagent.
Verdict: **DEPLOYED — prod healthy; false `deterministic-only/verified` eliminated; no rollback triggered.**

## 1. Summary / baseline → final

| Item | Before | After |
|---|---|---|
| 2dph `2dph-brain-1` container | `d3784c8b0e6e3faa3bb63c8c6df314bbcec6896cb6f7d3c603a5e58501eadcd3` | `e1ae9fb5150d1a881b552f1ae2ff217e58491c5e9bd8ba6f78ab7f1976ec6c1c` |
| 2dph image | `ghcr.io/eslider/2dph:api` id `42a4d48330ca5c6b7f8a78b2c135db34efb8c1e009f2c8f80d11f1626bb439d0` | `ghcr.io/eslider/2dph:api` id `4b5cc95b495ecc9b6761cee0ad7de3039b78865cee3e9c15ee195afe49a23d11` |
| 2dph image tags | `:api`, `:api-contract11-8da53c2` | `:api`, `:api-relevance-c288845`; old kept as `:api-pre-relevance-20261216` (`42a4d48330ca…`) |
| 2dph source | `8da53c2` | clean `main` `c288845ddfe477e2061d3596409df3a49c483e3d` (PR #90; PR #89 not merged/waited) |
| 2dph build | — | `git archive c288845` + `Dockerfile` target `api`; temp build ctx only pre-seeded `var/cache/zig-x86_64-linux-0.14.1.tar.xz` + host `lib-ladybug` (same method as #353), source files otherwise identical to `c288845` |
| `/stats` | contract `1.1`, total 1416 (facts 15, info 1401), ANN loaded 1416 | same; schema 1.1, graph_version `6e29af6b8a47884f`, ANN loaded 1416 (`dim=256 nlist=2000 nprobe=2000`) |
| `dist/arc-engine-serve` | sha256 `b21f1500dedc0f50599658f282c4875662080ad0a6fb10f2400b6ae56f686278`, revision `b7c4551d` | sha256 `f79b648ad2ea8c60e325e23065368ad9c0d618b6efa79ee45d552e0304f310a8`, revision `a0deec45792967872223fd430ef2dcabf266bbaf`, `vcs.modified=false` |
| arcserve source | `b7c4551d` | clean `release/2.1` `a0deec45792967872223fd430ef2dcabf266bbaf` (PR #785), `CGO_ENABLED=1 go build` |
| `etc/arcserve/arcserve.yml` | sha256 `6ba09c267e5def5ffbb6356e6d5ea424570f860922004a4e1a446353fe7db2b5` (already has `hybrid.min_score 0.45`, `min_lexical_score 0.12`, `min_coverage 0.30`, `top_factor 0.75`) | unchanged (same sha); `stack config check -etc etc` → `arcserve: ok`; existing hybrid/cache/vision keys preserved |
| `~/.config/opencode/opencode.jsonc` | sha256 `395918aa4ac160df99cf5a0c9e8d4eadc8e6fe9ef629a0ef77b821c2a02dc97d` | unchanged |
| systemd `arc-engine` | active, PID 3836470, NRestarts 0 | active, PID 3870209, NRestarts 0, start `2026-12-16 20:55:49 UTC` |

Backups under `/tmp/opencode/deploy-relevance-fix/backup-20261216T205423Z/`:
- `kb.lbug` (22478848, sha256 `b5524f654608824e97a3c531f0a3302908136f64a95f75d36f5b3e681dec961e`), `kb.lbug.wal` (152, `bcc446fceb9baa349a7c6413a55ac60f634b4dee6a6c8bbaf23cd653110db2dd`), `state/vector.ann` (1911169, `c4c2697e6769efc78fbf9fbdc6d3bd40cef27c083125a9c558da281b95a64e1d`), `lbhome/`, `etc-brain/config.yml` (sha256 `6bbda9384535790fe20ed83ed4025b2583e301932843132e98e60b3394857cc0`);
- `arc-engine-serve.bak-20261216T205423Z` (sha256 `b21f1500…`), `etc-arcserve/arcserve.yml`, `opencode/opencode.jsonc`;
- hashes/stats in `sha256sums.txt`, `files.stat`.

Baseline reference files: `baseline-*.json/txt/sha256/stat`, baseline `/stats` (`contract 1.1`, total 1416, facts 15/info 1401, ANN 1416), baseline arcserve `/health` (`status:ok`, `vision:true`, `restarts:0`, ctx 262144, q8_0, mtp4, tp2).

Notes:
- `etc/brain/config.yml` was already fast-forwarded to `c288845` by the review/merge step before this deploy (mtime `20:51:16`, sha `6bbda…`, includes `relevance.*`). It was **not modified** during this deploy; `etc/brain`, `/secret`, `/etc`, unit, engine `b70_engine`, `docpipe.db` untouched.
- Local repo tree `/root/projects/2dph` remains clean at `c288845`; `/root/projects/e2b-tiler` clean at `a0deec45`. PR #89 was neither merged nor waited for. No direct main/release changes.

## 2. 2dph deploy / DB / ANN

- Built new image from clean commit `c288845` (`api-relevance-c288845`), stopped **only** `brain` (`searxng` stayed running), backed up DB/WAL/ANN/lbhome/etc-brain single-writer, retagged old image as `api-pre-relevance-20261216`, tagged new as `api`, `docker compose up -d --no-build --force-recreate brain`.
- Ready in ~2s; container `healthy`, restarts 0, OOM false. Logs: only `brain/ann: index ... loaded (1416 live, 0 tombstoned...)`, `serve`, `pprof`; no errors/panics.
- `/stats`: contract 1.1, total 1416, facts 15 / info 1401, schema 1.1, graph_version `6e29af6b8a47884f`, ANN loaded 1416.
- **No schema migration** (code-only relevance gate); no ANN rebuild needed (existing v2 snapshot loaded cleanly).
- `var/kb.lbug`, `.wal`, `var/state/vector.ann` sha256/mtime unchanged before → after deploy and after all tests/stress (DB data not modified). `stale:true` in `/stats` is the existing freshness state (no index-sync cycle state), present in baseline too; it is not ANN staleness.

## 3. Functional checks (prod)

Saved in `/tmp/opencode/deploy-relevance-fix/functional/`.

### 2dph `/search` (read-only)
- `root=facts`: `What is the capital of France?` → 0; `What does docpipe do?` → 0; `What is e2b-tiler?` → 0; `Summarize the brainstation GPU setup.` → 0.
- `root=facts`: `Einfache Zinsen` → 1 confirmed `49baeb75627f5c98c207b88a1a7bb4a0`; `What is the formula for simple interest?` → same 1 confirmed; `Zinsformel` → same 1 confirmed.
- `root=info` `What is e2b-tiler?` → 5 info hits (info filter unaffected).

### arcserve health / models / normal / tools / vision
- `/health`: `status:ok`, `vision:true`, `ctx:262144`, `kv:q8_0`, `mtp:4`, `tp:2`, `restarts:0`.
- `/v1/models`: `qwen4-35b-a3b`, `qwen4-35b-a3b-rag` (both ctx/max_model_len 262144).
- normal (`qwen4-35b-a3b`, `Say OK.`): HTTP 200 `OK.`, no `evidence`/`hybrid`.
- tools smoke in RAG mode (`ping_tool`): HTTP 200, `finish_reason:tool_calls` (`ping_tool`), no `evidence`/`hybrid`.
- vision smoke normal (WebP data URL, `Say OK.`): HTTP 200 `OK`, no `evidence`/`hybrid`.

### RAG actual classes (prod `qwen4-35b-a3b-rag`, max_tokens 160 / stream 80)

| Query | Route / class | Evidence / answer |
|---|---|---|
| What does docpipe do? | `grounded-llm` / `unconfirmed` | 21 info claims, `(not confirmed)` |
| What is gator used for? | `grounded-llm` / `unconfirmed` | 23 info claims, `(not confirmed)` |
| What is the capital of France? | `grounded-llm` / `unconfirmed` | 16 info claims, `(not confirmed)` |
| What is e2b-tiler? | `grounded-llm` / `unconfirmed` | 17 info claims, `(not confirmed)` |
| Summarize the brainstation GPU setup. | `grounded-llm` / `unconfirmed` | 1 confirmed fact (CPU ryzenadj), `(not confirmed)` |
| Einfache Zinsen | `deterministic-only` / `verified` | 1 confirmed fact, `[E1]` |
| What is the formula for simple interest? | `deterministic-only` / `verified` | 1 confirmed fact, `[E1]` |
| Zinsformel | `deterministic-only` / `verified` | 1 confirmed fact, `[E1]` |
| formula (stream) | `deterministic-only` / `verified` | final chunk evidence 1 |

- `GET /v1/evidence/{id}`: 200 for verified fact (`route=deterministic-only`, `class=verified`, pack 1 claim, trace 3) and for unconfirmed (`route=grounded-llm`, `class=unconfirmed`, pack 21 claims, trace 14); graph_version `6e29af6b8a47884f`.
- Metrics present: `arc_serve_mode_requests_total{mode="normal"|"rag"}`, `arc_serve_hybrid_requests_total`, `arc_serve_hybrid_route_total`, `arc_serve_hybrid_answer_class_total`, `arc_serve_hybrid_evidence_hits_total`, `arc_serve_hybrid_evidence_rejected_total`.
- After functional probes (before stress): mode normal 2, rag 10 (9 hybrid + 1 tools bypass), hybrid requests 9, deterministic-only 4, grounded-llm 5, verified 4, unconfirmed 5, evidence_rejected 0 (2dph prefilters facts; counter verified by unit test in review #787). After stress: mode normal 2, rag 14, hybrid requests 13, deterministic-only 4, grounded-llm 9, verified 4, unconfirmed 9, rejected 0.
- **False `verified` on unrelated queries is eliminated** (5/5 unrelated = `unconfirmed`; previously 4/5 were false `verified`).

## 4. Short prod stress (Go harness, `/tmp/opencode/deploy-relevance-fix/stress/`)

Harness: existing Go stdlib harness `stress.go`/`stress-test` (sha256 `b0249525…`; source copied to `stress/stress.go`), read-only 2dph mix of `/stats`, `/get`, `/search` (no root/info/facts), `/evidence`, `/resolve`; RAG phase sends 4 requests via `qwen4-35b-a3b-rag` + `X-ArcServe-Mode: rag`; watchdog checks docker health/restarts/OOM, arc `/health`, severe logs, WAL growth, cgroup memory; pre/post milestones check `/stats`, known `/get`, control search.

| Phase | Config | Requests | Errors / 5xx | Throughput | p50 | p95 | p99 | Max | Peak RSS / cgroup anon / cgroup current (limit 2048 MiB) | CPU peak |
|---|---|---|---|---|---|---|---|---|---|---|
| 2dph read-only | 8 workers × 25s | 3355 | 0 / 0 | 134.2 rps | 60.5 ms | 105.8 ms | 114.2 ms | 126.1 ms | 1838.1 / 1815.7 / 1860.7 MiB | 183.5% |
| arcserve RAG | c=1, 4 req, max_tokens 128 | 4 | 0 / 0 | 0.20 rps | 6032 ms | 6863 ms | 6863 ms | 6863 ms | 1840.1 / 1817.9 / 1862.6 MiB | 6.9% |

- 2dph `by_kind` (all HTTP 200): search 1315 (p50 83.3 / p95 110.1 / p99 116.6 ms), get 517 (p50 25.0), evidence 577 (p50 45.1), resolve 471 (p50 83.6), stats 475 (p50 21.2). RAG stress classes: `unconfirmed` 4, routes `grounded-llm` 4.
- Watchdog: health failures 0, 2dph restarts 0, OOM false, severe logs 0, arc restarts 0/vision true, WAL stayed 152 bytes; DB/WAL/ANN sha unchanged after stress; container `healthy`, started `20:55:34Z`, restarts 0, OOM false.
- **Memory headroom risk:** 2dph steady anon ~1.82 GiB under 2 GiB limit (cgroup current ~1.86 GiB), same tight headroom as #353; no OOM/restart. Follow-up memory tuning/limit review remains open.

## 5. Logs / secrets / PII

- arcserve journal (27 lines since restart): 0 email matches, 0 bearer/token/key/secret/password matches, 0 long hex/base64 secrets, 0 query-text leaks (`docpipe do`, `capital of France`, `Einfache Zinsen`, `gator used` = 0). Only structured `arcserve:` completion/hybrid/bypass/startup metadata.
- 2dph logs: 3 startup lines only; no panic/fatal/error/OOM/severe lines.
- No secrets/PII printed or committed.

## 6. Rollback (prepared; NOT executed)

Triggers were restart/OOM/health fail/5xx/data corruption — none occurred, so no rollback.

```bash
# 2dph
cd /root/projects/2dph
docker compose stop brain
docker tag ghcr.io/eslider/2dph:api-pre-relevance-20261216 ghcr.io/eslider/2dph:api
# only if DB/ANN restore required:
B=/tmp/opencode/deploy-relevance-fix/backup-20261216T205423Z
cp -p $B/kb.lbug var/kb.lbug; cp -p $B/kb.lbug.wal var/kb.lbug.wal
cp -p $B/state/vector.ann var/state/vector.ann
docker compose up -d --no-build --force-recreate brain
# verify /health, /stats contract 1.1 total 1416

# arcserve (serialize with gpu.lock; config unchanged, backup available)
flock -w 1800 /tmp/opencode/gpu.lock bash -c '
  cp -p /tmp/opencode/deploy-relevance-fix/backup-20261216T205423Z/arc-engine-serve.bak-20261216T205423Z /root/projects/e2b-tiler/dist/.arc-engine-serve.rollback
  mv -f /root/projects/e2b-tiler/dist/.arc-engine-serve.rollback /root/projects/e2b-tiler/dist/arc-engine-serve
  systemctl restart arc-engine
'
# wait /health status:ok vision:true restarts:0
```

## 7. Final prod state / risks / artifacts

- Prod 2dph `:8630`: running/healthy, restarts 0, OOM false, image `4b5cc95b495e…`, contract 1.1, total 1416 (facts 15, info 1401), ANN loaded 1416; DB/WAL/ANN unchanged from baseline.
- Prod arcserve `:8092`: active/running, PID 3870209, NRestarts 0, `/health status:ok vision:true restarts:0 ctx 262144 q8_0 mtp4 tp2`; binary sha256 `f79b648a…` from `a0deec45`.
- Other services (searxng, docpipe, etc.) untouched. Git trees clean; no commits/PR merges by this deploy.
- Risks/follow-ups: tight 2dph 2 GiB memory headroom (~1.82 GiB anon steady); arcserve relevance gate has no separate `enabled` switch (thresholds configurable; rollback via binary/config); `arc_serve_hybrid_evidence_rejected_total` stays 0 because 2dph prefilters (counter path covered by unit test); thresholds calibrated on 15-fact prod corpus; `/stats stale:true` is pre-existing freshness state, unrelated to ANN.
- Artifacts: `REPORT.md`, `baseline-*`, `functional/`, `stress/`, `logs/`, `backup-20261216T205423Z/`, `deploy-arcserve.sh`.
