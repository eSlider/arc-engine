# Session archive — 2026-12-16 (arc-engine / arcserve / 2dph hybrid)

Host: brainstation. Scope of this session: Qwen4 vision on card3, engine/prefix-cache
work, hybrid LLM/RAG (`arcserve` ↔ `2dph`), production deploys + stress tests,
qwen4-hyperopt research candidates, memory cleanup and repo handoff.

## Current repo state (at archive time)

| repo | path | remote / branch | SHA |
|---|---|---|---|
| arc-engine | `/root/projects/arc-engine` | origin `git.produktor.io/vado/arc-engine`; gh `github.com/eSlider/arc-engine`; main | `fcde494` (docs branch `docs/agent-playbook-session-20261216` adds this archive; local checkout `feat/mtp-tau-runtime` @ `af631ea`) |
| e2b-tiler | `/root/projects/e2b-tiler` | origin `git.produktor.io/vad/e2b-tiler`; `release/2.1` | `a0deec45` |
| 2dph | `/root/projects/2dph` | origin `git.produktor.io/eSlider/2dph`; GitHub `eSlider/2dph`; main | `8956cb5` |

**Production snapshot at end of session (2026-12-16):**
- `arc-engine` (`:8092`): systemd active, `/health ok`, `vision:true`, ctx 262144,
  q8_0, MTP4, TP2, `restarts:0`; model `Qwen4-35B-A3B-XeBit3`, vision on card3.
  `arc-engine-serve` built from `a0deec45` (sha256 `f79b648ad2ea8c60e325e23065368ad9c0d618b6efa79ee45d552e0304f310a8`),
  hybrid enabled (`serve.hybrid.enabled=true`, `mode=normal`, brain `:8630`),
  models `qwen4-35b-a3b` (normal) and `qwen4-35b-a3b-rag`.
- `2dph-brain-1`: image `ghcr.io/eslider/2dph:api` = `sha256:4b5cc95b…` from `c288845`
  (contract 1.1 + relevance gate). **Stopped by owner request for memory cleanup**
  (`docker compose -f /root/projects/2dph/compose.yaml start brain` to resume);
  `2dph-searxng-1` also stopped. When started: contract 1.1, `total=1416`
  (facts 15 / info 1401), ANN v2 1416. RAG unavailable while stopped; normal works.
- Wehtop (`work-vm`, `work-vm-cdp`), `btop`, `nvtop` stopped for UI responsiveness
  and memory; old worktrees and scratch cleaned (`/tmp/opencode` 9.7→3.9 GB,
  RAM available ~20 GiB, Docker build cache pruned 21.6 GB).

## 1. Qwen4 vision (epic `vad/e2b-tiler#712`, closed)

- Native Qwen4 vision port (encoder, inject, M-RoPE, picture registry, WebP/EXIF/
  alpha/limits, DZH Canonical, 300dpi PDF crops, OSD gate, table split) in
  engine + `arcserve`; docs `e2b-tiler/docs/vision.md`, report
  `e2b-tiler/docs/reports/2026-12-15-vision.md`.
- Vision moved to **card3** (`--vision-card card3`): full 262K text restored on
  card0/1 + exact F16 vision on card3.
- Verified: DZH 10/10 Canonical, long prompt ~90k, prod vision smoke OK.

## 2. Engine / prefix-cache work

- **#749** sampled speculative decode: +29.1% MTP sampled, PR #125, main `87abae1d`.
- **#755/#756** sampled verify fast path: +10.6% MTP sampled, PR #130, main
  `f764c50`; flag `B70_SPEC_VERIFY_FAST=1` enabled in prod.
- **#750** QSA pipe opt-in default `0` (below gate); **#753** deployed engine
  `87abae1d`; **#759** prefix-cache audit + PR #131 `ckpt_bytes=` fix.
- **#760** prefix cache Phase 1 (RAM system-base snapshots; main `96e67b9`,
  serve `2b56b0df`): GPU A/B TTFT **0.197–0.203 s** vs **3.92–3.95 s** cold.
- **#761** Phase 2 NVMe AEB1 tier (main `fcde494`, serve `baa794fd`): restart
  TTFT **628/633 ms** vs **5.98 s** cold.
- **#763/#766** prod deploy/enable: 5 AEB1 files ~561 MB; base hits verified;
  config `system_cache_bases:4`, budget 1536 MiB, NVMe dir
  `/mnt/2TB/xe-serve/prefix-cache`, quota 4 GiB, TTL 168h, 0700/0600.
- Closed negative/queued: #598 marginal DFlash opt-in, #746 MoE IQ kernel,
  #747 external scan/Gitea audit, #754 xedraft vs MTP4, #758 DFlash2-v1 vs
  MTP4/Radix, #639 wave 2, #559 E7 benches, #574 CI speed, #560 docs/compose/
  skill, #579 strict lossless.
- Reports archived here: `prefixcache-759.md`, `prefix-phase1-760.md`,
  `prefix-phase2-761.md`, `arc-engine-scan.md`, `arc-engine-cycle2.md`,
  `arc-engine-cycle3.md`.

## 3. Hybrid LLM/RAG: 2dph contract 1.1 + arcserve

- **2dph contract 1.1** (`eSlider/2dph#347`, PR #351 → GitHub PR #88, review
  `#352` PASS): additive provenance/evidence/status/conflicts/supersedes/
  `graph_version`/`schema_version`, `GET /evidence?ids=`, `POST /resolve`,
  MCP/OpenAPI 1.1, `/ingest` `Leaf.Normalize/Validate`, preserve first
  `observed_at`/`created_at`, additive `created_at`/`updated_at`, idempotent
  ALTER; CLI `get --json` fix `5e9e42d`; merge `8da53c2` (GitHub/Gitea synced).
- **arcserve hybrid MVP** (`#771` PR #772 merge `97904ffe` into `release/2.1`):
  internal/hybrid 2dph HTTP client (no direct `.lbug`), evidence-pack,
  pre/post verifier, bounded induction→deduction detective loop, classes
  `verified|inferred|unconfirmed|conflict`, citations `evidence[]`, stream final
  chunk + `GET /v1/evidence/{id}`, metrics, docs; default off.
- **Mode switch** `#774` (PR #775, review #776 PASS, docs #780): `serve.hybrid.mode`
  `normal|rag`, header `X-ArcServe-Mode`, model alias `<alias>-rag`, priority
  header > alias > default; `normal` no 2dph calls/evidence/hybrid; `rag` uses
  hybrid path/evidence/metrics; tools/vision bypass in rag.
- **System test #773** (isolated 2dph 1.1 copy + real b70_engine via
  `arc-window.sh`): all scenarios PASS; fixed disabled hybrid metrics and
  `resolve.results` (`97300d9f`); prod-2dph 1.0 read-only fallback verified,
  prod DB unchanged. Report `hybrid-systest-773.md`.
- **Prod RAG deploy #781** (`release/2.1` `b7c4551d`): `serve.hybrid.enabled=true`,
  `mode=normal`, brain `:8630`; added OpenCode model `qwen4-35b-a3b-rag`;
  normal/rag/stream/evidence/metrics/vision verified. DB unchanged; report
  `deploy-hybrid-rag-781.md`.
- **Prod 2dph 1.1 deploy + stress #353** (report `deploy-2dph-11-353.md`):
  image from `8da53c2`, backup `backup-20261216T191459Z`, ANN v1→v2 rebuild
  (1416), contract 1.1/total 1416; stress 2dph 8w 113 rps p95 113 ms, 32w
  134 rps p95 311 ms; arcserve normal/RAG 0 errors, 0 5xx/restarts/OOM; found
  false `verified` risk (facts nearest neighbours) and thin 2g RAM headroom.
- **Relevance gate #354/#786** (review #787 PASS): 2dph GitHub PR #90 merge
  `c288845`; arcserve Gitea PR #785 merge `a0deec45`; rules:
  - 2dph: FTS coverage ≥0.30; vector cosine ≥0.45 OR coverage ≥0.30 + cosine
    ≥0.12 + ≥0.75× best facts score; stopword-only query drops facts; info
    unfiltered; config `relevance.*` default on.
  - arcserve: same pre-filter, `chooseRoute` requires confirmed + two-source +
    relevance, `VerifyAnswer` downranks weak citations, metric
    `arc_serve_hybrid_evidence_rejected_total`.
  - E2E: `Einfache Zinsen`/formula/`Zinsformel`/stream → deterministic-only/
    verified; docpipe/gator/capital/e2b/GPU → grounded-llm/unconfirmed +
    `(not confirmed)`.
- **Prod deploy relevance gate #788** (report `deploy-relevance-788.md`):
  2dph image from `c288845` (`4b5cc95b…`), old image saved
  `:api-pre-relevance-20261216`; arcserve binary `a0deec45`; prod RAG verified
  false `verified` removed; short stress 2dph 8w×25s 134.2 rps, 0 errors,
  p95 105.8 ms; proxy/DB untouched; rollback prepared.
- **2dph memory headroom #355/#356**: PR GitHub #89 merged `8956cb5`
  (`loadMatrix` streaming 1 MiB, ANN readSnapshot hint removed, bounded top-k
  heap, `GOMEMLIMIT=800MiB` for brain); independent review verified
  anon 1.81→1.37 GiB, 48 API responses byte-identical, tests PASS; **not yet
  deployed to prod** (2dph stopped; deploy with backup separately). Report
  `mem-355.md`, `review-2dph-356.md`.
- **GitHub OCR job removed** (PR #91 `9adc302`): tesseract job caused external
  Docker Hub 429/auth failures; removed from CI, internal/ocr tests still in
  main Test job (fixture skips without tesseract).
- **Backlog/epic:** `eSlider/2dph#346` epic; #348 episodic memory (ADR first),
  #349 negative/error corpus, #350 auth/ACL; `vad/e2b-tiler#771` open; #779
  long-context golden; #777 bit-plane LM head; #778 fused QSA indexer+top-k.
- Reports archived: `review-2dph-351.md`, `review-774.md`, `review-354.md`,
  `review-2dph-356.md`, `deploy-2dph-11-353.md`, `deploy-relevance-788.md`.

## 4. qwen4-hyperopt scan / candidates

Source: `GBMilady/qwen4-hyperopt` (CUDA/Metal fork of llama.cpp; not direct code
overlap with B580/SYCL/XeBit3). Created issues:
- **#777** exact 2-stage bit-plane Q8_0 LM head (upper nibble prune + exact
  candidates; bit-exact greedy) — feasibility/prototype gate ≥5% decode.
- **#778** fused QSA indexer + TOP_K + contiguous window expand (EXPAND=12).
- **#779** long-context two-hop/confabulation golden eval for arc-engine +
  hybrid/2dph.
- **#783/#784 slab research — final negative for exact q8 1M + vision:**
  - Gate 0 measured: pinned H2D/D2H **14.21/13.92 GB/s** card0, **7.17/7.10**
    card1, **7.02/7.08** card3 (sysfs 2.5 GT/s ×1 was misleading); gather 512
    blocks + contiguous H2D 0.117–0.196 ms/layer/rank (~17× faster than scatter
    512×2176B 1.96–2.04 ms); P2P 0↔1 7.05–7.16 GB/s, card3→0/1 **963 MB/s**;
    NVMe cold O_DIRECT QD8 512×4K **4.38 ms/layer** (479 MB/s).
  - VRAM static KV full context: 262K q8 MTP4 **21.99 GiB** (fits); 393K q8 MTP0
    **21.80 GiB** (fits; with vision requires `B70_IDX_POOL_FP8=0` — fp8=1 not
    supported by vision); 512K MTP0 ~23.1 GiB (+1.1); 1M MTP0 ~28.1 GiB (+6.1);
    host RAM ~7 GiB available/8 GiB swap; card3 after vision ~10 GiB (1M KV
    10.6 GiB doesn't fit).
  - **Conclusion:** exact q8 1M + vision via cold KV slab impossible by
    VRAM/RAM/card3/NVMe and miss cost; **393K + vision** via `long` +
    `B70_IDX_POOL_FP8=0`; **512K** preferred `q4v` (−1.33 GiB, −4.9% decode);
    **1M** only `q4v`/`q4_0` + card3/host slab or MoE offload, or RAG/2dph.
  - Branch `research/tiered-qsa-slab#783` @ `fc71281`, PR **vado/arc-engine#134**
    open (not merged); reports `tiered-qsa-slab-783.md`,
    `tiered-qsa-slab-1m-784.md`.

## 5. Cleanup / resource state

- Removed stale worktrees across e2b-tiler/2dph/arc-engine and old scratch
  (`xedraft-754`, `dflash2-v1-758`, `qsa750`, `build-766`, `build-ctx-8da53c2`,
  `zigdl`); `/tmp/opencode` 9.7 → 3.9 GB; tmpfs `/tmp` 66% → 27%.
- Stopped `2dph-brain-1`, `2dph-searxng-1`, `work-vm`/`work-vm-cdp` (webtop),
  `btop`, `nvtop`; Docker build cache pruned 21.6 GB + dangling images 536 MB.
- After cleanup: RAM available ~20 GiB, swap 1.6 GiB/8, load avg <1, CPU idle
  ~96%, iowait ~0; internet ~90 Mbps down / ~37 Mbps up (Cloudflare FRA),
  latency 8–16 ms; local link 1 Gbps.
- Remaining open items: PR `arc-engine#134` (slab docs/bench) review; backlog
  #777/#778/#779; 2dph episodic/negative/auth #348/#349/#350; deploy 2dph
  memory PR #89 (GOMEMLIMIT=800MiB + new image) when 2dph is started again;
  relevance-gate thresholds calibrated on 15 facts (tunable).

## Rollback / backups

- 2dph prod old images: `ghcr.io/eslider/2dph:api-pre-relevance-20261216`
  (pre-relevance, contract 1.1), `:api-pre-hybrid-20261216T191459Z` (contract
  1.0); DB/ANN backups in `/tmp/opencode/deploy-2dph-11/backup-20261216T191459Z/`
  and `/tmp/opencode/deploy-relevance-fix/backup-20261216T205423Z/`.
- 2dph git rollback: base `19912d9`, tag `pre-hybrid-20261216`, branch
  `backup/pre-hybrid-20261216`; main commits `8da53c2` (1.1), `9adc302`
  (no-tesseract), `8956cb5` (memory headroom).
- arcserve rollback backups (`TS=20261216T151223Z`): serve `27b1b006`,
  `arcserve.yml`, `opencode.jsonc` in `/tmp/opencode/*.bak-20261216T151223Z`;
  release/2.1 before hybrid `97904ffe`, relevance merge `a0deec45`.
- arc-engine rollback: branches/commits intact; prod engine baseline backups
  in `/root/projects/arc-engine/build/b70_engine.prev`, `_pre15k`, etc.
