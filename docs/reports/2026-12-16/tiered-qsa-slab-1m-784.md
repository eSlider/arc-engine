# Tiered QSA cold KV — follow-up #784 (measured Gate 0, VRAM, KV-read spike)

Issue: `vad/e2b-tiler#784` (follow-up to #783 / PR `vado/arc-engine#134`).
Research/spike only. No engine defaults, prod unit, `/etc`, `dist` or `docpipe.db` changed;
all GPU runs were inside `arc-window.sh --tag slab-1m-784`; prod restored `active`/health ok
after every window.

**Verdict after hardware measurements: Gate 0 passes on the host path, but full exact-q8
cold KV is still not worth building for 1M. 393K + vision is feasible now with `long` and
`B70_IDX_POOL_FP8=0` (21.80 GiB main). 512K exact q8 + vision is technically plausible only
with a host-RAM slab (~1.1 GiB relief, ~79–88% hot hit, multi-week engine work, no MTP,
LM4 PLE required) and is dominated by the existing `q4v` branch (~1.33 GiB saving, no host
tier). 1M exact q8 + vision is impossible by budget (28.1 GiB vs 21.99 GiB wall), host RAM
(10.6 GiB cold vs ~7 GiB available), card3 (~10 GiB free after vision vs 10.6 GiB q8 trunk
KV), and NVMe (4.4 ms/layer/QD8 → ~24.5 ms/token at 56% miss + verify union). No full
engine prototype/TOKENS A/B was built; the spike is the measured Gate 0/P2P/NVMe/VRAM/KV-read
microbenchmarks now committed in the PR.**

## 1. Gate 0 — real PCIe/H2D/D2H (measured)

- `lspci -vv` / sysfs 03:00.0, 07:00.0, 0d:00.0: `LnkCap`/`LnkSta` = **2.5 GT/s, x1**,
  max supported 2.5 GT/s. Actual copy engine is much faster than that reported link.
- `b70-engine/tests/gate0_h2d_bench.cpp` (per-device SYCL context, device USM +
  `sycl::malloc_host` pinned host USM; 4 KiB round-trip data integrity OK):

| per card | card 0 (03) | card 1 (07) | card 2 / card3 (0d) |
|---|---:|---:|---:|
| stream 64 MiB H2D QD1 | 14210 MB/s | 7172 MB/s | 7015 MB/s |
| stream 64 MiB D2H QD1 | 13923 MB/s | 7104 MB/s | 7080 MB/s |
| 2 KiB QD1 | 9.0 µs, 227 MB/s | 8.8 µs, 234 MB/s | 9.1 µs, 225 MB/s |
| 4 KiB QD1 | 9.4 µs, 438 MB/s | 9.6 µs, 426 MB/s | 10.5 µs, 392 MB/s |
| 4 KiB QD8 | 849 MB/s | 810 MB/s | 729 MB/s |
| 64 KiB QD1 | 5.06 GB/s, 13.0 µs | 3.57 GB/s, 18.4 µs | 3.35 GB/s, 19.6 µs |
| 2 MiB QD1 | 13.55 GB/s, 154.7 µs | 6.98 GB/s, 300.5 µs | 6.80 GB/s, 308.6 µs |
| scatter 512×2176 B QD1 / QD8 | 1.96 / 1.95 ms/L/R | 2.04 / 2.04 ms | 10.2 / 2.69 ms |
| scatter 4096×2176 B QD8 | 15.67 ms/L/R | 16.34 ms | 18.16 ms |
| **gather 512 + one contiguous H2D** | **0.117 ms/L/R** | **0.188 ms** | **0.196 ms** |
| gather 128 + one H2D | 0.032 ms/L/R | 0.054 ms | 0.057 ms |
| gather 4096 + one H2D | 1.193 ms/L/R | 2.156 ms | 2.079 ms |

- Per-block SYCL copies are launch-bound (~3.8–4.0 µs/block); QD=8 does not help scatter.
  Host gather + one contiguous H2D is ~17× faster at 512 blocks.
- QSA cold-miss cost per token (512 blocks × 10 trunk layers × 2176 B/layer/rank; ranks
  parallel): **1.17–1.96 ms at 100% miss**, 0.26–0.43 ms at 22% miss, 0.59–0.98 ms at
  50% miss. MTP/DFlash verify union is up to `8 × n_top_pool = 4096` blocks: full-miss
  gather cost 1.19–2.16 ms/layer/rank → 11.9–21.6 ms per 8-row verify step across 10
  layers; 2.6–4.7 ms/step at 22% miss if union is near cap.

## 2. P2P, card3 and NVMe

- `b70-engine/tests/p2p_probe.cpp`: Level Zero peer access allowed all pairs.
  card0↔card1 7054–7164 MB/s both ways; card0/1→card3 **6997–6998 MB/s**; card3→card0/1
  **962.7–962.8 MB/s** (asymmetric; card3 on separate downstream bridge).
- Card3 has ~10 GiB free after vision (~1.25 GiB of 11.33 GiB). 512K q8 trunk KV 5.3 GiB
  fits there but card3→main read is slower than host gather (~1.2 ms/L/R vs 0.12–0.20);
  1M q8 trunk KV 10.6 GiB does not fit card3 after vision.
- `tools/nvme-bench-784/main.go` (`/mnt/2TB`, 1 GiB file, 512 random 4 KiB reads/layer):
  page-cache warm 0.394 ms/layer (5318 MB/s); O_DIRECT cold QD1 32.46 ms/layer
  (65 MB/s, 63 µs/read); O_DIRECT cold QD8 4.378 ms/layer (479 MB/s, 8.5 µs/read).
  At 56% miss → ~24.5 ms/token just NVMe before compute/indexer; verify union worse.
  NVMe is suitable only as snapshot/base tier, not per-token random KV.

## 3. Exact VRAM budget (measured, `B70_MEM_RESERVE_MB=64`, static KV)

Static KV (`B70_VMM_KV=0`) isolates full-context main-card usage. `B70_VMM_KV=auto` prints
low startup VRAM because pages are uncommitted (262K q8 MTP4 no vision: 18.99 GiB at 2
tokens; 512K fp8 17.97; 1M fp8 18.61) — not a full-context budget. Per-card limit observed:
`limit=11541 MiB` (11541 MiB/card; 64 MiB reserve); practical max 21.99 GiB total.

| config main cards 0,1 | measured/est | vs wall 21.99 | result |
|---|---:|---:|---|
| 262144 q8_0 MTP4 (fast) | **21.99 GiB** | 0.00 | fits; prod + vision card3 |
| 393216 q8_0 MTP0 chunk=65536 fp8=0 | **21.80 GiB** | −0.19 | fits; with vision only fp8=0 |
| 393216 q8_0 MTP4 chunk fp8=0 | ~23.6 GiB | +1.6 | FAIL card0 +150 MiB at 11497/11541 |
| 524288 q8_0 MTP0 chunk fp8=0 | ~23.1 GiB | +1.1 | FAIL card0 +64 MiB at 11541/11541 |
| 524288 q8_0 MTP4 chunk fp8=0 | ~25.0 GiB | +3.0 | FAIL card0 +256 MiB at 11491/11541 |
| 1048576 q8_0 MTP0 chunk fp8=0 | ~28.1 GiB | +6.1 | FAIL card0 +256 MiB at 11330/11541 |
| 1048576 q8_0 MTP4 chunk fp8=0 | ~29.8 GiB | +7.8 | FAIL card0 +256 MiB at 11374/11541 |

Findings:
- **Vision + `B70_IDX_POOL_FP8=1` is rejected**: `Qwen4Graph: vision does not support
  B70_IDX_POOL_FP8`. So prod `long` profile (chunk+fp8) fails with vision even at 393K.
  With fp8=0, 393216 q8_0 MTP0 + vision loads (`vision encoder on card 2 ('card3')`,
  startup `VRAM=19.26 GiB` VMM-uncommitted) and full-context static is 21.80 GiB main
  cards (~0.2 GiB margin) + vision ~1.25 GiB on its own card3.
- q4v (`origin/feat/kv-q4`) halves V: saves ~1.0 GiB @393K, ~1.33 GiB @512K, ~2.66 GiB
  @1M. 512K q8_0+q4v ≈ 21.8 GiB fits without cold tier; 1M q4v ≈ 25.4 GiB still +3.4 GiB.
- Host RAM during audit: 29 GiB total, ~6.8–7 GiB available, 8 GiB swap in use; cold 512K
  KV 5.3 GiB is tight (needs LM4 PLE 9.6 GiB to free the 20.8 GiB int8 PLE page cache);
  1M 10.6 GiB does not fit without OOM/swap thrash.

## 4. Recommendation

- **393K + vision:** enable via `long` with `B70_IDX_POOL_FP8=0`; fix or drop the
  vision/fp8 rejection. This is a small config/code fix, not cold-KV work.
- **512K exact q8 + vision:** cold slab plausible only with host-RAM cold tier:
  hot slab ~400–450K (78–88% resident) frees ~1.1 GiB; cold 5.3 GiB pinned/mmap host RAM
  (LM4 PLE first); expected gather+H2D cost 0.26–0.98 ms/token at 22–50% miss + staging
  kernel; multi-week engine work (QSA block staging, LRU, spill-on-prefill, checkpoint/base
  coherence), MTP off. Prefer `q4v` branch (no host tier, fits ~21.8 GiB, measured −4.9%
  decode, greedy drift) unless exact greedy q8 parity at 512K is mandatory.
- **1M + vision:** not feasible as exact q8 with cold KV; 28.1 GiB needed vs 21.99 wall,
  cold state exceeds host RAM/card3 and NVMe is too slow. Route: q4v/q4_0 + card3/host
  slab or MoE offload, or RAG/2dph.
- **Prototype:** none built; minimal spike measurements are committed with PR. Exact
  greedy TOKENS parity A/B not run (requires full engine cold-KV integration).

## 5. Artifacts

- Worktree `/tmp/opencode/wt-arc-slab-783`, branch `research/tiered-qsa-slab#783`
  (base `origin/main` `fcde494`), updated commit pushed to git.produktor.io/vado/arc-engine,
  PR **vado/arc-engine#134** (review, not merged).
- Added: `b70-engine/tests/gate0_h2d_bench.cpp`, `b70-engine/tests/p2p_probe.cpp`,
  `tools/nvme-bench-784/main.go`, updated `docs/ctx-tiered-qsa-cold-kv.md`.
- Issue comments: #784 (full), #783 (short pointer to #784/PR #134).
- Prod after work: `active`, `/health` ok, ctx 262144, q8_0, mtp4, tp2, vision true,
  restarts 0.
