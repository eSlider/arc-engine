# Tiered QSA cold KV (qwen4-hyperopt) — feasibility on 2× Arc B580

Issue: `vad/e2b-tiler#783` (epic #551). Research only; **no engine code, defaults, prod unit/config/dist/db changed; no GPU window taken**.

**Verdict (revised after #784 hardware measurements): Gate 0 passes on the host path, but
full exact-q8 cold KV is still NOT worth building for 1M; 512K exact q8 + vision is
feasible only with a host-RAM cold tier and a multi-week engine change, and is dominated by
the existing V-only 4-bit branch.** Measured Gate 0: pinned H2D/D2H streaming is
**7.0–14.3 GB/s** per card (not 250 MB/s; lspci/sysfs reports 2.5 GT/s ×1 but the real
transfer rate is 7–14 GB/s), and a host gather of 512 QSA blocks (1.06 MiB) plus one
contiguous H2D costs **0.117–0.196 ms/layer/rank** (0.49–0.90 ms/token for 10 layers on
both ranks at 100% miss). Per-block 2176 B H2D is much slower (3.8–4.0 µs/block,
1.96–2.04 ms/layer/rank) — it must be gathered, not copied block-by-block.
Measured full-context VRAM (static KV, B70_VMM_KV=0, no vision, reserve 64 MiB):
262144 q8_0 MTP4 = **21.99 GiB**; 393216 q8_0 MTP0 + chunked scores = **21.80 GiB**
(fits; **with vision `B70_IDX_POOL_FP8=1` is rejected**, so `long` must use fp8=0 with
vision); 512K q8_0 MTP0 needs ~23.1 GiB (**+1.1 GiB over the practical wall**); 1M q8_0
MTP0 needs ~28.1 GiB (**+6.1 GiB over**). Vision stays on card3 (~1.25 GiB of its own
11.33 GiB card), leaving ~10 GiB free there; P2P works on all pairs but card3→main reads
are only **963 MB/s** (main→card3 7.0 GB/s), and 1M q8 trunk KV (10.6 GiB) does not even
fit card3 after vision. Host RAM currently has ~7 GiB available with 8 GiB swap used;
512K cold KV is ~5.3 GiB (needs LM4 PLE to free host RAM), 1M is ~10.6 GiB (does not fit),
and NVMe random reads are **4.4 ms/layer at QD=8** for 512×4 KiB (QD1 32.5 ms/layer).
No full prototype or TOKENS A/B was built: the spike is the measured Gate 0/VRAM/KV-read
benchmarks in `b70-engine/tests/gate0_h2d_bench.cpp`, `p2p_probe.cpp` and
`tools/nvme-bench-784/main.go`; the remaining work for a real cold-KV prototype is large
(slab allocator, write-through prefill spill, gather/contiguous staging kernel, QSA
indexing, checkpoint/base-snapshot coherence).

## 1. Audit: where the memory actually lives

Production (checked `GET :8092/health`: `status=ok`, `arch=qwen4exp`, `ctx=262144`,
`kv=q8_0`, `mtp=4`, `tp=2`, `vision=true`, `restarts=0`):

- Only 10 trunk full-attention layers + the unsharded MTP layer hold QSA KV
  (`qwen4_graph.hpp`: `n_trunk` / `layer_is_recurrent`, `kv_local = n_kv_heads/tp = 1`,
  MTP `unsharded` and duplicated on both ranks).
- q8_0 row layout = int8 data + one f16 scale per 32 values (1.0625 B/value). Per token
  summed over both cards:
  - trunk K/V: `10 layers × 2 ranks × 2 (K,V) × 1.0625 × 256 B` = **10.625 KiB/token**
    (2.656 GiB at 262144)
  - MTP K/V (2× duplicated): **2.125 KiB/token** (0.531 GiB at 262144)
  - QSA pooled indexer `idx_k_pooled`: 11 layers × 128 dims × F16 / 4 tokens = **1.375 KiB/token**
    (0.344 GiB at 262144; E4M3 + row scale = 0.70 KiB/token, 0.172 GiB)
  - indexer score scratch `d_idx_scores`: `512 × (ctx/4+1) × 4 B` per rank = 0.125 GiB/rank
    (0.25 GiB both) at 262K; chunked mode caps it (0.25 GiB/rank at 1M).
  - Total analytic growing cells at 262K ≈ **3.78 GiB** (1.89 GiB/rank); the measured slope
    from `docs/ctx-memory.md` / `docs/perf/2026-12-13.md` is **14.0 KiB/token**:
    18.60 GiB @8K → **21.99 GiB @262144** against a measured wall of **21.99 GiB**.
- **What already exists (no duplication needed):**
  - `shared/vmm_kv.hpp`: Level Zero VMM pool per rank. Reserves VA once, commits 2 MiB
    physical pages as sequence positions are written (`init_vmm_kv`, `ensure_vmm_kv_rank`),
    with a VRAM reserve and cap (`B70_VMM_KV_MAX_MB`). It is on-demand VRAM paging
    (a 4K prompt does not pay for 262K), not eviction/offload; committed pages are never
    demoted. Scales stay static. Kernels still index flat `pos * kv_dim`.
  - `shared/checkpoint.hpp` (#582): host-RAM LRU of non-rewindable running state (GDN
    conv/SSM, PLE conv, QSA raw tail, MTP hidden state), ~151 MiB/ckpt; KV staying in place
    is rewound by position. Prod runs `--ckpt-slots 4 --ckpt-budget-mb 1536`.
  - `shared/base_snapshot.hpp` + `base_snapshot_save/restore` (#760): host-RAM snapshot of
    a full system-prefix **including positional KV rows, pooled indexer blocks and running
    state**, restored by DMA; AEB1 NVMe file container (#761) makes it persistent. Prod runs
    `--base-slots 4 --base-budget-mb 1536`. This already solves the "cold prefix state in
    RAM/NVMe" use case explicitly, with key/fingerprint/CRC validation.
  - QSA indexer layout is **already the compact pooled-only layout** qwen4-hyperopt calls
    "8× compact `mem_idx`": per position only the 4-token pooled row is stored; the raw
    indexer ring is flat (`raw_ring_cap = max(1024, prefill_chunk_cap + kpool + MAX_MTP_DRAFT + 64)`)
    and does not grow with ctx. We also have exact chunked score-select (`B70_QSA_SCORE_CHUNK`)
    and opt-in E4M3 pool (`B70_IDX_POOL_FP8`).
- **What does not exist:** any per-block KV eviction/LRU slab, host-mapped/pinned copy of
  active KV, or cold-KV fetch path. The sparse attention kernel
  (`launch_qsa_sparse_attn_256`, `QsaSparseAttn256XmxQ8Kernel`) reads `k_q8/v_q8/k_sc/v_sc`
  directly from the flat device arrays by token index; there is no block map, no host-visible
  KV, and VMM host↔device copies bounce through a temporary device buffer
  (`vmm_copy_host_dev`). `--slots N` is a wide-batch allocation and clamps QSA to dense
  `slot_ctx <= top_k + kpool - 1 = 2051`; serve always spawns `--slots 1`, so prod has no
  parallel-QSA multi-slot concurrency.

## 2. What qwen4-hyperopt actually does (and why it does not transfer 1:1)

Source: `GBMilady/qwen4-hyperopt` README + patches `0021–0025`, `0037–0038`, `0065`
(checked 2026-12-16). It is a llama.cpp overlay:

- `LLAMA_QSA_COLD_KV=<cells>` allocates only a fixed GPU slab per layer and maps cold
  blocks to host RAM / read-only `mmap` state file (3 tiers with `LLAMA_QSA_COLD_RAM_MB`),
  a CLOCK LRU per layer with pin generations and parallel (`QD=8`) page-fault + H2D scatter.
- `LLAMA_QSA_COMPACT_IDX` stores only pooled indexer rows — the same data model we already
  have; their `LLAMA_QSA_IDX_TYPE=q4_0|q8_0` is an extra knob we have as optional E4M3.
- Headline numbers are for 1M–33.55M: A100-80GB `3.5M` HBM slab (+56.5 GiB DDR4 or RO mmap,
  0 B SSD writes) and M3 Pro 36 GB **unified memory** with a `64K` slab + bounded RAM/mmap
  (1M 48.3 t/s; 4.19M 35.8 t/s; 8.39M 21.3/26.8 t/s but true-YaRN lossless floor 4.50 t/s and
  slab hit only 49.7%; 16.78M true-YaRN lossless floor 3.65 t/s, 28.8% slab hit).
- Their own README admits earlier `25M–33.55M`/`E044`/`E046` slab hit rates were inflated by
  tiled filler with frozen seed-position RoPE; true YaRN drops hit rate and exposes the
  NVMe floor. Unique-code `8.36M` with 3.5M slab (42% resident) = 84.3% hit.
- All kernels/copies are CUDA/Metal/ggml-backend-tensor based. Transferring the idea to
  our SYCL engine means writing the equivalent block manager, the write-through prefill
  spill, a staging/scatter kernel or per-layer DMA copies, and changing sparse attention
  addressing — not a kernel port.

## 3. Memory/benefit model for our scenarios

Measured/projected budget (`docs/ctx-memory.md`, `docs/perf/2026-12-13.md`,
`e2b-tiler/docs/repo/profiles.md`):

| ctx / profile | VRAM estimate | vs wall 21.99 GiB | status |
|---|---:|---:|---|
| 262144 q8_0 mtp4 `fast` | 21.99 GiB measured | 0.00 | prod, fits |
| 393216 q8_0 mtp0 chunk+fp8 `long` | ~21.8 GiB (measured ceiling 409.6K, fails at 409600) | ~−0.2 | already supported, prod profile |
| 524288 q8_0 mtp0 chunk+fp8 | ~22.5–23.3 GiB | **+0.5…+1.3** | needs V 4-bit (q4v branch) or ~0.6 GiB offload |
| 1048576 q8_0 mtp0 chunk+fp8 + lm_head | ~27.15 GiB | **+5.2** | not reachable without much more |

Tiered cold KV could only reduce the KV term (10.625 KiB/token without MTP; 12.75 with MTP).
The non-KV base is ~17.3 GiB (weights + fixed scratch + reserve), so at most ~4.7 GiB remains
for KV + indexer + scores. Holding MTP off:

| target | max GPU KV slab | slab/resident | cold fraction | full-miss traffic* | expected miss traffic** |
|---|---:|---:|---:|---:|---:|
| 262144, slab cut to 64K (free ≈2.47 GiB) | 64K | 24% | 76% | 24.5 MB/tok (with MTP) | 18.4 MB/tok |
| 524288 mtp0 | ~404K | 77% | 23% | 22.3 MB/tok | ~5.0 MB/tok |
| 1048576 mtp0 | ~366K | 35% | 65% | 22.3 MB/tok | ~14.5 MB/tok |

\* 512 blocks × 10 layers × 4352 B/block/layer (both ranks, q8_0 K+V+scales; MTP adds the
11th layer). \*\* assuming uniform selection ~ cold fraction; qwen4-hyperopt's unique-code
microbench is in this range (84% hit at 42% resident), tiled results are higher but disclosed
as inflated, true-YaRN results are lower.

Transfer time at the optimistic and sysfs link rates:

| traffic/token | @3 GB/s (optimistic) | @250 MB/s (sysfs 2.5 GT/s ×1) |
|---|---:|---:|
| 5.0 MB (512K mtp0) | 1.7 ms | 20 ms |
| 14.5 MB (1M mtp0) | 4.8 ms | 58 ms |
| 18.4 MB (262K, 64K slab) | 6.1 ms | 74 ms |

Current decode is ~5.6–8 ms/token (178–217 tok/s in prod; 125 at 60K in the 12-13 bench),
so even the optimistic case is a 20–100% decode regression and the sysfs case collapses to
~10–20 tok/s. (TP collectives imply the link is not actually 250 MB/s, but Gate 0 has not
been measured; `docs/ctx-1m-research.md` already names the pinned 512 MB H2D benchmark as
the gate for any host offload.)

Host RAM is also tight: `free -g` during this audit showed 29 GiB total, 22 used, **7 raw
available**, 7 GiB swap in use (PLE int8 table is 20.8 GiB page-cache/lazy-mapped; LM4 is
9.6 GiB on disk but is not the prod default). Cold KV for 512K is ~5.3 GiB and for 1M
~10.6 GiB; 512K barely fits and 1M needs NVMe random access, which is worse than the RAM
tier and bypasses the "0 SSD wear" if the state is prefill-written. Base snapshots and
checkpoints already budget 1.5+1.5 GiB host RAM.

### Scenario verdict

- **(a) >262K:** 384K/393216 is already served by the existing `long` profile (q8_0, mtp0,
  chunked score lossless, E4M3 pool +0.036% PPL, ceiling 409.6K); tiered cold KV adds
  nothing. 512K is cheaper via the existing V-only 4-bit branch (saves ~1.33 GiB, decode
  −4.9%, greedy drift) plus chunk/fp8; the cold-KV exact-q8 alternative would need ~77%
  slab hit with 5 MB/token host traffic, a new spill/staging path, and loses MTP anyway.
  1M is 5.2 GiB over even with the free wins and needs either 4-bit KV + expert offload or
  an exact cold tier with 14.5 MB/token cold traffic and >10.6 GiB host/NVMe state.
- **(b) freeing VRAM for concurrency/vision/MTP/DFlash:** engine concurrency is not
  available for QSA (wide `--slots > 1` clamps ctx to 2051; serve uses one engine slot and
  queue/checkpoint preemption). Vision already lives on card3; card0/1 retain ~267 MiB spare
  at 262K+vision. MTP4 is already running at 262K (1.69 GiB). Freeing 2.47 GiB with a 64K
  slab costs 18.4 MB/token at best (or ~74 ms/token on sysfs), i.e. it trades half the decode
  speed for space that no current feature can use. Worse, MTP/DFlash verify builds a union
  of up to 8 per-row top-k selections (`qsa_tile8_union_cap = 8*n_top_pool = 4096` blocks
  per 8-row tile), so cold misses per verify step multiply by up to 8× relative to decode.
- **(c) alternatives that own the job better:**
  - **VMM** already handles sparse occupancy (short prompts pay only committed pages).
  - **Prefix/base snapshots + checkpoints** already put system-prefix KV/indexer/state in
    host RAM and NVMe with validation and restore-by-copy; much cheaper than per-token cold
    fetch and exact.
  - **Quant tiers**: chunked score-select is lossless and already in prod `long`; E4M3
    indexer pool is small and measured; `q4v` (K int8, V 4-bit) exists on
    `origin/feat/kv-q4`; full q4_0 k8v4/q4_0 paths are 2 kernels per `ctx-1m-research.md`,
    not a tiered runtime.
  - **RAG/2dph hybrid** is enabled in prod (`normal`/`rag` switch, #771/#781) and is the
    right answer for knowledge beyond 393K; pushing the active window to 1M exact q8_0 on
    22 GiB has a poor quality/latency/memory tradeoff.

## 4. Why not a full prototype now

- 1M exact q8_0 + vision is impossible by the measured budget (~28.1 GiB vs 21.99 GiB
  wall) without at least ~6 GiB of cold/quant savings, and the cold tier itself does not
  fit in host RAM (10.6 GiB vs ~7 GiB available) or on card3 after vision (~10 GiB free);
  NVMe at 4.4 ms/layer/QD8 would cap decode near 30–40 tok/s and verify union is worse.
- 512K exact q8_0 + vision needs ~1.1 GiB back; a host-RAM slab is plausible but requires
  a multi-week engine change across `shared/xe2_ops.hpp` (gather/contiguous staging and
  block-indexed attention), `qwen4_graph.hpp` (slab allocator/LRU, write-through prefill
  spill, checkpoint/base-snapshot coherence), LM4 PLE to free host RAM, and a fp8+vision
  fix. The existing q4v branch closes 512K with no host tier and ~−4.9% decode; under the
  ≥5% / quality gate the cold-q8 path is not worth building unless exact q8 parity at
  512K is a hard requirement.
- 393K+vision is already reachable with `long` and `B70_IDX_POOL_FP8=0` (21.80 GiB), once
  the vision/fp8 rejection is fixed or the profile drops fp8.

## 5. Follow-up #784: measured hardware numbers

All GPU measurements were taken inside `arc-window.sh --tag slab-1m-784` windows with the
production engine stopped; the unit was restored to `active`/health ok after each window.
Sources: `b70-engine/tests/gate0_h2d_bench.cpp`, `b70-engine/tests/p2p_probe.cpp`,
`tools/nvme-bench-784/main.go`.

### Gate 0 — PCIe/H2D/D2H (pinned host USM → device USM)

`lspci -vv` / sysfs for 03:00.0, 07:00.0, 0d:00.0 all report `LnkCap/LnkSta: 2.5 GT/s,
Width x1` (max supported 2.5 GT/s), but the measured copy engine does not obey that ceiling:

| test (per card) | card 0 (03) | card 1 (07) | card 2 / card3 (0d) |
|---|---:|---:|---:|
| stream 64 MiB H2D QD1 | 14210 MB/s | 7172 MB/s | 7015 MB/s |
| stream 64 MiB D2H QD1 | 13923 MB/s | 7104 MB/s | 7080 MB/s |
| 2 KiB QD1 latency / BW | 9.0 µs / 227 MB/s | 8.8 µs / 234 MB/s | 9.1 µs / 225 MB/s |
| 4 KiB QD1 latency / BW | 9.4 µs / 438 MB/s | 9.6 µs / 426 MB/s | 10.5 µs / 392 MB/s |
| 4 KiB QD8 BW | 849 MB/s | 810 MB/s | 729 MB/s |
| 64 KiB QD1 | 5.06 GB/s (13.0 µs) | 3.57 GB/s (18.4 µs) | 3.35 GB/s (19.6 µs) |
| 2 MiB QD1 | 13.55 GB/s (154.7 µs) | 6.98 GB/s (300.5 µs) | 6.80 GB/s (308.6 µs) |
| scatter 512×2176 B QD1/QD8 | 1.96 / 1.95 ms/layer/rank | 2.04 / 2.04 ms | 10.2 / 2.69 ms |
| scatter 4096×2176 B QD8 | 15.67 ms/layer/rank | 16.34 ms | 18.16 ms |
| **gather 512 + one contiguous H2D** | **0.117 ms/layer/rank** | **0.188 ms** | **0.196 ms** |
| gather 4096 + one contiguous H2D | 1.193 ms/layer/rank | 2.156 ms | 2.079 ms |

Interpretation: small per-block SYCL copies are launch/overhead bound (3.8–4.0 µs/block);
QD=8 does not help scatter. A host-side gather into a pinned/contiguous buffer followed by
one H2D is ~17× faster at 512 blocks. Cost of one cold miss-sized fetch per decode token
(512 blocks × 10 trunk layers, 2176 B/block/layer/rank) is 1.17–1.96 ms at 100% miss,
0.26–0.43 ms at 22% miss, 0.59–0.98 ms at 50% miss (both ranks run in parallel). For
MTP/DFlash verify the QSA tile union is up to `8 × n_top_pool = 4096` blocks; a full-miss
tile costs 11.9–21.6 ms per 8-row verify step across 10 layers, i.e. 2.6–4.7 ms/step at
22% miss (if union is near its cap) — cold KV and speculative verify do not mix cheaply.

### P2P and NVMe tiers

- Level Zero peer access is allowed on all pairs. card0↔card1: 7.05–7.16 GB/s both ways.
  card0/1 → card3: 7.0 GB/s; **card3 → card0/1: 963 MB/s** (asymmetric; card3 is on a
  separate downstream bridge). Card3 has ~10 GiB free after vision (~1.25 GiB); 512K q8
  trunk KV 5.3 GiB fits there but is slower to read than host gather, and 1M q8 trunk KV
  10.6 GiB does not fit.
- `/mnt/2TB` NVMe random 4 KiB reads (512 blocks/layer, 1 GiB file, O_DIRECT):
  page-cache warm 0.394 ms/layer (5318 MB/s); cold QD1 32.46 ms/layer (65 MB/s,
  63 µs/read); cold QD8 4.378 ms/layer (479 MB/s, 8.5 µs/read). A 1M cold KV with 56%
  misses would be NVMe-bound at ~24.5 ms/token before compute; verify union would be far
  worse. NVMe is only viable as a cold snapshot/base tier, not per-token random KV.

### VRAM budget measured (`B70_MEM_RESERVE_MB=64`, static KV, full context)

Static KV (`B70_VMM_KV=0`) with no vision isolates full main-card usage; vision on card3 is
a separate 11.33 GiB card plus ~0.9 MiB/card M-RoPE scratch on the main cards:

| config (main cards 0,1, TP=2) | measured / estimated | vs wall 21.99 GiB | result |
|---|---:|---:|---|
| 262144 q8_0 MTP4 (prod `fast`) | **21.99 GiB** | 0.00 | fits (prod, vision card3) |
| 393216 q8_0 MTP0 chunk=65536 fp8=0 | **21.80 GiB** | −0.19 | fits; with vision works only fp8=0 |
| 393216 q8_0 MTP4 chunk fp8=0 | ~23.6 GiB | +1.6 | fails: card0 requested +150 MiB at 11497/11541 |
| 524288 q8_0 MTP0 chunk fp8=0 | ~23.1 GiB | +1.1 | fails: card0 requested +64 MiB at 11541/11541 |
| 524288 q8_0 MTP4 chunk fp8=0 | ~25.0 GiB | +3.0 | fails: card0 requested +256 MiB at 11491/11541 |
| 1048576 q8_0 MTP0 chunk fp8=0 | ~28.1 GiB | +6.1 | fails: card0 requested +256 MiB at 11330/11541 |
| 1048576 q8_0 MTP4 chunk fp8=0 | ~29.8 GiB | +7.8 | fails: card0 requested +256 MiB at 11374/11541 |

Details/blockers found while measuring:

- `--vision` + `B70_IDX_POOL_FP8=1` is rejected at graph attach:
  `Qwen4Graph: vision does not support B70_IDX_POOL_FP8`. So the documented `long`
  profile (chunk+fp8) does **not** start with vision; with fp8=0, 393216 q8_0 MTP0 loads
  with vision (`VRAM=19.26 GiB` at startup, VMM uncommitted) and its full-context static
  size is 21.80 GiB (fits with ~0.2 GiB margin).
- `B70_VMM_KV=auto` prints low startup VRAM because KV pages are uncommitted (e.g. 1M
  q8_0 MTP0 fp8=1 prints 18.61 GiB at 2 tokens) — do not use startup numbers as the
  full-context budget; VMM hits the ceiling at ~409.6K tokens as documented in
  `e2b-tiler/docs/repo/profiles.md`.
- q4v (V 4-bit, `origin/feat/kv-q4`) saves half of V: ~1.0 GiB at 393K, ~1.33 GiB at 512K,
  ~2.66 GiB at 1M (trunk KV 10.625 → ~7.97 KiB/token). At 512K q8_0+q4v ≈ 21.8 GiB fits
  without a cold tier; at 1M q4v ≈ 25.4 GiB still +3.4 GiB over the wall.
- Per-card limit observed: `limit=11541 MiB` per card (11.33 GiB visible, 64 MiB reserve);
  practical full-context max 21.99 GiB total (262K static). Main cards at 262K+vision have
  ~282 MiB/card headroom; card3 vision ~1.25 GiB leaves ~10 GiB free on card3.

### Final recommendation for #784

- **393K + vision:** available now via `long` profile with `B70_IDX_POOL_FP8=0`
  (21.80 GiB main + vision on card3), after either allowing fp8+vision or dropping fp8
  from the long profile. This is a concrete one-line/flag fix candidate, not a cold-KV task.
- **512K exact q8_0 MTP0 + vision:** cold slab is technically plausible: hot slab must hold
  ~400–450K of 512K (~78–88% resident) to free ~1.1 GiB; cold ~5.3 GiB host RAM (host
  currently ~7 GiB available + 8 GiB swap used; requires LM4 PLE first), expected gather
  cost 0.26–0.98 ms/token at 22–50% miss, plus a new staging kernel and engine integration
  (multi-week, no MTP; fp8+vision blocked). The existing q4v branch is strictly simpler
  (no host tier, no gather) and fits ~21.8 GiB, at measured −4.9% decode and greedy drift;
  prefer q4v unless exact greedy q8 parity at 512K is mandatory.
- **1M + vision:** not feasible as exact q8_0 with cold KV: needs ~28.1 GiB (+6.1 GiB over
  wall), cold KV 10.6 GiB > 7 GiB host available / 29 GiB total, NVMe QD8 4.4 ms/layer
  (24.5 ms/token at 56% miss + verify union), card3 after vision ~10 GiB cannot hold
  10.6 GiB q8 trunk KV. Best 1M route remains q4v/q4_0 KV quant + card3/host slab or MoE
  offload, or RAG/2dph; do not build a cold-q8 engine path for 1M.
- **Prototype status:** minimal spike done (Gate 0, P2P, NVMe, full-context static VRAM,
  real KV gather/scatter microbench); no opt-in engine cold-KV prototype and no TOKENS A/B
  — not justified by the measured budget/speed and the much cheaper q4v path.

No engine defaults/prod unit/etc were changed; all GPU windows were run through
`arc-window.sh --tag slab-1m-784` and prod was restored `active`/health ok after each.
