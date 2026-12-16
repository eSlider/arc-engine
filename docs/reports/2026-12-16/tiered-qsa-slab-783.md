# Tiered QSA cold KV (qwen4-hyperopt) — feasibility on 2× Arc B580

Issue: `vad/e2b-tiler#783` (epic #551). Research only; **no engine code, defaults, prod unit/config/dist/db changed; no GPU window taken**.

**Verdict: DO NOT BUILD (negative).** On our 2×12 GB B580 a tiered GPU LRU slab + host/NVMe
cold KV does not pay for itself at 262K (the KV already fits, VMM already pages it on demand)
and for >262K it is strictly more work and risk than the existing/planned paths: the `long`
profile already serves **393216 q8_0** (`B70_QSA_SCORE_CHUNK=65536`, `B70_IDX_POOL_FP8=1`,
`mtp 0`, measured ceiling 409.6K), a V-only 4-bit branch (`feat/kv-q4`, commit `68cf9b9`)
closes 512K, and 1M is not a realistic target on 22 GiB total VRAM (5.2–10.6 GiB over the
wall before any cold tier). The SYCL/Xe2 port would need a new per-block cold store, a
staging/scatter path in the QSA kernels, and would multiply miss traffic on MTP/DFlash
verify (up to `8 × n_top_pool` union blocks per 8-row tile). No prototype was attempted;
the remaining gate for any future revisit is a pinned H2D benchmark (Gate 0), since sysfs
reports PCIe 2.5 GT/s ×1 (≈250 MB/s/direction) on all three cards.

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

## 4. Why not prototype now

- No scenario where it beats an existing path on this host; the only positive cell is
  "exact q8_0 at 512K without MTP" and it is dominated by the existing V-4bit branch in
  effort, memory margin and risk (and requires a host bandwidth/no-swap story that is not
  there yet).
- Xe2/SYCL requires new code across `shared/xe2_ops.hpp` (block-indexed KV load/staging,
  union across verify rows, miss bitmaps), `qwen4_graph.hpp` (slab allocation, LRU/CLOCK,
  write-through prefill spill, checkpoint/base-snapshot invalidation/coherence, VMM bounce
  DMA), and serve/ops flags; the math must stay exact for greedy parity, and spill-gate/AOT
  G21 verification would be a multi-session effort for a negative expected gain.
- Gate 0 (pinned 512 MB H2D/D2H) is unmeasured and sysfs suggests x1; measuring it is only
  worth doing if a future hard requirement asks for exact q8_0 >393K with MTP off and LM4
  PLE freeing host RAM.

No GPU window was taken, `gpu.lock` was untouched, and prod remained `active` with
`status=ok`, `vision=true`, `restarts=0`.

## 5. Deliverables

- Worktree `/tmp/opencode/wt-arc-slab-783`, branch `research/tiered-qsa-slab#783`
  from `origin/main` `fcde494`.
- Commit `ef1881a` (`docs/ctx-tiered-qsa-cold-kv.md`), pushed to
  `git.produktor.io/vado/arc-engine`; PR **vado/arc-engine#134** (review, not merged).
- Issue comment posted to `vad/e2b-tiler#783`.
- Engine code/defaults/prod unit/`/etc`/`dist`/`docpipe.db` untouched; no GPU window;
  prod `/health` checked at end (`status=ok`, ctx 262144, q8_0, mtp4, tp2,
  vision=true, restarts=0).
