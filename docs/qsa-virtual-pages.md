---
type: explanation
status: current
subject: engine
---

# Training-free virtual-page QSA indexer grouping — offline recall/scan gate (NO-GO)

Status: **no-go for a kernel port / opt-in flag in this slice**. The offline CPU
reference and evaluation were added, and every page-grouping variant that keeps a
useful scan/key-read reduction misses the top-block recall gate at long-context
scales. Production defaults, flags, units, configs, snapshots and GPU kernels are
unchanged. The reference is host-only (`shared/qsa_virtual_pages.hpp`); the
evaluation harness is `b70-engine/tests/qsa_virtual_pages_eval.cpp` and is
compiled by the static CI job (not run there).

Motivation: the exact QSA indexer scores every visible pooled block (`kpool=4`,
up to 262,144 blocks at 1M tokens) and keeps the top `n_top_pool=512` blocks.
Published profiles put `qsa_indexer` at ~14–28% of long-context decode and
~27.6% of 412K q4v wall. arXiv:2612.30315 (MappedAttention) reports a
training-free virtual-page router with 7.88x router speedup at 1M tokens; this is
an offline check of whether coherent virtual pages transfer to our pooled-key
geometry and single-session top-512 selection.

## Reference model

`shared/qsa_virtual_pages.hpp` implements the engine indexer score:

```
score(q, k) = (1/sqrt(128)) * sum_{h=0..3} max(0, dot(q[h], k))
```

and builds deterministic online causal pages over the pooled block keys (no KV
movement):

- **Fixed contiguous pages**: up to `page_size` consecutive blocks per page.
  No key-similarity comparisons are needed; build cost is one centroid
  accumulation per pooled block, amortized into the pool write.
- **Similarity-gated pages**: start a new page when the next block's cosine to
  the current page centroid drops below `sim_threshold` (raw or running-mean
  centered), capped by `page_size`.
- **Bounded similarity clustering**: append a block to the best matching open
  page within a local block span (`cluster_span=1024`) and candidate cap
  (`cluster_candidates=64`) if `cos >= sim_threshold`, else open a new page.
  All pages are deterministic partitions of the block axis.
- **Representatives**: normalized mean scaled to the mean member norm, raw
  centroid, or member medoid. **Page score**: representative score or a
  residual-norm upper bound (`score(q, centroid) + w * rmax * sum_h ||q_h|| /
  sqrt(128)`).
- **Two-stage selection**: score one representative per visible page, select
  pages by descending score until the refined block budget reaches
  `ceil(n_top_pool * oversample)` (or `n_top_pool`), then score the exact blocks
  inside the selected pages and select the global top-k with lower-index tie
  break. Selecting all pages is bit-identical to the exact selector (host test).
- **Cost definitions**: `pgScanX = visible_blocks / pages_scored`;
  `keyReadX = visible_blocks / (pages_scored + refined_blocks)` (one 128-d key
  read per page or refined block); `refine% = refined_blocks / visible_blocks`.
  Completed pages are immutable, so there is no per-decode-step refresh cost;
  the last open page's centroid is updated on append. `bldCmp` is the one-time
  online similarity comparisons per pooled block.

No PPL/needle CPU fixture exists in the repository; this gate is recall/scan
only. Any candidate passing it would still need a GPU PPL/needle gate before a
kernel port.

## Pre-declared gate

A configuration passes the offline gate only if, at 60K/190K/412K-equivalent
contexts, it has:

1. top-512 block recall vs the exact selector >= **0.95** (Gaussian and
   needle-like queries both >= 0.90);
2. rank-1 retention >= **0.95**;
3. exact-scan key-read reduction `keyReadX` >= **2.0x**.

## Inputs

- **Real pooled keys (short contexts)**: 19 read-only F16-pool AEB1 base
  snapshots (`kpool=4`, 11 QSA layers, TP=2; rank-0 pooled keys), 209 layers /
  409,112 block rows / 418 queries (one Gaussian + one perturbed-key query per
  layer). Contexts are 2,055–19,586 tokens, average ~1,957 blocks/layer, so these
  are **not** production 60K/190K/412K contexts. Measured key statistics:
  mean pairwise cosine **0.3323**, adjacent-block cosine **0.6952**, per-dim RMS
  max/min **57.4** (anisotropic with strong local coherence).
- **Synthetic long-context fixtures**: deterministic keys at pos
  60,000/190,000/412,000 = 15,000/47,500/103,000 pooled blocks. Three
  distributions: `isotropic` (iid, normalized; mean cos ~0.00, adjacent ~0.00,
  dim RMS ratio ~1.1); `anisotropic` (common direction + AR(1) local trajectory
  with decay 0.545 and occasional jumps; mean cos ~0.33, adjacent ~0.69, dim
  RMS ratio ~2.3–2.7); `aniso-outlier` (same plus log-spaced dimension scales;
  mean cos ~0.27–0.32, adjacent ~0.66–0.69, dim RMS ratio ~57–84, matching the
  real outlier range). Queries are 2 Gaussian (`N(0,0.2)`) + 2 perturbed-key
  needle-like (`q_h = k_target + 0.5*N(0,1)`) per context/distribution; the
  sweep has 12 queries per distribution (small for rank-1/target-top-1; top-512
  recall is much less noisy).

Synthetic keys are a calibrated proxy, not production long-context snapshots;
that limitation is part of the reason the result is a negative rather than a
production quality claim.

## Results

### Synthetic long-context sweep (primary evidence)

Aggregate over 60K/190K/412K (pos 60k/190k/412k; 12 queries/distribution):

| distribution | config | recall | recG | recN | rank1 | tgtTop1 | pgScanX | keyReadX | refine% | bldCmp |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| isotropic | fixed p8 | 0.0955 | 0.0918 | 0.0993 | 0.583 | 0.833 | 8.00 | 7.32 | 1.16% | 0.00 |
| isotropic | fixed p8 ov8.0 | 0.3491 | 0.3320 | 0.3662 | 0.750 | 1.000 | 8.00 | 5.02 | 7.42% | 0.00 |
| anisotropic | fixed p4 | 0.3563 | 0.3441 | 0.3685 | 0.917 | 1.000 | 4.00 | 3.82 | 1.16% | 0.00 |
| anisotropic | fixed p8 | 0.2189 | 0.2021 | 0.2357 | 0.500 | 1.000 | 8.00 | 7.32 | 1.16% | 0.00 |
| anisotropic | fixed p16 | 0.1315 | 0.1162 | 0.1468 | 0.500 | 1.000 | 16.00 | 13.49 | 1.16% | 0.00 |
| anisotropic | fixed p32 | 0.0846 | 0.0729 | 0.0964 | 0.417 | 0.833 | 31.99 | 23.30 | 1.17% | 0.00 |
| anisotropic | fixed p8 ov2.0 | 0.2920 | 0.2734 | 0.3105 | 0.500 | 1.000 | 8.00 | 6.97 | 1.86% | 0.00 |
| anisotropic | fixed p8 ov4.0 | 0.4199 | 0.3981 | 0.4417 | 0.583 | 1.000 | 8.00 | 6.17 | 3.71% | 0.00 |
| anisotropic | fixed p8 ov8.0 | 0.5776 | 0.5518 | 0.6035 | 0.917 | 1.000 | 8.00 | 5.02 | 7.43% | 0.00 |
| anisotropic | c-sim .50 p16 | 0.5257 | 0.5365 | 0.5150 | 1.000 | 1.000 | 2.14 | 2.09 | 1.16% | 1.00 |
| anisotropic | clust p8 t.70 | 0.5568 | 0.6771 | 0.4365 | 1.000 | 1.000 | 1.63 | 1.60 | 1.16% | 63.93 |
| anisotropic | clust p8 t.80 | 0.9980 | 0.9984 | 0.9977 | 1.000 | 1.000 | 1.00 | 0.99 | 1.16% | 63.96 |
| anisotropic | ub0.25 p8 | 0.1937 | 0.1527 | 0.2347 | 0.500 | 1.000 | 8.00 | 7.32 | 1.16% | 0.00 |
| aniso-outlier | fixed p8 | 0.2075 | 0.2188 | 0.1963 | 0.667 | 1.000 | 8.00 | 7.32 | 1.16% | 0.00 |
| aniso-outlier | fixed p8 ov8.0 | 0.5736 | 0.5641 | 0.5830 | 1.000 | 1.000 | 8.00 | 5.02 | 7.42% | 0.00 |
| aniso-outlier | clust p8 t.80 | 0.9504 | 0.9525 | 0.9482 | 1.000 | 1.000 | 1.07 | 1.06 | 1.16% | 63.96 |

Per-context fixed p8 (one page per 8 blocks, 1.25x budget) shows recall getting
worse as context grows because the top-512 blocks become sparser and spread
across pages:

| context pos (blocks) | distribution | recall | recG | recN | keyReadX | refine% |
|---|---:|---:|---:|---:|---:|---:|
| 60,000 (15,000) | isotropic | 0.1455 | 0.1396 | 0.1514 | 5.96 | 4.27% |
| 60,000 (15,000) | anisotropic | 0.3032 | 0.2988 | 0.3076 | 5.96 | 4.27% |
| 60,000 (15,000) | aniso-outlier | 0.2905 | 0.2842 | 0.2969 | 5.96 | 4.27% |
| 190,000 (47,500) | isotropic | 0.0811 | 0.0820 | 0.0801 | 7.22 | 1.35% |
| 190,000 (47,500) | anisotropic | 0.2109 | 0.2080 | 0.2139 | 7.22 | 1.35% |
| 190,000 (47,500) | aniso-outlier | 0.1909 | 0.1865 | 0.1953 | 7.22 | 1.35% |
| 412,000 (103,000) | isotropic | 0.0557 | 0.0518 | 0.0596 | 7.62 | 0.62% |
| 412,000 (103,000) | anisotropic | 0.1602 | 0.1533 | 0.1670 | 7.62 | 0.62% |
| 412,000 (103,000) | aniso-outlier | 0.1284 | 0.1406 | 0.1162 | 7.62 | 0.62% |

Oversampling raises recall but pays for it in refined blocks: at 412K
anisotropic, `fixed p8 ov8.0` reaches recall 0.4595 with `keyReadX=6.07` and
3.98% refined; reaching recall >= 0.95 on the real short-context snapshots
required `ov4.0` (75.94% refined, `keyReadX=1.13`), below the 2.0x gate.

### Real short-context snapshots

| config | recall | recG | recN | rank1 | tgtTop1 | pgScanX | keyReadX | refine% | bldCmp |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| fixed p4 | 0.8193 | 0.7915 | 0.8471 | 0.9976 | 0.9952 | 4.00 | 1.74 | 32.38% | 0.00 |
| fixed p8 | 0.7714 | 0.7408 | 0.8020 | 0.9904 | 0.9952 | 7.98 | 2.22 | 32.42% | 0.00 |
| fixed p16 | 0.7343 | 0.7009 | 0.7677 | 0.9593 | 0.9904 | 15.93 | 2.58 | 32.50% | 0.00 |
| fixed p8 ov2.0 | 0.9070 | 0.8828 | 0.9312 | 0.9952 | 0.9952 | 7.98 | 1.66 | 47.84% | 0.00 |
| fixed p8 ov4.0 | 0.9866 | 0.9792 | 0.9941 | 0.9976 | 0.9952 | 7.98 | 1.13 | 75.94% | 0.00 |
| medoid p16 | 0.6838 | 0.6458 | 0.7217 | 0.8971 | 0.9761 | 15.93 | 2.58 | 32.50% | 0.00 |
| c-sim .50 p16 | 0.8433 | 0.8175 | 0.8692 | 0.9976 | 0.9952 | 3.13 | 1.55 | 32.50% | 0.99 |
| clust p8 t.70 | 0.8554 | 0.8279 | 0.8829 | 1.0000 | 0.9952 | 3.13 | 1.55 | 32.47% | 54.91 |
| clust p8 t.80 | 0.9577 | 0.9422 | 0.9733 | 1.0000 | 0.9952 | 1.43 | 0.98 | 32.41% | 60.83 |
| ub0.25 p8 | 0.7214 | 0.6463 | 0.7965 | 0.9689 | 0.9952 | 7.98 | 2.23 | 32.40% | 0.00 |

The high refine fraction on real snapshots is because contexts are short
(average ~1,957 blocks) and 512 top blocks are a large fraction of the axis.
Even there, fixed pages need ~2x key-read reduction only at recall ~0.77, and
`clust p8 t.80` reaches 0.958 recall only by splitting into nearly singletons
(`pgScanX=1.43`, `keyReadX=0.98`).

### Sensitivity findings

- **Isotropic vs anisotropic**: grouping only helps when keys are locally
  coherent. Isotropic random keys are the worst case (fixed p8 recall 0.056–0.146
  at long contexts); anisotropic local coherence raises fixed p8 to 0.160–0.303,
  still far below 0.95. Anisotropy alone does not make top-k pages compact.
- **Dimension outliers**: the anisotropic+outlier fixture lowers recall by
  ~0.01–0.03 vs the clean anisotropic fixture and hurts medoid and upper-bound
  page scores more; anisotropic keys with extreme dim RMS ratios need their own
  layout/codec care, not just a universal threshold.
- **Page size**: larger pages improve `pgScanX` but reduce recall roughly
  monotonically (fixed p4 > p8 > p16 > p32). Fixed p4 has the best recall of the
  fixed family (0.356 anisotropic aggregate) but still fails by a wide margin and
  pays 3.82x `keyReadX` only at 1.25x budget.
- **Oversample**: recall rises roughly linearly with refined fraction and cannot
  reach 0.95 at long context without refining a large fraction of blocks;
  oversampling trades away the scan win.
- **Similarity split / clustering thresholds**: tightening similarity makes
  pages smaller and more coherent, so recall rises toward 1.0 while pages
  approach one block (`clust t.80`: `keyReadX` < 1.1, no win). Lower thresholds
  keep reduction but recall stays ~0.5. Clustering adds ~64 similarity
  comparisons per block at build (bounded candidate cap; ~16x the per-block
  compute of one indexer head, paid once at pool time) and does not fix the
  recall/reduction frontier.
- **Representative/score variants**: medoid and residual-norm upper bound did
  not improve the frontier; normalized mean / raw centroid were within ~0.01
  recall on real keys.
- **Quality proxy limits**: needle target top-1 stays near 1.0 for fixed pages,
  but top-512 recall collapses. Sparse attention attends the selected 512
  blocks (plus tail), so losing 70–90% of the exact top blocks at long context is
  a material quality risk even when one needle target remains top-1. No PPL/KL or
  GPU needle run was performed because the offline recall gate failed.

## Decision and follow-up

**NO-GO**: do not port virtual-page grouping to SYCL, do not add an opt-in
`B70_QSA_VIRTUAL_PAGES` flag, and do not change production defaults in this
slice. The reference header, host tests and offline evaluator are kept as the
gate/evidence for any future revisit.

Reopen only if one of these is demonstrated offline first:

1. On production 60K/190K/412K pooled-key snapshots (not the short 2K–20K
   snapshots available here), exact top-512 blocks show strong spatial or
   key-cluster concentration such that a two-stage page selector reaches
   recall >= 0.95 with `keyReadX >= 2.0x`.
2. A multi-prototype/hierarchical page scorer or an online refresh cadence keeps
   page count >= 4x lower than blocks while preserving >= 0.95 top-512 recall;
   build/refresh cost must be included in the tradeoff.
3. A CPU PPL/needle proxy or a GPU quality gate (PPL/KL <= 0.02, 60K/190K/412K
   needle, decode within -2%) is available to validate any approximate selector.

If a future variant passes, the proposed opt-in contract would be: explicit
`B70_QSA_VIRTUAL_PAGES=1` (default off) selecting virtual-page top-k only for
M=1/non-tree sparse QSA rows beyond the dense threshold; page keys built at pool
write (F16 or split-plane C-RHT-2b codec) with page membership index; selected
pages refined via the exact block score kernel; DDTree/prefill/unsupported
codecs fail closed to the exact selector; snapshots/checkpoints carry a tag and
reject mismatches; exact fallback when `keyReadX` budget would be exceeded. No
such contract is activated in this slice.

## Reproduce

```bash
# Host suite (includes qsa_virtual_pages host invariants)
g++ -std=c++20 -O2 -DB70_SHARED_HOST_ONLY shared/test_shared_cpu.cpp -o /tmp/test_shared_cpu
/tmp/test_shared_cpu

# Offline evaluator: real snapshots (pass paths; only aggregate metrics printed)
g++ -std=c++20 -O2 -I shared b70-engine/tests/qsa_virtual_pages_eval.cpp -o /tmp/qsa_virtual_pages_eval
/tmp/qsa_virtual_pages_eval /path/to/snapshot.aeb1 [...] --queries 1

# Synthetic 60K/190K/412K-equivalent fixtures (default with no paths)
/tmp/qsa_virtual_pages_eval --synthetic
```
