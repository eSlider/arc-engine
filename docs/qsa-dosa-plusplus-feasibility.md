---
type: explanation
status: current
subject: engine
related:
  - docs/qsa-decode-pipeline.md
  - docs/benches.md
---

# DoSA++ query folding/shared rerank for Qwen4 QSA — host-only feasibility probe (#175)

Status: **clean negative / no-go for a SYCL/XMX port in this slice**. The audit
and offline host simulator are added; production defaults, GPU kernels,
configs, units, snapshots and formats are unchanged. No GPU window was used.

Motivation: DoSA++ ("One Query, One Scan for Sparse Attention", alphaXiv
2612.dosa-plus-plus-sparse-attention, 22 Dec 2026; report/artifact
`llm-sys/flash-indexer` / `llm-sys/dosapp-artifact`; SGLang PR #44439 / vLLM PR
#63381) reports 14.17–17.50× faster full DSA indexers and 99.5%+ mean top-K
recall. Qwen4 QSA already selects sparse blocks from a learned 4-head pooled
indexer, and long-context prefill spends 96.1 ms/step of 721.2 ms wall at 412K
in `qsa_indexer` (13.3%). This note checks whether the algorithm transfers to
Qwen4 QSA before any kernel work.

## 1. Source/algorithm audit vs public Qwen4 QSA

DoSA++'s native DSA formula is
`score(i) = a_i * sum_{h=0..H-1} w_h * A_hi * (q_h · k_i)` with `A_hi =
1[q_h·k_i > 0]`, signed learned head weights `w_h`, a positive key scale `a_i`,
and H=32/64 in the report. Its algorithm uses probe-key sampling (global 512
probes; local 4 segments × 512 strata, seed 2027), the top 2% probe tail,
per-head activation frequencies `p_h`, folded query `q̃ = sum_h w_h p_h q_h` for
one dot-product screening per key, a second 4096-position sample for the
512-bin cutoff calibration, four-query groups (2 global + 2 local
predictors, L=4 local segments), regular-interval proposal cap `Cmax=16384`,
shared candidate bitmap/gather/rerank with the original multi-head scorer, and
previous-chunk vote seeds (`S=12288` keys).

Public Qwen4 QSA (all from `shared/xe2_ops.hpp`, `b70-engine/src/models/qwen4_graph.hpp`):

- `kpool=4` mean-pools raw keys over 4 tokens, RMSNorm, partial NEOX RoPE at
  block position `b*4`, then stores the pooled key as F16 or E4M3+per-row scale
  (`B70_IDX_POOL_FP8`) or C-RHT-2b 2-bit codes (`B70_QSA_INDEX=crht2b`).
- Native score is `a_b * (1/sqrt(128)) * sum_{h=0..3} max(0, q_h · k_b)`:
  `qsa_score_128_scalar_ref`, `qsa_score_128_xmx_ref` and
  `QsaScore128XmxKernel` all apply per-head ReLU and equal unit weights, then
  multiply once by `1/sqrt(128)` and the non-negative per-block E4M3 scale.
  The C-RHT-2b kernel uses `max(0, fma(dot*qscale, rms, qbias))` per head and
  the same equal sum. Query heads are RMSNorm+RoPE rotated before scoring.
- Default `indexer_top_k=2048` tokens means `n_top_pool = top_k/kpool = 512`
  selected **blocks** (512 blocks × 4 tokens = 2048 attended tokens plus tail),
  not 2048 blocks. `shared/qsa_wide_plan.hpp` and `launch_qsa_topk_blocks`
  radix-select 512 blocks with lower-index tie break.
- TP=2 prefill row-shards contiguous query rows (`B70_TP_QSA_SHARD`, default on
  for whole prefill batches) and exchanges selected top blocks through host
  staging; M=1 long decode can split indexer score/top-k chunks across ranks
  (`B70_QSA_IDX_TP_SPLIT`/`_P2P`), but there is no four-query grouping for
  decode.

Mapping and blockers:

| DoSA++ requirement | Qwen4 QSA reality | Consequence |
|---|---|---|
| Signed head weights `w_h` | **None**: all 4 heads have unit +1 weight; no per-head scale tensor; E4M3/C-RHT scales are non-negative quantization factors, not signed learned weights | DoSA++'s signed-weight motivation (attenuating negative-weight spurious rewards) does not exist. Folding is still algebraically defined as a non-negative head combination `sum_h p_h q_h`, but it is a degenerate case. |
| Key-dependent ReLU gates `A_hi` | Present (`dot > 0`; C-RHT uses dequantized pre-activation >0) | ReLU crosstalk remains the approximation error: inactive heads' negative dot products still subtract in the folded linear predictor. |
| Positive key scale `a_i` | E4M3 per-block non-negative row scale (or 1 for F16) | Matches; folded proxy multiplies by the same `a_b`. |
| Multi-head query scoring H×D | H=4 × D=128; native XMX kernel already computes all 4 heads in one tiled pass with K loaded once | Folding's 1-head scan saves Q loads/MMAs but not K loads, SLM transpose or launch overhead; ideal compute reduction is at most 4× before probes/rerank, far below the H=64 CUDA reports, and actual XMX time is likely 2–3× at best. |
| Probe/activation folding | Well-defined; probe sizes can be reused in block space (`n_top_pool=512`) | Folding direction `q̃ = sum_h p_h q_h` requires a new proposal kernel; probe scoring and cutoff sampling add native-head work per query. |
| 4-query global/local sharing | Only prefill has adjacent query groups (M≥4); M=1 decode/verify and TP row-shard boundaries do not form 4-query groups | Decode (`qsa_indexer` ~1.45 ms/step at 60K) cannot use shared-candidate pooling; prefill gains are the only target. Sharing needs candidate bitmaps and a new shared gather/rerank path. |
| Shared rerank with native scorer | Native scorer is available, but **sharing adds multi-head score evaluations**: a key proposed by c queries costs 4−c extra 4-head evaluations while saving c−1 key loads | On a compute/XMX-bound B580 this trade can cost more than it saves; it helps recall even when work savings shrink (measured below). |
| Budget/cutoff calibration | DoSA++ targets 6K/12K keys (3–6× K=2048). In block space K=512; proportional budget is 1536–3072 blocks (512–16384 swept). `S=12288` token keys map to 3072 blocks | No existing cross-chunk vote seed store in QSA; simulator uses a deterministic common strided seed set of 3072 blocks (cost included). |
| FP8 fold direction | Paper stores `v/γ` in E4M3 with per-direction γ | Simulator keeps fold coefficients in FP32 (optimistic upper bound). |

**Audit conclusion:** head folding is well-defined for Qwen4 QSA only as a
weaker non-negative linear-head predictor preserving native 4-head rerank.
Qwen4 QSA has no signed head weights, only 4 heads (vs 32/64 in the report), an
XMX kernel that already loads K once for all heads, no decode 4-query group, and
no prior-chunk vote-seed store. A weaker adaptation worth testing is
activation-frequency folding + native rerank (what the simulator implements),
with simple uniform linear folding as the no-probe baseline.

## 2. Host simulator

`tools/qsa-dosa-probe` (Go, stdlib only, host-only, no GPU) simulates the exact
Qwen4 score algebra on deterministic public-safe synthetic dot-product
matrices. It implements DoSA++ Algorithm 1 adapted to block space:

- global probes (512 evenly spaced visible blocks) and local probes (4 segments
  × 512 strata, LCG seed 2027); top 2% tail including ties; coefficients
  `p_h = active_h / |T|`, folded proxy `a_b/sqrt(128) * sum_h p_h (q_h·k_b)`;
- cutoff sample at 4096 positions (exact sample quantile; a full visible scan
  sample was checked and changes Gaussian recall by <0.5 pp, so this is not the
  bottleneck); regular-interval `Cmax=16384` proposal cap;
- 2 global + 2 local rows per 4-query group, causal visibility (last rows can
  miss the newest block), common-prefix sharing Eq. 6, common strided seeds,
  and final native 4-head top-512 rerank (`S ∪ C_r`);
- metrics: top-512 block set recall vs native exact selection, proxy
  attention-mass recall (`softmax(2 × native score)` over visible blocks,
  normalized by top-512 mass; no attention-head weights exist offline),
  needle retention (four single-head needles injected at native ranks
  20/40/60/80% of K), score-MAC work ratio (folded scan + probe/cutoff/seed +
  native rerank, divided by native 4-head score MACs), candidate count per query,
  gather savings (`1 - unique/sum` per group), and calibration fractions.

Scenarios (all synthetic because the public repository contains no model pooled
key/query snapshots):

- `gaussian`: unit-normalized random keys, Gaussian RMS-normalized query heads,
  lognormal E4M3-like positive per-block key scale. This matches the engine-like
  score-row generator in `b70-engine/tests/qsa_topk_census.cpp` and is the hard
  i.i.d. case.
- `clustered`: keys/query heads share four segment directions (favourable
  local/head-activation structure).
- `needle`: Gaussian base plus four single-head needle blocks for query 0 at
  20/40/60/80% of native top-512 rank.

Reproduce (host-only, ~2 s full matrix):

```sh
cd tools
go test -race ./qsa-dosa-probe
go run ./qsa-dosa-probe
# ablations / weaker baselines:
go run ./qsa-dosa-probe -ablation -ablation-budget 1536
go run ./qsa-dosa-probe -contexts 262144 -budgets 1024,1536,3072,6144 -uniform-fold
```

### Results at 262K/512K/60K tokens (seed 1, K=512 blocks, group 4, 2G+2L)

`B` is proposal budget per query in blocks; `work` = DoSA score-MACs / native
4-head score-MACs (lower is better); `save%` = 1−work; `cand/q` = mean
candidates after sharing; `probe%` includes probe+seed native-scored block
fraction; `rerank%` = candidate native-scored block fraction.

| scenario | tokens | blocks | B | set% | mass% | needle | cand/q | gather% | work | save% |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| gaussian | 60000 | 15000 | 512 | 81.40 | 98.01 | — | 1450 | 75.0 | 0.705 | 29.5 |
| gaussian | 60000 | 15000 | 1024 | 91.31 | 99.27 | — | 2712 | 75.0 | 0.789 | 21.1 |
| gaussian | 60000 | 15000 | 1536 | 94.78 | 99.56 | — | 3977 | 75.0 | 0.874 | 12.6 |
| gaussian | 60000 | 15000 | 3072 | 98.39 | 99.89 | — | 7013 | 75.0 | 1.076 | −7.6 |
| gaussian | 60000 | 15000 | 6144 | 99.76 | 99.96 | — | 10525 | 75.0 | 1.310 | −31.0 |
| gaussian | 262144 | 65536 | 512 | 70.85 | 96.05 | — | 1987 | 75.0 | 0.362 | 63.8 |
| gaussian | 262144 | 65536 | 1024 | 83.59 | 98.34 | — | 3722 | 75.0 | 0.389 | 61.1 |
| gaussian | 262144 | 65536 | 1536 | 88.43 | 98.98 | — | 5636 | 75.0 | 0.418 | 58.2 |
| gaussian | 262144 | 65536 | 3072 | 94.09 | 99.51 | — | 10330 | 75.0 | 0.490 | 51.0 |
| gaussian | 262144 | 65536 | 6144 | 98.10 | 99.83 | — | 19688 | 75.0 | 0.632 | 36.8 |
| gaussian | 262144 | 65536 | 8192 | 98.54 | 99.87 | — | 25363 | 75.0 | 0.719 | 28.1 |
| gaussian | 262144 | 65536 | 12288 | 99.37 | 99.93 | — | 34674 | 75.0 | 0.861 | 13.9 |
| gaussian | 524288 | 131072 | 512 | 73.24 | 96.35 | — | 2329 | 75.0 | 0.309 | 69.1 |
| gaussian | 524288 | 131072 | 1024 | 85.30 | 98.50 | — | 4446 | 75.0 | 0.325 | 67.5 |
| gaussian | 524288 | 131072 | 1536 | 89.50 | 98.91 | — | 6122 | 75.0 | 0.338 | 66.2 |
| gaussian | 524288 | 131072 | 3072 | 94.24 | 99.42 | — | 11199 | 75.0 | 0.376 | 62.4 |
| gaussian | 524288 | 131072 | 6144 | 97.61 | 99.78 | — | 21757 | 75.0 | 0.457 | 54.3 |
| clustered | 60000 | 15000 | 512 | 99.12 | 100.00 | — | 918 | 75.0 | 0.670 | 33.0 |
| clustered | 60000 | 15000 | 1536 | 100.00 | 100.00 | — | 2569 | 75.0 | 0.780 | 22.0 |
| clustered | 262144 | 65536 | 512 | 98.19 | 99.98 | — | 1593 | 75.0 | 0.356 | 64.4 |
| clustered | 262144 | 65536 | 1024 | 99.76 | 100.00 | — | 2855 | 75.0 | 0.376 | 62.4 |
| clustered | 262144 | 65536 | 1536 | 99.76 | 100.00 | — | 3906 | 75.0 | 0.392 | 60.8 |
| clustered | 262144 | 65536 | 3072 | 100.00 | 100.00 | — | 6747 | 75.0 | 0.435 | 56.5 |
| clustered | 262144 | 65536 | 6144 | 100.00 | 100.00 | — | 12831 | 75.0 | 0.528 | 47.2 |
| clustered | 524288 | 131072 | 512 | 98.00 | 99.99 | — | 1549 | 75.0 | 0.303 | 69.7 |
| clustered | 524288 | 131072 | 1024 | 100.00 | 100.00 | — | 2875 | 75.0 | 0.313 | 68.7 |
| clustered | 524288 | 131072 | 1536 | 100.00 | 100.00 | — | 3996 | 75.0 | 0.322 | 67.8 |
| needle | 262144 | 65536 | 1024..6144 | 83.6..98.1 | 98.3..99.8 | **100%** | same | 75.0 | same | same |
| needle | 524288 | 131072 | 512 | 73.24 | 96.36 | 75% | 2332 | 75.0 | 0.309 | 69.1 |
| needle | 524288 | 131072 | 1024..6144 | 85.3..97.6 | 98.5..99.8 | **100%** | same | 75.0 | same | same |

Needle retention is 100% for all budgets >=1024 blocks and 75% at the 512-block
budget on 512K (one single-head needle falls outside the truncated proposal
union); its overall set recall is the same as Gaussian.

### Ablation (262K, budget 1536 blocks)

| scenario | mode | set% | mass% | work save% | cand/q | gather% |
|---|---|---:|---:|---:|---:|---:|
| gaussian | 2G+2L (shared) | 88.43 | 98.98 | 58.2 | 5636 | 75.0 |
| gaussian | 4 global (shared) | 89.21 | 98.93 | 59.2 | 5740 | 75.0 |
| gaussian | 4 local (shared) | 89.21 | 99.08 | 57.2 | 5519 | 75.0 |
| gaussian | 2G+2L no-share | 85.30 | 98.57 | 64.5 | 1514 | 0.0 |
| clustered | 2G+2L (shared) | 99.76 | 100.00 | 60.8 | 3906 | 75.0 |
| clustered | 4 global (shared) | 100.00 | 100.00 | 60.5 | 4903 | 75.0 |
| clustered | 4 local (shared) | 100.00 | 100.00 | 60.5 | 3381 | 75.0 |
| clustered | 2G+2L no-share | 79.00 | 98.50 | 64.4 | 1563 | 0.0 |

- **Sharing, not local prediction, drives recall.** Turning sharing off raises
  MAC savings but drops clustered recall from 99.76% to 79.00% (Gaussian
  88.43%→85.30%). Sharing saves 75% of candidate key loads but increases native
  4-head rerank work (cand/q 3906 vs 1563; work saving 60.8% vs 64.4%). On XMX
  compute-bound B580 the extra 4-head scoring is not free.
- **Global/local split is weak on QSA.** 2G+2L, 4global and 4local differ by
  <1 pp on Gaussian and ≤0.24 pp at 1536; at 8192 blocks, clustered was
  100/100/100%. Qwen4's 4 equal-weight heads and segment-symmetric synthetic
  fixtures do not reproduce the paper's 90.3%→98.9% allocation jump.
- **Uniform linear (LISA-like) baseline is at least as good as activation
  folding.** With `p_h=1` and no probes (262K): Gaussian set 85.11/89.94/95.61/
  98.49% and work save 63.0/60.3/52.7/38.5% at B=1024/1536/3072/6144; clustered
  99.71/100/100/100% and work save 64.5/62.8/57.4/48.6%. Activation-frequency
  folding gives no meaningful QSA recall advantage over a simple linear head sum;
  this is consistent with the audit (no signed weights to correct).
- **Seed sensitivity (262K):** Gaussian B=1536 seed 1–4 = 88.43/92.04/91.26/
  91.80%; B=6144 = 98.10/99.02/98.58/98.63%. Clustered B=1536 = 99.76/100/100/
  100%; B=6144 = 100% for all. Conclusion is stable across seeds.
- **Mass vs set recall:** proxy attention-mass recall stays 98–100% even when
  set recall is 88–94%, because missed native top blocks are predominantly
  lower-score tail members. Set recall against the exact top-512 is the strict
  gate.

## 3. Cost-ceiling analysis (public B580 prefill profile)

Measured public baseline at 412K needle prefill (public `docs/benches.md`,
2026-12-22 baseline `f2aa205` / #80 profile): `wall=721.152 ms/step`,
`qsa_indexer=96.119 ms` (13.3% wall): `qsa_idx_score=26.857`,
`qsa_idx_topk=62.257`, `qsa_idx_qproj=3.725`, `qsa_idx_merge=1.466`,
`qsa_idx_kproj=1.397`, `qsa_idx_pool=0.417`; `qsa_attn=149.812 ms` (sparse
top-512 block attention is context-independent per 2048-token chunk). The
non-indexer part is ~625 ms/step and does not shrink with indexing.

Scaling `qsa_idx_score` and `qsa_idx_topk` linearly with average visible blocks
(half the prompt; fixed other indexer work 7.0 ms/step):

| prompt | avg visible blocks | native score | native topk | other idx | indexer | est. wall |
|---|---:|---:|---:|---:|---:|---:|
| 60K | 7500 | 3.91 ms | 9.06 ms | 7.0 ms | 20.0 ms | ~645 ms |
| 262K | 32768 | 17.07 ms | 39.57 ms | 7.0 ms | 63.6 ms | ~689 ms |
| 512K | 65536 | 34.14 ms | 79.14 ms | 7.0 ms | 120.3 ms | ~745 ms |

Projection assumptions: (a) folded scan + probes/seeds/rerank score work scales
as the simulator `work` ratio times the native score time; (b) a candidate
top-k kernel scans `seeds + cand/q` compact scores instead of all visible
blocks, scaled by `min(1, (seeds+cand/q)/avg_visible_blocks)` (adds no credit for
launch/merge overhead, and ignores any extra host/TP gather synchronization);
(c) `qsa_idx_score` and `qsa_idx_topk` keep their native throughput per MAC/element;
actual single-head XMX DPAS keeps the same K loads/SLM store so real speedup
may be lower than the MAC ratio. Positive control is the favourable clustered
case; hard case is Gaussian.

| case (262K) | work | cand+seeds / avg blocks | score proj | topk proj | idx proj | idx save | TTFT gain |
|---|---:|---:|---:|---:|---:|---:|---:|
| clustered B=1024 | 0.376 | 5927/32768=0.181 | 6.4 ms | 7.2 ms | 20.6 ms | 43.1 ms (3.09×) | **6.3%** |
| clustered B=1536 | 0.392 | 6978/32768=0.213 | 6.7 ms | 8.4 ms | 22.1 ms | 41.5 ms (2.88×) | **6.0%** |
| gaussian B=3072 | 0.490 | 13402/32768=0.409 | 8.4 ms | 16.2 ms | 31.5 ms | 32.1 ms (2.02×) | 4.7% (recall 94.1% ✗) |
| gaussian B=6144 | 0.632 | 22760/32768=0.695 | 10.8 ms | 27.5 ms | 45.3 ms | 18.4 ms (1.41×) | 2.7% (recall 98.1% ✗) |
| gaussian B=12288 | 0.861 | 37746/32768≥1 | 14.7 ms | 39.6 ms | 61.3 ms | 2.4 ms (1.04×) | 0.3% (recall 99.4%) |
| gaussian B=6144 (512K) | 0.457 | 24829/65536=0.379 | 15.6 ms | 30.0 ms | 52.6 ms | 67.7 ms (2.29×) | 9.1% (recall 97.6% ✗) |
| clustered B=1024 (512K) | 0.313 | 5947/65536=0.091 | 10.7 ms | 7.2 ms | 24.9 ms | 95.4 ms (4.84×) | **12.8%** |

TP=2 and XMX implications:

- Prefill `B70_TP_QSA_SHARD` row-shards contiguous query slices across ranks;
  4-query groups are local on each rank except one boundary group per chunk
  (can fall back to unshared rows). TP top-block exchange (`qsa_idx_gather`
  204.1 ms/step host at 412K, overlapped/blocked wait) still exchanges the same
  top-512 blocks per row, so it is not reduced by DoSA++; a shared candidate
  bitmap exchange across ranks would add synchronization and is not included
  in the gain projection.
- Decode `M=1` (60K `qsa_indexer` ~1.45 ms/step) has no 4-query group; a
  single-query folded-scan variant is not covered here and its probe/cutoff
  overhead relative to 15,000 blocks is larger. Production decode is unchanged.
- XMX kernel `QsaScore128XmxKernel` already computes 4 heads from one K tile;
  folding drops 4 head accumulator sets/MatB loads to 1 but keeps K loads, SLM
  transpose and launch overhead. The new proposal bitmap/threshold, probe
  scoring, shared gather and candidate top-k kernels do not exist today; each
  would need AOT G21 spill-free builds. No TMA/FP8 tensor-core path exists on
  B580 like the paper's CUDA implementation.

## 4. Gate and decision

**Explicit gate for any later separate SYCL/XMX prototype slice** (all required):

1. **Recall/quality:** on a public-safe fixture of real Qwen4 pooled keys and
   query heads (or a dedicated read-only capture slice, not this host slice),
   mean top-512 block set recall >= **99.0%** of native exact top-512,
   needle/target retention **100%**, and proxy/quality checks intact; the budget
   must satisfy the cost condition below at both 262K and 512K-equivalent
   visible block counts.
2. **Cost:** projected prefill TTFT gain >= **3%** at 262K **or** >= **2×**
   `qsa_indexer` work reduction at 262K (equivalently >= ~21 ms/step indexer
   saving on the measured 412K profile scaled to 262K), including probe, seed,
   candidate rerank and calibration cost, and a concrete candidate-compaction
   path that shrinks `qsa_idx_topk` rather than only the scan.
3. **Kernel feasibility (separate slice):** zero new AOT spills/private memory,
   default-off opt-in, no production/config/snapshot change, TP=2 row-shard
   parity, and bounded shared-candidate exchange.

**Verdict for #175: NO-GO / clean negative for starting a SYCL/XMX kernel
now.**

- On the hard engine-like i.i.d. Gaussian distribution, folding misses the
  99% top-512 recall gate at useful budgets (88.4% at 1536 blocks / 98.1% at
  6144 blocks at 262K, stable across seeds); reaching 99.4% needs 12,288 blocks
  where score-MAC savings are only 13.9% and the candidate set exceeds the
  average visible block count, so projected TTFT gain is <1% (fails both the
  3% TTFT and 2× indexer reduction arms).
- On the favourable clustered synthetic distribution, the gate is passed
  (99.76–100% recall, 2.9–4.8× indexer reduction, 6–13% projected TTFT gain),
  but this is synthetic structure, not measured Qwen4 indexer activation
  statistics; the public repository has no real pooled-key/query fixture. The
  paper's speedups come from 32/64 signed-weight heads and a CUDA TMA/FP8
  kernel absent on B580; Qwen4's 4 equal-weight heads make the gain much
  smaller and make activation-frequency folding no better than a uniform linear
  head sum.
- The new simulator and its focused record are kept as the host gate/evidence.
  A future reopen needs a separate, explicit data-capture slice producing
  public-safe real Qwen4 QSA pooled-key/query traces at 262K/512K, followed by a
  recall check showing structured activation concentration (clustered-like)
  rather than i.i.d. Gaussian behavior.
