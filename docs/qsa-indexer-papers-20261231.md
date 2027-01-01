---
type: explanation
status: current
subject: engine
---

# QSA indexer papers (arXiv, 2026-12-31): Spark-Regroup and Axis16 — host-only audit and probe (NO-GO)

Status: **clean negative / no-go for a SYCL/XMX port in this slice**. The paper
audit and host-only Go probe (`tools/qsa-axis-probe`) are added; production
defaults, engine kernels, configs, units, snapshots and formats are unchanged.
No GPU window was used.

Baseline: public `main` `6ebe5847`. Part of epic `#101`; does not reopen the
closed QSA negatives `#125` (virtual-page grouping), `#175` (DoSA++ query
folding), `#178` (short-row gather/load shape) or `#778` (fused top-k /
window expand).

## 1. Papers

### 1.1 Spark-Regroup — arXiv:2612.50290v1

"From Adjacency to Similarity: Mitigating Periodic Weak Spots in Compressed
Sparse Attention Indexers" (Zecheng Tang et al., submitted 2026-12-31, cs.CV).

- **Problem.** Compressing adjacent keys into one mean-pooled index key dilutes
  the strongest key response. A key with logit 12 in a group `(0,0,0,12)` gets
  pooled score 3 and loses to a uniform group `(7,7,7,7)`. Under causal
  attention the position inside a chunk changes the dilution, producing
  periodic weak spots (worst at chunk end in their setup).
- **Analysis.** Proposition 1 bounds the logit drop as
  `sqrt(Vq/(m-1)) <= Δ <= sqrt((m-1) Vq)`. Averaged over queries this becomes
  a pairwise objective using the uncentered query second moment
  `M = (1/S) Q^T Q`: `d^2(ki,kj) = (ki-kj)^T M (ki-kj)`.
- **Method (Spark-Regroup).** Nested temporal + feature-space bisections:
  temporal bisection splits the causal region into fully visible query–key
  rectangles (leaf diagonal block `B=256` kept exact); inside each rectangle,
  balanced bisection on query-transformed keys `x = A^T k` (`M = A A^T`,
  sampled/regularized Cholesky) forms equal-size groups of `m=4`, which may
  span original chunk boundaries. Group size, unweighted mean pooling and
  single-stage top-K are preserved; every quartet competes independently.
- **Evaluation.** Frozen dense Qwen3.6-35B-A3B with a parameter-free MoBA-style
  indexer on its 10 dense attention layers (no extra projections, no training);
  NIAH at 32K–256K with 4- and 8-token records. At 256K / 8-token records:
  phase gap 28.71 → 0.78 pp, worst-phase accuracy 61.72% → 88.09%, mean
  81.25% → 88.62%. At 128K / 4-token records: gap 20.70 → 1.56 pp, worst
  75.00% → 87.70%. Request time is ~9% higher at 256K with ReLU-Sum.
- **Relevant control.** Native Qwen4 QSA (contiguous pool, ReLU-Sum,
  GQA-shared) is reported as a phase-sensitivity baseline, not as a
  Spark-Regroup target: 128K 4-token gap 31.64 pp (worst 60.55%, mean 78.66%);
  256K 8-token gap 21.68 pp (worst 67.58%, mean 81.01%).
- **Cost.** Regrouping is `O(N log^2 N)` per full temporal tree, and
  `O(N^2/P log P)` under chunked prefill with segment length `P`; decode freezes
  the prefill layout and appends new keys in order.

### 1.2 Axis16 — arXiv:2612.50036v1

"Routing by Block Summaries Can Miss High-Scoring Keys in Compressed Sparse
Attention" (Jin Kang, Lin Tian, submitted 2026-12-31, cs.LG/cs.AI; IEEE Big
Data 2026 Workshops).

- **Setting.** Two-stage CSA on adapted Qwen3-0.6B checkpoints: persistent
  compressed summaries (8-token blocks) over a 64-token raw ring (16 local +
  48 extra raw positions). A block router nominates up to 4 blocks (≤32 raw
  candidates), then full-dimension reranking picks ≤16 raw attention links per
  KV group. Summary and routing grids are varied independently.
- **Finding.** At fixed summary-grid origin, changing the routing grid changes
  final-word predictions on 24.46% of natural documents (LAMBADA, 512 docs ×
  3 checkpoints). Summary grid explains 61.80% of within-document loss
  variance, routing grid 33.32%, interaction 4.88%. Eligibility repair alone
  ("Boundary") leaves block-ranking misses; "Refill" adds selector overhead
  (+13.19 ms/token at 8K, B1 on L40S) without fixing the misses.
- **Axis16.** Score all available extra raw keys on 16 query-selected
  coordinates (`I = top-16 |q_j|` of the group-mean query), keep a 32-key
  shortlist, then full-dimension rerank for 16 links. Training-free, no new
  persistent KV copy. 512 D63 examples at 8K: worst-source-phase 98.57% vs
  95.51% Refine, 93.62% Boundary (+4.95 pp over Boundary); Fullscan 98.63%.
  At 8K B1 L40S, Axis16 is 50.27 ms/token vs Refine 55.07 and Fullscan 43.73;
  Axis16 launches 65 kernels/call vs 24 for Fullscan. The coordinate selector
  only beats Fullscan at ≥3072 keys (B8 eager) or ≥1536 keys (CUDA graph), and
  is slower at B1 at every tested size.
- **Scope note.** Axis16 repairs candidate routing inside a 48-token raw
  window; it is not a global block-selector approximation.

## 2. Compatibility audit vs public Qwen4 QSA

Public QSA geometry (`shared/xe2_ops.hpp`, `b70-engine/src/models/qwen4_graph.hpp`):

- learned `idx_q_proj` (4 heads × 128) and single-head `idx_k_proj` (128);
- `kpool=4`: mean over 4 raw projected keys → RMSNorm → partial NEOX RoPE at
  `pos_first = b*4` → F16 or E4M3+scale pool, computed when a block completes
  and cached in `idx_k_pooled` / `idx_k_pooled_q`;
- score `score(q, k_b) = scale_b * (1/sqrt(128)) * sum_{h=0..3} max(0, q_h·k_b)`;
- `top_k=2048` tokens → `n_top_pool = 512` pooled **blocks**, selected by exact
  radix top-k with lower-block-id tie break;
- selected block IDs are a static contract consumed by sparse attention block
  gather, the 8-row `tile8` union builder (`cap = 8*512`), TP row-shard
  exchange, MTP draft reuse, checkpoints/snapshots, and wide/dense fallbacks.

### Spark-Regroup: not compatible with the cached-pool QSA contract

1. **Dynamic, query-aware pool.** Spark-Regroup chooses group membership per
   query rectangle and per KV head from the query second moment; group mean
   keys change with the query interval and cannot reuse a pool computed once
   at block completion. Applying it to QSA needs raw projected keys retained
   and re-pooled (mean → RMSNorm → RoPE → codec) per rectangle, plus a
   membership map from groups to arbitrary token sets.
2. **Block-ID contract.** Noncontiguous groups break `top_blocks` consumer
   assumptions (contiguous 4-token block gather, tile8 union, TP exchange,
   MTP share, snapshot/checkpoint layouts). A kernel would need a new
   membership/gather path and new snapshot tags, not an indexer tweak.
3. **Training/distribution.** The paper validates a parameter-free MoBA-style
   indexer on frozen dense Qwen3.6. Native Qwen4 QSA is a phase-gap control,
   not a regrouped system; its learned 4-head ReLU indexer was trained on
   contiguous pooled keys with RoPE anchored at block starts. Query-dependent
   regrouping is out-of-distribution for those weights and unproven without
   retraining, so it is not a training-free QSA change.
4. **Cost.** `O(N log^2 N)` regrouping per temporal tree and quadratic chunked
   prefill cost; our prefill is chunked (~2K-token steps) and `qsa_idx_topk`
   already dominates the indexer share (prior public profile: ~3.3% prefill
   wall at 66K, ~5.1% at 133K; 262K `qsa_idx_score` ~14.8 ms/step and
   `qsa_idx_topk` ~29.1 ms/step from `#178`). Adding per-rectangle regrouping
   and re-pooling is not viable on the current XMX score/top-k layout.
5. **Closing gap.** The reported native-Qwen4 periodic weak spots are a real
   quality signal, but the mitigation tested in the paper does not transfer
   to our static indexer pool. A separate quality measurement on production
   Qwen4 (phase-controlled NIAH) is needed before considering any retraining
   or static-compatible mitigation; no code/kernel port is justified now.

### Axis16: direct port inapplicable; only coordinate screening transfers

QSA has no block-summary router followed by a raw-key refiner over a recent
window: it is a single-stage top-512 pooled-block selector whose sparse
attention consumes selected 4-token blocks directly. Axis16's 16-coordinate
screen over 48 raw keys is therefore a different problem. The only transferable
training-free mechanism is: select `C` query coordinates by largest `|q_j|`,
screen all visible blocks in that subspace, shortlist `B` blocks, and rerank
them with the exact native 4-head ReLU score. The host probe below tests that
adaptation (both paper-style mean-query `linear` scoring and QSA-faithful
4-head `relu` scoring on the selected coordinates).

## 3. Host-only probe (`tools/qsa-axis-probe`, Go stdlib, CPU only)

Public-safe synthetic fixtures generated deterministically per seed at 60K /
262K tokens (= 15,000 / 65,536 pooled blocks), 4 adjacent queries at the prompt
end (causal visibility), 4 heads × 128 dims, `kpool=4`, `top_k=512`:

- `gaussian`: unit keys, Gaussian query heads, lognormal positive per-block
  scale;
- `anisotropic`: common direction + AR(1) local trajectory + log-spaced
  dimension scales (public proxy for anisotropic pooled keys);
- `clustered`: four segment directions shared by keys and query heads;
- `needle`: Gaussian plus four single-head needle blocks at 20/40/60/80% of
  native top-512.

Metrics: top-512 block **set recall** vs exact native selection, proxy
attention-mass recall under `softmax(2 * native score)` (capped at 1),
needle retention, rerank fraction `B/visible`, and scalar MAC ratio
`(screen + rerank) / native score` (`macX`; linear screen counts `C` MACs/block,
ReLU screen `4*C`, rerank `B*4*128`). Coordinate selection, top-B extraction,
memory gather/locality, top-k radix work and TP exchange are **not** in
`macX`.

Reproduce (~3 s full matrix, ~0.9 s tests):

```sh
cd tools
go test -race ./qsa-axis-probe
go run ./qsa-axis-probe
go run ./qsa-axis-probe -queries 8 -seed 2
```

### 3.1 Primary 16-coordinate Axis16-style screen

Seed 1, 4 queries. `GATE => FAIL (80/80 primary rows fail:
set_recall<99%=80, needle<100%=13; real Qwen4 trace fixture still OPEN)`.

At 262K (65,536 blocks), C=16:

| scenario | mode | B=2048 set% | mass% | needle | macX | B=8192 set% | mass% | needle | macX |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|
| gaussian | linear | 55.47 | 91.99 | 100% | 0.063 | 79.79 | 97.29 | 100% | 0.156 |
| gaussian | relu | 56.88 | 92.31 | 100% | 0.156 | 82.62 | 97.90 | 100% | 0.250 |
| anisotropic | linear | 58.15 | 92.73 | 100% | 0.063 | 83.50 | 98.02 | 100% | 0.156 |
| anisotropic | relu | 59.67 | 93.15 | 100% | 0.156 | 85.64 | 98.37 | 100% | 0.250 |
| clustered | linear | 65.38 | 97.97 | 100% | 0.063 | 88.38 | 99.53 | 100% | 0.156 |
| clustered | relu | 65.62 | 97.98 | 100% | 0.156 | 88.33 | 99.53 | 100% | 0.250 |
| needle | linear | 55.57 | 91.99 | 75% | 0.063 | 79.79 | 97.30 | 100% | 0.156 |
| needle | relu | 56.98 | 92.32 | 75% | 0.156 | 82.62 | 97.90 | 100% | 0.250 |

At 60K (15,000 blocks), C=16, best B=8192 rows still only reach 92.09–96.48%
set recall (linear/relu) with macX 0.577–0.671; B=2048 rows are 67–77% set
recall. Mass recall stays 95–99.8% because missed blocks are mostly the
lower-score tail, but the set-recall gate fails by a wide margin.

Seed sensitivity at 262K C=16 relu (8 queries, seeds 1–3):

| scenario | B=2048 set% (seeds 1/2/3) | B=8192 set% (seeds 1/2/3) | needle@2048/8192 |
|---|---|---|---|
| gaussian | 57.3 / 57.0 / 60.6 | 83.0 / 83.7 / 85.1 | 100% / 100% |
| anisotropic | 60.1 / 58.1 / 65.5 | 85.0 / 84.0 / 87.9 | 100% / 100% |
| clustered | 68.9 / 67.8 / 66.6 | 90.6 / 92.0 / 88.6 | 100% / 100% |
| needle | 57.4 / 57.1 / 60.7 | 83.0 / 83.7 / 85.1 | 75% / 100% |

### 3.2 Coordinate-width controls and the synthetic reopen lead

Controls at 262K, seed 1, 4 queries:

| config | set recall (gaussian / aniso / clustered / needle) | macX | note |
|---|---|---:|---|
| C=64 relu B=2048 | 92.63 / 91.21 / 90.33 / 92.68% | 0.531 | fails recall |
| C=64 relu B=4096 | 97.36 / 96.83 / 96.34 / 97.36% | 0.563 | fails recall |
| C=64 relu B=8192 | 99.46 / 99.32 / 99.02 / 99.46% | 0.625 | synthetic pass at 262K |
| C=128 linear B=8192 | 97.85 / 97.95 / 98.63 / — | 0.375 | fails recall |
| C=128 relu B=512 | 100.00 / 100.00 / 100.00 / 100.00% | 1.008 | exact control (score + rerank) |

C=64 relu B=8192 with 8 queries, seeds 1–3 still reaches >=99.02% set recall
at 262K and 100% needle retention (mass >=99.94%), and >=99.85% set recall at
60K — but at 60K rerank covers 54.62% of visible blocks, so `macX=1.046` (no
saving; more work than exact). It is the only synthetic operating point that
meets recall at 262K with a MAC saving, and it is not enough for a SYCL slice:

1. **Not Axis16.** C=64 is half the head dimension; the paper's 16/128 screen
   over 48 raw keys does not cover global 65K-block selection.
2. **XMX layout blocker.** Coordinates are query-selected, so each query row
   masks a different 64-dim subspace. The current `QsaScore128XmxKernel` loads
   one K tile into SLM and shares it across 16 query lanes with dense
   `joint_matrix` DPAS; masking query coordinates still executes full 128-dim
   tiles (no MAC saving), while compacting keys per query row destroys K reuse
   and adds scattered gather/permute traffic. The scalar `macX=0.625` assumes a
   per-query compacted key read that does not exist on this layout; a new
   kernel/gather design and memory-traffic model are required before claiming
   the saving.
3. **60K regression / fallback.** Screen only pays at long contexts; using it
   at 60K at the recall-safe budget costs `macX>1`. It would need exact
   fallback below ~128K visible tokens and a measured dispatch path.
4. **Real-data gap.** All fixtures are synthetic; no public real Qwen4
   pooled-key/query traces exist at 60K/262K. `#175` and `#125` reached the
   same gap.

## 4. Pre-declared gate and decision

Gate for any future SYCL/XMX prototype slice (all required):

1. **Recall/quality:** on public-safe real Qwen4 pooled-key/query traces at
   60K and 262K (plus synthetic controls), mean top-512 block set recall vs
   exact selector >= **99.0%**, needle/target retention **100%**, proxy
   attention mass >= **99.0%**, and no downstream PPL/KL/needle regression.
2. **Cost:** at 262K, scalar score+screen+rerank+top-k work and projected
   prefill TTFT must show >= **3%** TTFT gain or >= **2×** `qsa_indexer`
   reduction, including coordinate gather, top-K compaction, calibration and
   TP=2 row-shard exchange; no >1% regression at 60K.
3. **Kernel feasibility:** zero new AOT G21 spills/private/scratch, bounded
   SLM, a concrete XMX/gather layout for query-selected coordinate filtering
   (or a shared-coordinate design validated for recall), default-off opt-in,
   fail-closed on unsupported codecs/tree/wide slots, and unchanged
   snapshot/checkpoint compatibility until an explicit tag is added.
4. **Spark-Regroup** additionally needs a new membership/gather contract,
   snapshot tag, raw-key retention/re-pooling cost model and real quality
   evidence for the learned Qwen4 indexer (or retraining); it is out of scope
   for a training-free kernel slice.

**Verdict: NO-GO / clean negative for starting a SYCL/XMX port now.**

- Spark-Regroup is structurally incompatible with the static pooled-key QSA
  contract and unvalidated on native Qwen4; the paper leaves Qwen4 as a
  phase-gap control.
- Axis16's actual mechanism (raw-key refinement in a 48-token window) does not
  exist in QSA; the transferred 16-coordinate block screen fails the 99%
  top-512 set-recall gate on every synthetic scenario/context/mode/budget
  (80/80 primary rows fail; best 262K set recall 88.4% at B=8192).
- The C=64, B=8192 synthetic 262K row is retained as a reopen lead, not a go:
  it fails 60K cost, has no XMX-realizable coordinate layout yet, and lacks
  real Qwen4 trace validation.

## 5. Audit card and gaps

- **Claim:** neither paper yields a training-free, static-pool-compatible QSA
  indexer change that passes the recall/cost gate for a SYCL slice.
- **Premises:** `FACT-Q1` public Qwen4 QSA geometry/static pool contract
  (`shared/xe2_ops.hpp`, `b70-engine/src/models/qwen4_graph.hpp`); `FACT-Q2`
  closed negatives `#125`, `#175`, `#178`, `#778`; `FACT-P1` arXiv:2612.50290v1;
  `FACT-P2` arXiv:2612.50036v1.
- **Inference:** deduction from the block-ID/pool architecture + induction from
  the synthetic probe.
- **Gaps:** `OPEN-1` no public real Qwen4 pooled-key/query trace fixture at
  60K/262K; `OPEN-2` no production phase-controlled NIAH measurement of native
  Qwen4 periodic weak spots in this repo (paper reports 21.68 pp at 256K
  8-token / 31.64 pp at 128K 4-token); `OPEN-3` no measured XMX layout for
  query-selected coordinate compaction and no top-k/gather/TTFT measurement.
- **Counter:** synthetic C=64 relu B=8192 at 262K reaches 99.02–99.61% set
  recall with `macX=0.625`; rejected for a SYCL slice because it fails 60K cost
  (`macX=1.046`), has no XMX-realizable coordinate path and no real trace
  validation.
- **Verdict:** reject / NO-GO for implementation; reopen only with `OPEN-1` +
  `OPEN-3` evidence and a real fixture pass. A separate quality measurement of
  periodic weak spots on production Qwen4 is a reasonable PO follow-up, but
  does not authorize a kernel port.

## 6. Files and validation

- `tools/qsa-axis-probe/{main.go,probe.go,probe_test.go}` — host-only probe and
  tests; no Python, no engine/SYCL changes, no production defaults.
- `go test -race ./...` and `go vet ./...` in `tools/` pass; host G21 CI is
  unchanged because no C++/AOT file changed.
- No production config/unit/snapshot/format changes; no GPU window used.
