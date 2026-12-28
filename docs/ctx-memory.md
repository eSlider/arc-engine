# Long-context VRAM: chunked indexer scores and an E4M3 indexer pool (E28)

Only three per-rank allocations grow with `--ctx` once the weights are resident:

| allocation | bytes per rank | @262144 | @524288 | @1048576 |
|---|---:|---:|---:|---:|
| trunk K/V + scales (q8_0, sharded 1 head/rank) | `slot_ctx x 256 x 1.0625 x 2` | 5.44 GiB/4 | — | — |
| MTP layer K/V (unsharded, duplicated on every rank) | `max_ctx x 2 x 256 x 1.0625` | | | |
| indexer pool `idx_k_pooled` | `(ctx/4+1) x 128 x 2 B` x 11 layers | 0.17 | 0.34 | 0.69 |
| indexer score matrix `d_idx_scores` | `prefill_mb_cap(512) x (ctx/4+1) x 4 B` | 0.125 | 0.25 | 0.50 |

The measured slope of the whole engine is 14.0 KiB/token (18.60 GiB @8K → 21.99 GiB @262144, XeBit3,
`B70_MEM_RESERVE_MB=128`). The two indexer terms are the ones that do not depend on the KV scheme, so they
are the cheapest GiBs to remove — and they need no new attention kernel.

With `--kv q4v` (K stays q8_0, V is block-32 4-bit; below) the trunk K/V data bytes drop to 0.75× the q8_0
figure while the per-32 scale arrays are unchanged. That is an opt-in KV scheme for long contexts, not a
change to the default `q8_0` (balanced) / `f16` (lossless) profiles.

## `B70_QSA_SCORE_CHUNK=<blocks>` — chunk the score matrix

Default **0**: the score matrix is `[rows, max_blocks]`, exactly the pre-E28 layout.

With a value `cap > 0` only `cap` block columns are live. The block axis is walked in chunks: each chunk
scores its own columns, publishes the blocks that survive its own top-k into a compact candidate row, and a
final merge selects the global top-k over the candidates.

The selection is **identical**, not approximate:

* a block dropped by its own chunk's top-k cannot belong to the global top-k — the chunk already holds `k`
  blocks that outrank it (a chunk narrower than `k` keeps every block);
* equal scores keep the lowest block index in both stages, and candidates are stored chunk-major, so the
  merge sees a row that is ascending by block index — the same order the single-shot kernel emits.

`qsa_topk_global_ref` and `qsa_topk_chunked_ref` (`shared/xe2_ops.hpp`) are the host references the CPU
suite compares over random, tie-heavy, all-zero and non-positive score rows; the GPU path is gated by
`TOKENS` md5 parity (`cap=0` vs `cap>0`).

Prefill fast paths (#80) do not add VRAM: `B70_QSA_TOPK_FAST` (default on, bit-exact) uses the
per-SG 8-bit chunk top-k and 4x8-bit merge for M>8 prefill; `B70_TP_QSA_SHARD` (default on, TP>1,
`B70_TP_QSA_SHARD_MIN_BLOCKS=6144` ≈24.5K ctx, prefill-only) splits score/top-k rows across ranks
and exchanges sparse top blocks through a shared host staging buffer (`prefill_mb_cap × n_top_pool
× 4 B` = 1 MiB at 512 rows × 512 top blocks; host RAM only). See
[benches.md](benches.md#512k-qsa-prefill-optimization-80).

The opt-in #92 `B70_QSA_IDX_TP_P2P=1` exchange for the M=1 chunk split
(`B70_QSA_IDX_TP_SPLIT=1`, `B70_TP_P2P=1`) adds a 24 KiB/rank peer-VRAM
staging stage (48 KiB total at 3 chunks × 512 candidates) and no host
staging; default off, banner/VRAM unchanged.

Cost: one extra score + top-k launch per chunk and one merge launch per layer (`n_chunks == 1` keeps the
old kernels, so short contexts are untouched). At 1M that is 4 chunks x 11 layers.

Saving: 0.50 → 0.13 GiB/rank at 1M, 0.25 → 0.13 GiB/rank at 512K (plus 8 MiB of candidates).

### Prefill launch guard (`-fsycl-id-queries-range=int`)

DPC++ compiles id queries with `-fsycl-id-queries-range=int` by default and aborts at launch once
the range exceeds `INT_MAX` (llama.cpp #34326: 2^31 work-items at deep prefill). The scalar QSA
indexer score kernel allocates one 16-lane sub-group per `(row, block)` pair with 16 SGs per
work-group, so its 1-D range is `ceil(M * scan_w / 16) * 256` work-items (`M * scan_w * 16` on
aligned sizes). `qsa_score_validate_prefill` checks the worst case at graph init and
`qsa_score_check_launch` checks every launch before submission; both are overflow-safe `uint64_t`
guards and fail closed with a `std::length_error` naming `ctx`, `rows`, `scan_w` and the limit.

With `kpool=4`, `max_blocks = ctx/4 + 1`:

| ctx | `prefill_mb_cap` (TP2=512, TP1=1024) | work-items | result |
|---:|---:|---:|---|
| 262144 | 512 / 1024 | 536,879,104 / 1,073,758,208 | allowed |
| 393216 | 512 / 1024 | 805,314,560 / 1,610,629,120 | allowed |
| 524288 | 512 | 1,073,750,016 | allowed |
| 524288 | 1024 | 2,147,500,032 (> 2^31) | rejected |

A chunk override (`B70_PREFILL_CHUNK=2048`/`B70_TP_PIPE_MB_CAP=1024`) is rejected if it pushes the
range over the limit; `B70_QSA_SCORE_CHUNK=65536` (or a smaller cap) keeps `scan_w` bounded and
brings it back under the limit. The guard does not change the kernel arithmetic or selection.

## `B70_IDX_POOL_FP8=1` — E4M3 indexer pool

Default **0** (F16). When on, every pooled block row is stored as 128 E4M3 codes plus one `f16` row scale
(`amax/448`) = 130 B instead of 256 B; `launch_qsa_pool_blocks_128_fp8` writes it and
`launch_qsa_score_128_impl` dequantizes on read. The DDTree scratch (`d_idx_tree_pooled`) stays F16.
Vision picture chunks use the same codec through the M-RoPE pool kernel (its first-row 3D RoPE
coordinates are unchanged), so `--vision` works with either indexer pool format.

Saving: 0.69 → 0.35 GiB/rank at 1M, 0.34 → 0.17 GiB/rank at 512K.

### Prefill XMX score path (`B70_QSA_IDX_XMX=1`)

Without the XMX kernel the E4M3 pool fell back to the scalar `(row, block)` score kernel, which cost
**2.7× prefill** at 262K. With `B70_QSA_IDX_XMX=1` prefill batches (M ≥ 32, 4 indexer heads, non-tree)
now use the XMX score kernel for both pool formats:

- an E4M3 code value is exact in F16 (3 mantissa bits), so the conversion kernel writes the code values
  into an F16 scratch without rounding;
- the per-block row scale (`amax/448`, non-negative) is applied once in FP32 after the ReLU/head sum,
  which preserves the scalar E4M3 arithmetic up to DPAS accumulation order (`qsa_score_128_scalar_ref`
  comparison in `b70-engine/tests/qsa_score_xmx_gpu_test.cpp`: max relative L2 drift ~1.2e-7);
- decode/verify (M ≤ 8), DDTree verification and non-4-head models keep the scalar path; the F16 pool
  path is unchanged.

The scratch is `(score_w + 32) × 128 × 2 B` per rank when both flags are on: 16 MiB at a 65536-block
chunk or 262K single-shot, 32 MiB at 512K single-shot, 64 MiB at 1M single-shot. It reduces the net
pool saving by that amount (for example ~92 MiB saved minus 16 MiB at 262K).

Measured (2× Arc B580, Qwen4-35B-A3B XeBit3, TP=2, ctx 393216, `q8_0`, balanced, MTP=0, chunk cap
65536, vision + cvec; all three arms exact needle recall 1/1 on the 262K NIAH case):

| workload | `fp8=0` F16 | `fp8=1` scalar (legacy) | `fp8=1` XMX |
|---|---:|---:|---:|
| 262K NIAH prefill (239,841 tok) | 84.9 s | 207.4 s | **85.1 s** |
| 153K prefill (153,549 tok) | 52.9 s | 103.2 s | **53.1 s** |
| 153K decode (128 tok) | 83.3 tok/s | 81.1 tok/s | 81.1 tok/s |

Decode/verify still uses the unchanged scalar E4M3 path (−2.7 % vs F16, the pre-existing pool cost);
the XMX change recovers the prefill gap to within +0.3 % of F16.

This one **is** lossy: 3 mantissa bits bound the relative error at 2^-4 of the value (of the row scale near
zero), and the score kernel is a dot product of 128 such values. Ship it only with the quality gate
(prefill-logit KL vs F16 ≤ 0.02, needle at 60K/190K not below the F16 baseline, decode within −2 %).

## `B70_QSA_INDEX=crht2b` — opt-in C-RHT-2b indexer pool (34 B/group, default off)

`B70_QSA_INDEX` selects the QSA indexer key-pool codec explicitly:

| value | pool codec | bytes/group |
|---|---|---:|
| unset / `auto` / `legacy` | legacy `B70_IDX_POOL_FP8` (`0` = F16, `1` = E4M3) | 256 / 130 |
| `f16` (alias `bf16`) | 128 FP16 values | 256 |
| `e4m3` (alias `fp8`) | 128 E4M3 codes + FP16 row scale | 130 |
| `crht2b` (alias `crht-2b`) | 32 B 2-bit Lloyd-Max codes + FP16 RMS | **34** |

Unknown values fail closed with a startup error. Defaults are unchanged: the legacy F16/E4M3 paths
and `B70_IDX_POOL_FP8` behavior are byte-for-byte identical to before; `crht2b` is opt-in and requires
`indexer_head_dim=128`, `indexer_n_head=4` and `kpool=4`. M-RoPE/vision pooling and DDTree tree
verification fail closed under `crht2b` (not implemented in this slice).

Design (adapted from public xe-serve PR #257, Apache-2.0, see `NOTICE`):

- pool write: the existing pooled+RMSNorm+partial-RoPE block arithmetic feeds `center(mu) * sign ->
  orthonormal FWHT-128 -> per-group RMS -> N(0,1) 2-bit Lloyd-Max` (codes `{-1.5104,-0.4528,0.4528,
  1.5104}` represented as signed-int8 levels `{-50,-15,15,50}`, FP16 RMS). No SLM, no barriers.
- query/score: queries stay asymmetric with per-head max-abs INT8 (`RHT(Q)`), exact bias
  `(Q_h . mu) / sqrt(128)` inside QSA ReLU; scoring uses the INT8 query bytes x 2-bit key codes and
  the FP16 RMS. Selection is the existing exact radix top-k over the approximate scores, so chunking
  and TP row/chunk splits keep their exact semantics.
- audit note: the public xe-serve PR allocates `mu` zero and never updates it, so its claimed
  mean-centering bias is effectively zero in that implementation. This port uses the same `mu=0`
  layout (buffers exist, exact bias path exercised by the host tests) and does not yet implement a
  running-mean update; the host evaluation below also measures a per-layer mean-centering oracle.

Packing contract: the 16-lane subgroup layout owns dims `d = lane + 16*p` (p=0..7), codes stored in
the little-endian uint16 at bytes `[2*lane, 2*lane+1]` and queries in matching lane-major bytes
`[lane*8+p]`; both sides are identical so lane dot products are exact. The host reference is
`shared/qsa_crht2b.hpp`; the SYCL kernels are `launch_qsa_pool_blocks_128_crht2b`,
`launch_qsa_crht2b_prepare_q` and `launch_qsa_score_128_crht2b` in `shared/xe2_ops.hpp`.

Snapshots: the existing 32-bit `BaseSnapshotHeader::idx_pool_fp8` field is kept at the same offset
and width and now carries the pool codec tag (`0` F16, `1` E4M3, `2` C-RHT-2b). Existing snapshots
with 0/1 stay valid; unknown tags and cross-codec restores fail closed in header decode, geometry
check, key hash, and payload-size checks. The base snapshot save/restore path copies the 32 B code
plane and 2 B RMS plane. Running-state checkpoints remain process-local and carry the pool tag in
`RunningStateLayout`/`RunningState`; restore rejects a tag mismatch.

Memory: 34 B/group is 3.82x smaller than the E4M3 pool and 7.53x smaller than F16. Across 10 trunk +
1 MTP QSA layers per rank the E4M3 -> C-RHT-2b saving is ~69 MiB at 262K, ~138 MiB at 512K and
~277 MiB at 1M (pool itself: 89.3/178.6/357.2 MiB E4M3 vs 23.4/46.8/93.6 MiB C-RHT-2b). This is
still thin for the 512K MTP fit gap and mainly reduces indexer score read bandwidth.

### Host evaluation (real F16-pool base snapshots, CPU reference)

Input: 19 available F16-pool base snapshots (kpool 4, 11 QSA layers, TP 2; rank-0 pooled keys),
209 layers and 409,112 block rows, 418 Gaussian queries and 418 perturbed-key queries
(`sigma=0.5`, target-block retrieval). `b70-engine/tests/qsa_crht2b_eval.cpp` reports:

| metric (vs exact F16 pool) | E4M3 + FP32 Q | C-RHT-2b mu=0 | C-RHT-2b mu=layer mean |
|---|---:|---:|---:|
| key reconstruction SQNR | 32.01 dB | 9.38 dB | 11.19 dB |
| key reconstruction cosine | 0.9995 | 0.8863 | 0.9248 |
| Gaussian top-512 overlap | 0.9849 | 0.8104 | 0.8393 |
| Gaussian rank1 retention | 0.9354 | 0.3038 | 0.3684 |
| Gaussian score rel-L2 | 0.0204 | 0.2655 | 0.2191 |
| perturbed-key top-512 overlap | 0.9896 | 0.8887 | 0.9109 |
| perturbed-key target top-1 | 1.0000 | 1.0000 | 0.9976 |
| perturbed-key score rel-L2 | 0.0088 | 0.1439 | 0.0820 |

The pooled keys are anisotropic (mean pairwise cosine ~0.33; per-dim RMS max/min ~56 before RHT and
~2.6 after RHT). Two-bit key distortion is visible in Gaussian score rank1 (0.30/0.37 vs 0.94 for
E4M3) even though a strongly matching needle-like target key stays top-1; top-512 overlap drops from
0.98-0.99 to 0.81-0.91. `mu=layer mean` improves all C-RHT-2b metrics but requires a running mean
not present in the upstream PR.

### GPU parity / gates

`b70-engine/tests/qsa_crht2b_gpu_test.cpp` (AOT G21, Arc B580) compares pool encode, query prepare
and scoring against `shared/qsa_crht2b.hpp`: codes/RMS byte-identical (0/32 B mismatches over 8 and
37 groups), prepared INT8 0/2560 byte mismatches, score max-abs ~5e-7, relative L2 <1e-7, masked
cells untouched. AOT spill gate: 3 new kernels, 0 spilling; the 3 pre-existing spills (Fa2 x2 and
QSA XMX decode x1, total 63488 B) are unchanged.

PPL/KL on real-model sparse context (Qwen4-35B-A3B XeBit3, TP=2, ctx 8192, `q8_0`, MTP 0,
balanced; corpus from public `README.md` + `docs/ctx-memory.md` + `docs/benches.md`, prefill 4096 +
512 scored positions so the sparse indexer is active; reference logits from the F16 arm):

| arm (all 512 rows) | PPL | PPL point delta | PPL upper95 | mean KL | max KL | top1 match | loop tok/s |
|---|---:|---:|---:|---:|---:|---:|---:|
| F16 | 7.1776 | — | — | — | — | — | 75.84 |
| E4M3 (`B70_IDX_POOL_FP8=1`) | 7.2502 | +1.01 % | +2.44 % | 0.00738 | 1.09011 | 97.07 % | 72.17 |
| C-RHT-2b (`B70_QSA_INDEX=crht2b`) | 7.2051 | +0.38 % | +1.63 % | 0.00759 | 0.35563 | 94.73 % | 68.18 |

This single-seed 512-token corpus passes the `mean_kl <= 0.02` gate for both lossy pools, but the
C-RHT-2b top1 match is 2.3 pp below E4M3 and the host pooled-key rank1 drop above is much larger;
this is evidence to keep C-RHT-2b opt-in, not a default promotion. `loop tok/s` is the M=1 PPL loop
rate at ~4.6K active context (not the production MTP4 profile); the 68.2 vs 72.2/75.8 difference
mixes indexer cost and run noise and does not establish a decode-regression claim.

### 104K needle gate (single greedy run per arm)

Qwen4-35B-A3B XeBit3, TP=2, ctx 262144, `q8_0`, MTP 0, balanced; 104,272-token prompt built from
public repo docs with three six-digit facts at 45k/110k/175k byte offsets and a trailing question;
32 greedy tokens. All three arms used the same binary and prompt; E4M3 ran the legacy scalar score
path (`B70_QSA_IDX_XMX` unset).

| arm | prefill tok/s | decode tok/s (32 tok) | VRAM banner | three codes answered |
|---|---:|---:|---:|---|
| F16 | 2377.4 | 79.01 | 17.80 GiB | 3/3 |
| E4M3 (`B70_IDX_POOL_FP8=1`) | 2145.8 | 81.22 | 17.65 GiB | 3/3 |
| C-RHT-2b (`B70_QSA_INDEX=crht2b`) | 2590.5 | 82.05 | 17.53 GiB | **0/3** |

C-RHT-2b was not slower here (single-run MTP0 prefill/decode), but it **failed the needle**: it
repeated the question and drifted into document text instead of emitting the three codes. Combined
with the rank1/top512 drop on real pooled keys, this keeps C-RHT-2b default-off. Higher-context
412K/512K needle and MTP4 production-profile runs were not measured in this slice.

## `--kv q4v` — V-side 4-bit KV cache (opt-in)

`--kv q4v` (alias `--kv k8v4`) keeps K in the q8_0 block-32 cache (int8 + f16 scale) and stores V as
block-32 q4_0 nibbles in 16 bytes plus an f16 scale in the same per-32 scale array: 32 values per 16 bytes,
byte `j` holds value `j` in the low nibble and value `j + 16` in the high nibble,
`value = (nibble - 8) * scale`, `scale = amax / 7`. A V row is `kv_dim / 2` bytes, so K q8_0 + V 4-bit is
832 B/token/layer across TP=2 instead of 1088 B/token/layer. It applies to `qwen4exp` only; `--kv q4` /
`--kv q4_0` (4-bit K) are rejected because that codec is not implemented.

The default stays `--kv q8_0` (balanced/speed) and `--kv f16` (lossless). `q4v` is lossy on the V side and is
mapped to `balanced` like `q8_0`; do not use it where the V-side 4-bit accuracy is unverified. All attention
paths (dense XMX prefill, decode/tree/wide, sparse QSA shared-KV and split-K, DDTree compaction, wide write)
and the paged-KV / base-snapshot layouts take a per-cache codec pair. The CPU reference
`test_kv_q4_codec_and_roundtrip` (`shared/test_shared_cpu.cpp`) checks the round-trip error against the f16
source within half a quantisation step, the exact `amax/7` scale, all-zero and full-scale blocks, the
elementwise / 8-wide / 32-wide read paths, and the mode mapping. AOT G21 builds with no new spilling kernel
(the three pre-existing Fa2 / QSA-XMX-128 spills are unchanged).

### q4v revision 1 — V FWHT-256 rotation and exact BF16 attention sinks

The opt-in `--kv q4v` codec was upgraded in place (revision 1; no new CLI flag; `q8_0` and `f16` are
unchanged):

- **V rotation.** Each 256-dim V head is multiplied by the orthonormal FWHT-256 transform `H / 16`
  (`H^2 = 256 I`, so the inverse is the same transform and the 1/16 factor is a power of two) before the
  block-32 q4 quantizer; the attention output is un-rotated after the PV reduction. The KV row layout is
  unchanged (K q8_0 + V block-32 q4 with f16 per-32 scales = 416 B/head including scales; no FP32 per-row
  scale layout change in this revision).
- **Exact attention sinks.** Positions 0..3 of every layer keep exact BF16 K (unrotated) and exact BF16 V
  (rotated) rows in small side buffers `k_sink`/`v_sink` of shape `[slots][4][kv_heads][256]`. The fused
  QSA prep kernel and the non-fused/wide rotate+sinks kernel capture them on KV write; every dense, sparse,
  split-K, tree, wide and XMX attention path reads the sinks for key positions 0..3 and the cache for
  positions >= 4, then the output unrotation kernel (`launch_kv_q4v_unrotate_out`) restores V space. Paged
  VMM KV rows keep their existing layout; sinks are regular small allocations.
- **Compatibility and fail-closed snapshots.** KV row bytes and VMM row geometry do not change, but the V
  payload is now rotated and the sinks are new state: a snapshot written by old q4v must not be restored by
  q4v revision 1. Base snapshots encode the q4v revision-1 tag in the existing `kv_q8` header field
  (`3`; legacy q8_0 is `1`, f16 is `0`), include both sink buffers in the per-layer KV payload, and reject
  any tag/geometry mismatch (old q4v snapshots wrote `1` and fail closed). `q8_0`/`f16` tags and payload
  bytes are unchanged, so their snapshots remain compatible and their kernel/data paths stay byte-identical.
- **Tests.** `test_kv_q4_rotation_sinks_snapshot` (CPU) checks FWHT-256 involution/norm/orthogonality,
  rotated+q4+unrotated error bounds, BF16 round-to-nearest-even, sink address math/read, and the snapshot
  tag/sink-byte layout. `b70-engine/tests/kv_q4v_quality_gpu_test.cpp` checks device rotation/sinks against
  the host, fused-prep rotation/sinks, attention against a CPU FP32 oracle for dense decode/prefill, split-K
  and sparse generic/XMX V1/V2 (including queries at edge positions 0..4), and bit-identical repeated
  launches.
- **Limits.** `q4v` remains opt-in and lossy on V. The sink side buffers assume `head_dim == 256` and
  causal KV writes; speculative/tree verification that begins before position 4 is outside the tested
  sink contract (post-prefix verify at `pos0 >= 4` leaves the prefix sinks intact). See the quality and
  performance results below before treating q4v as verified.

The QSA sparse-attention XMX kernels (`B70_QSA_ATTN_XMX`, `B70_QSA_ATTN_XMX_V2`, and the small-M split-K
decode kernels behind `B70_QSA_ATTN_DECODE_XMX` / `B70_QSA_ATTN_DECODE_PIPE`) are templated on the V codec:
K stays q8_0 and V is read as q8_0 or block-32 4-bit. The old `B70_QSA_ATTN_XMX_GRF=128`
q8_0 branch spilled (1,152 B) and was removed in #174; all sparse-attention kernels use the
256-GRF zero-spill path. The generic mixed dense decode/tree/wide path keeps K on
the direct int8x8 path and reads V4 as two 32-bit words per 8 values; the generic sparse M=1 decode path reads
one packed byte per lane per 32-value block (low = dim `32b+lane`, high = `32b+lane+16`). The read-path
changes are bit-exact: with the XMX sparse-attention flags off, the 4K greedy md5 and the 412,485-token
needle md5 match the pre-optimization binary (`865c992b88a3d1f86d56d8f2825fd644` and
`1be5b9db671f47351f73c4fe200fcea8`); the 4K fixture also keeps that md5 with the flags on. The XMX path
rounds dequantized K/V/P to FP16, so long-prompt continuation tokens are not guaranteed identical to the
FP32 shared-KV path (needle recall stays 3/3).

Limits: V-side error is bounded by `0.5 * scale` per element; greedy output is not guaranteed identical to
`q8_0` in general (on a 4K natural prompt `q8_0` and `q4v` produced the same 65-token greedy stream, md5
`865c992b88a3d1f86d56d8f2825fd644`, but that is one fixture, not a guarantee). Revision 1 adds the PPL/KL
quality gate and keeps `q4v` opt-in/experimental:

- **Quality gate** (Wikitext-2 raw test split, cached positions, `--ppl-ref-logits`/`--ppl-items`):
  4K tier = 4096 scored rows at positions 2048..6143; 60K/190K = 256 scored rows at 60000..60255 and
  190000..190255 (small sample). Against `q8_0`, new q4v PPL point delta is `-0.14 %` at 4K
  (upper95 `+0.60 %`; old q4v `-0.21 %` / `+0.49 %`), `+0.24 %` at 60K (upper95 `+2.48 %`; old
  `-0.44 %` / `+1.92 %`) and `-0.25 %` at 190K (upper95 `+2.98 %`; old `+0.01 %` / `+2.74 %`).
  Mean KL improves over old q4v on every tier (`0.0169 -> 0.0156` 4K, `0.0137 -> 0.0126` 60K,
  `0.0244 -> 0.0210` 190K); top-1 match is 94.3 % / 94.5 % / 93.0 % (old 94.1 % / 92.6 % / 95.3 %);
  max KL is 1.067 / 0.349 / 0.384 (old 0.877 / 0.365 / 1.340). The 4K point/upper gates pass; the
  60K/190K point is near zero but the 95 % upper bound exceeds +1.0 % because only 256 rows were scored,
  so keep q4v experimental until a larger long-tier sample is run.
- **Performance/VRAM** (2x B580, ctx 524288, `--kv q4v --mtp 0`, prod env flags + 512K overrides):
  512K static banner stays **21.76 GiB** (free 268 MiB/card, 4 MiB below the pre-revision 272 MiB due to
  the sink allocations), paged banner **18.01 GiB** (free 2148 MiB/card); 4K static 544 ms/64 tok
  (~117.6 tok/s, parity with old 543 ms) and 5210-5256 tok/s prefill; 412,485-token needle **3/3**
  facts, prefill **3412.8 tok/s** (-2.2 % vs the 3489 tok/s pre-revision run), decode 40 tok
  **506 ms = 79.05 tok/s** (vs 79.21). `q8_0` and `f16` 4K greedy md5s are byte-identical to
  `ae25db7` (`4995c342...` and `a0b0ad1f...`). See [docs/benches.md](benches.md) for the full table.
- **Known limits**: the sink side buffers assume `head_dim == 256`; speculative DDTree verify starting
  before position 4 is outside the tested sink contract; old q4v snapshots (tag 1) are rejected.

## 512K profile

```sh
B70_MEM_RESERVE_MB=64 B70_QSA_SCORE_CHUNK=65536 B70_IDX_POOL_FP8=1 B70_QSA_IDX_XMX=1 \
  arc-engine ... --ctx 524288 --kv q4v --mode balanced --mtp 0
```

Keep `B70_QSA_IDX_XMX=1` with `B70_IDX_POOL_FP8=1`: the E4M3 pool falls back to the scalar score kernel
without it (2.7× prefill at 262K, see above). `B70_QSA_SCORE_CHUNK=65536` is exact (identical selection) and
`B70_IDX_POOL_FP8=1` is the lossy E4M3 pool with the quality gate above.

Measured on 2× Arc B580, Qwen4-35B-A3B XeBit3, TP=2, AOT G21, ctx 524288, `--kv q4v --mode balanced
--mtp 0`, `B70_MEM_RESERVE_MB=64` (static KV, `B70_VMM_KV=0`) with the production env flag set from the
project's engine environment (including `B70_QSA_ATTN_XMX=1`, `B70_QSA_ATTN_XMX_V2=1`,
`B70_QSA_ATTN_DECODE_XMX=1`):

| run | KV/flags | VRAM banner | free per main card |
|---|---|---:|---:|
| q4v, chunk+fp8 off | static | 22.27 GiB | 16 MiB |
| q4v, chunk 65536 + fp8 + idx XMX | static | **21.76 GiB** | **272 MiB** |
| q4v, chunk 65536 + fp8 + idx XMX | paged KV (`auto`) | 18.01 GiB (weights+scratch; KV paged) | 2152 MiB at load |

The 21.76 GiB static banner is ~40 MiB above the earlier 21.72 GiB combined figure; the XMX E4M3 score path
adds 16 MiB/rank of F16 scratch, which accounts for most of the difference. The free-VRAM margin at reserve
64 is 272 MiB/card in the #71 session (278 MiB in the #66 run; same 21.76 GiB banner rounded). With the
default paged-KV path (`B70_VMM_KV=auto`) the banner excludes paged KV. Long-context NIAH on the #71 fixture
(412,485 tokens; same prompt static and paged): prefill **2678.3 tok/s** (154.01 s), decode **44.94 tok/s**,
facts **3/3**; paged KV decodes **44.99 tok/s** with the same 3/3 and md5. The earlier #66 session reported
2245.2 tok/s / 39.68 tok/s on a 418,452-token prompt with a smaller env flag set; the same-host binary A/B
in the next section is the code-change comparison. Vision on the third card does not change the main-card
ceiling: encoder + slab uses ~1.16 GiB on card3, while the main graph keeps `ctx=524288`, `vision=true`,
`restarts=0` (health `ctx=524288`, `kv=q4v`, `mtp=0`, `vision:true`; image HTTP 200, text HTTP 200).

Budget at 512K with `q8_0` remains 25.49 GiB today (q8_0 + MTP4) − 2.37 (MTP off) − 0.25 (chunked scores)
− 0.34 (E4M3 pool) = 22.53 GiB, which still does not fit the 21.99 GiB wall; the V-side 4-bit step is what
brings 512K under the wall. `lm_head` is already Q8_0_P for XeBit inputs (`B70_XEBIT4_BF16_LMH=0` is the
default), so that 0.47 GiB is already inside today's numbers.

### q4v decode optimization and long-context breakdown (2026-12-17)

Same-host A/B on the same prompt fixtures and environment (`--kv q4v --mode balanced --mtp 0`, static KV,
`B70_MEM_RESERVE_MB=64`, `B70_QSA_SCORE_CHUNK=65536`, `B70_IDX_POOL_FP8=1`, `B70_QSA_IDX_XMX=1`, plus the
production sparse-attention XMX flags):

| measurement | before | after, XMX flags on | after, flags off |
|---|---:|---:|---:|
| 4K prefill (tok/s) | 4538.3 | **5288.5** | 4530.3 |
| 4K decode, 64 tok (ms / tok/s) | 694 ms / 92.2 | **542 ms / 118.1** | 542 ms / 118.1 |
| 4K `qsa_attn` (`B70_PROF`, ms/step) | 3.881 | **1.506** | — |
| 412,485-token needle prefill (tok/s) | 2558.6 | **2678.3** | 2560.1 |
| 412,485-token needle decode 40 tok (ms / tok/s) | 983 ms / 40.69 | **890 ms / 44.94** | 882 ms / 45.35 |
| same needle, paged KV banner / decode | 18.01 GiB / 39.64 | **18.01 GiB / 44.99** | — |

`q8_0` control on the same host: 4K 5033.3 tok/s prefill / 552 ms decode (115.9 tok/s), md5 identical for
all 4K runs (`865c...`). The 4K q4v-vs-q8_0 V penalty was ~1.26x before and ~1.02x after (parity within
fixture noise). At 412K the 40-token decode gain is ~2.3 ms/step, matching the `qsa_attn` drop; the profile
at 412K is now `qsa_indexer` 14.24 ms (64%), sparse attention 1.55 ms (7%), dense trunk 6.31 ms (29%) of
22.09 ms GPU busy (baseline 14.53 / 4.00 / 6.32 of 24.85 ms). The indexer path is codec-independent and
dominates long-context decode; `B70_QSA_IDX_XMX=1` requires M >= 32 (prefill only), so MTP0 M=1 decode stays
on the scalar indexer path. `B70_GQA_DECODE_TILED=1` gave the same 4K q4v time (542-543 ms, md5 same) and is
not needed.

Long-context q8_0 control at ctx 393,216, 296,923 tokens (static, same flags): q8_0 prefill 3171.7 tok/s,
decode 40 tok in 745 ms (53.69 tok/s), 3/3 facts, 21.60 GiB banner / 275 MiB free per card. q4v at the same
ctx/prompt: prefill 3186.2 tok/s, decode 739 ms (54.13 tok/s), 3/3 facts, 20.66 GiB banner / 835 MiB free per
card. Thus at ~297K tokens q4v is ~1.008x q8_0 (parity), and the 4K-to-long-context factor is ~2.16x (q8_0)
to ~2.18x (q4v), not a KV codec penalty.

### M=1 indexer decode path (2026-12-17, #74)

The #74 decode changes add no device allocation and do not change the score-buffer or pool layout:
static q4v stays **21.76 GiB / 272 MiB free per card** and paged q8_0 stays **18.01 GiB / 2072 MiB free per
card** at ctx 524288. New kernels use registers (Q preload) and the existing 32 KiB-per-WG SLM histogram for
the M<=8 chunk top-k; spill gate is unchanged (`18 images, 1903 kernels, 3 spilling, 63488 B`, the three
pre-existing Fa2/QSA-128 spills, 0 new).

`B70_QSA_IDX_DECODE_SCALAR=1` now also selects the per-SG 8-bit chunk top-k for M<=8 (score + single-shot
top-k were already on this flag). `B70_QSA_IDX_XMX=1` remains prefill-only (`M >= 32`). At 412,485 tokens
`qsa_indexer` drops 14.239 -> 4.633 ms/step (gpu_busy 22.094 -> 13.138), decode 40 tok 889 -> 504 ms
(44.99 -> 79.37 tok/s); 393,216-ctx q8_0 decode 743 -> 470 ms (53.84 -> 85.11 tok/s); greedy md5 and 3/3
facts are unchanged.

Score-buffer memory as a function of `B70_QSA_SCORE_CHUNK` at ctx 524288 (`prefill_mb_cap=512`, 4 B/score):

| cap | score buffer per rank | static free/card at 189K (no MTP) |
|---:|---:|---:|
| 8192 | 16 MiB | 371 MiB |
| 16384 | 32 MiB | 370 MiB |
| 32768 | 64 MiB | 342 MiB |
| **65536** | **128 MiB** | **272 MiB** |
| 131072 | 256 MiB (+0.25 GiB total) | 131 MiB |

The 189K sweep shows 65536 is the best speed/memory point (decode 403 ms vs 404 ms at 131072, +141 MiB/card
free); the 512K profile stays at 65536. See [docs/benches.md](benches.md) for the full A/B and exactness data.

### MTP at 512K q4v — memory audit (2026-12-17)

MTP layer weights are loaded unsharded on every rank (`B70_TP_LOCAL_MTP=1` default), so they are duplicated
on both cards. At ctx 524288 with q4v, the extra memory for `--mtp N` is (per rank unless noted):

| component | bytes / rank | notes |
|---|---:|---|
| MTP layer weights (unsharded) | 344.95 MiB | MoE experts XeBit3 315.0 MiB; QSA/HC/fc XeBit4 26.20 MiB; norms/router/indexer BF16/F32 3.75 MiB |
| same weights on both cards | 689.90 MiB total | duplicated because the local MTP layer runs unsharded on both ranks |
| draft head `lm_head_draft` shortlist | 42.81 MiB | 81,920-row shortlist split by row; 85.63 MiB both ranks (no full lm_head_draft load); `B70_MTP_SHORTLIST=0` removes it |
| MTP KV (q4v, unsharded 2 KV heads) | 416.00 MiB | K 256 + V 128 + scales 32; duplicated on both ranks = 832 MiB total. q8_0 would be V 256 -> 544 MiB/rank (q4v saves 128 MiB/rank) |
| MTP indexer pool (E4M3, fp8) + raw ring | 16.75 MiB | `B70_IDX_POOL_FP8=1` at 512K |
| MTP runtime scratch | 32.03 MiB | last_h, h_in, eh_cat, res_hc |
| GDN replay buffer (MTP mode) | 3.78 MiB | allocated once when MTP is on |
| extra state slab per draft depth | 31.69 MiB | SSM 30.0 + conv 1.41 + PLE 0.28; `state_slabs = 1 + N` |
| local-MTP widened scratch | 21.00 MiB | `B70_TP_LOCAL_MTP=1` widens q/k/attn scratch for all ranks |

`--mtp 1` therefore adds ~909 MiB/rank (~1.77 GiB across both cards), `--mtp 2` ~941 MiB/rank, `--mtp 4`
~1004 MiB/rank. The MTP0 static q4v run leaves 272 MiB/card physically free (engine allocation is 21.76 GiB
total; the reserve guard still has ~400 MiB/card of headroom before its 11,541 MiB/card limit). Probes at
512K q4v all fail: `--mtp 1` (requested +64 MiB, in_use 11535/11541), `--mtp 2` (+90, 11457/11541),
`--mtp 4` (+150, 11460/11541). Thus MTP1 is short by ~0.50 GiB/card (~1.0 GiB total) against the guard,
and ~0.62 GiB/card (~1.24 GiB total) against physical free; MTP4 is short by ~0.59 GiB/card guard
(~1.18 GiB total) and ~0.71 GiB/card physical (~1.43 GiB total). Reduced state does not fit either:
`B70_TP_LOCAL_MTP=0 B70_MTP_SHORTLIST=0 --mtp 1` fails at 512K (requested +128 MiB, in_use 11530/11541);
measured at ctx 393,216 it costs ~548 MiB/card vs ~804 MiB/card for the default local MTP1, extrapolating to
~600 MiB/card at 512K, still ~0.20 GiB/card (~0.39 GiB total) over the guard headroom (~0.32 GiB/card over
physical free). Fitting MTP at 512K would need a 4-bit K codec for the MTP KV layer (q4_0 K saves ~64 MiB/rank
on the sharded KV) plus offloading MTP weights/scratch/state or a larger wall; MTP4 at 512K is not reachable
on this hardware without that stretch work. MTP0 at 4K is the structural ceiling (~107 tok/s q8_0 MTP0 in
the #66 session; 118 tok/s q4v in this A/B) whereas production MTP4 at 262K is ~190 tok/s.

The `q8_0` MTP0 profile at 393,216 with chunked scores and the F16 indexer pool still fits at ~21.8 GiB
(vision works on the third card; issue #49); with `B70_IDX_POOL_FP8=1` it measures 21.60 GiB total / 275 MiB
free per card above.

## Host memory: oneAPI multi-device SYCL context leak (2026-12-28)

OneAPI 2026.2/2026.3 `KernelProgramCache::saveKernel` drops fast-kernel-cache entries
for the other device when several devices share one SYCL context
([intel/llvm#24149](https://github.com/intel/llvm/issues/24149)). On a TP=2 P2P
engine that alternates kernel launches between two cards this misses the fast cache
on every launch and grows `MProgramToFastKernelCacheKeyMap` by ~103 bytes per
launch. `B70_TP_P2P` needs one native Level Zero context for peer allocations, so
`make_shared_l0_device_context()` in `shared/device.hpp` wraps that native context in
a separate SYCL context per device: kernel caches stay isolated while peer
allocations remain in the shared Level Zero context. The fix is upstreamed in
PRs [#23083](https://github.com/intel/llvm/pull/23083) /
[#24267](https://github.com/intel/llvm/pull/24267).

## 1M stretch (not implemented)

1M remains a stretch target, not a supported profile. Today's 1M q8_0 KV is ~32.55 GiB, ~10.5 GiB over the
21.99 GiB wall. Budget sketch with 4-bit K+V (`q4_0` KV, not implemented) + MTP0 + chunked/fp8 + ~5% expert
tail offload (~0.65 GiB) is ~22.15 GiB, still ~0.16 GiB over the wall. Required work: a 4-bit K codec and
quality gate (K is currently kept q8_0; the q4v implementation does not build `--kv q4`), a MoE tail
offload path with its synchronization/prefill cost, and a 1M needle/KL run. The existing Gate 0 H2D
measurement (~7–14 GB/s per card) is not the blocker. 1M is intentionally out of scope here.
