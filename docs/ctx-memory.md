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

Cost: one extra score + top-k launch per chunk and one merge launch per layer (`n_chunks == 1` keeps the
old kernels, so short contexts are untouched). At 1M that is 4 chunks x 11 layers.

Saving: 0.50 → 0.13 GiB/rank at 1M, 0.25 → 0.13 GiB/rank at 512K (plus 8 MiB of candidates).

## `B70_IDX_POOL_FP8=1` — E4M3 indexer pool

Default **0** (F16). When on, every pooled block row is stored as 128 E4M3 codes plus one `f16` row scale
(`amax/448`) = 130 B instead of 256 B; `launch_qsa_pool_blocks_128_fp8` writes it and
`launch_qsa_score_128_impl` dequantizes on read. The DDTree scratch (`d_idx_tree_pooled`) stays F16.

Saving: 0.69 → 0.35 GiB/rank at 1M, 0.34 → 0.17 GiB/rank at 512K.

This one **is** lossy: 3 mantissa bits bound the relative error at 2^-4 of the value (of the row scale near
zero), and the score kernel is a dot product of 128 such values. Ship it only with the quality gate
(prefill-logit KL vs F16 ≤ 0.02, needle at 60K/190K not below the F16 baseline, decode within −2 %).

## 512K profile

```sh
B70_MEM_RESERVE_MB=128 B70_QSA_SCORE_CHUNK=65536 B70_IDX_POOL_FP8=1 \
  b70_engine ... --ctx 524288 --kv q8_0 --mtp 0
```

Budget at 512K: 25.49 GiB today (q8_0 + MTP4) − 2.37 (MTP off) − 0.25 (chunked scores) − 0.34 (E4M3 pool)
= 22.53 GiB against the 21.99 GiB wall, so it still needs the V-side 4-bit step (k8v4, −1.25) or ~0.6 GiB of
expert offload. `lm_head` is already Q8_0_P for XeBit inputs (`B70_XEBIT4_BF16_LMH=0` is the default), so
that 0.47 GiB is already inside today's numbers.
