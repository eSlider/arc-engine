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

## 512K profile

```sh
B70_MEM_RESERVE_MB=128 B70_QSA_SCORE_CHUNK=65536 B70_IDX_POOL_FP8=1 \
  b70_engine ... --ctx 524288 --kv q8_0 --mtp 0
```

Budget at 512K: 25.49 GiB today (q8_0 + MTP4) − 2.37 (MTP off) − 0.25 (chunked scores) − 0.34 (E4M3 pool)
= 22.53 GiB against the 21.99 GiB wall, so it still needs the V-side 4-bit step (k8v4, −1.25) or ~0.6 GiB of
expert offload. `lm_head` is already Q8_0_P for XeBit inputs (`B70_XEBIT4_BF16_LMH=0` is the default), so
that 0.47 GiB is already inside today's numbers.

Status on public main: the CLI accepts only `--kv f16|q8_0`. The 512K target
combining `B70_QSA_SCORE_CHUNK=65536`, `B70_IDX_POOL_FP8=1` (with
`B70_QSA_IDX_XMX=1` to keep E4M3 prefill at F16 speed), MTP0 and the V-side
4-bit KV (`q4v`: K q8_0 + V block-32 4-bit) is tracked in issue #66; earlier
combined measurements were ~21.72 GiB (or ~20.8 GiB depending on
reserve/settings), needle 3/3, decode ~39 tok/s, and verification on current
main is in progress. 393,216 q8_0 MTP0 with chunked scores and the F16 indexer
pool fits at ~21.8 GiB (vision works on the third card; issue #49).
