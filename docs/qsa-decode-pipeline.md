# QSA sparse decode K/V staging pipeline (`B70_QSA_ATTN_DECODE_PIPE`)

Opt-in `B70_QSA_ATTN_DECODE_PIPE=1` (default `0`) selects
`QsaSparseAttn256XmxQ8DecodePipeKernel` for the small-M (`M = 2..8`)
q8_0/q4v sparse decode/verify path; when the flag is off the existing
`QsaSparseAttn256XmxQ8Kernel<256, true>` is used unchanged. Both kernels are
templated on the V codec (`B70_KV_Q8` or `B70_KV_Q4`; K stays q8_0), and the
GPU test checks the q4v V1/pipe paths against the FP32 shared-KV reference too.

The kernel keeps the V1 BK=16 tile grid, split boundaries and online-softmax
arithmetic, so the partial `(O, max, sum)` and the reduced output are
bit-identical to the V1 decode XMX kernel (GPU test checks `memcmp == 0` for
M=1..8 and splits 32/7). Staging is pipelined:

- the next tile's K and V are prefetched into registers before the QK DPAS;
- both are committed after the score barrier (K over the finished current K
  tile, V into the alternate buffer of a double-buffered V SLM);
- PV reads the current V buffer, so the trailing PV barrier is gone:
  2 WG barriers per tile instead of 4.

ISA/spill (`18 images, 1872 kernels, 3 spilling, total 63488 B`, AOT
`intel_gpu_bmg_g21`): the new kernel is 256 GRF, SIMD16, 0 B spill / 0 B
private / 0 B scratch, SLM 39.75 KiB/WG (was 31 KiB for the single-buffer V1).
The 3 spilling kernels at that baseline were the pre-existing `GqaFlashAttn256Fa2Kernel` x2
and the unused 128-GRF `QsaSparseAttn256XmxQ8Kernel<128, false>`; #174 removed the unused
128-GRF template, so the current AOT spill gate is 19 images / 2,018 kernels / 2 spilling /
62,336 B (the two Fa2 images).

Microbench (one B580, rank-local geometry n_heads=8/n_kv_heads=1, pos0=60000,
n_top_pool=512, 32 splits; union builder + kernel + reduce):

| shape | shared top-k V1 / pipe | delta | random top-k V1 / pipe | delta |
|---|---:|---:|---:|---:|
| M=2 | 0.0508 / 0.0492 ms | +3.0 % | 0.0632 / 0.0606 ms | +4.2 % |
| M=3 | 0.0534 / 0.0518 ms | +3.1 % | 0.0781 / 0.0750 ms | +4.0 % |
| M=5 | 0.0576 / 0.0561 ms | +2.6 % | 0.1039 / 0.0980 ms | +5.7 % |
| M=8 | 0.0604 / 0.0587 ms | +2.7 % | 0.1336 / 0.1269 ms | +5.0 % |

Engine decode profile (`B70_PROF:decode`, prod flags, ctx 262144, q8_0,
balanced, MTP4 adaptive), `qsa_attn` ms/step V1 -> pipe:
16K 0.551 -> 0.525 (-4.7 %), 32K 0.626 -> 0.597 (-4.6 %),
64K 0.718 -> 0.685 (-4.6 %), 128K 0.835 -> 0.803 (-3.8 %).

Unprofiled end-to-end A/B (3 interleaved runs, medians, same binary env 0/1):
60K MTP4 adaptive 644.16 -> 642.29 ms (+0.29 %), 4K 591.17 -> 590.15 ms
(+0.17 %). Greedy TOKENS md5 and lossless f16 fixtures (`rep`, `nat`, `short`,
60K) are identical; dense/short-context paths are untouched. The end-to-end
gain is below the +1..3 % expectation of because the prior QSA decode XMX
switch already reduced `qsa_attn` to 2.8..4.4 % of wall; default stays off.

## QSA decode/verify fast path (`B70_QSA_FAST`, dense <= 131072 / sparse <= 524288 tokens)

Opt-in `B70_QSA_FAST=1` (default off) enables the Wave-8Y tiled QSA
decode/verify attention and register-resident radix top-512 selector, ported
from public `steveseguin/b70-optimization-lab` commit `7018787e5` (Unlicense;
`xe2_qsa_decode.hpp` + its GPU parity test) and adapted to this tree: B580
AOT G21, TP=1/2/4 local head layouts, XeBit3, F16/Q8_0 dense attention and
F16/Q8_0 plus sparse q4v (K q8_0 + V 4-bit + exact BF16 sinks) attention,
DDTree verify and the existing QSA env flags. Sparse rows attend only the
selected top blocks + tail, so the 131K attention cap remains for dense rows
while sparse rows run to 524288 tokens using the top blocks from the existing
single-shot/chunked selector. Unset or `=0` keeps the previous dense
flash-decode, 16-stream sparse, XMX decode and legacy top-k dispatch
unchanged; production defaults/units/configs are not changed.

### What the fast path does

- **Attention** (`shared/xe2_qsa_decode.hpp`, `launch_qsa_decode_attn`): for
  head_dim 256 and M=1..15 rows (decode, MTP/DFlash-2 verify, prompt tails,
  DDTree), each work-group owns one chain of one row for all G=4/8 query heads
  of a KV head and stages K/V tiles through double-buffered SLM (2G keys per
  tile, next tile's global loads in registers). Scores are computed up front
  (split over P=1/2/4 sub-groups when the machine is not saturated); each
  key applies the legacy online-softmax update as `sum*x+y`, `acc*x+y*v` in
  the same per-element order, and the merge runs 4 sub-groups per head with
  the legacy dense/sparse reduction order. The arithmetic is bit-identical
  (0 ULP) to the legacy kernels a serial M=1 decode at that position runs.
  Dense F16 launches that already fill the machine use the direct split
  kernel; every Q8_0 and sparse launch uses the tiled chain kernel. Sparse
  q4v stages K q8_0 and packed V nibbles/scales, evaluates the four exact BF16
  sink positions in stream 0 (when the selected top blocks include block 0;
  those four tokens are skipped in the selected-key streams) and leaves the
  output rotated for the existing graph unrotation pass, matching the fused
  legacy output bit for bit. Sparse q4v kernels use 256 GRF registers to keep
  the added V/sink decode spill-free; F16/Q8_0 keep 128 GRF.
- **Per-row dense/sparse selection**: the legacy engine chose dense vs sparse
  from the launch's last row, so a verify block straddling the sparse
  threshold ran earlier rows through the sparse kernel's dense mode. The fast
  path plans each row from its own logical position (and DDTree depth), so
  row m of an M-row launch equals an M=1 launch at that position. This is the
  only place fast results differ from the legacy multi-row launch, and there
  they match the serial M=1 oracle.
- **Top-k selector** (`launch_qsa_topk_fast`): for single-shot rows with at
  most 32768 visible pooled blocks (131072 tokens at kpool 4), loads each
  row's scores into registers once and runs the deterministic 4x8-bit MSB
  radix select with 16-bit bin fields (no shared counter contention), then an
  exclusive scan emits the same threshold/tie-budget/ascending block list as
  `launch_qsa_topk_blocks[_tree]`. Tree rows use their per-node depth. Chunked
  score selection (`B70_QSA_SCORE_CHUNK` with more than one chunk) stays on
  the legacy chunk/merge path.
- **Caps and fallbacks**: dense rows keep `pos0 + row_offset + 1 <= 131072`
  tokens. Sparse rows (visible complete blocks `> n_top_pool`) are accepted up
  to `<= 524288` tokens, independent of the block count; their top blocks come
  from the existing selector (the fast single-shot selector keeps its
  `<= 32768`-block cap, and the chunked selector supplies longer rows). Top-k
  still requires `<= 32768` visible blocks and a wide enough score row
  (`n_pool_stride`). Rows beyond the relevant cap return `false` before
  launching and the caller runs the legacy kernels. `B70_FLASH_DECODE=0` or a
  non-in-order queue also falls back.
- **Codec composition**: the fast attention supports F16/F16, Q8_0/Q8_0 and
  sparse-only Q8_0/q4v (K q8_0 + V block-32 4-bit + BF16 sinks); dense q4v and
  q4v DDTree stay on the existing templated `QsaSparseAttn256Xmx` / generic
  legacy route. The top-k selector is KV-codec independent and exact for any
  codec. With `B70_QSA_FAST=1` the fast attention replaces the legacy
  flash-decode/16-stream kernels for supported rows when the current selector
  would use them, and composes around `B70_QSA_ATTN_DECODE_XMX`/`_PIPE`: when
  those flags select the small-M (M=2..8, non-tree, q8_0/q4v) sparse XMX decode
  kernel for a launch, that launch stays on XMX so production-env tokens stay
  identical (the same predicate is shared by the launcher and graph via
  `qsa_sparse_decode_xmx_selected`). M=1 sparse drafts, tree rows, dense rows
  and M=9..15 sparse rows use the fast attention; prefill `M >= 32` XMX
  sparse attention (`B70_QSA_ATTN_XMX`/`_V2`) and
  `B70_QSA_IDX_XMX`/`B70_QSA_IDX_DECODE_SCALAR` remain unchanged.
  `B70_QSA_TOPK_FAST=0` independently disables the fast single-shot top-k.

### M=1 long-context chunked indexer TP split (`B70_QSA_IDX_TP_SPLIT`)

Opt-in `B70_QSA_IDX_TP_SPLIT=1` (default off) splits the chunked QSA indexer
score + chunk top-k work of M=1 non-tree decode across TP ranks: rank `r`
processes chunks `c % tp == r`, publishes its chunks' exact candidate slices
(`score, block id`) through shared host staging, synchronizes with the
existing TP barrier pair, fills the peer chunk candidates locally and both
ranks run the unchanged exact merge. The candidate layout is the same as the
serial path, so the selected top blocks are bit-identical; decode only (M=1,
non-tree, more than one active chunk, > `n_top_pool` visible blocks; prefill,
tree, MTP verify rows and the single-chunk path are unchanged). Pure host
plan/ownership helpers are covered by the CPU suite; GPU parity is proven by
the identical 412K/393K needle md5 and GPU gate outputs.

Opt-in `B70_QSA_IDX_TP_P2P=1` (default off; requires `B70_QSA_IDX_TP_SPLIT=1`
and `B70_TP_P2P=1` on TP=2) replaces that host staging copy and its two host
barriers with one in-order GPU mailbox kernel (`TpP2PQsaIdxExchangeKernel` in
`shared/tp_allreduce.hpp`): each rank publishes its owned chunk candidate
slices (float scores + int32 block ids) into its own ping-pong peer-VRAM stage,
signals with a system-scope release store, waits for the peer's epoch on an
acquire load, then copies the peer-owned slices into its local candidate
buffers; the unchanged exact merge follows. The stage is 24 KiB per rank at
the default 3 chunks x 512 candidates (`tp_p2p_qsa_stage_bytes`), allocated
only when both flags are set; flag off or any initialization failure falls
back to the host staging path bit-for-bit. The kernel is byte-exact (same
candidate values, 0-ULP) and adds one launch per QSA layer; the CPU host test
covers the stage geometry and the TP P2P GPU test covers 8 rounds plus 128
queue-ahead exchanges for both completion paths. With `B70_TP_P2P_POSTED=1`
(default off, same opt-in flag as the allreduce) the QSA exchange publishes its
completion epoch with an ordinary posted store bracketed by system-scope
release fences instead of the non-posted release atomic store; exact candidates,
selection and fail-closed timeout signaling are unchanged. See
[benches.md](benches.md#posted-tp-p2p-completion-flags-audit-and-qsa-exchange-119-2026-12-21)
for the audit, A/B (parity, no clear gain at 393K q8_0 MTP0) and gates.

### Gates

- **CPU host suite** (`g++ -std=c++20 -O2 -DB70_SHARED_HOST_ONLY
  shared/test_shared_cpu.cpp`): PASS including `Wave-8Y QSA row plan`
  (2,097,152 rows seq 1..2^20, indexer on/off), `Wave-8Y QSA launch plan +
  131K boundary` (straddling rows, DDTree depths, attention `<=131072`
  tokens, top-k `<=32768` blocks, parts budget, scratch) and `Wave-8Y unified
  softmax update bit-exact vs legacy branches` (1,000,000 cases incl. +-0,
  subnormals, inf, NaN). `go test -race ./...` and `go vet ./...` in `tools/`
  PASS.
- **GPU parity gate** (`b70-engine/tests/qsa_decode_gpu_test.cpp`, JIT with
  the engine's precise FP flags, one B580): `GATE cases=2676
  failed_cases=0 total_mismatch=0 max_ulp=0 row_invariance_mismatch=0
  determinism_mismatch=0 nonfinite=0` (rows=13536: dense 7368, sparse 6168,
  tree 2844; boundary_refused=102) across M=1..15, dense/sparse, F16 and
  Q8_0, sparse q4v, TP=1/2/4 local head layouts, DDTree shapes (5/8-node
  branching, chain, star), positions around the dense/sparse switch and long
  sparse positions up to 524287/524288 plus dense 131K boundaries, plus
  row-invariance vs M=1 and the comparator's 1-bit self-check. Straddling
  rows where the legacy launch used the sparse kernel's dense mode are counted
  separately (1416 rows; all match the M=1 oracle under the fast path).
  `Q4V cases=90 failed=0 refused=12 rows=390 mismatch=0 max_ulp=0 det=0
  nonfinite=0 => PASS` (K q8_0 + V 4-bit + BF16 sinks, block 0 selected and
  not selected, M=1/4/8, long positions, dense/tree/over-cap refusals,
  external unrotation vs legacy fused output). `TOPK cases=1656 failed=0
  refused_over_cap=183 rows=16608 mismatching_entries=0 => PASS` over
  uniform, tie-heavy, mostly-negative, all-equal, NaN/inf and engine-like
  scores, M=1..64, DDTree and cap positions 131071..131075.
- **Warm-state determinism** (`tools/serve-determinism`, lossless f16, ctx
  4096, MTP4 adaptive, slots 2, `B70_QSA_FAST=1` and
  `B70_QSA_IDX_TP_SPLIT=1`): all 12 cases OK — repeat, A->B->A, B->A->B,
  checkpoint prefix restore, base prefix restore, adaptive MTP vs MTP0, MTP
  option restore, wide slot cold/reuse.
- **AOT G21**: `scripts/build.sh` + `scripts/verify-aot.sh` PASS
  (`intel_gpu_bmg_g21`, #88 binary md5 `9061470646f4aae2900e56372416b7f0`;
  baseline `d0602f4` md5 `f64a0c8f4d67f6ef21f05940447ebb4f`).
- **Spill gate** vs `d0602f4`: 18 images, 1983 -> 1995 kernels (+12), 3
  spilling, 63,488 B both; 0 new spills. The three pre-existing spills
  (`GqaFlashAttn256Fa2Kernel` f16/q8 and the unused 128-GRF
  `QsaSparseAttn256XmxQ8Kernel<128,false>`) are unchanged and none is
  eliminated by this slice. Sparse q4v chain kernels use 256 GRF to stay
  spill-free.

### Microbench (one B580, legacy scalar reference vs fast)

Warm GPU time per launch in microseconds, single-card test harness, legacy
kernels with the XMX sparse-attn flags off; the fast path is exact vs those
references. Representative TP2 (local H8/KV1) Q8_0 sparse rows:
M=1 pos 2100: 118.2 -> 22.8 us (5.2x); M=4 pos 60000: 122.5 -> 58.1 us
(2.1x); M=8 pos 60000: 146.8 -> 90.7 us (1.6x). F16 TP2 M=1 pos 60000:
79.3 -> 20.0 us (4.0x). TP1/TP4 geometries show 1.2-5.3x on the tested
shapes. Top-512 selector (legacy single-shot vs fast, us): pos 2100 M=1:
28.3 -> 10.6 (2.7x); pos 65000 M=1: 169.8 -> 31.7 (5.4x); pos 131000 M=1:
320.3 -> 49.7 (6.5x); pos 32700 M=8: 103.3 -> 25.1 (4.1x); pos 6144 M=256:
158.8 -> 75.0 (2.1x). The legacy single-shot comparator is the pre-existing
4-pass 8-bit kernel (exact output); when `B70_QSA_IDX_DECODE_SCALAR=1` is set
the M<=8 legacy route used the per-SG 8-bit decode selector instead, which
is faster than the plain single-shot reference above. End-to-end engine A/B
is reported in `docs/benches.md`.

### Opt-in subgroup-aggregated radix top-k histograms (`B70_QSA_TOPK_AGG`, #131)

Opt-in `B70_QSA_TOPK_AGG=1` (default **off**) replaces per-element SLM
histogram atomics in the pass-0 8-bit radix histogram of the chunk/decode-persg
and legacy shared-histogram top-k paths (`qsa_radix_select_wg<8>`, and all
passes of `qsa_radix_select_wg<4>`) with subgroup-aggregated atomics. Each subgroup step (32 lanes for the
shared-histogram kernels and per-SG M > 8, 16 lanes for per-SG M <= 8
decode/verify) finds the two highest distinct bins with subgroup max
reductions and adds each bucket's lane count with one leader atomic;
remaining lanes fall back to one atomic each. The
integer histogram, threshold bits, tie budget, descending score selection,
ascending block output, NaN/inf ranking and TP chunk/merge order are
byte-identical to the unchanged default-off legacy path. The
`B70_QSA_FAST` register-resident single-shot top-k (`QsaTopkKernel`) and all
production defaults/configs are untouched.

The census (`b70-engine/tests/qsa_topk_census.cpp`) shows why the 8-bit pass-0
histogram is the target: deterministic engine-like rows put 45-52 % of scores
in one pass-0 bin (and the top two bins cover 84 %), while 4-bit first-pass
concentration is 93-95 %. The opt-in path is exact on uniform, tie-heavy,
all-zero, NaN/inf and engine-like rows (GPU parity gate and host references)
and improves the exact chunk-persg and legacy `qsa_radix_select_wg<8>`
microbenchmarks at M=1 and M=256 (per-SG 8-bit chunk kernel +22-39 % at
M=256 and +2-7 % at M=1; legacy `<8>` +21-66 % at M=256 and +5-33 % at M=1).
End-to-end parity, bucket and A/B evidence are in
[benches.md](benches.md#qsa-radix-top-k-subgroup-aggregated-histograms-131-2026-12-21).

## DoSA++ query folding / shared rerank — host feasibility probe (#175, clean negative)

Part of epic #101 (long-context prefill TTFT). Audit and host-only Go simulator
(`tools/qsa-dosa-probe`) of DoSA++-style query folding, global/local predictors,
four-query candidate sharing and native-scorer rerank on the Qwen4 4-head QSA
indexer. No GPU window, kernel, default, config or production change.

**Verdict: no-go for a SYCL/XMX prototype now.** Qwen4 QSA has 4 equal-weight
(+1) ReLU heads and no signed head weights, so DoSA++ folding degenerates to a
non-negative linear head predictor (no better than a uniform linear baseline in
simulation). On the engine-like i.i.d. Gaussian fixture, top-512 set recall is
below 99% until a 12K-block proposal budget where score-MAC savings are only
13.9% and candidate count exceeds average visible blocks (projected 262K TTFT
gain <1%). Only the favourable clustered fixture passes the recall/work gate
(99.76% recall, 2.9x indexer work reduction, ~6% projected TTFT gain at 262K);
no public real pooled-key/query fixture exists to confirm that structure. See
[qsa-dosa-plusplus-feasibility.md](qsa-dosa-plusplus-feasibility.md) for the
audit, simulator matrix, ablations, cost ceiling and explicit reopen gate.

## Sparse decode occupancy/SLM headroom probe (#151, clean negative, 2026-12-21)

Part of epic #101 (H5). The production small-M sparse q8_0 decode/verify path is
`QsaSparseAttn256XmxQ8Kernel<256, true, KVV>` (V1; M=2..8 via
`B70_QSA_ATTN_DECODE_XMX`) with the existing opt-in
`QsaSparseAttn256XmxQ8DecodePipeKernel<256, KVV>` (`B70_QSA_ATTN_DECODE_PIPE`).
This slice profiles occupancy/SLM/wave count and microbenchmarks V1, PIPE and one
bounded lower-SLM V1 variant (reusing `k_slm` for Q staging, `SHARE_QS=true`,
4,094 fewer SLM bytes) on one Arc B580 at the TP=2 rank-local geometry
(H=8, KV=1), `kpool=4`, `n_top_pool=512`, 32 splits, M=1 and MTP verify M=5 at
positions 60K and 262K. The variant keeps the BK=16 tile grid, split boundaries,
online-softmax arithmetic, q8_0/q4v codecs and MTP row behavior (`SHARE_QS`
defaults to false and is used only by the isolated harness). No production
default, dispatch, config, unit or dist file was changed.

### Occupancy / SLM / waves

Device query: Intel Arc(TM) B580 Graphics, 160 EUs (5 slices x 4 subslices x
8 EUs = 20 Xe cores), SIMD16, `local_mem_size` 131,072 B, max work-group 1024.
AOT `.ze_info` for both kernels reports 256 GRF, SIMD16, `eu_thread_count: 4`
(0 B spill/private/scratch for the 256-GRF decode instantiations, including the
q4v and `SHARE_QS` variants). A work-group is 16 sub-groups = 16 hardware
thread slots; the 256-GRF register limit is therefore 32/16 = **2 WGs per Xe
core**, while the 128 KiB SLM budget allows `floor(128 KiB / SLM)` WGs.

| kernel | GRF | source SLM/WG | SLM WGs/core | reg WGs/core | max WGs/core | grid | waves |
|---|---:|---:|---:|---:|---:|---:|---:|
| V1 decode q8_0 | 256 | 31,744 B (31.0 KiB) | 4 | 2 | 2 | 32 WGs | 0.8 (1) |
| PIPE decode q8_0 | 256 | 40,192 B (39.25 KiB) | 3 | 2 | 2 | 32 WGs | 0.8 (1) |
| V1 lower-SLM q8_0 | 256 | 27,650 B (27.0 KiB) | 4 | 2 | 2 | 32 WGs | 0.8 (1) |

The grid is `n_q_tiles=1 x n_kv_heads=1 x n_splits=32 = 32` WGs; with 20 Xe
cores x 2 WGs/core the wave capacity is 40 WGs, so the launch is one wave at
80 % fill (12 cores get 2 WGs, 8 get 1). SLM usage at 2 WGs/core is 62,240 B
(47.5 %) for V1, 80,384 B (61.3 %) for PIPE and 55,300 B (42.2 %) for the
lower-SLM variant. **SLM is not the binding occupancy limit for any of them**:
the 256-GRF register cap fixes co-residency at 2 WGs/core even if SLM were
zero, and halving staged SLM cannot double co-residency. The 32-WG grid also
fits inside that one-wave capacity. A 128-GRF decode instantiation would be
needed to raise the register cap, and the existing 128-GRF sparse XMX
instantiation already spills (1,152 B); no such variant was added.

### Isolated microbenchmark and parity (one B580)

Harness: `b70-engine/tests/qsa_sparse_occupancy_gpu_test.cpp` (JIT:
`icpx -fsycl -fsycl-targets=spir64 -O2 -std=c++20 -I shared -lze_loader ...`;
see file header). Kernel-only times are event-profiled per launch; full-path
times are unprofiled in-order-queue wall time (union builder + kernel + reduce,
ABBA average of 40 iterations). Shared top-k uses one 512-block selection for
all M rows; random top-k draws independent selections per row (worst-case union
2,410-2,517 blocks at M=5). `union` is the tile8 union builder time.

| M | pos0 | top-k | union us | V1 kernel us | PIPE kernel us | lower-SLM kernel us | full V1 us | full PIPE us | full lower-SLM us |
|---:|---:|---|---:|---:|---:|---:|---:|---:|---:|
| 1 | 60K | shared | 13.5 | 23.9 | 22.8 | 23.8 | 47.7 | 46.5 | 47.7 |
| 1 | 60K | random | 13.6 | 24.0 | 22.7 | 23.9 | 47.7 | 46.6 | 47.5 |
| 1 | 262K | shared | 52.3 | 23.9 | 22.8 | 23.8 | 86.4 | 85.3 | 86.2 |
| 1 | 262K | random | 52.2 | 24.0 | 22.8 | 23.9 | 86.2 | 85.3 | 86.5 |
| 5 | 60K | shared | 15.4 | 31.3 | 30.0 | 31.2 | 56.5 | 55.3 | 56.5 |
| 5 | 60K | random | 15.6 | 89.4 | 83.7 | 87.9 | 115.3 | 109.7 | 114.2 |
| 5 | 262K | shared | 58.1 | 31.2 | 30.1 | 31.1 | 99.4 | 98.1 | 99.2 |
| 5 | 262K | random | 60.4 | 93.1 | 87.2 | 92.0 | 164.1 | 158.4 | 163.0 |

Lower-SLM vs V1 full-path deltas are +0.05 to +0.97 % (M=5 random),
-0.06 to +0.30 % at M=1 and +0.18 % on M=5 shared; kernel-only low-SLM vs V1
is at most +1.6 % (M=5 random 60K; 89.36 -> 87.93 us) and unchanged at M=1.
No >= 5 % isolated gain exists at long context, so no opt-in engine flag or
engine A/B is proposed. V1 and lower-SLM are 0-ULP bit-identical on the full
output, partial `part_o` and `part_ms` for q8_0 and q4v at M=1/2/5/8,
positions 60K/262K, including q4v BF16 sinks and deterministic repeats. PIPE
remains the faster existing opt-in kernel (kernel-only -4.4 % at M=1 262K,
-6.4 % at M=5 random 60K/262K), consistent with #750's barrier/pipelining
result; its higher SLM still has no occupancy effect because registers bind.

### Gates

- Existing exact gates: `qsa_decode_gpu_test gate` PASS (`cases=2676
  failed_cases=0 total_mismatch=0 max_ulp=0 row_invariance_mismatch=0
  determinism_mismatch=0 nonfinite=0`), `TOPK` PASS (`1656` cases) and `Q4V`
  PASS (`90` cases, 0 mismatch/0 ULP). `qsa_sparse_attn_xmx_gpu_test` passes
  all V1/pipe/q4v comparisons and determinism checks with and without
  `B70_QSA_ATTN_DECODE_XMX/PIPE` dispatch; its V2-BK32-vs-V1 bit-identity check
  fails on two M=40 shapes identically on baseline main `1b7ebe0` and this
  branch (pre-existing, unrelated to #151).
- AOT G21: full engine build PASS (`intel_gpu_bmg_g21`), spill gate unchanged
  (`19 images, 2019 kernels, 3 spilling, total spill 63,488 B`; 0 new spills).
  AOT harness spill gate: `10 images, 122 kernels, 0 spilling, total spill 0 B`
  for V1/PIPE/lower-SLM q8_0 and q4v instantiations.
- Host CPU suite (`shared/test_shared_cpu.cpp`) PASS; `go test -race ./...`
  and `go vet ./...` in `tools/` PASS; `git diff --check` clean.

**Verdict: clean negative.** The lower-SLM prototype preserves exact bits,
adds no spills and changes no production dispatch, but does not move occupancy
(register-limited at 2 WGs/Xe-core, 32 WGs in a 40-WG wave) or deliver a
repeatable >= 5 % kernel gain. Leave V1/PIPE dispatch unchanged.

## Sparse prefill attention SLM/staging/barrier probe (#157, clean negative, 2026-12-22)

Part of epic #101 (H3). Isolated one-B580 profile of the production QSA sparse
prefill attention kernels `QsaSparseAttn256XmxQ8Kernel<256>` (V1) and
`QsaSparseAttn256XmxQ8V2Kernel<256>` (V2, production
`B70_QSA_ATTN_XMX_V2=1`), plus a bounded reduced-SLM / two-barrier
double-buffered-V prototype preserving exact union/block selection, split
boundaries, FP32 reduction and online-softmax order, q8_0/q4v sinks and TP row
geometry. Harness: `b70-engine/tests/qsa_prefill_probe_gpu_test.cpp` (JIT with
the engine's precise FP flags; `gate` and `bench`). No production kernel,
dispatch, default, config, unit or dist file was changed; no flag is shipped.
Baseline public main `49860b1`.

### Geometry and occupancy (B580)

Device query: Intel Arc(TM) B580 Graphics, 160 EUs (20 Xe cores), SIMD16,
`local_mem_size` 131,072 B, max work-group 1024. AOT `.ze_info` for V1/V2
q8_0/q4v: 256 GRF, SIMD16, 0 B spill / 0 B private / 0 B scratch. With 16
sub-groups per work-group, the 256-GRF register limit fixes co-residency at
**2 WGs per Xe core** (40 WGs machine-wide). Source SLM per work-group:

| kernel | GRF | source SLM/WG | SLM WGs/core | reg WGs/core | max WGs/core | grid (M=2048, KV=1) | waves |
|---|---:|---:|---:|---:|---:|---:|---:|
| V1 q8_0/q4v | 256 | 31,744 B (31.0 KiB) | 4 | 2 | 2 | 256 WGs | 6.4 |
| V2 q8_0/q4v | 256 | 55,040 B (53.75 KiB) | 2 | 2 | 2 | 256 WGs | 6.4 |
| prototype `PROBE=64` | 256 | 63,936 B (62.4 KiB) | 2 | 2 | 2 | 256 WGs | 6.4 |
| control `PROBE=128` | 256 | 71,936 B (70.25 KiB) | 1 | 2 | 1 | 256 WGs | 12.8 |

V2's SLM staging does not limit occupancy: it fits 2 WGs/core at 107.5 KiB of
the 128 KiB budget, the same as the register cap. The full-SLM double-buffered
control exceeds 64 KiB/WG and halves occupancy to 1 WG/core.

### Harness profile and ablation (one B580, M=2048 prefill)

TP=2 rank-local geometry H=8/KV=1, kpool=4, n_top_pool=512, positions
60K/190K/412K. Shared top-k uses one 512-block selection for all rows; random
top-k draws independent selections per row (union 3,639-4,036 blocks at V2
kernel level; 3,639-4,020 for q4v). Event-profiled kernel times and unprofiled
full-path (union builder + kernel) wall times in microseconds, median of 8
iterations (kernel) / 4 iterations (full path):

| pos0 | top-k | union | V1 kernel | V2 kernel | V2/V1 | full V1 | full V2 | full Δ |
|---:|---|---:|---:|---:|---:|---:|---:|---:|
| 60K | shared | 512 | 4,004.8 | 3,463.4 | 0.865 | 4,084.9 | 3,533.4 | -13.50 % |
| 60K | random | 3,639 | 25,861.5 | 22,893.3 | 0.885 | 25,943.7 | 22,976.9 | -11.44 % |
| 190K | shared | 512 | 4,013.8 | 3,464.0 | 0.863 | 4,190.3 | 3,638.1 | -13.18 % |
| 190K | random | 3,959 | 28,822.9 | 25,766.2 | 0.894 | 28,987.2 | 25,925.9 | -10.56 % |
| 412K | shared | 512 | 4,022.2 | 3,467.9 | 0.862 | 4,362.6 | 3,802.0 | -12.85 % |
| 412K | random | 4,036 | 30,389.2 | 27,193.2 | 0.895 | 31,221.7 | 27,553.7 | -11.75 % |

q4v (K q8_0 + V 4-bit + BF16 sinks): V2 is 0.898-0.910 of V1 kernel time
(60K shared 4,108.6 -> 3,694.9 us, 412K random 31,308.4 -> 28,124.2 us);
unprofiled full path 60K shared 4,192.7 -> 3,760.6 us (-10.31 %), 412K random
32,459.3 -> 28,480.5 us (-12.26 %). The tile8 union builder is 55-65 us
(shared/random 60K), 150-162 us (190K), 313-333 us (412K shared/random), i.e.
about 9 % of the shared 412K kernel and 1.2 % of the random 412K kernel.

V2 ablation controls (event-profiled kernel, us; ratios relative to V2):

| pos0 | top-k | V2 | skip global K/V loads | skip all loop staging | skip next-V only | remove in-loop barriers |
|---:|---|---:|---:|---:|---:|---:|
| 60K | shared | 3,463.4 | 2,645.2 (-23.6 %) | 2,444.3 (-29.4 %) | 3,022.2 (-12.7 %) | 3,105.4 (-10.3 %) |
| 60K | random | 22,893.3 | 18,055.8 (-21.1 %) | 16,230.9 (-29.1 %) | 19,562.6 (-14.5 %) | 21,011.7 (-8.2 %) |
| 190K | shared | 3,464.0 | 2,656.6 (-23.3 %) | 2,445.6 (-29.4 %) | 3,037.0 (-12.3 %) | 3,110.4 (-10.2 %) |
| 190K | random | 25,766.2 | 19,542.2 (-24.2 %) | 17,559.4 (-31.9 %) | 21,817.8 (-15.3 %) | 23,204.8 (-9.9 %) |
| 412K | shared | 3,467.9 | 2,647.9 (-23.7 %) | 2,449.1 (-29.4 %) | 3,033.9 (-12.5 %) | 3,107.7 (-10.4 %) |
| 412K | random | 27,193.2 | 19,928.1 (-26.7 %) | 17,893.9 (-34.2 %) | 22,696.3 (-16.5 %) | 24,480.6 (-10.0 %) |

ISOLATED breakdown: loop K/V staging costs 29-34 % of V2 kernel time, of
which global K/V loads (with dequant and SLM stores kept) are 21-27 points and
the barriers are 8-10 %. This is the remaining headroom, but it cannot be
taken by overlapping staging in a second V buffer or double-buffering the
tiles without hitting either the register or SLM occupancy limit (below).

### Bounded prototype: reduced-SLM score exchange + two-barrier double-V

The bounded path keeps V2's BK=32 fused score pass and exact arithmetic, but:

- exchanges only the partner-half MatC rows through SLM using
  `joint_matrix_apply` (the Xe2 8x16 float fragment maps lane = key column,
  element order = row 0..7), halving `s_slm` from 16,384 B to 8,192 B;
- double-buffers the 32-key `v_slm` (2 x 16,896 B), moving next-V staging
  next to next-K staging after the score barrier and removing the trailing PV
  barrier: 2 WG barriers per 32 keys instead of 3. SLM stays at 63,936 B/WG
  (2 WGs/core).

Outputs are bit-identical (0 ULP) to V2 for q8_0 and q4v, shared and random
top-k, all four gate cells `V1 == V2 == probe baseline == prototype ==
full-SLM control`, deterministic repeats and finite non-zero output.

Result: **rejected.** The extra live register state across the score barrier
uses 3,072 B of AOT private memory (`spill_size=0`, `private_size=3072` on
both q8_0 and q4v `PROBE=64` instantiations, violating the 0-private/0-spill
gate), and runtime regresses: q8_0 kernel 4,086-4,100 us vs 3,464-3,468 us
(1.18-1.22x slower) shared, 27,978-33,006 us vs 22,893-27,193 us
(1.21-1.22x slower) random; q4v 1.008-1.022x slower. The full-SLM double-V
control (`PROBE=128`, 71,936 B/WG, 1 WG/core, 0 B private) regresses
1.64-1.80x q8_0 and 1.68-1.81x q4v, confirming the 2-WG/core occupancy cliff.
A zero-SLM / 2D global block-read K/V path is not viable for this kernel:
Xe2 XMX `joint_matrix` operands are loaded from SLM, q8_0/q4v dequantization
and union gather still need ALU on the staged tile, and the 256-GRF kernel
has no register headroom for a cross-barrier raw prefetch (any extra live tile
pushed AOT private memory to 3,072 B in the prototype).

**Verdict: clean negative.** No isolated prefill-attention path reaches the
required >= 5 % long-context gain with 0 new spills/private memory and intact
2-WG/core occupancy, so no opt-in flag, prefill dispatch change or engine A/B
is proposed. V2 remains the production prefill path unchanged.

### Gates

- Harness gate: `GATE ALL => PASS` (q8_0/q4v, shared/random, M=2048 pos 60K;
  V1 == V2 == probe == 2-barrier prototype == full-SLM control bit-identical,
  deterministic, finite, non-zero).
- Existing sparse-attention GPU gates: `qsa_sparse_attn_xmx_gpu_test` all
  comparisons and V2-vs-V1 bit-identity checks PASS; `qsa_decode_gpu_test gate`
  PASS (`cases=2676 failed_cases=0 total_mismatch=0 max_ulp=0
  row_invariance_mismatch=0 determinism_mismatch=0 nonfinite=0`, `TOPK` 1656
  cases PASS, `Q4V` 90 cases 0 mismatch/0 ULP).
- AOT G21 (`intel_gpu_bmg_g21`): harness build PASS; spill audit 10 images,
  129 kernels, 0 B total spill. Production V1/V2 q8_0/q4v instantiations are
  256 GRF, SIMD16, 0 B spill / 0 B private / 0 B scratch; the reduced-SLM
  prototype reports 3,072 B private and the full-SLM control 0 B private.
- Host CPU suite (`shared/test_shared_cpu.cpp`) PASS; `go test -race ./...`
  and `go vet ./...` in `tools/` PASS; `git diff --check` clean.

## Short-row QSA gather shape and vector-load probe (#178, clean negative, 2026-12-22)

Part of epic #101 (H5). Baseline public main `073aa4e`, AOT G21
(`intel_gpu_bmg_g21`, md5 `8b9755ec85b07f53544d1e04c4d68d07`), 2x Arc B580
TP=2, Qwen4-35B-A3B XeBit3 + int8 PLE, production all-flags environment,
`--ctx 262144 --kv q8_0 --mode balanced --mtp 4 --mtp-adaptive --mtp-tau 0.9
--mtp-tau-cum 0.10 --mtp-depth-decay 0.95 --cvec --cvec-layers 1 39`. No
production kernel, dispatch, default, config, unit, snapshot, protocol or
dist change; no flag shipped.

### Profile (`B70_PROF=1`)

Profiled runs use the public `tools/mtp-depth-audit` prompt classes (agent
60,031 tokens, 261,045 tokens) and are compared by GPU bucket time and launch
counts only (`B70_PROF` disables `discard_events`, so profiled wall time is
host-starved). Prefill is 2,001-2,039 tokens/step; decode is MTP4 adaptive.

| profile bucket | 60K prefill | 262K prefill | 60K decode | 262K decode |
|---|---:|---:|---:|---:|
| steps / tok/step | 30 / 2,001.0 | 128 / 2,039.4 | 35 / 1.80 | 4 / 1.75 |
| `gpu_busy` ms/step | 441.966 | 510.235 | 16.475 | 15.978 |
| launches/step | 6,214.4 | 6,303.9 | 1,070.1 | 1,062.5 |
| `qsa_attn` ms/step | 114.887 | 149.683 | 0.612 | 1.010 |
| `qsa_idx_topk` ms/step | 11.452 | 29.104 | (in `qsa_indexer`) | (in `qsa_indexer`) |
| `qsa_idx_score` ms/step | 4.535 (XMX) | 14.815 (XMX) | (in `qsa_indexer`) | (in `qsa_indexer`) |
| `qsa_idx_pool` ms/step | 0.292 | 0.303 | (in `qsa_indexer`) | (in `qsa_indexer`) |
| `qsa_idx_gather` host ms/step | 82.109 (23.7 calls) | 173.772 (36.2 calls) | — | — |
| `qsa_indexer` ms/step | — | — | 0.873 (76.6 launches) | 2.932 (75.0 launches) |

Stage readout:

- `qsa_idx_gather` is the TP prefill row-shard host staging exchange: the
  timed region includes the in-order queue wait for the preceding top-k and
  the peer barrier, so it is blocked-wait/transport time, not a GPU row-shape
  or vector-load kernel. Its GPU-side equivalent for prefill would be a TP P2P
  transport change (out of this slice), not a 32x16/vec4 gather port.
- Prefill `qsa_idx_score` is already the XMX `joint_matrix` kernel (4.5 ms =
  0.42% of prefill wall at 60K; 14.8 ms = 1.25% at 262K) and `qsa_idx_pool`
  is 0.03% of wall. Neither is shape/vector-load limited.
- Decode/verify M<=8 uses the scalar indexer score path
  (`B70_QSA_IDX_DECODE_SCALAR=1`): `launch_qsa_score_128_decode_m1` for M=1
  and `launch_qsa_score_128_decode_scalar` for M=2..8. Each 16-lane subgroup
  owns one 128-wide block column; a 16x16 workgroup (16 rows x 16 lanes)
  covers 16 blocks, reading each 256-byte F16 pool row with 8 scalar loads per
  lane and each 512-byte FP32 Q row with 8 scalar loads per head per row.
  `qsa_indexer` is the only QSA decode bucket with material headroom at 262K
  (2.932 ms/step, 7.78% of profiled wall, 39.1 us/launch).

### Isolated probe: 16-byte subgroup block reads

`b70-engine/tests/qsa_score_block_load_probe_gpu_test.cpp` (one B580, JIT
SPIR-V, engine precise FP flags) compares the current scalar decode score
kernels against block-read twins:

- one `us8` (16-byte) per-lane subgroup block read for the 256-byte F16 row;
- two `u4` (16-byte) block reads for the 512-byte FP32 Q row;
- one `uc8` (8-byte) block read for the 128-byte E4M3 row (opt-in pool);
- workgroup row sweeps: 8, 16 and 32 sub-groups (128, 256 and 512 threads).

The subgroup block-read layout is `p[lane + 16 e]`, element for element the
same as the scalar loads, and the dot accumulation, head order and
`reduce_over_group` are unchanged, so the output is bit-identical (0 ULP).
Gate: `GATE cases=116 failed=0 => PASS`, `memcmp` identical over the full
score buffers (including untouched sentinels) for F16 and E4M3, M=1..8,
`scan_w` 128..65536, positions up to 262,143, chunk offsets 0/1024 and
masking boundaries; deterministic, no device faults.

Median event time per launch (us; 9 interleaved reps, warm and after a
192 MiB L2 flush), F16 pool, 16x16 workgroup:

| M | scan_w / pos0 | warm ref -> block | speedup | cold ref -> block | speedup |
|---:|---|---:|---:|---:|---:|
| 1 | 15,360 / 61,439 | 7.92 -> 6.98 | 1.13x | 13.12 -> 12.50 | 1.05x |
| 2 | 15,360 / 61,439 | 22.40 -> 20.00 | 1.12x | 28.54 -> 25.52 | 1.12x |
| 5 | 15,360 / 61,439 | 45.21 -> 42.71 | 1.06x | 56.15 -> 51.35 | 1.09x |
| 8 | 15,360 / 61,439 | 68.44 -> 65.52 | 1.04x | 82.50 -> 77.08 | 1.07x |
| 1 | 65,536 / 262,143 | 26.36 -> 23.33 | 1.13x | 47.92 -> 46.77 | 1.02x |
| 2 | 65,536 / 262,143 | 90.42 -> 81.04 | 1.12x | 104.48 -> 91.77 | 1.14x |
| 5 | 65,536 / 262,143 | 192.60 -> 179.90 | 1.07x | 206.56 -> 191.46 | 1.08x |
| 8 | 65,536 / 262,143 | 291.98 -> 277.08 | 1.05x | 306.98 -> 290.42 | 1.06x |

At the opt-in E4M3 pool the block reads give 1.08-1.25x warm / 1.11-1.26x
cold over 15,360/65,536 blocks. The 32x16 (32 row sub-groups, 512 threads)
shape is consistently slower than 16x16 on F16 (e.g. 60K M=5 44.69 -> 43.02
us 1.04x, M=8 68.02 -> 66.25 us 1.03x; 262K M=5 190.73 -> 183.23 us 1.04x),
so 16x16 stays the shape. The isolated row-load speedup is 4-14% (most cold
M=1/2/5/8 cells and warm M=1/2/5 >=5%), so one temporary default-off opt-in
variant (`B70_QSA_SCORE_BLOCK`) was wired for the production-profile A/B.

### Same-binary production-profile A/B

Temporary default-off `B70_QSA_SCORE_BLOCK=1` selected the block-read twins
in `launch_qsa_score_128_decode_m1`/`launch_qsa_score_128_decode_scalar`; the
generic/tree scalar score and XMX prefill paths were unchanged. AOT G21 build
with the temporary flag: 19 images, 2,021 kernels (+3), 2 pre-existing
spilling, 62,336 B, 0 new spills; `verify-aot.sh` PASS. Same binary, 2x B580
TP=2, production profile (XeBit3 + int8 PLE, ctx 262144, q8_0 balanced, MTP4
adaptive, cvec layers 1 39), 60K prompt classes (agent 60,031 / prose 60,178
/ verbatim 60,184 tokens), 64 generated tokens, greedy and sampled
(T=1.0, top_p=0.95, top_k=20, seed 12345):

| 60K cell | flag 0 tok/s (runs/median) | flag 1 tok/s (runs/median) | delta | token md5 |
|---|---:|---:|---:|---|
| greedy agent | 155.1 / 152.0 (153.6) | 149.8 / 149.5 (149.7) | −2.5 % | `711335232a` |
| greedy prose | 149.5 / 151.5 (150.5) | 139.4 / 154.6 (147.0) | −2.3 % | `7ee9e65358` |
| greedy verbatim | 240.5 / 213.9 (227.2) | 236.5 / 232.5 (234.5) | +3.2 % | `780091acb3` |
| sampled agent | 124.6 | 116.8 | −6.3 % | `bd844d5376` |
| sampled prose | 136.3 | 131.4 | −3.6 % | `708814f8d1` |
| sampled verbatim | 200.1 | 202.1 | +1.0 % | `780091acb3` |

Acceptance and step counts are identical in every off/on cell; all greedy and
sampled token streams are md5-identical. The deltas are mixed-sign (agent and
prose greedy slower, verbatim greedy slightly faster, sampled agent/prose
slower), with no repeatable >=2% gain. Long-context prefill/TTFT at 261,045
tokens: feed time 96,910 ms (flag 0) vs 98,960 ms (flag 1); the prefill XMX
path is unchanged, and the 2.1% difference is clock/order drift. Lossless f16
parity (ctx 65536, 4K and 60K agent/prose/verbatim, 32 generated tokens): all
six token md5 pairs identical (4K agent `c40c5b66ef`, prose `9c3de8987a`,
verbatim `c992847908`; 60K agent `58f2648226`, prose `60e2813e54`, verbatim
`c992847908`), acceptance identical; decode deltas are mixed-sign and noisy
(4K +0.6% to +42%, 60K −6.6% to +24%), including regressions on agent/verbatim
cells, so no gain survives the natural/verbatim gate.

**Verdict: clean negative.** The QSA indexer scalar score row load is
vectorizable with exact 0-ULP identity and gives a repeatable 4-14% isolated
score-kernel gain, but that kernel is only a small part of a 60K/262K decode
step and the same-binary production A/B shows no repeatable >=2% decode/ITL or
prefill TTFT gain. The temporary flag is removed; the default/engine code is
unchanged (baseline AOT spill gate 19 images / 2,018 kernels / 2 spilling /
62,336 B), and the probe harness plus this evidence are retained. Host CPU
suite, Go tools `go test -race ./...` + `go vet ./...` and `git diff --check`
PASS.

## INT8 XMX sparse prefill attention for balanced q8_0 (#183, opt-in)

Part of epic #101 (H1). Opt-in `B70_QSA_ATTN_XMX_INT8=1` (default **off**)
selects `b70::qsa_int8_prefill::Kernel` for flat balanced `q8_0` prefill
attention on the production TP=2 rank-local geometry (`H=8, KV=1, kpool=4,
n_top_pool=512`). It is adapted from the public B70 optimization lab Wave-26P
header (`769bcbaa`, Unlicense): one work-group per (row, KV head), 4 threads
x 64 dims, raw `int8` K/V with q8_0 block scales, 16-bit hi/lo Q codes across
DPAS lanes against raw K, and `weight * v_sc` as chained signed-high /
unsigned-low 16-bit INT8 DPAS (negative `v_sc` exact) with hardware VNNI4 V
loads. It reads per-row `top_blocks` directly (no tile8 union builder), keeps
FP32 online softmax, and emits clean zeros for a query head holding NaN/Inf.
`QsaSparseAttn256XmxQ8V2Kernel<256>` remains the default q8_0 prefill kernel;
the INT8 path is excluded from lossless/f16, speed, tree, wide, q4v, decode,
MTP layer/verify and unsupported geometry, and falls back to V2/legacy.

### CPU reference and compile/ISA gates

`b70-engine/tests/qsa_int8_prefill_ref_cpu_test.cpp` models the INT8 DPAS math
against the current FP16-dequant QSA path at production geometry (`M=2001`,
`H=8`, `KV=1`, `kpool=4`, `n_top_pool=512`, q8_0 KV; scalar host reference, no
GPU/SYCL). All 10 cases pass:

| case | rel-L2 | max abs | notes |
|---|---:|---:|---|
| normal shared 60K (full M=2001) | 3.80e-4 | 2.23e-4 | shared top-k |
| normal random 60K (full M=2001) | 3.87e-4 | 1.74e-4 | random top-k |
| lognormal shared 60K | 1.06e-3 | 6.33e-2 | max ref 26.9 |
| 40x outlier shared/random 60K | 1.21e-3 / 8.82e-4 | 4.53e-1 / 3.16e-1 | max ref ~152 |
| negative `v_sc` / mixed signs | 3.83e-4 / 4.19e-4 | 1.06e-4 / 1.31e-4 | exact negative handling |
| dense/sparse boundary + all tails | 3.87e-4 | 1.14e-4 | M=64, pos0=2040 |
| masked/future invalid blocks | 3.89e-4 | 1.91e-4 | invalid top_blocks masked |
| Inf/NaN queries | — | — | finite output, poisoned heads exactly zero |

The CPU reference test is part of the static CI host-only suite. Compile-only
AOT G21 `.ze_info` on the standalone probe: `qsa_int8_prefill::Kernel` is
GRF=128, SIMD=1 (ESIMD internal width, see
[device-isa-audit.md](device-isa-audit.md)), SLM=4,096 B, DPAS yes, 0 B
spill / 0 B private / 0 B scratch. Source SLM/WG is 4 KiB vs V2's 55,040 B;
the 128-GRF/4-KiB footprint fits the 2-WG/core occupancy target (the kernel's
grid is 2,048 work-groups at M=2048). Full engine AOT G21 build:
`scripts/verify-aot.sh` PASS; spill gate 19 images / 2,019 kernels (+1 new
INT8 kernel) / 2 pre-existing spilling Fa2 kernels / 62,336 B / **0 new
spills** (baseline before this opt-in is 19 / 2,018 / 2 / 62,336 B).

### Isolated one-B580 microbenchmark and parity gate

`b70-engine/tests/qsa_int8_prefill_probe_gpu_test.cpp` (JIT, precise FP flags,
one B580, M=2048 prefill rows, TP=2 local H=8/KV=1, shared/random top-k)
compares INT8 directly against the production V2 kernel and full union+V2
path. Kernel-only event times / unprofiled full-path times in microseconds
(warm median of 8 iterations):

| pos0 | top-k | union blocks | V2 kernel | INT8 kernel | kernel x | V2 full | INT8 full | full x |
|---:|---|---:|---:|---:|---:|---:|---:|---:|
| 4K | shared | 512 | 3,451.3 | 1,751.1 | 1.971x | 3,481.2 | 1,750.9 | 1.988x |
| 4K | random | 1,025 | 8,037.0 | 1,463.8 | 5.491x | 8,084.7 | 1,459.4 | 5.540x |
| 60K | shared | 512 | 3,466.0 | 1,783.1 | 1.944x | 3,524.0 | 1,783.1 | 1.976x |
| 60K | random | 3,671 | 22,838.9 | 1,718.6 | 13.289x | 22,903.8 | 1,717.0 | 13.339x |
| 262K | shared | 512 | 3,466.6 | 1,805.2 | 1.920x | 3,689.2 | 1,800.8 | 2.049x |
| 262K | random | 3,998 | 26,336.4 | 2,457.0 | 10.719x | 26,563.2 | 2,455.5 | 10.818x |

All isolated gates pass: normal shared/random M=2048 rel-L2 3.73e-4 /
3.86e-4, negative `v_sc` and mixed signs 3.79e-4 / 4.14e-4, 40x outliers
1.22e-3 / 1.34e-3, dense/sparse boundary 3.71e-4, non-finite queries finite
with zeroed heads, existing f16 control deterministic/finite, repeats
bit-identical on every shape; INT8 kernel properties `local_mem=4096 B,
private=0, spill=0` and V2 `private=0, spill=0` (device: B580, 160 EUs,
128 KiB local memory).

### Same-binary production-profile A/B (2x B580 TP=2)

Binary: AOT G21 build with the temporary default-off
`B70_QSA_ATTN_XMX_INT8` flag. Profile: Qwen4-35B-A3B XeBit3 + int8 PLE,
TP=2, ctx 262144, `q8_0`, balanced, MTP4 adaptive (`tau 0.9`, `cum 0.10`,
`decay 0.95`), cvec layers `1 39`, same binary for both arms; env differs
only by `B70_QSA_ATTN_XMX_INT8=0/1`. `tools/mtp-depth-audit` deterministic
prompts (`agent`, `needle`, `verbatim`); greedy and sampled (`T=1.0, top-p
0.95, top-k 20, seed 12345`); feed time is TTFT prefill, `tok/s` is decode.

Greedy prefill and decode (first pass; reversed-order pass confirms 60K/262K):

| cell | prompt tok | prefill flag 0 -> 1 ms | prefill delta | prefill tok/s 0 -> 1 | decode tok/s 0 -> 1 | md5 0 / 1 |
|---|---:|---:|---:|---:|---:|---|
| agent 4K | 4,028 | 849.72 -> 807.05 | +5.0% | 4,740.4 -> 4,991.0 | 179.5 -> 202.9 | `0876a73bfa` / `e6bc386883` |
| agent 60K | 60,031 | 14,344.97 -> 11,513.26 | +19.7% | 4,184.8 -> 5,214.1 | 176.8 -> 182.0 | `711335232a` / `44c0395e61` |
| agent 262K | 261,045 | 70,804.32 -> 54,502.07 | +23.0% | 3,686.9 -> 4,789.6 | 159.3 -> 156.6 | `bd46242b46` / `fd0d866ed4` |
| needle 60K | 60,223 | 14,358.40 -> 11,560.65 | +19.5% | 4,194.3 -> 5,209.3 | 147.4 -> 171.8 | `8b20349478` / `8b20349478` |
| needle 262K | 261,221 | 69,239.04 -> 54,222.98 | +21.7% | 3,772.7 -> 4,817.5 | 132.0 -> 132.7 | `8b20349478` / `8b20349478` |

Reversed-order greedy agent pass: 60K 14,339.48 -> 11,491.24 ms (**+19.9%**),
262K 70,850.89 -> 54,504.63 ms (**+23.1%**). Needle retrieval stayed
`quality_match_pct=100.0` in both arms at 60K/262K; 4K needle was also 100%.
Verbatim 60K: 14,371.28 -> 11,528.00 ms (+19.7%), `quality_match_pct=51.2`
in both arms with identical md5 `780091acb3`. Sampled agent prefill: 4K
846.36 -> 808.16 ms (+4.5%), 60K 14,358.52 -> 11,612.87 ms (+19.1%), 262K
70,734.64 -> 54,489.84 ms (+23.0%); sampled decode tok/s 145.8 -> 159.8 /
143.9 -> 142.2 / 127.1 -> 140.7 (mixed, acceptance-driven). Decode/ITL is not
a kernel change: per-step decode ms/step at 262K greedy was 14.41 -> 13.63 ms
(first) and 13.67 -> 13.27 ms (reversed); per-token ITL tracks MTP
acceptance on the changed token stream (mixed within ±4.5%).

### Quality, determinism, lossless control and vision gates

- **Strict JSON** (`tools/json-schema-gate`, same binary, flag 0/1): PASS in
  both arms; all 3 tool schemas complete with identical JSON text, unmasked
  3/3 md5 identical (`fe6181945d…`, `82a42839ce…`, `7aeb13a129…`), constrained
  decode ratio 1.05x/1.06x (gate <1.25x).
- **PPL/KL** (`--ppl-file`, public `docs/qsa-decode-pipeline.md` corpus,
  15,233 tokens, prefill 4,096 sparse positions, 512 scored rows, ctx 8192,
  q8_0 balanced, MTP0): PPL 5.8173 -> 5.7870; NLL delta -0.005211; PPL point
  -0.5197%, upper95 +0.3712%; mean KL 0.003649, max KL 0.214767; top-1
  492/512 (96.094%). A 64-row sparse-position run gave point -0.945%, upper95
  +1.765%, mean KL 0.006687, top-1 63/64.
- **Agent-quality fixtures**: deterministic math, Go-code and tool-JSON tasks
  pass identically in both arms; vision fixture (64x64 solid-red RGB, native
  Qwen4 `mmproj-F16` encoder on the vision card) encoded in 0.032/0.033 s and
  both arms answered `red`.
- **Finite/NaN guards**: isolated GPU gate returns force-finite/zero output
  for Inf/NaN query heads; production A/B produced only finite outputs. CPU
  reference covers masked/future rows, negative `v_sc` and 40x outlier scales.
- **Determinism**: repeated same-binary flag=1 process on 4K agent greedy
  reproduced md5 `e6bc386883`, steps=18, accept 18/26 (identical). Lossless
  f16 control (`--mode lossless --kv f16 --mtp 0`, ctx 8192, 4K agent):
  token md5 `c40c5b66ef` identical for flag 0 and flag 1; lossless/path is
  excluded by mode, KV codec, tree/wide checks and fallback.

**Verdict: keep as default-off opt-in.** The opt-in lives behind
`B70_QSA_ATTN_XMX_INT8=1` (default off; balanced flat q8_0 prefill only, V2
remains default). It clears the isolated kernel/occupancy gates (1.92-1.97x
shared, 5.5-13.3x random, GRF=128, 4 KiB SLM, 0 spill/private/scratch), the
same-binary prefill/TTFT gate (+19.5-23.1% at 60K/262K, +4.5-5.5% at 4K,
repeatable in reversed order), and the JSON/needle/PPL/agent/vision/
determinism/lossless gates. Production configs, defaults, units and dist are
unchanged.

## TP prefill row-shard staging profile and pinned-staging probe (clean negative)

Fresh `B70_PROF=1` on the production profile (4K/60K/262K `agent` prompts)
shows the TP row-shard `qsa_idx_gather` host bucket at 43.458 ms/step
(23.7 calls/step) at 60K and 95.724 ms/step (36.3 calls/step) at 262K; 4K
is below the 6144-block shard threshold. Most of that bucket is blocked wait
for the preceding top-k kernel and the peer barrier.

A temporary default-off per-rank pinned host staging prototype
(`sycl::malloc_host`, peer CPU slice copy between barriers, non-blocking H2D)
was bit-exact on all cells (identical token md5) and improved production
prefill/TTFT by **+0.94%** at 60K and **+1.87%** at 262K (AOT G21 spill gate
unchanged, 0 new spills, host CPU/Go tests pass), below the ≥2% keep gate.
The prototype was removed; no flag ships. Full profile/A/B tables and reopen
criteria are in [benches.md](benches.md#tp-prefill-qsa-row-shard-host-staging-profile--pinned-staging-probe--clean-negative).
