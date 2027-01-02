---
type: reference
status: current
subject: engine
---

# Quality modes (`--mode lossless|balanced|speed`)

`arc-engine` trades arithmetic for speed through one mode switch. `lossless`
never quantizes TP partial sums: on TP > 1 it runs the exact FP32 allreduce on
both decode and prefill, rather than the Q16_64/Q12_64 D2H transports used by
the faster modes.

## Contract

| mode | KV | TP decode allreduce | TP prefill allreduce | Levers | Output guarantee |
|---|---|---|---|---|---|
| `lossless` (default) | `f16` | `f32` | `f32` (`B70_TP_PREFILL_Q16` forced `0`) | every expert, exact greedy acceptance | exact FP32 arithmetic; `--mtp 0` == `--mtp N` == DFlash-2; matches the exact-FP32 reference path |
| `balanced` | `q8_0` | `auto` (`f32`) | `Q16_64` (`q16=1`, D2H+H2D) | ESIMD `hc_up` prefill | near-lossless, not bit-exact |
| `speed` | `q8_0` | `auto` (`f32`) | `Q12_64` (`q16=3`, D2H + FP32 H2D) | balanced + MoE top-k pruning + relaxed acceptance | lossy by design |

- An explicit `--kv q8_0` cannot run `lossless` (the CLI reports it as
  balanced). The opt-in long-context `--kv q4v` (K q8_0 + V block-32 4-bit)
  is likewise mapped to `balanced` and is documented in
  [docs/ctx-memory.md](ctx-memory.md). An explicit `--decode-wire bf16` is refused with `lossless`.
- `B70_TP_PREFILL_Q16=-1|0|1|2|3` (`-1` auto, `0` FP32, `1` Q16 D2H+H2D,
  `2` Q16 D2H+FP32 H2D, `3` Q12_64 D2H+FP32 H2D) is honoured in `balanced` and
  `speed`. In `lossless` the transport always resolves to `0` regardless of an
  explicit non-zero env (a warning is printed) so an environment override
  cannot make the mode lossy.
- On TP > 1 the descriptor printed by `quality_desc()` / `@@READY` / logs is
  `mode=lossless prefill=fp32 wire=f32`; `balanced`/`speed` keep `mode=...`
  plus `topk=`/`delta=` in speed.

## Scope of exactness

`lossless` removes the Q16_64/Q12_64 allreduce quantization on both TP
transports. The pipeline still segments prefill into micro-batches
(`B70_TP_PIPE_MB_CAP`, default 512) and all ranks use the same schedule for
base, MTP and DFlash-2, so their greedy token streams match bit-for-bit. A
non-pipelined flat run (`B70_TP_PIPELINED_PREFILL=0`, 256-row chunks) uses a
different segmentation; on short/repeating fixtures its tokens match, while a
long natural prompt can diverge on batch-size-sensitive low-order arithmetic
even with FP32 allreduce. Compare exactness against the exact-FP32 reference
(`parity-lossless.sh`); use `--strict-flat` if a specific fixture must also
match the non-pipelined 256-row path.

## Arithmetic invariance contract

The same binary, flags, environment, prompt and greedy decoder always repeat
the same token stream. Where the contract claims invariance, a second slot, a
wide batch or a different prefill segmentation must leave a request's greedy
tokens unchanged. `tools/invariance-matrix` runs the deterministic matrix for
those axes in both quality profiles:

```sh
cd tools
go run ./invariance-matrix -bin ../build/arc-engine \
  -model /path/Qwen4-35B-A3B.gguf -out ../build/invariance-matrix
```

Profiles are `lossless-f16` (`--mode lossless --kv f16`) and `q8_0`
(`--mode balanced --kv q8_0`). The tool strips inherited `B70_*` variables so
every cell is reproducible; pass `-env KEY=VALUE` to exercise an opt-in flag.
Each case is compared with the single-slot, `--mtp 0` baseline of the same
profile and fixture. `-only` selects a subset of cases; `-strict` turns
reported differences into failures, which is the gate for a future consistency
fix.

| axis | case | lossless f16 | q8_0 |
|---|---|---|---|
| determinism | same config repeated (`short`, `nat`) | guaranteed | guaranteed |
| slot count, one prefill chunk | `--slots 1` vs `--slots 4`, `short` | guaranteed | reported |
| prefill rows, short prompt | `B70_PREFILL_CHUNK` 1 / 4 / 16 vs default | guaranteed | reported |
| verify batch | `--mtp 0` vs `--mtp 2`, `short` | guaranteed | reported |
| wide batch row parity | `--wide-bench` B=1 / 4 / 8 slot 0 and all-slot `WIDE_PARITY`, `short` | guaranteed | reported |
| multi-chunk prefill | `B70_PREFILL_CHUNK` 64 / 128, flat 256 rows, `--slots 4`, `nat` | reported | reported |

A guaranteed cell must match; a failure is a regression. A reported cell is
recorded with its first differing token but equality is not promised, so a
change that makes it match is allowed (and can be gated with `-strict`). The
measured table is in [docs/benches.md](benches.md).

Not guaranteed:

- **q8_0 across batch or slot count.** q8_0 KV is explicitly non-batch-invariant
  on prompt-sensitive inputs. Determinism per configuration is guaranteed, but
  MTP/DFlash verify rows, wide batches above one slot and multi-chunk
  re-segmentation can produce a different greedy stream. The matrix observes
  this on `wide-b4` (slot 3 diverges) and `wide-b8` (slot 4 diverges at the first
  token); single-row cases and the short MTP fixture happen to agree.
- **multi-chunk prefill re-segmentation, even in lossless f16.** Changing the
  prefill schedule (smaller `B70_PREFILL_CHUNK`, disabling the TP pipeline, or
  `--slots 4`, which disables the pipeline) changes batch-size-sensitive
  low-order arithmetic on a longer natural prompt. On the `nat` fixture every
  64/128-row or flat 256-row split diverges from the default 512-row pipeline
  (first difference between tokens 47 and 50). Token exactness is guaranteed for
  the same schedule and for the short single-chunk cases above, not across
  arbitrary segmentation; use `--strict-flat` in `parity-lossless.sh` only for a
  fixture that is known to match the flat schedule.
- **opt-in WY GDN recurrence (`B70_GDN_WY_XMX=1`).** It is a different BF16
  chunked recurrence rather than the exact sequential order; it is not part of
  the lossless exactness guarantee. Cover it with `-env B70_GDN_WY_XMX=1`.
- **opt-in `B70_GDN_PREFILL_BT32=1`.** Default **off**; balanced flat `q8_0`
  prefill GDN only (`M=32..4096`, no snapshots, ring/DC, tree, wide or MTP
  verify). It replaces the balanced WY XMX prep+recur pair with one
  single-launch BT=32 FP16 XMX kernel per v-head (`shared/gdn_prefill_fast.hpp`,
  128 GRF, 121,856 B SLM, zero global scratch, 0 spill/private/scratch).
  Lossless/f16, speed, tree, wide, snapshots, decode and MTP verify fall back
  to the unchanged paths. Isolated B580 M=512/1024/1839/2048: 2.74-3.10x
  faster than production WY XMX; rel-L2 3.5-4.6e-4 vs FP32 sequential (WY
  reference 4.6-4.8e-3); exact GDN control unchanged and deterministic.
  Same-binary production A/B (2x B580 TP=2, XeBit3 + int8 PLE, ctx 262144,
  q8_0 balanced, MTP4 adaptive): greedy prefill/TTFT +4.4-5.1% at 4K/60K/260K,
  reversed order +3.1-4.5%, sampled +3.6-5.6%; strict JSON PASS with identical
  md5, needle 100% both arms, PPL point -0.46% (upper95 +0.55%, mean KL
  0.0049), lossless f16 md5 identical. See
  [benches.md](benches.md#single-launch-bt32-gdn-prefill-b70_gdn_prefill_bt32-189-opt-in).
- **opt-in `--wide-chunk-prefill`.** Dense wide multi-token chunked prefill
  (#127) keeps the short-fixture wide parity gate exact in lossless f16 (both
  slots, identical token stream) and leaves one-token `W`/single-slot off paths
  unchanged. Longer-prompt multi-token chunking is a different prefill
  segmentation and stays reported-only like multi-chunk prefill; it never
  enables sparse QSA and q8_0/q4v wide batching remains non-guaranteed/lossy.
  See [docs/wide-chunk-prefill.md](wide-chunk-prefill.md).
- **opt-in `--wide-prefix-snapshots`.** Per-slot dense wide prefix snapshots
  (#129) keep the lossless f16 parity target: restored prefix continuation
  matches cold wide prefill token-for-token for each slot, including after slot
  reuse/overwrite, and cross-slot/corrupt/geometry-mismatched snapshots are
  rejected before device state is touched. The payload contract also records
  q8_0 scales and q4v sinks where present, but q8_0 wide batching stays
  non-guaranteed and q4v stays opt-in/lossy; wide mode remains dense-only.
  See [docs/wide-prefix-snapshot.md](wide-prefix-snapshot.md).
- **opt-in `B70_QSA_ATTN_XMX_INT8=1`.** Default **off**; balanced flat `q8_0`
  prefill attention only (TP=2 local geometry `H=8/KV=1`, `kpool=4`,
  `n_top_pool=512`). It replaces FP16-dequant QSA attention with an INT8 DPAS
  kernel (16-bit Q hi/lo codes, chained s8/u8 PV weights with exact negative
  `v_sc`, 128 GRF, 4 KiB SLM, 0 spill/private/scratch). Lossless/f16, speed,
  tree, wide, q4v, decode, MTP layer/verify and unsupported shapes fall back to
  the unchanged paths. Validated evidence: isolated 1.92-1.97x shared /
  5.5-13.3x random kernel; same-binary production A/B 60K/262K prefill
  +19.5-23.1% (reversed-order repeat +19.9/+23.1%), 4K +4.5-5.5%; strict JSON
  PASS with identical md5; needle 60K/262K 100% recall; sparse PPL 512 rows
  5.8173 -> 5.7870 (point -0.52%, upper95 +0.37%, mean KL 0.00365, top-1
  96.1%); lossless f16 md5 `c40c5b66ef` identical; vision fixture answers
  `red` in both arms. See
  [qsa-decode-pipeline.md](qsa-decode-pipeline.md#int8-xmx-sparse-prefill-attention-for-balanced-q8_0-183-opt-in).
- **rejected probe: INT8 Xn / FP32-residual HC prefill (`#191`).** A
  Wave-26O-style chain that keeps the FP32 residual but quantizes normalized
  `Xn` (s8, 128-col groups) and `SiLU(lo)` (s8, 64-col groups) to INT8 XMX
  DPAS was evaluated behind a temporary balanced flat-prefill opt-in over
  `B70_HC_TRAFFIC=1`, then removed. It was finite/deterministic, 0-spill
  (GRF 128, SLM <= 101,376 B), +24.42 % in the isolated B580 chain and
  +4.64-5.26 % production prefill feed at 4K/60K/260K, but ~1 % HC activation
  rel-L2 (30-60x the FP16 P-plane error) failed the near-lossless PPL/KL gate
  (point +0.71 %, upper95 +2.01 %, mean KL 0.00834, top-1 92.6 %) and changed
  greedy agent token streams; needle stayed 100 %. No flag or kernel change
  ships; see [hc-chain.md](hc-chain.md).
- **rejected probe: dense XeBit4 W8A8 prefill (`#182`).** A per-row int8
  activation quant + INT8 DPAS dense XeBit4 probe (`shared/xe2_xebit4_dense_int8.hpp`,
  `b70-engine/tests/xebit4_dense_int8_probe_gpu_test.cpp`) was evaluated behind
  a temporary default-off balanced flat-prefill switch and removed. Isolated
  GDN QKV+gate `M=64/128/512` projection gain was +20.4-27.7 % including quant
  (0-spill, 128 GRF, 4 KiB SLM), but rel-L2 vs exact XMX was ~0.83 %. The
  same-binary production A/B gave 60K +2.3-2.5 % and 4K pooled +1.05 % (agent
  4K -0.6 %), with PPL point +0.132 %, upper95 +1.212 %, mean KL 0.006239,
  top-1 93.945 % and divergent greedy agent streams (needle 100 %). The 4K
  performance and PPL/KL/greedy gates were not met; no flag or kernel change
  ships. See [benches.md](benches.md#dense-xebit4-int8-xmx-prefill-probe--clean-negative-182).
- **opt-in `--kv q4v`.** The V cache is block-32 4-bit with revision 1 (K stays
  q8_0; V is rotated with orthonormal FWHT-256 before quantisation and the
  attention output is un-rotated; exact BF16 attention sinks are kept for
  positions 0..3 per layer). KV row layout and VMM geometry are unchanged, old
  q4v base snapshots fail closed via the revision tag, and output is not promised
  identical to `q8_0` in general. A long-context quality gate (Wikitext-2 raw
  test split, cached positions) measured mean KL improvement over old q4v on all
  tiers; the 4K tier (4096 scored rows, positions >= 2048) passed the suggested
  PPL point/upper gates (`-0.14 %` point, `+0.60 %` upper95, mean KL `0.0156`),
  while the 60K/190K small-sample tiers (256 rows) stayed near zero point
  (`+0.24 %` / `-0.25 %`) with wider confidence bounds (`+2.48 %` / `+2.98 %`
  upper95). `q4v` therefore remains opt-in/experimental; see
  [docs/ctx-memory.md](ctx-memory.md) and [docs/benches.md](benches.md) for the
  full table, perf/VRAM results and the failed long-tier upper bounds. The
  sparse-attention XMX flags (`B70_QSA_ATTN_XMX`, `_V2`,
  `B70_QSA_ATTN_DECODE_XMX`/`_PIPE`) also apply to q4v; `--kv q4`/`q4_0` are
  rejected.

## Cost

Exact FP32 TP prefill allreduce replaces the Q16_64 D2H+H2D transport that
`lossless` auto-selected before (`balanced` still uses Q16_64). E11
measured 883 vs 888 tok/s prefill at 766 prompt tokens (2 cards, ctx 4096,
`UD-IQ4_XS`), about **0.2 %**. Decode is unchanged (the decode wire was already
`f32` in lossless).

Measured on the prod XeBit3 model (2 cards, f16 KV, `--mtp 0`, 3 runs, median;
new `lossless` q16=0 vs the previous binary's lossless q16=2):

| prompt | tokens | prefill old → new (tok/s) | prefill delta | decode old → new (tok/s) |
|---|---:|---:|---:|---:|
| 4K | 6 342 | 3 214.1 → 3 162.0 | **−1.62 %** | 105.9 → 105.8 |
| 32K | 39 224 | 2 747.0 → 2 725.2 | **−0.79 %** | 99.9 → 99.9 |
| 128K | 153 549 | 1 923.5 → 1 914.5 | **−0.47 %** | 83.1 → 83.5 |

The XeBit3 prefill is ~3× faster than the E11 `UD-IQ4_XS` run, so the fixed
FP32 D2H share is larger in relative terms; the previous binary with an
explicit `B70_TP_PREFILL_Q16=0` reproduces the new speed at 4K (3 163.5 tok/s),
confirming the delta is only the prefill transport.

## Verification

- Host CPU: `shared/test_shared_cpu.cpp` checks `prefill_q16_mode_for()`:
  lossless resolves to `0` for every request, balanced/speed keep auto and
  explicit values.
- Engine parity (GPU, 3 fixtures): `b70-engine/scripts/parity-lossless.sh`
  compares `--mode lossless` (default env, hostile non-zero
  `B70_TP_PREFILL_Q16`, MTP 1/2 and DFlash-2) against the explicit exact-FP32
  reference and requires identical `TOKENS`; the non-pipelined flat path is
  reported alongside. Verified on rep/nat/short: lossless == exact-FP32 ==
  MTP1 == MTP2 == DFlash-2 in every fixture; the non-pipelined 256-row flat
  path also matches rep/short and differs on nat 1695 (schedule, not Q16).
