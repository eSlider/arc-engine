# GDN fusion (`B70_GDN_FUSION` prefill, `B70_GDN_FUSED` decode/verify)

Two independent GDN flags:

- `B70_GDN_FUSION` (default off, prefill beta/alpha K-split; described first
  below). It remains off after the quality rollback and is unrelated to the
  decode/verify step below.
- `B70_GDN_FUSED` (default off, single-launch decode/verify/wide GDN step;
  described in "Single-launch decode/verify step" at the end).
- `B70_GDN_PREFILL_BT32` (default off, single-launch BT=32 balanced flat
  prefill; probe and A/B evidence in [docs/benches.md](benches.md#single-launch-bt32-gdn-prefill-b70_gdn_prefill_bt32-189-opt-in)).

## Prefill beta/alpha fusion (`B70_GDN_FUSION`)

Flag default off. Prefill only (`M >= 33`, Q8_0_P `w_ba`, fused `wqkv_z` model).
Decode M=1, verify M<=8 and small prefill (`M < 32`) are untouched.

## What changed

- `EsimdGdnBetaAlphaQ8PFusedKernel` (`shared/xe2_gemv.hpp`) reads FP32 `d_cur` directly
  and builds the exact two-part BF16 split in registers (same `bf16_split2` rounding as
  `launch_xmx_split_x<2>`), removing the `[M,K]` split scratch write+read and one launch.
- K is split across `B70_GDN_BA_KSPLIT` (default 8; slices 8 blocks, contiguous 32-K blocks)
  so the narrow `N=2*hv_local=32` GEMM gets enough workgroups to saturate memory bandwidth.
  The epilogue `launch_gdn_beta_alpha_ksplit_reduce` sums the K-split partials in launch
  order and applies sigmoid(beta) / softplus(alpha+dt)*ssm_a in one kernel, replacing the
  old `split_x + ESIMD GEMM + beta_g_merged` three-launch sequence.
- Only FP32 partial-summation rounding changes (~2e-7 rel vs the single-accumulator baseline).

## Measured (AOT G21, 2xB580 TP=2, all 14 prod flags)

Prompts 4K=6342, 60K=89525, MTP=0, `B70_PROF=1`; per rank 0.

| phase | 4K base | 4K fusion | 60K base | 60K fusion |
|---|---:|---:|---:|---:|
| gdn_beta_alpha ms/step | 4.998 | **2.269 (-54.6 %)** | 6.327 | **2.915 (-53.9 %)** |
| GDN bucket ms/step | 53.557 | **50.686 (-5.4 %)** | 67.966 | **64.434 (-5.2 %)** |
| gpu_busy ms/step | 311.452 | 308.783 (-0.9 %) | 489.484 | 486.222 (-0.7 %) |
| GDN launches/step | 975.0 | 877.5 | 1193.1 | 1073.7 |
| total launches/step | 4903.2 | 4805.8 | 6081.2 | 5961.9 |
| profile wall ms/step | 420.100 | 428.438 (tp_sync noise) | 614.551 | 614.333 |

Profile wall is dominated by noisy `tp_sync`; unprofiled prefill 7637 tokens (3 runs):
base 4910.4 tok/s median (4892.0/4910.4/4913.2) -> fusion **4953.7 tok/s**
(4947.2/4954.5/4953.7), **+0.88 %**.

## Quality

- PPL 1.6736 -> 1.6716 (Δ -0.12 %, limit 0.3 %).
- Needle 60K/190K 3/3; 60K prefill 4211.8 -> 4233.9 tok/s.
- Short (MTP0) and verify (MTP4) md5 base == fusion; decode MTP0 tok/s unchanged
  (107.0 vs 107.2), md5 `fba77352…` identical.
- Greedy 4339 prompt agreement 2/65 (3.08 %), same low-precision-prefill class as WY 4.62 %.
- GPU unit (`b70-engine/tests/gdn_wy_xmx_gpu_test.cpp`) K-split vs base rel ~2e-7;
  CPU host mirror (`shared/test_shared_cpu.cpp`) rel < 1e-5.
- AOT spill gate: 3 pre-existing spills 63488 B, new kernels 0 B, 128 GRF.

## Quality rollback (2026-12-15)

`B70_GDN_FUSION` kept default off and removed from the prod unit.

- Agent-quality gate (18 flags, 2 deterministic rounds): **1/3** with
  `B70_GDN_FUSION=1` + `B70_GDN_WY_XMX=1` (t3 `ChunkSum(nil,3)=[0]`) vs
  **2/3** base; disabling either `B70_GDN_FUSION` or `B70_GDN_WY_XMX`
  restores stable **2/3**.
- Speed cost of disabling: prefill 60K tok/s **−0.89 %** (wall +0.90 %),
  4K ~−0.66 %; decode path unchanged (prefill-only flag).
- Standalone quality numbers above remain valid (PPL −0.12 %, greedy 2/65),
  but do not override the combined W3A8 regression.
- Prod unit now has **17 flags** without `B70_GDN_FUSION`; `B70_GDN_WY_XMX=1`
  stays enabled. Re-enable only after agent-quality revalidation.

## Rejected: conv1d fused into WY prep

Tried `GdnWyPrepC64XmxKernel<true>` fusing Conv1d+SiLU+L2norm into WY prep
(port of xe-serve `qwen4_gdn_conv_wy_prep_c64`). Bit-exact/near-exact GPU parity
(4 ULP diffs in a few entries), but on 60K `gdn_conv1d + gdn_step` went
28.90 -> 29.49 ms/step (+0.6 ms): fewer workgroups and scalar BF16 writes in the
prep WG lost more than the eliminated Q/K/V round-trip saved. Removed.

## Single-launch decode/verify step (`B70_GDN_FUSED`)

Opt-in flag, default off (`B70_GDN_FUSED=1` enables it). Ported from the public
b70-optimization-lab Wave-8X `xe2_gdn_fused.hpp` (Unlicense) to this snapshot's
XeBit3/q4v layout without changing the GDN weight formats: every GDN operation
in this path is BF16/FP32-independent and operates on the model's float
activation buffers.

`shared/xe2_gdn_fused.hpp` fuses, for one GDN layer, the non-wide chain

- `Conv1dSiluL2NormSplitKernel` (conv1d, SiLU, conv-window shift, two-level
  per-head L2 norm of Q/K, Q/K/V split, ring/conv-state ownership), plus
- `GdnStepNormSigQwen4Kernel` (Q/K/V in SLM, delta-rule recurrence, gated RMSNorm,
  sigmoid output gate, optional XeBit4 signed FWHT for M <= 8), or the
  sequential recurrence + `launch_gated_rmsnorm_sigmoid_strided` for M = 9..15,

into one kernel launch per layer for M = 1..15. It covers decode M=1, MTP ring
verify, DC-GDN chain/replay, DDTree verify (`TREE = true`, state save/restore
slots, conv ring, final-only SSM slab) and the wide continuous-batching chain
(per-slot conv/SSM state, `pos == 0` fresh slots, B = 1..64). The fused wide
step replaces the wide conv + two per-head L2 norms + wide recurrence + gated
norm chain and uses its own single-sub-group L2 reduction order.

Design points:

- One work-group per local V head (S/2 sub-groups of 16, two state rows per
  sub-group). Q/K/V, raw Q/K conv inputs, decay/beta, norm weights, FWHT signs
  and sigmoid(z) stay in SLM; Q/K conv state is written once per K head by the
  last of its `readers_per_k` local V-head work-groups via device arrival
  counters (zero between launches, reset on graph reset). One-reader geometries
  need no counters.
- The arithmetic order is the chain's own: conv taps
  `((s0*w0 + s1*w1) + s2*w2) + cur*w3`, SiLU `y / (1 + exp(-y))`, the conv
  kernel's two-level L2 reduction, the recurrence's per-lane dot accumulation
  and sub-group reductions, the gated RMSNorm + sigmoid + signed FWHT. Output,
  SSM state, conv state, replay rows and DDTree slots are bit-identical
  (0 ULP) to the unfused chain on the GPU parity gate.
- Tensor-parallel head geometry is checked once at init (`Plan::make`). If a
  rank has no uniform readers-per-K-head mapping (e.g. grouped TP without Q/K
  sharding), the launcher returns false and the legacy chain runs. The fused
  path is not used for M >= 16 chunked prefill, nor for the XeBit4 FWHT fp16
  prefill operand (`gdn_xe_fuse_prf`); those keep the existing chain.
- Arrival counters are allocated only when `B70_GDN_FUSED=1`, zeroed at init
  and again on `reset()`. No default, production config, unit or dist file is
  changed by this flag.

Parity/gates:

- GPU gate `b70-engine/tests/gdn_fused_gpu_test.cpp` (adapted from the upstream
  Wave-8X device gate): 494/494 cases, `total_mismatch=0`, `max_ulp=0`,
  self-checks ok. Cases cover M = 1..16, plain/ring/DC-GDN/DDTree, XeBit4 FWHT
  signs on/off, TP = 1/2/4 grouped/tiled geometries, S = 128/64, one-reader
  layouts, replay rows, wide B = 1..64 with fresh/reused/restarted slots, plus
  out-of-order queue rejection and repeated-run determinism. Build with the
  engine's precise FP flags (`-fp-model=precise -ffp-contract=off
  -foffload-fp32-prec-div -foffload-fp32-prec-sqrt`) or the chain/fused
  comparison is not meaningful.
- CPU host suite `shared/test_shared_cpu.cpp` covers the head plan (TP 1/2/4,
  grouped/tiled, one-reader, overflow-safe head math, rejection of degenerate
  geometry), launch argument checks (rows, buffers, counters, strides, rings,
  FWHT sign range, wide batch), and `check_tree_plan` over all 625 DFS
  pre-order trees of 2..8 nodes plus single-field corruptions.
- AOT G21 build and spill gate: the six fused kernels add 0 B spill; the
  pre-existing Fa2/QSA spill images are unchanged (see `docs/benches.md`).
- End-to-end parity: greedy md5 on 4K/412K/393K fixtures is identical between
  the legacy chain and `B70_GDN_FUSED=1`; the warm-state determinism gate
  passes with the flag enabled (repeat, A->B->A, checkpoint/base restore,
  adaptive MTP vs MTP0, wide-slot reuse).

## Evaluation: opt-in FP16 recurrent-state storage (#149, clean negative)

Part of epic #101 (H3). Evaluated deterministic IEEE FP16 (round-to-nearest-
even) storage for the GDN SSM state against the production FP32 state. The
device-side capability is isolated in `shared/xe2_gdn_fused.hpp` as the
template state type plus `launch_step_f16` / `launch_wide_f16` /
`launch_step_tree_f16`; the reproducible harness is
`b70-engine/tests/gdn_f16_state_gpu_test.cpp`. No engine flag, production
default, prefill kernel, snapshot layout or configuration was changed.

Conclusion: **clean negative**. FP16 state is measurably lossy on the balanced
production profile (PPL +0.91 %, above the 0.3 % gate class used for GDN
changes), and same-binary production A/B decode does not show a repeatable
>= 1 % gain across greedy/sampled cells. The isolated kernel and host state
copy/CRC savings are real but do not justify the lossy quality trade-off and
the half-stride development across prefill, MTP/DC-GDN, wide and snapshot
paths.

### Isolated kernel microbenchmark (2x Arc B580, TP=2 geometry)

Production TP=2 geometry (`S=128`, `H_k=8`, `H_v=16`, 30 recurrent layers),
same-binary JIT harness, ABBA order, 150 iterations; both cards agree:

| geometry / call | FP32 state ms/step | FP16 state ms/step | saved ms | speedup |
|---|---:|---:|---:|---:|
| M=1 decode (grouped) | 0.2614 / 0.2615 | 0.1646 / 0.1664 | 0.0967 / 0.0951 | 1.588x / 1.571x |
| M=1 decode (tiled) | 0.2617 / 0.2617 | 0.1679 / 0.1679 | 0.0938 / 0.0938 | 1.559x / 1.559x |
| M=5 MTP verify, 5-slab ring (grouped) | 0.6540 / 0.6518 | 0.5898 / 0.5896 | 0.0642 / 0.0622 | 1.109x / 1.105x |
| M=5 MTP verify, 5-slab ring (tiled) | 0.6515 / 0.6454 | 0.5856 / 0.5862 | 0.0659 / 0.0592 | 1.113x / 1.101x |

Quality over 64 successive steps at T=64 (same inputs/weights; initial state
rounded deterministically to FP16), both cards identical:

| geometry | output max abs | output rel-L2 | output cos | state max abs | state rel-L2 | state cos | NaN/Inf | repeat mismatch |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| grouped | 0.000567 | 0.000085 | 1.00000000 | 0.000484 | 0.000218 | 0.99999998 | 0 | 0 |
| tiled | 0.000651 | 0.000083 | 1.00000000 | 0.000623 | 0.000245 | 0.99999997 | 0 | 0 |

State and snapshot accounting (one rank = 30 layers x 16 V heads x 128 x 128 =
7,864,320 elements):

| quantity | FP32 | FP16 | reduction |
|---|---:|---:|---:|
| SSM slab per rank | 31,457,280 B (30 MiB) | 15,728,640 B (15 MiB) | 50.0 % |
| SSM slab two ranks | 62,914,560 B (60 MiB) | 31,457,280 B (30 MiB) | 50.0 % |
| host memcpy + FNV32 proxy, per rank | 26.29 / 26.22 ms | 13.18 / 13.16 ms | 49.8 % |
| checkpoint running state (`--ckpt-slots 4` layout) | 66,552,832 B (SSM 60.0 MiB) | ~36,552,832 B projected (SSM 30.0 MiB) | ~45 % |

The memcpy/FNV32 row is a host-side proxy for snapshot copy/CRC time on one
rank, not a production snapshot path measurement; no snapshot format or CRC
code was changed in this slice.

### Production-profile same-binary A/B

2x Arc B580, Qwen4 XeBit3, TP=2, ctx 262144, q8_0, balanced, production env
(all flags, cvec, MTP4 adaptive tau 0.9 / cum 0.10, slots=1), direct
`--serve` protocol with the same binary; two engine processes per arm in
opposite order. Prompt classes: 4K = 6,442 tokens; 60K = 66,757 tokens.
Generated tokens differ between arms (lossy state changes the continuation),
so acceptance and per-step mixtures are not identical.

| cell | run 1 base -> FP16 tok/s | run 2 FP16 -> base tok/s | mean base | mean FP16 | mean delta |
|---|---:|---:|---:|---:|---:|
| 4K greedy (192 gen) | 194.66 -> 189.38 | 187.92 -> 196.06 | 191.29 | 192.72 | +0.75 % |
| 4K sampled (192 gen) | 149.31 -> 140.89 | 149.14 -> 139.92 | 149.23 | 140.41 | -5.91 % |
| 60K greedy (128 gen) | 138.44 -> 161.80 | 151.08 -> 167.45 | 144.76 | 164.63 | +13.73 % |
| 60K sampled (128 gen) | 127.73 -> 122.74 | 134.14 -> 130.24 | 130.94 | 126.49 | -3.40 % |

The 60K greedy difference is not a GDN-kernel effect: the isolated kernel can
save at most 0.096 ms/step while 60K greedy per-step wall moved 13.02 -> 12.17
and 11.93 -> 11.76 ms with different accepted token streams (71 vs 65 MTP
steps). No cell shows a repeatable >= 1 % decode gain across modes and orders.

### Quality gates

- PPL/KL (teacher-forced M=1 over a public docs-derived English corpus,
  256 prefill + 256 scored tokens, prod flags): base NLL 2.798368 / PPL
  16.4178; FP16 NLL 2.807466 / PPL 16.5679; PPL point delta **+0.9139 %**
  (95 % upper +2.8243 %), mean KL 0.006694, max KL 0.069064, top-1 agreement
  242/256 = 94.531 %. This exceeds the 0.3 % PPL gate class used for prior GDN
  changes.
- Needle 60K/190K prompts (66,837 / 193,913 tokens, three facts): both arms
  recalled 3/3 facts (7419, 2863, 9052); generated token md5 differs as
  expected from the state rounding.
- Long-copy, tool-call and agent-quality fixtures were not available in the
  repository and were not run.
- Determinism: repeated FP16 runs are bit-identical (0 mismatches); no NaN/Inf.

Decision: do not ship a production `B70_GDN_STATE_F16` flag or snapshot-format
tag in this slice. The kernel FP16 template and microbenchmark remain as a
public, default-unused evaluation harness; revisit only if a future path keeps
PPL within the gate and shows a repeatable >= 1 % decode gain or a compelling
VRAM/snapshot win without the lossy state regression.
