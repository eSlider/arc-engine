# GDN prefill beta/alpha fusion (`B70_GDN_FUSION`)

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
