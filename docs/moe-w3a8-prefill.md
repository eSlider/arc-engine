# XeBit3 prefill MoE: W3A8 INT8 DPAS (`B70_MOE_W3A8_PREFILL`)

Opt-in `B70_MOE_W3A8_PREFILL=1` (default `0`) replaces the prefill routed-MoE
path (`dispatch_m(M) >= 64`, native XeBit3, fused gate_up, FF_local 128/256)
with the XeBit3 W8A8 design ported from xe-serve
(`qwen4_moe_w3a8_dpas_tile128_bf16` + `qwen4_moe_silu_actq8_had128`):

- **Weights**: native `xebit3_g16_v1` is bit-identical to xe-serve W3
  (`q_pack[3K/32,N]`, `u_pack[K/64,N]`, `d_row[N]`). The 3-bit block is
  unpacked straight into int8 VNNI DPAS B words with `(code-4)*u` folded in.
- **Activations**: signed FWHT-128 per row → per-row int8 + FP32 scale
  (`amax/127`). Between gate_up and down one kernel fuses
  `BF16(SiLU(gate)*up)` + FWHT-128 + int8 quant.
- **Kernel**: ESIMD INT8×INT8→INT32 `xmx::dpas<8,8,int32_t>`, expert-stationary
  128-token tiles (tile list from `MoeGroupPlan` with `m_tile=128`). Default
  geometry is 32 rows × 32 columns per work-item (`B70_MOE_W3A8_GRF128=1`),
  `B70_MOE_W3A8_GRF128=0` selects the 64-row variant for A/B. Epilogue writes
  BF16 `acc * Sx[row] * d_row[col]`; down reduce reads BF16 in ascending k order.
- IGC 2.28.4 does not raise GRF for `SYCL_ESIMD_KERNEL` via `grf_size<256>`;
  both variants report `grf_count=128`, `spill_size=0` in `.ze_info`. The
  32-row geometry is ~1.65× faster on the routed phases than the 64-row one.
- Decode M=1 and verify M≤8 stay on the existing kernels.

Measured on 2× Arc B580, TP=2, `Qwen4-35B-A3B-XeBit3`:
4K routed MoE 160→90 ms/step, 60K routed MoE 205→115 ms/step;
PPL Δ +0.084 %; needle 3/3 at 60K and 190K; greedy agreement 3.08 %.
Flag stays off until promoted after the gates.

## Optimized path (`B70_MOE_W3A8_OPT`, default off)

`B70_MOE_W3A8_OPT=1` opts into two bit-identical changes inside the W3A8
prefill path (decode M=1 / verify M≤8 are untouched):

- **Quantize X once per token**: all `top_k` slots of a token share the same
  X row and gate_up FHWT signs, so `W3A8Actq8ScatterOptKernel` runs the
  two-pass FWHT-128 + INT8 quant once per unique token (`M` work-items) and
  broadcasts the quantized row / `Sx` to every valid slot from
  `d_slot_to_pos` (instead of `P = M * top_k` duplicate quantizations). Same
  bits, `moe_gu_actq8` 18.15 → 4.92 ms/step at 60K (4K 14.25 → 3.99).
- **Vectorized BF16 weighted reduce**: `launch_moe_weighted_reduce_bf16`
  handles 4 columns per thread with one 64-bit BF16 load + `float4` store
  (same ascending-k `mac` order per column). `moe_dn_reduce` 13.76 → 7.64
  ms/step at 60K (4K 10.69 → 5.91).

Gate (AOT G21, prod flags + `B70_HC_TRAFFIC=1`, base vs `OPT=1`):
- 60K routed MoE 138.84 → 119.50 ms/step (−19.34 ms, −13.9 %); gpu_busy
  508.95 → 489.75 (−3.8 %); 4K MoE 108.58 → 93.55 (−15.02 ms, −13.8 %),
  gpu_busy 326.02 → 311.45 (−4.5 %). Profile wall 60K is TP-sync-noisy
  (611.3 → 613.0); unprofiled prefill 7637 tok median 1630.7 → 1554.4 ms
  (**+4.9 % tok/s**).
- PPL 1.6736 → 1.6736 (Δ 0.000 %), greedy 65/65 md5 match, short MTP0 and
  MTP4 verify md5 match, decode 512 md5 identical, needle 60K/190K 3/3
  (60K md5 `b1953ab89db477e2` identical to base).
- Spill gate: 18 images / 1822 kernels, same 3 pre-existing spills 63488 B,
  new 0; AOT `verify-aot` ok.
- Rejected: register double-buffered W loads + `lsc_prefetch_2d` (W/A two k64
  ahead) in the tile kernel regressed tile phases (60K `moe_gu_tile`
  48.80 → 49.17, `moe_dn_tile` 25.74 → 26.71 ms), so it was dropped.
- `B70_W3A8_PROF_SPLIT=1` splits the profiler rows into `moe_gu_plan`,
  `moe_gu_actq8`, `moe_gu_tile`, `moe_gu_silu`, `moe_dn_tile`, `moe_dn_reduce`
  (default off keeps the `moe_gate_up` / `moe_down` aggregate rows).

## Dense XeBit4 int8 probe (clean negative, #182)

The W3A8 actq8 + int8 DPAS pattern was also evaluated for dense XeBit4
GDN/QSA projections (weights `(q-8)*(u+1)` are exact int8, activation is the
already FWHT-128-rotated `P_rot` rounded to per-row int8). Isolated GDN QKV+gate
projections were 20.4-27.7 % faster including quant (0 spills, 128 GRF, 4 KiB
SLM), but ~0.83 % activation-quant rel-L2 and production A/B gave only 60K
+2.3-2.5 % / 4K pooled +1.05 % with PPL upper95 +1.21 % and divergent greedy
agent streams. The temporary balanced-only wiring was removed and no dense
W8A8 flag ships; see
[benches.md](benches.md#dense-xebit4-int8-xmx-prefill-probe--clean-negative-182).
