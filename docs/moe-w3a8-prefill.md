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

Measured on 2× Arc B580, TP=2, `Qwen4-35B-A3B-XeBit3` (see
`/tmp/opencode/moe-w3a8-prefill.md` for the full gate report):
4K routed MoE 160→90 ms/step, 60K routed MoE 205→115 ms/step;
PPL Δ +0.084 %; needle 3/3 at 60K and 190K; greedy agreement 3.08 %.
Flag stays off until promoted after the gates.
