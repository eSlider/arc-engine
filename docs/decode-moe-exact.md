# Decode MoE bit-exact micro-opt (`B70_MOE_DECODE_EXACT`)

Flag default off. Opt-in `B70_MOE_DECODE_EXACT=1` makes the native XeBit3
per-pair decode/verify MoE kernels (`M <= 7`) load each 3-row 32-K `q_pack`
block once per u-row and reuse the shared `hi` row for both 16-value halves.
The legacy `xebit3_dot16` loaded `hi` twice per 32-K block, so the old path
issued 4 q_pack bursts per 32-K block instead of the 3 unique rows (33 % extra
LSC traffic for the same 3-bit weights). Gate-up and down arithmetic is
unchanged per row: same `code = lo2 | hi<<2`, same t=0..15 order, same K-split
and SLM reduction order.

- `xebit3_dot16_loaded` (`shared/xe2_xebit4.hpp`): caller loads `(lo0, lo1,
  hi)` once and computes both `sub=0/1` dots from those registers.
- `xebit3_dot16_loaded_splitlast`: the legacy down kernel's t=15 product is
  separately rounded before its add (while t=0..14 are fused `mad`), so the
  down path keeps that split using a runtime-1.0 scale (`zero_guard`, always
  0) so the compiler cannot contract it back into a fused `mad`.
- `MoeGateUpSwigluXeBit4EsimdKernel` and `MoeDownReduceXeBit4EsimdKernel`
  gained an opt-in `X3_MODE=1` body; `X3_MODE=0` (default) is byte-for-byte the
  old kernel. Launchers take `x3_mode`; `qwen4_graph.hpp` maps the env flag on
  for `bits == 3` only. Shared-expert (XeBit4), prefill and non-XeBit3 paths are
  untouched.
- Grid shapes and launch count are unchanged (80 gate_up / 80 down launches per
  step at 4K/60K decode).

## Measured (AOT G21, 2x B580, TP=2, all 16 prod flags, same binary env 0/1)

Unprofiled decode, gen 128 (`prof-decode.sh` serve protocol; 4K prompt 6342 tok,
60K 89525 tok):

| case | flag 0 ms/step | flag 1 ms/step | delta | flag 0 tok/s | flag 1 tok/s |
|---|---:|---:|---:|---:|---:|
| 4K MTP4 adaptive (2 runs) | 11.32 / 11.36 | **10.94 / 10.98** | **-3.3 %** | 205.7 | **212.7 (+3.4 %)** |
| 60K MTP4 adaptive (2 runs) | 13.12 / 13.09 | **12.77 / 12.81** | **-2.4 %** | 187.7 | **192.6 (+2.6 %)** |
| 4K MTP4 fixed (M=5 verify) | 14.91 | **14.27** | **-4.3 %** | 168.3 | **175.9 (+4.5 %)** |
| 4K MTP0 gen 128 | 1.196 s | **1.166 s** | **-2.5 %** | 107.0 | **109.8 (+2.6 %)** |

Accept/avg_nd identical in both arms (4K adaptive: 72/96, avg_nd 1.75; 60K:
75/106, avg_nd 2.04; fixed: 76/200, avg_nd 3.92).

`B70_PROF=1` MoE phases (ms/step):

| phase | 4K 0 | 4K 1 | delta | 60K 0 | 60K 1 | delta |
|---|---:|---:|---:|---:|---:|---:|
| moe_gate_up | 1.449 | **1.380** | -4.8 % | 1.688 | **1.618** | -4.1 % |
| moe_down | 1.113 | **0.885** | **-20.5 %** | 1.262 | **1.005** | **-20.4 %** |
| shexp_gate_up / down | 0.441 / 0.213 | 0.440 / 0.213 | 0 | 0.473 / 0.225 | 0.474 / 0.225 | 0 |
| moe_router | 0.363 | 0.360 | 0 | 0.372 | 0.373 | 0 |
| MoE bucket sum | 3.579 | **3.278** | **-8.4 %** | 4.020 | **3.695** | **-8.1 %** |
| gpu_busy | 9.866 | 9.532 | -3.4 % | 11.900 | 11.535 | -3.1 % |

Launch counts unchanged (1280.0 / 1308.5 per step).

Kernel microbench (AOT, isolated, cold 256-expert bank, ms/launch):
`gate_up` M=1 0.0215 -> 0.0204, M=5 0.0827 -> 0.0812;
`down` M=1 0.0246 -> 0.0160 (-35 %), M=3 0.0501 -> 0.0341 (-32 %),
M=5 0.0540 -> 0.0402 (-26 %). Effective unique-byte rate rose from 141-321
to 217-432 GB/s (profile `moe_down` 179 -> 225 GB/s at 4K, 185 -> 232 at 60K).

## Quality (all bit-exact)

- GPU unit `b70-engine/tests/moe_decode_exact_gpu_test.cpp`: M=1..5
  gate_up and down legacy (mode 0) == exact (mode 1) bitwise (0 diff; includes
  duplicate expert ids across rows). CPU host mirror in
  `shared/test_shared_cpu.cpp` checks the split-last sequence bits.
- MTP0 128-token md5 `867d11d4aee7ea38c37a7924e70d7867` identical.
- Decode 128-token md5: 4K `8267c3474c56dabdd306cf5194547fce` identical;
  60K `60b9eebe5a5cfaefe2973d59da8807e0` identical; fixed MTP4
  `8b0f760008a59002fa40b21811ca5f51` identical; accept/avg_nd identical.
- MTP0 short (3 prompts) md5 identical; greedy MTP4 adaptive 3 prompts 195/195
  identical.
- Short PPL (2048 scored / 4096 prefill): nll 0.590064 / ppl 1.8041 identical
  both arms.
- Needle 60K (fixed MTP4, verify M=5): 3/3 both arms, md5
  `16fe2a2902f1ef5a` identical.
- AOT G21 + `verify-aot.sh` ok. Spill gate: 18 images, 1833 kernels, same 3
  pre-existing spills (GqaFlashAttn x2 + QsaSparseAttn x1, 63488 B); new
  kernels spill 0 B, GRF 128.

## Findings / not done

- **Duplicate experts are common in verify, but cross-row weight reuse is not
  profitable.** A 4K/60K MTP4 trace on public main (see
  [decode-moe-verify-rowreuse.md](decode-moe-verify-rowreuse.md)) measured
  routed pair-slot duplicate shares of 20-22 % at M=2, 28-31 % at M=3,
  31-36 % at M=4 and 40-42 % at M=5 (max multiplicity up to M). An opt-in
  bit-exact cross-row prototype kept the per-row arithmetic order, added no
  launches and no spills, but was slower (+1.9 % 60K adaptive MTP4, +3.7 % 4K
  adaptive MTP4, +4.7 % fixed M=4, +11.0 % fixed M=5): duplicate rows already
  hit L2, while sharing weights cut down occupancy and added down SLM
  barriers. Not merged; do not retry row reuse without preserving down
  occupancy.
- **Fused gate_up+FWHT on TP2** (existing `MoeGateUpSwigluFwhtXeBit4EsimdKernel`)
  is bit-exact (parity test M=1/M=5) but slower in isolation: 0.0253 vs
  0.0215 + 0.0018 ms (old gate_up + separate FWHT) at M=1 and 0.0886 vs
  0.0731+0.0018 at M=4 (WG=32 underfills / NEO IOH skew on TP2), so the TP2
  guard stays.
- **Pack4 SWAR unpack** (`(lo & 0x33)*magic` bytes) was bit-exact for gate_up
  and only ~2-3 % faster in isolation, but needs its own t=15 split on down and
  adds integer-multiply codegen; dropped as marginal complexity.
- **Shared expert** (`shexp_gate_up` 0.44 ms/step) stays XeBit4. NT8/KS16 was
  1.6x faster in isolation but is not bit-exact to the current KS8 reduction
  order and WG=16 risks the TP>1 NEO IOH cliff; left for a separate quality
  gate.
- Flag stays opt-in; not enabled in the prod unit by this change.
