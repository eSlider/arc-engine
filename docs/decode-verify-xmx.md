# Decode/verify M=5: Q8_0_P ESIMD rows 5..8 (`B70_Q8P_ESIMD_M8`)

Opt-in `B70_Q8P_ESIMD_M8=1` (default `0`) lets the Q8_0_P ESIMD decode GEMVs
serve rows 5..8 outside `VerifyScope`, instead of falling back to the wide /
SIMT kernels on MTP verify steps that reach `M_ver = 5` (1 anchor + 4 drafts):

- `dispatch_gemv_mr` (`lm_head`, `hc_head`) — `GemvQ8PR2EsimdKernel<5..8>`;
- `launch_hc_up_pre_mean` (`hc_up`, both HC mixes and head) — the paired-row
  ESIMD kernel for `M = 6..8` and the 4-stream kernel for `M = 5`;
- `launch_gemv_kpar` and `launch_shexp_gate_up_swiglu` Q8_0_P branches.

The rows are per-row bit-identical to M = 1 (the same reduction order the
Q8_0_P ESIMD family already uses under VerifyScope and in `hc_down` after), so MTP0 decode md5, greedy output, acceptance counts and PPL are
unchanged. M = 1..4 and VerifyScope paths are untouched.

Measured on 2x Arc B580 (Qwen4-35B-A3B-XeBit3, balanced, TP=2, ctx 262144,
q8_0, fixed MTP4 → M=5 every step, unprofiled, same binary env 0/1):

| metric | base | `=1` | delta |
|---|---:|---:|---:|
| 4K MTP4 fixed, ms/step | 17.61 | **15.84** | **−10.0 %** |
| 4K MTP4 fixed `hc_up` (B70_PROF) | 1.618 | **0.719** | −55.6 % |
| 4K MTP4 fixed `lm_head` (B70_PROF) | 0.890 | **0.638** | −28.3 % |
| 4K MTP7 fixed, ms/step | 26.64 | 25.09 | −5.8 % |
| 4K MTP4 adaptive, ms/step (median) | 13.95 | 13.44 | −3.7 % |
| 60K MTP4 adaptive, ms/step | 16.41 | 16.40 | noise |
| 4K MTP0, ms/step / token md5 | 9.80 / `6f30a1eb` | 9.68 / `6f30a1eb` | unchanged |

Quality: PPL 1.6698 → 1.6698 (identical), greedy MTP4 adaptive 195/195 tokens
over 3 prompts (100 %), MTP0 short md5 match, needle 60K 3/3.

The XeBit3 grouped-XMX verify candidate (`MoeGroupedXmxXeBit4Kernel<MT>`,
bits=3, M=2..5) was also measured behind a temporary flag and rejected: it
made the MoE bucket 1.90 → 4.63 ms/step (route plan + FWHT + gather + extra
launches) and lost 25 % greedy agreement, so it is not in this change.

The M=2..8 shared-expert/HC-up row-group work-split probe (#170) was also
rejected on this profile: isolated `sff=256` buckets showed 1.10-1.52x for
gate/up and down with 0-ULP parity and no new spills, but a same-binary
production-profile A/B (flag off/on, 4K/60K code/prose/agent/verbatim,
greedy + sampled, lossless f16 token streams all md5-identical) had no
repeatable >=2 % decode/ITL gain: the first-pass apparent gain flipped sign
or collapsed to noise when the arm order was reversed, while untouched
prefill drifted by up to 3.1 %. No flag or variant is shipped; see
[benches.md](benches.md#m28-shared-expert--hc-up-work-split-probe-170-clean-negative-2026-12-22).
`B70_Q8P_ESIMD_M8=1` remains the shipped narrow-M8 opt-in.

The M=3..5 dense GDN/QKV work-split probe (#180) was also rejected on this
profile. Production XeBit3 safetensors dense GDN/QSA projections are XeBit4
(4-bit); in an isolated one-card B580 probe the 64-input-load/AHEAD work split
was bit-identical (0-ULP, GRF=128, 0 B spill/private/scratch) and reached
1.17x / 1.10x on GDN QKV gate M=4 / M=5 (M=3 1.04x, below the 5% gate), but a
same-binary production-profile A/B (flag off/on and reversed order, 4K/60K
code/prose/agent/verbatim, greedy + sampled) had no repeatable >=2% decode/ITL
gain and showed natural/verbatim regressions; all q8_0 and lossless f16 token
streams were md5-identical. No flag or variant is shipped; see
[benches.md](benches.md#narrow-m35-dense-gdn-qkv-work-split-probe-180-clean-negative-2026-12-22).
