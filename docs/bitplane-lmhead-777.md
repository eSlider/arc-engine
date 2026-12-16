# Bit-plane Q8_0 LM head (`qwen4-hyperopt`) — feasibility on 2× Arc B580

Issue: `vad/e2b-tiler#777` (epic #551). Research only: **no engine code, no default
change, no prod config/unit/dist/db touched**. Branch `research/bitplane-lmhead#777`
from `origin/main` `edb7d24`.

**Verdict: negative.** The exact 2-stage bit-plane scheme (4-bit hi-plane prune +
full-Q8 candidate pass) is mathematically applicable to our Q8_0_P lm_head, but its
memory-traffic ceiling is **1.889×** on the lm_head and the lm_head is only **5.98%**
of the prod adaptive-MTP4 decode step. Best-case end-to-end saving is **2.82%**
(≤4.11% even with the separate draft head); the acceptance gate is ≥5%. No prototype
was built (per issue: stop on negative feasibility with measured numbers).

## 1. Audit: our lm_head format and path

Prod model `/mnt/2TB/xe-serve/Qwen4-35B-A3B-XeBit3` (`config.json`: vocab 248320,
hidden 2048; `GET :8092/health`: `arch=qwen4exp`, `ctx=262144`, `kv=q8_0`, `mtp=4`,
`tp=2`, `vision=true`, `restarts=0`).

- Source tensor `lm_head.weight`: BF16 `[248320, 2048]`.
- XeBit3 loader (`b70-engine/src/models/qwen4_graph.hpp` `is_xe` branch) quantizes it
  with `upload_sf_2d_bf16_or_q8p` (`q8_lmh = is_xe && !B70_XEBIT4_BF16_LMH`, default on)
  into **`GGML_Q8_0_P` (planar)**:
  - int8 data `[N, K]` row-major contiguous, **no per-32 padding** (`K` bytes/row),
  - fp16 scales `[N, K/32]` in a separate contiguous block after all rows,
  - per rank `N = V/TP = 124160`, `K = 2048`, `nb = 64`, `row_bytes = 2176`,
    **270,172,160 B/rank = 257.7 MiB** (both ranks 540.3 MB).
  - This is not ggml's block-Q8_0 layout, but it is the same Q8 precision at
    1.0625 B/weight.
- TP sharding: `v_start = (V*r)/tp`, `v_count = 124160`; decode runs a local argmax per
  shard and merges rank records via `tp_argmax` (exact global argmax).
- MTP draft head is a separate `lm_head_draft` XeBit4 tensor (`q_pack`/`u_pack`/
  `d_row`, 80K shortlist) — not Q8_0_P, so the Q8 bit-plane scheme does not apply to
  it directly; any optimistic estimate below counts it only as a hypothetical bonus.
- Decode/verify kernel: `dispatch_gemv_mr` → `GemvQ8PR2EsimdKernel<M>` /
  `GemvQ8PEsimdKernel<M>` (`shared/xe2_gemv.hpp`). Prod sets `B70_Q8P_ESIMD_M8=1`,
  so M=1..8 verify rows read the weight once. Measured effective bandwidth is
  **423–446 GB/s per rank** — at the card's memory ceiling, i.e. bandwidth-bound.

## 2. Profile on the prod profile

Environment: exact prod `etc/arcserve/engine.env` flags (18 `B70_*`, incl.
`B70_XEBIT3=1`, `B70_Q8P_ESIMD_M8=1`, `B70_SPEC_VERIFY_FAST=1`, `B70_TP_P2P=1`,
`B70_MOE_DECODE_EXACT=1`, …) + `B70_PROF=1` for kernel buckets. Binary
`/root/projects/arc-engine/build/b70_engine`, sha256
`84f6438e1ef4bf6f09a13d81cdac83cc299080650662066335392aeb79ba93b3`.
Model XeBit3 + PLE `ngram_int8_row128.bin`, `--cards 0,1 --ctx 262144 --kv q8_0
--mode balanced --cvec qwen4-35b-a3b-cvec-nht.gguf:1.0 --cvec-layers 1 39`.
Prompt `b70-engine/scripts/parity/nat.txt` (1695 tokens), `--gen 128`.
Wall/ms/step from 3 unprofiled runs (medians); kernel ms/step from `B70_PROF=1`
(profiled runs pay ~7 µs/launch host gap, so only kernel times/launch counts are used).

Single GPU window: `bin/arc-window.sh --tag bitplane-lmhead-777-prof -- …` (203 s).
After window: `systemctl is-active arc-engine` = active, `/health` `status:ok`,
`vision:true`, `restarts:0`.

| mode | decode tok/s (median) | ms/step | lm_head ms/step | lm_head share | mtp_lm_head ms/step | ceiling @1.889× |
|---|---:|---:|---:|---:|---:|---:|
| adaptive MTP4 (prod) | **218.06** (runs 215.88/218.23/218.06) | 10.39 (582.40 ms / 56 steps) | 0.622 | **5.98%** | 0.285 (XeBit4 shortlist) | **2.82%** target / 4.11% both |
| fixed MTP4 (M=5) | 188.33 (180.19/188.33/188.55) | 13.22 (674.34 ms / 51 steps) | 0.638 | 4.82% | 0.564 | 2.27% / 4.28% |
| MTP0 | 136.77 (136.77/136.71/136.89) | 7.255 (928.58 ms / 128 steps) | 0.606 | 8.35% | — | 3.93% |

Effective lm_head bandwidth from `B70_PROF` bytes: 434.2 GB/s (adaptive), 423.3 GB/s
(fixed M=5), 445.7 GB/s (MTP0); 1 launch/step on target head.

Prefill: 1695 tokens in ~370 ms (~4530–4580 tok/s); only one lm_head call at the end,
0.638 ms = **0.17%** of prefill — bit-plane cannot move prefill.

## 3. Why the gate is unreachable

`qwen4-hyperopt`'s exact 2-stage scheme reads the upper 4-bit nibble plane in stage 1.
On our planar Q8_0_P the Q8 bytes are raw int8; reading a nibble of each byte still
touches the whole byte, so a real traffic reduction needs an **extra precomputed 4-bit
plane** at upload:

- full Q8_0_P row: `K + (K/32)*2 = 2048 + 128 = 2176 B`
- hi4 plane + same fp16 scales: `K/2 + (K/32)*2 = 1024 + 128 = 1152 B`
- traffic ratio: **2176 / 1152 = 1.889×** — a hard ceiling even if stage 2, candidate
  extraction and launch overhead were zero. (Extra VRAM: +143.0 MB/rank = 0.28 GiB both
  cards.)
- Stage 2 exact candidate pass costs >0; the 99.9% pruning assumption is unverified on
  our Q8_0_P weights (a weaker bound increases stage 2 cost and lowers the ceiling).
- With max 1.889×, saving = `1 − 1/1.889 = 47.1%` of current lm_head time:
  - prod adaptive MTP4: `0.622 × 0.471 = 0.293 ms/step` = **2.82%** of 10.39 ms/step;
  - fixed MTP4: 0.300 ms/step = 2.27%;
  - MTP0: 0.285 ms/step = 3.93%;
  - even if the separate XeBit4 draft head also achieved 1.889×, prod total is
    `(0.622+0.285)×0.471 = 0.427 ms/step` = **4.11%**, still < 5%.
- To clear 5% on prod (0.52 ms/step) the target head would need to be ~6.1× faster
  than today — impossible with a 1.889× byte reduction.

Gate ≥5% end-to-end decode is not reachable for the described scheme on this hardware
and profile. Decision: **feasibility negative, default unchanged, no prototype**.

## 4. Artifacts / reproduction

- Work branch: `research/bitplane-lmhead#777` (from `origin/main` `edb7d24`).
- Raw runs/profiler stderr were scratch under `/tmp/opencode` and removed per the
  agent-cleanup contract; measured numbers are recorded in this file and in #777.
- Summary file: `/tmp/opencode/bitplane-lmhead-777.md`.

## 5. Remainder / what would change the verdict

- If the target lm_head alone were >~10.6% of the decode step (e.g. fixed-draft workload
  or no-MTP on narrower bandwidth), or if a 3-bit/1-bit filter with a proven tight bound
  and >5× traffic reduction were demonstrated, revisit.
- Until then #777 stays closed as a measured negative; do not spend engine changes on
  this head. Related already-shipped head win is the XeBit4 shortlist draft head and
  `B70_Q8P_ESIMD_M8=1` (docs/decode-verify-xmx.md).
