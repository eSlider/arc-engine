# Device ISA audit — what the AOT binary actually contains

Static audit of `build/b70_engine` (AOT `intel_gpu_bmg_g21`, ocloc 26.05,
IGC 2.28.4): embedded device images, `.ze_info` metadata, and IGA
disassembly of the hot kernels. No counters were available (the cards were
busy); every number below is static metadata or instruction counts, and the
"hot" ranking comes from the engine's own prof labels
(`b70-engine/src/models/qwen4_graph.hpp:5002-5161`) and `docs/moe-prefetch.md`.

Reproduce with `tools/zebin-extract` + `ocloc disasm -device bmg-g21`; the
exact commands are in the tool's package comment. The CPU-only spill audit is
`cd tools && go run ./spill-gate [-only-spills] [-fail-on-spill] build/b70_engine`
and runs automatically after every AOT link (`B70_SPILL_GATE=report|fail|off`).

## Why this exists

The MoE step was suspected of being occupancy-limited ("91 GB/s at 40 % of the
step"). The audit answers the static half of that question: which kernels exist,
their GRF/SIMD/SLM/spill budget, whether expected DPAS/2D-block paths are
present, and where instruction issue is wasted. It does **not** replace
counters — it narrows what to measure.

## Method

1. `zebin-extract build/b70_engine -o build/zebin` — 19 Zebin images (one per
   translation unit, `e_machine = EM_INTELGT`), `manifest.txt` lists kernels.
2. `.ze_info` (Zebin metadata version 1.62) parsed per kernel: `grf_count`,
   `simd_size`, `slm_size`, `barrier_count`, `has_dpas`, `eu_thread_count`,
   `private_size`, `spill_size`, `indirect_stateless_count`.
3. `ocloc disasm -file <img>.zebin -dump <dir> -device bmg-g21` for images
   000/003/006/008/009/014/015/016 (1344 kernels) — every hot family.

Image numbering is not stable across builds; map by kernel name, not by index.

## Metadata (occupancy facts, not guesses)

| kernel | GRF | SIMD | eu_thr | SLM B | DPAS | spill B | WG |
|---|---:|---:|---:|---:|:--:|---:|---:|
| `MoeGroupedXmxGemmKernel<12,4,8>` (Q4_K) | 256 | 16 | 4 | — | yes | 0 | 128 |
| `MoeGroupedXmxXeBit4Kernel<8>` | 128 | 16 | 8 | — | yes | 0 | 128 |
| `GemvXeBit4EsimdKernel<1,32,4,4>` | 128 | 1* | — | 2048 | no | 0 | 16 |
| `w8g_xebit4::MoeGUW8GKernel<8>` | 128 | 1* | — | 8192 | no | 0 | grouped |
| `MoeGroupedSmallMGateUpKernel<12,false>` | 128 | 16 | 8 | — | **no** | 0 | 128 |
| `MoeGateUpActScalarKernel<IQ2_XXS…>` (live) | 128 | 16 | 8 | — | no | 0 | 128 |
| `MoeDownReduceScalarKernel<IQ3_S…>` (live) | 128 | 16 | 8 | — | no | 0 | 128 |
| `GqaFlashAttn256Fa2Kernel<false>` | 256 | 16 | 4 | — | yes | **35520** | 128 |
| `GqaFlashAttn256Fa2Kernel<true>` (q8 KV) | 256 | 16 | 4 | — | yes | **26816** | 128 |
| `GqaFlashAttn256XmxKernel<false>` | 256 | 16 | 4 | — | yes | 0 | 128 |
| `launch_gqa_attn_kernel` (decode) | 128 | 16 | 8 | — | no | 0 | 128 |

\* `simd_size: 1` on ESIMD kernels is not a scalar fallback: the width lives
inside `es::simd<T,32>`.

Only **two kernels in the whole binary spill** — both Fa2 attention
instantiations (35 520 + 26 816 = 62 336 B). Every MoE/GEMV/W8G/decode-attention
kernel has `spill_size = 0`. The third pre-existing spill, the unused 128-GRF
`QsaSparseAttn256XmxQ8Kernel<128,false,1>` template (1 152 B), was removed in
#174: the AOT gate is 19 images / 2 018 kernels / 2 spilling / 62 336 B, down
from 19 / 2 019 / 3 / 63 488 B. The opt-in #183 INT8 QSA prefill kernel adds
one 128-GRF / 4,096 B SLM / 0 spill image: the gate is 19 images / 2 019
kernels / 2 spilling / 62 336 B with 0 new spills.

Occupancy from the repo's own statement (`shared/xe2_ops.hpp:1020`): the Xmx
attention kernel is 25.7 KB SLM/WG → 4 WG per Xe-core, 100 % at GRF < 256, 0 B
spill. Fa2 declares 61 KB/WG (`shared/xe2_ops.hpp:1311-1314`) → **at most 1 WG
per Xe-core** on the same budget.

## Findings

### F1 — prefill attention spills its output tile inside the KV loop

`spill_size` 35 520 B (f16) / 26 816 B (q8 KV); 1506 / 1714 `a32.ss` scratch
messages in the body, ~11.8 per DPAS; one back-edge (`L27824→L145280`, 117 KB)
means the whole kernel is one KV-tile loop, so the scratch traffic is hot, not a
cold tail. The Xmx twin is the same math with 0 spill and 4273 vs 15 251
instructions.

Sources: `shared/xe2_ops.hpp:1296` (Fa2<false>), `:1883` (Fa2<true>),
accumulators `:1379-1381`, KV loop `:1399`, dispatch `:2123-2124`.

Zero-risk A/B exists: `B70_FA2_XMX=0|1` on the same binary, prefill tok/s at
ctx 4K and 16K with ≥ 32 new tokens (the switch only affects the `M >= 32`
branch). If Xmx wins, the fix is structural, not arithmetic: split HD 256 into
2 SGs × 128 dims (halves `MatC`, drops the duplicated `q_slm`) or `BQ=4`.

**Measured 2026-12-09 (A/B/A/B, prod flags, q8_0):** 4K / 3709 tok —
Xmx 1177.3 / 1177.0 vs Fa2 1161.5 / 1162.2 (**Xmx +1.3 %**); 16K / 14 256 tok —
1091.2 / 1091.3 vs 1087.9 / 1088.3 (**+0.3 %**). Inside an arm the spread is
≤ 0.8 tok/s, so the delta is real but far below the 5 % bar. Parity: f16/mtp0
identical (64/64, md5 `d5e4c3fe45e8`), but **q8_0 diverges from token 61**
(`cdc4998b5d0d` vs `89ca7f8d86d6`) and 16K/mtp7 from token 15 — the two branches
are not numerically equivalent on the prod KV format. **Verdict: reject the env
switch.** The spill still deserves a structural fix (2 SG × 128 dims, `BQ=4`),
not a mode toggle.

**Spill-free audit 2026-12-22 (#174).** CPU-only `.ze_info`/AOT inventory mapped
the three spilling images to their exact symbols and reachability:

- `GqaFlashAttn256Fa2Kernel<false,1>` (35 520 B) and `<true,1>` (26 816 B) are
  in AOT image 001 (65 kernels). Both are **reachable** in production:
  `launch_gqa_attn_impl` → `launch_gqa_flash_attn_256_xmx` selects Fa2 for
  `KVV == B70_KV_Q8`, `M >= 32`, `head_dim == 256`, `gqa_ratio == 8`, and dense
  rows (visible complete `kpool=4` blocks `<= top_k/4 = 512`, positions
  `<= 2050`). TP=2 prefill micro-batches (`M=512`) at positions 0..2047 run it
  in both lossless f16 and balanced q8_0 for 1K/4K/60K prompts. Dense
  decode/verify (`M <= 8`) uses the flash-decode/QSA-fast kernels, sparse
  long-context rows use the 0-spill 256-GRF QSA V1/V2 kernels, and vision uses
  the separate 0-spill ViT kernels in `shared/xe2_vit_ops.hpp`.
- `QsaSparseAttn256XmxQ8Kernel<128,false,1>` (1 152 B) is in AOT image 007
  (82 kernels). It is reached only through
  `launch_qsa_sparse_attn_256_xmx_q8_grf<128>` selected by
  `B70_QSA_ATTN_XMX_GRF=128`; the default is 256, production env never sets it,
  and the V2 branch requires 256. It was **dead** in production; the branch and
  env knob were removed, leaving the 256-GRF V1/V2 0-spill kernels unchanged.

Routing reachable dense rows to the existing 0-spill `GqaFlashAttn256XmxKernel`
was built and measured in a candidate (19 images / 2 016 kernels / 0 spilling /
0 B). It **fails the 0-ULP fixture gate**: on 2× B580 production-profile A/B,
lossless f16 token streams diverge from baseline at generated token 21
(1,611-token prompt) and token 3 (5,707-token prompt); q8_0 diverges at
generated token 1/1/6 (dense 1K/4K and long sparse prompts). Per-arm repeats are deterministic, but Xmx
sums 4 × 64-dim D-slices while Fa2 accumulates 256 dims sequentially, so the
two kernels are not numerically equivalent. Prefill at 4K was +0.5 % in both
runs (matching the earlier +1.3 % band); f16 decode deltas were mixed and q8_0
token trajectories differed, so no repeatable L0 cross-kernel slow-mode was
observed. Vision encode was unchanged (same digests; 1024×768 warm 112.8 ms,
512×512 45.6 ms). **Verdict: reject the Xmx default route; keep Fa2 and prune
only the unused 128-GRF QSA branch.** The final binary (19 / 2 018 / 2 /
62 336 B) matches baseline token MD5 on 1,611/5,707/60,993-token q8_0 and
lossless f16 1K/4K fixtures; no arithmetic or production-default change.

### F2 — decode MoE is the scalar IQ path, and it is issue-bound

**Live path correction (2026-12-09).** The shipped checkpoint carries
`IQ2_XXS`/`IQ3_S` expert tensors, and the engine never re-packs on upload
(`shared/device.hpp:671-674` keeps `ti.type`). So decode takes
`launch_moe_gate_up_act` → scalar branch (`shared/xe2_gemv.hpp:13933-13953`,
`:9946`) → `MoeGateUpActScalarKernel<IQ2_XXS,…>` (`:9527`) and
`MoeDownReduceScalarKernel<IQ3_S,…>` for down (`:10337`), both verified present
in the binary (img-008, SIMD16, GRF 128, no scratch). XMX is cut twice for IQ
(`dispatch_m(M) >= 4` on decode and `moe_xmx_type_supported` knows only
Q8_0/BF16/F16/Q4_K/Q5_K/Q6_K), which is why `B70_MOE_XMX=0` measured 0.0 %
(111.50 vs 111.00 tok/s). The `moe_ffn_xmx` prof label is a graph branch, not a
kernel. `MoeGateUpSwigluXeBit4EsimdKernel` is unreachable for this checkpoint
unless the experts are `GGML_XEBIT4`.

**Cost of the live kernel.** Gate/up K-loop body: 134 instructions for 8 `mad`
(6 %) — 54 `mov` (40 %), 16 `and`, 11 `shr`, 12 `mul`, 8 `sel`, 8 pred-mov,
7 `send.ugm`; ~37 of 134 (28 %) are unpack, 16 (12 %) are sign handling. Down
(IQ3_S) is similar: 152–216 instructions per 8–9 `mad`. That is ≈4.1
instructions per weight byte for gate/up and ≈2.8 for down: at small M the kernel
is **instruction-issue bound, not DRAM bound**, which explains the "91 GB/s at
40 % of the step" observation without needing occupancy counters.

**`0x6400` does not transfer.** That trick removes an *additive* integer bias
(nibble 0..15) by building `half2(w|0x6400)` = 1024+n. IQ values are LUT bytes
(`iq2xxs_grid`/`iq3s_grid`, 0..255) scaled by a *multiplicative* group factor
`db = d·(0.5+aux)·0.25`, so there is nothing to subtract; int→f32 is already one
instruction, and each half can carry only one byte. Adding `|0x6400` would cost
+2–3 instructions per value — a regression, not a win. The `0x6400` idea stays
only as an opt-in for 4-bit packed (`GGML_XEBIT4`) checkpoints in
`GemvXeBit4EsimdKernel`, `MoeGateUpSwigluXeBit4EsimdKernel`,
`ShexpGateUpSwigluXeBit4EsimdKernel`, `MoeGateUpSwigluFwhtXeBit4EsimdKernel`
(bias **1024**, not 1032, while the `(gg-8·sx)·ug` tail is unchanged; debias in
fp16, keep fp32 `mad`).

**What the live path can actually gain.** (a) `B70_MOE_PREFETCH=1` already ships
per-type kernels (`moe_dot_rows_sg<WType,4>` loads `x` once per two output rows,
gate+up) — black-box A/B on the real path. (b) Sign handling was `pred-mov` +
`sel` (2 instructions per value, 12 % of the loop); an exact sign-bit XOR now
replaces it behind `B70_IQ_SIGN_XOR=1` (`shared/gguf.hpp:523-548`; IGC folds the
mask into `shl`+`bfn`). The host test proves bit-exactness over all sign
bits/LUT entries/scales, and the GPU A/B on one binary measured **+2.3 %** decode
(106.25/106.23 → 108.66/108.63 tok/s, accept and token md5 identical). The same
flag now also covers the grouped prefill path (`MoeIqGrouped*`, dense IQ g8,
`iq_dot_block`): grouped kernels lose 106–119 instructions (−4.1…−4.4 %), and the
deployed binary measured **+2.3 % prefill** at 9493 tokens (1105.9 → 1131.5
tok/s) with decode unchanged. Lifting the grouped pair cap
(`M*top_k <= 8192`) adds nothing — 0.0 % at 14K — because the TP pipeline already
feeds 512-row chunks; the VRAM ceiling (`B70_TP_PIPE_MB_CAP=1024`) is reached
first.
(c) Larger and not bit-exact:
integer-domain dot (`dpas`/`iv`) or a decoded-weight cache — with 4.1
instructions per weight byte, issue is the ceiling, so only these can move it
substantially.

The XeBit4 fused-kernel analysis (869 instructions / 128 FMA, 498 `mov`, 0 DPAS
by design; fusing already saves 16 % vs two separate loops; the XMX path splits
gate/up structurally at `shared/xe2_gemv.hpp:11515`) remains valid for 4-bit
packed checkpoints and is kept below as context for that opt-in path.

### F3 — weight reads are LSC bursts, not 2D block, in the ESIMD gate/up

16 × `send.ugm.d32x32t.a64` (128 B) per iteration: 2 K-rows × gate/up, row pitch
`2*FF_exp*4` B, gate→up offset `FF_exp*4` B, immediate offsets, `.flat` only for
activations. No prefetch instruction exists anywhere in the binary (1344 kernels
scanned); the code relies on burst MLP. `docs/moe-prefetch.md` already measured
per-row prefetch as neutral/worse — do not re-litigate.

### F4 — the M=16..32 MoE path has no XMX

`MoeGroupedSmallM*` has 0 DPAS and 2543 instructions of scalar work; the
dispatch takes the small-M branch for `M <= 32` before the
`dispatch_m(M) >= 4` XMX switch (`shared/xe2_gemv.hpp:13979-14040`). Only the
M=9..32 window is affected (chunked prefill), so it is low frequency.

Cheap check: `B70_MOE_SMALL_M_MAX=8` (existing `env_int`) vs default 32, prefill
tok/s at batch 16/32.

### F5 — MoE epilogues and glue have nothing to optimise

`launch_moe_route` 366, `launch_moe_act_scatter` 305,
`launch_moe_weighted_reduce` 181 instructions, all streaming, no barriers. If
they cost time it is launch overhead (`docs/launch-overhead.md`), not ISA.

### F6 — the q8_0 sparse-prefill attention was the split-K fallback (fixed)

`launch_qsa_sparse_attn_256` gated its fast shared-KV path on `!Q8_KV`, and prod
runs `--kv q8_0`, so every sparse-prefill token took the 16-way split-K
fallback: one workgroup per (m, q-head), each of the 8 GQA heads re-reading the
same K/V (8x duplication) plus per-element scale loads — 145 instructions per
key per subgroup, 51 global loads, 402 `send.slm`; 898 instructions in the
kernel. (The `launch_qsa_attn_wide` row in the census is the wide-batch decode
twin of the same body, not the live prefill kernel.)

Fixed by `GqaSparseAttn256Gqa8Q8Kernel<BK=16>`: one WG per (m, kv-head), the 16
selected keys dequantized to fp32 SLM once, hot loop reading `float4` —
25 instructions per key, 0 global loads, 26 SLM messages, 252 instructions.
`qsa_attn` 267 -> 164 ms/step; prefill **+3.4 % / +5.6 % / +6.0 %** at 3 961 /
9 493 / 14 256 tokens, `TOKENS` md5 identical on q8_0 and f16, decode unchanged.
Default on (`B70_QSA_TILED=0` reverts). The remaining 164 ms is the sequential
online-softmax chain (group-reduce + EX2 per key), i.e. an algorithm change, not
a defect.

## Where not to spend time

- Adding prefetch: none exists in the binary and the measurement says neutral.
- "Adding DPAS" to GEMV/W8G/decode attention: M=1 has no K-reuse; an 8-row tile
  would be 7/8 waste.
- The 256-GRF MoE GEMMs: 0 spill, one DPAS per 2D-block A load, one loop edge.
- `w8g::MoeGUW8GKernel<8>` code size (146 KB): reached only for M=6..8 and it
  buys "read each expert's weights once"; no spill, no unexpected `.flat`.

## Ranked next steps

1. Live decode MoE is issue-bound scalar IQ (F2): A/B `B70_MOE_PREFETCH`
   kernel pairs on the real prompt, then try exact sign XOR (`pred-mov`+`sel`
   → one XOR, 12 % of the loop) with a bit-identical gate. The `0x6400` unpack
   is **not** applicable to IQ (multiplicative LUT scale, not an additive
   nibble bias) and stays opt-in for `GGML_XEBIT4` checkpoints only.
2. Fa2 attention spill: env switch **rejected** (+0.3…1.3 %, q8_0 parity drifts
   from token 61). The structural split (2 SG × 128 dims, 8 heads/WG, same
   arithmetic) was built and measured: spill 35 520 → 12 224 B, 15 251 → 8 870
   instructions, **parity exact on f16 and q8_0**, but prefill only **+1.0 %**
   at 4K / +0.5 % at 16K — rejected (< 2 %). Spill is not the prefill bottleneck:
   the 0-spill Xmx twin sits in the same +1 % band. #174 removed the unused
   128-GRF QSA spill but rejected the Xmx default route on the 0-ULP fixture
   gate, so Fa2 remains the only spilling kernel; a 0-spill structural rewrite
   with exact arithmetic would be required to remove it.
3. Load look-ahead depth in the same ESIMD kernels (one group of look-ahead now;
   +2.8…3.6 % op-level is the observed class from `moe-prefetch.md`).
4. Route M=16..32 to XMX (`B70_MOE_SMALL_M_MAX=8`).

## Limits

- No hardware counters: "hot" is inferred from prof labels and prior docs.
- `.ss` reads are scratch by correlation with `spill_size` (2 kernels of 1344).
- Fa2 SLM/WG is counted from the source, not from the driver.
- The audit covers every kernel family in the shipped binary. The served
  checkpoint's expert type is now confirmed (`IQ2_XXS`/`IQ3_S`, see F2), so the
  XeBit4 findings apply only to `GGML_XEBIT4` checkpoints.
