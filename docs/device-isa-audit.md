# Device ISA audit — what the AOT binary actually contains

Static audit of `build/b70_engine` (AOT `intel_gpu_bmg_g21`, ocloc 26.05,
IGC 2.28.4): embedded device images, `.ze_info` metadata, and IGA
disassembly of the hot kernels. No counters were available (the cards were
busy); every number below is static metadata or instruction counts, and the
"hot" ranking comes from the engine's own prof labels
(`b70-engine/src/models/qwen4_graph.hpp:5002-5161`) and `docs/moe-prefetch.md`.

Reproduce with `tools/zebin-extract` + `ocloc disasm -device bmg-g21`; the
exact commands are in the tool's package comment.

## Why this exists

The MoE step was suspected of being occupancy-limited ("91 GB/s at 40 % of the
step"). The audit answers the static half of that question: which kernels exist,
their GRF/SIMD/SLM/spill budget, whether expected DPAS/2D-block paths are
present, and where instruction issue is wasted. It does **not** replace
counters — it narrows what to measure.

## Method

1. `zebin-extract build/b70_engine -o build/zebin` — 17 Zebin images (one per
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
| `GqaFlashAttn256Fa2Kernel<false>` | 256 | 16 | 4 | — | yes | **35520** | 128 |
| `GqaFlashAttn256Fa2Kernel<true>` (q8 KV) | 256 | 16 | 4 | — | yes | **26816** | 128 |
| `GqaFlashAttn256XmxKernel<false>` | 256 | 16 | 4 | — | yes | 0 | 128 |
| `launch_gqa_attn_kernel` (decode) | 128 | 16 | 8 | — | no | 0 | 128 |

\* `simd_size: 1` on ESIMD kernels is not a scalar fallback: the width lives
inside `es::simd<T,32>`.

Only **two kernels in the whole binary spill** — both Fa2 attention
instantiations. Every MoE/GEMV/W8G/decode-attention kernel has `spill_size = 0`.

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

### F2 — the fused ESIMD gate/up is issue-bound on int4 unpack

`MoeGateUpSwigluXeBit4EsimdKernel<32,16>` (and the FWHT variant) has **0 DPAS**
by design (M=1..8 has no K-reuse), but the loop body is 869 instructions for 128
vector FMAs — **498 of them `mov` (57 %)**, 128 `mad`, 22 `send.ugm`. The int4 →
fp32 unpack is per byte: `and`, `shr`, `mov :ub` (16 of 32 lanes), `mov :uw`,
`mov :f` widen, ~4 moves per dword against 32 `mad`.

The 16 `mad` for gate then 16 for up per 16-K group are independent chains (8
independent chains of depth 16 per iteration), so the compiler already pipelines
the *unpack* between them. Triton-style loop distribution does not apply here:
fusing already saves 16 % (869 vs 2×517 ≈ 1034 instructions), and the XMX path
already does it structurally (`MoeGroupedXmxGateUpActKernel`,
`shared/xe2_gemv.hpp:11515`, gate fully then up, MT=4 staged through SLM at
`:11746-11758`).

Bit-exact replacement exists in-tree:
`detail::unpack_xebit4_matb_0x6400` (`shared/xe2_xebit4.hpp:1955`) builds
`bit_cast<half2>(w | 0x6400)` = 1024+n in exact fp16, removes the 1024 bias in
fp16 (exact — integers with ulp 1), then widens. **The bias must be removed in
fp16, not folded into the fp32 correction**: `gg - 1024*sx - 8*sx` loses ~5e-5
relative (not 0 ULP). Keep the existing fp32 `mad` order and the
`(gg - 8.0f*sx) * ug` tail; do not accumulate in fp16 and do not move `ug` into
the dot — both break the M-invariance invariant
(`shared/dispatch_m.hpp:1-30`).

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

## Where not to spend time

- Adding prefetch: none exists in the binary and the measurement says neutral.
- "Adding DPAS" to GEMV/W8G/decode attention: M=1 has no K-reuse; an 8-row tile
  would be 7/8 waste.
- The 256-GRF MoE GEMMs: 0 spill, one DPAS per 2D-block A load, one loop edge.
- `w8g::MoeGUW8GKernel<8>` code size (146 KB): reached only for M=6..8 and it
  buys "read each expert's weights once"; no spill, no unexpected `.flat`.

## Ranked next steps

1. `0x6400` unpack in `MoeGateUpSwigluXeBit4EsimdKernel` /
   `ShexpGateUpSwiglu…` / `GemvXeBit4EsimdKernel`, behind an env flag; assert
   bit-identical output first (MTP=0 vs MTP=1, `--verify-census`), then decode
   tok/s on the fixed 1695-token prose prompt, 2 interleaved runs. **Caveat
   (2026-12-09, #639):** the shipped checkpoint carries `IQ2_XXS`/`IQ3_S` expert
   weights, so decode runs the scalar IQ `gate_up`/`down` kernels
   (`gu_xmx=0 dn_xmx=0`), not this XeBit4 path — confirm the live kernel before
   investing here.
2. Fa2 attention spill: env switch **rejected** (+0.3…1.3 %, q8_0 parity drifts
   from token 61) — go straight to the structural fix (2 SG × 128 dims or
   `BQ=4`) with 0-ULP parity as the gate.
3. Load look-ahead depth in the same ESIMD kernels (one group of look-ahead now;
   +2.8…3.6 % op-level is the observed class from `moe-prefetch.md`).
4. Route M=16..32 to XMX (`B70_MOE_SMALL_M_MAX=8`).

## Limits

- No hardware counters: "hot" is inferred from prof labels and prior docs.
- `.ss` reads are scratch by correlation with `spill_size` (2 kernels of 1344).
- Fa2 SLM/WG is counted from the source, not from the driver.
- The audit covers every kernel family in the shipped binary but does not prove
  which weight type the served checkpoint selects at runtime.
