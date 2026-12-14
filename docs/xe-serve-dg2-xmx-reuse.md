# DG2/Xe-HPG XMX: reusable OpenCL C implementations

Research done 2026-12-14 for the XeBit3 DG2 port (`docs/xe-serve-dg2-verdict.md`,
Gitea epic #63). This is source/documentation inspection only: no candidate
library was compiled or run on the A770M for this note. DPAS emission, spills
and speed claims are the projects' own unless later verified in an SE task.

## Verdict

No project is a drop-in replacement for xe-serve's XeBit3 format (3b/3b Qwen4
XeBit layout) plus Level Zero host API. Kernel-level reuse is practical:
permissively licensed DG2 SG8 OpenCL C kernels exist for prompt GEMM, MoE
expert GEMM, attention, GDN and few-column verify. The host/dispatch/layout
glue still has to be adapted to XeBit3.

OpenCL C + Level Zero remains the right base (DG2 is not a focus for current
SYCL/ESIMD work, and the existing engine is C++20 + Level Zero + ocloc AOT).
Use only DG2 SG8 paths: `intel_reqd_sub_group_size(8)` with the XeHP
`int`/`int8` A-operand overloads. Xe2 SG16 `short8` paths emit zero `dpas` on
DG2, and DG2 has no 2D block I/O.

## Ranked candidates

| Rank | Repo | License | Stack | Reusable code | Measured evidence | Reuse |
|---:|---|---|---|---|---|---|
| 1 | [`marfrit/arcint`](https://github.com/marfrit/arcint) | Apache-2.0 (llama.cpp patches also MIT) | C++ / llama.cpp `ggml-opencl`, OpenCL C | SG8 int8 DPAS GEMM `mul_mm_q40_i8_sg8.cl`, Q4_K int8 DPAS, MoE row-sets `mul_mm_id_i8_sg8.cl`; `gated_delta_net_intel.cl`; SG8 flash-attn; `docs/a770-reference.md` | A770: Llama2-7B Q4_0 pp512 2,813 t/s; Qwen3.6-27B-A3B-Coder prefill 1,344.4 t/s @4K (ub512, mixed quant, q8_0:q4_0 KV, MTP4), decode 76.4 t/s served | Port kernels; A770 paths untested after 1.7.0 |
| 2 | [`rizagp/inferzero`](https://github.com/rizagp/inferzero) | Apache-2.0 | C++20 **Level Zero** + OpenCL C AOT/cache | `zero/kernels/gemm_xw8.cl` (SG8 int8 wide-tile prompt GEMM, `dpasw`, `XW_PACKA/PACKW`, fused gate+up), `gemm_x8.cl` (`-DMOE_TILES`), `moe_xw8.cl`, `h8.cl`, `gdn_x.cl` (`-DGDN_XMX8`); host `zero/clrt.h`, `zero/xe2/engine_xw.h`, `zero/gemm/kind_defaults.h` | A770: Qwen4-35B-A3B pp4096 ~810 -> ~912 t/s (`ARC_MOE_Q2_GEMM`), ~960 t/s with `ARC_HC_W8`; 27B 4K prompt 1,774 t/s with `ARC_GEMM_XW_DPASW` | Best host/Level Zero fit; A770 attention is DP4a (XMX attention removed as slower) |
| 3 | [`Damix48/e2.c`](https://github.com/Damix48/e2.c) | MIT | C + OpenCL C + Level Zero | `src/gpu/kernels/e2.cl`: SG8 int8/f16 DPAS GEMM `k_gemm_dpas*`, f16 attention; `src/gpu/l0.c` ocloc SPIR-V + Level Zero loader/replay | Arc 140T (same SG8 Xe-HPG class): 196-token doc 12.4 ms; no A770 result | Clean minimal reference; validate on A770 |
| 4 | [`openvinotoolkit/openvino`](https://github.com/openvinotoolkit/openvino) | Apache-2.0 | C++ intel_gpu JIT + OpenCL C | `ocl_v2/sdpa_ocl_hpg_pa_prefill.cl` (DG2/ARL-H SG8 attention prefill), `gather_matmul*.cl` / `expert_gemm_compute.cl` (SG8 + split DPAS); PR #40967 `ocl_perf_guide` | DG2 SG8 f16/bf16 M=1/2/4/8 validated; SG16 `short8` silently emits 0 DPAS; 16x16 tile / 4x2 subgroups / 256 GRF microbenchmark | Attention/prefill reference; kernels are coupled to OpenVINO JIT macros; PR #40967 is open/unmerged |
| 5 | [`libxsmm/TernOCL`](https://github.com/libxsmm/TernOCL) | BSD-3-Clause | OpenCL C Xe2 | inline vISA low-bit unpack, epilogue patterns, SWAR, codegen notes | B70/LNL only | Patterns only: SG16 + 2D block I/O, rewrite for DG2 SG8 |
| - | [`p3psi-boo/ucor-xe`](https://github.com/p3psi-boo/ucor-xe) | **No LICENSE** | C++20 Level Zero + OpenCL C, `libocloc.so` | 18 DG2 OpenCL C kernels: W4A16/W4A8 batched XMX, MoE prefill/decode, INT8 KV, sparse attention, vision, route | Arc A380 6 GB Linux: W4A8 129 tok/s single / 1,098 tok/s batch-15 | Ideas/patterns only, **do not copy** code unless license is added |
| - | `Blackwood416/Aurex`, `Aila`, `A770-Kernel-Optimization` | Aurex none; Aila MIT; skill MIT | SYCL/ESIMD + Level Zero and docs | `dpasw<8,8>`, 0-dummy grouping, `ocloc`/spill audit, OpenCL flag table | A770 desktop: BF16 ~92-94 TFLOPS, INT8 ~129.6 TOPS (ESIMD) | Reference only for matrix kernels (ESIMD, not OpenCL C) |
| - | `ef777/a770-qwen-xe1` | No license | llama.cpp SYCL/ESIMD patches | embeds inferzero `gemm_xw8.cl` unmodified | A770 Qwen3.8-27B prefill ~556 -> ~945 t/s with H8 | Use upstream `rizagp/inferzero` instead |
| - | `ggml-org/llama.cpp` SYCL/Vulkan DG2, `PrismML-Eng/llama.cpp`, `steveseguin/b70-optimization-lab` | MIT / MIT-0 | SYCL/Vulkan/ESIMD | algorithms, tiling, `xmx-compat.hpp` | B70/A770 numbers | Algorithm references, not OpenCL C integration |

Also checked: `intel/llvm`, `intel/llm-scaler`, `vllm-xpu-kernels`,
`intel/SyclKittens`, `intel/compute-runtime`, `intel/intel-graphics-compiler` —
Apache/MIT infrastructure, no reusable DG2 OpenCL C XMX kernels found. IGC
`IBiF_dpas.cl` / Khronos docs are useful for exact overload signatures.
`bashbaug/SimpleOpenCLSamples` (MIT) has minimal SG8/SG16 DPAS layout samples.

## Key implementation notes from the candidates

- **SG8 DPAS only** (`intel_reqd_sub_group_size(8)`), XeHP `int`/`int8` A
  operand; no 2D block I/O on DG2 (use 1D block reads/SLM/prepack).
- **256 GRF on DG2**: inferzero notes `-cl-intel-256-GRF-per-thread` may not
  survive native-binary loading and uses `-ze-opt-large-register-file`; verify
  with `ocloc disasm` and `zeKernelGetProperties` (spills/private/scratch).
- **int8 prompt GEMM pattern** (inferzero `gemm_xw8`/`gemm_x8`, arcint
  `0099`): pack activations to int8 per 32-block with scales, packed weight
  layouts `XW_PACKA/PACKW`, wide tiles, fused gate+up SwiGLU, DPAS k32.
  `dpasw` works in `gemm_xw8` big-tile form; `gemm_x8` MoE tile form failed on
  A770 ("no fused-EU pairing") — test per kernel.
- **MoE**: arcint `0103/0104` packs routed activations once and owns multiple
  row sets per subgroup; inferzero `moe_xw8` uses 16x32/16x16 tiles.
- **Attention**: openvino `sdpa_ocl_hpg_pa_prefill.cl` is real SG8 prefill
  attention (f16 heads 64-512, causal/window/sink); arcint SG8 flash-attn.
  inferzero A770 attention is DP4a because XMX attention was 1.4-1.6x slower
  there — do not force XMX into decode attention.
- **GDN**: inferzero `gdn_x.cl -DGDN_XMX8`; arcint
  `gated_delta_net_intel.cl`.
- **H8 rotation**: inferzero `h8.cl` / `h8r_*` changes numerics (KL-tested, not
  bit-exact to f32) and is disabled for some MoE paths. XeBit3 uses its own
  Hadamard/quant layout; do not adopt H8 blindly.
- **Licensing**: Apache-2.0/MIT/BSD-3 can be reused with LICENSE/NOTICE
  attribution. No-license (`ucor-xe`, Aurex) and GPL/AGPL repos are ideas only,
  not copy sources.

## Mapping to epic #63 tasks

| Task | Use from candidates |
|---|---|
| T1 dense XeBit3 SG8 | inferzero `gemm_x8`/`gemm_xw8` int8 activation packing and tile shapes; arcint `0099`/`0102` SG8 sample; `e2.c` minimal Level Zero/SPIR-V + GEMM skeleton |
| T2b adapt/compare | standalone harness and head-to-head comparison of the above candidates against our SG8 kernels; adopt the fastest clean implementation per family |
| T3 MoE W3A8/fast decode | inferzero `gemm_x8 -DMOE_TILES`, `moe_xw8`, `gemm_xw8`; arcint `0103`/`0104` MoE row-sets |
| T4 HC | inferzero `gemm_x8` layout/reuse patterns; verify W8A16/W3A8 codegen |
| T5 QSA/GDN | openvino `sdpa_ocl_hpg_pa_prefill.cl` + arcint flash-attn; GDN from inferzero `gdn_x.cl` and arcint |
| T6 LM head/PLE | dense GEMM packing/tile patterns; keep M=1 SIMD if faster |
| T7 DG2 prepack/load | inferzero `clrt.h`, `XW_PACKA/PACKW`, `kind_defaults.h`; 256-GRF load flag check; prepack at model load |
| T9 long prompts | inferzero/arcint pitfalls on A770; verify workspace/VRAM |

## A770M validation (T2b, GPU phase 2026-12-14)

Harness on A770M (`renderD129`, `8086:5690`, iGPU not exposed), 30 iters /
5 warmup, device-timestamp ms, numeric PASS vs CPU oracle for every candidate
(max rel 1e-7..1.6e-5). All bins built with
`-cl-intel-256-GRF-per-thread` (static `.ze_info grf_count=256`) and loaded
with `pBuildFlags="-ze-opt-large-register-file"`; without the flag
`inf_big_m256` went 0.0503 -> 0.0893 ms and `moe_id_nr2` 0.6977 -> 0.8415 ms.

### MoE gate/up (N=512 K=2048 topk=8 NE=256; M=29 = 232 pairs, M=512 = 4096)

| candidate | M=29 ms / eff TOPS | M=128 ms | M=512 ms / eff TOPS | GRF/SIMD/SLM/priv/spill |
|---|---|---|---|---|
| inferzero `moe_xw8` (W8 101 NC2 WGX2 PF1) | 0.7489 / 0.65 | 1.0584 | 1.4251 / 6.03 | 256/8/0/2112/0 |
| inferzero `moe_x8` (`gemm_x8 -DMOE_TILES` dpas) | 0.6937 / 0.70 | 1.0173 | 1.4716 / 5.84 | 256/8/0/0/0 |
| inferzero `moe_x8_dpasw` | 0.7069 / 0.69 | 0.9721 | 1.3512 / 6.36 | 256/8/0/0/0 |
| inferzero `moe_rg_iq4xs` (raw SG8) | 0.8808 / 0.55 | 1.3805 | 2.0328 / 4.23 | 256/8/32/0/0 |
| inferzero `moe_rg_iq4xs_dpasw` | 0.8284 / 0.59 | 1.3038 | 1.9221 / 4.47 | 256/8/32/0/0 |
| arcint `mul_mm_id_i8_sg8` NR=1 IQ4_XS | 0.7941 / 0.61 | 1.2450 | 1.3553 / 6.34 | 256/8/0/0/0 |
| arcint `mul_mm_id_i8_sg8` NR=2 IQ4_XS | 0.6977 / 0.70 | 1.0862 | 1.1856 / 7.25 | 256/8/0/0/0 |

Down N=2048 K=512: M=29 best `moe_x8_dpasw` 0.5718 ms, `moe_xw8` 0.5876,
`moe_id_nr2` 0.7014; M=512 best `moe_id_nr2` 1.2246 ms (7.01 eff TOPS),
`moe_x8_dpasw` 1.3156. At M=29 the 16/32-slot tiles have 11-22x padding
(160 tiles for 232 pairs): padding TOPS 7-15 while effective 0.55-0.70.
Per-slot/small tiles are needed for M=29; prompt-tile GEMMs win for M>=512.

### `dpasw` on A770M/IGC 2.28.4 (all numeric PASS)

- `gemm_xw8` big tile: Mpad256 N2048 K2048 0.0503 ms (42.69 pad TOPS) vs
  plain DPAS 0.0799 ms (26.89); M=512 0.0914 (47.01) vs 0.1050 (40.89).
  On N=1536 K=5120 M=29 plain DPAS 0.2562 is faster than DPASW 0.2789.
- `gemm_x8 -DMOE_TILES` DPASW: PASS, 0 spill (max rel 7.12e-6); M=512
  1.3512 vs 1.4716 ms (+8%), M=29 0.7069 vs 0.6937. The earlier note that
  MoE-tile `dpasw` failed on A770 was not reproduced on this A770M/IGC.
- `moe_rg` SG8 IQ4_XS DPASW: PASS, 0 spill (max rel 4.98e-6); M=29 0.8284
  vs 0.8808 (-6%), M=512 1.9221 vs 2.0328 (-5.5%).

### Dense M=29 (pad32) vs T1 SG8

| candidate | N=8192 K=2048 ms/eff TOPS | N=1536 K=5120 ms/eff TOPS |
|---|---|---|
| T1 baseline `m32_sk4` | 0.163 / 5.97 | 0.134 / 3.41 |
| inferzero `inf_32x16` packed+DB | **0.0898 / 10.83** | **0.1026 / 4.45** |
| inferzero `inf_32x32` | 0.1022 / 9.52 | 0.1430 / 3.19 |
| arcint `q4_0` | 0.1045 / 9.32 | 0.1570 / 2.91 |
| arcint `q8_0` | 0.1679 / 5.80 | 0.1462 / 3.12 |
| inferzero `inf_big_m256` (Mpad256 DPASW) | 0.0768 / 12.68 | 0.2789 / 1.64 |
| e2 `k_gemm_dpas_small` | 0.1819 / 5.35 | 0.0894 / 5.10 |

### Recommendation for T3

- Primary short-M skeleton: inferzero `moe_rg` SG8 with our 3b/4b group-16
  XeBit3 decoder (raw row decode, no W8 materialisation, 0 spill, DPASW
  verified) plus a small/per-slot tile (avoid 16/32-slot padding at M=29).
- Long-M (>=512): arcint `mul_mm_id_i8_sg8` NR=2 (1.186 ms / 7.25 eff TOPS
  gate-up; NR=4 spills).
- W8 fallback/reference: inferzero `gemm_x8 -DMOE_TILES` DPASW / `moe_xw8`.
- Dense XeBit3 candidates are faster than T1 `m32_sk4` but dense XeBit3 is 0%
  of this checkpoint (only routed experts are XeBit3); keep for other tiers.

## T2c static adaptation of arcint prefill patches

Extracted prefill workflow from arcint (`PREFILL-ANALYSIS.md` in scratch):
activations are int8 per-256 blocks packed as `xq[k/32][tp][32B]` + `xd[k/256][tp]`
(8 tokens x 32 B = one `block_read8`). Dense SG8 GEMM uses WG=8/TMM=32,
K%256==0, ncols>=16. MoE row-sets sort route pairs `p=token*topk+slot` by
expert into 32-pair tiles `int4(e, first, count, 0)`; a subgroup owns `NR`
sets of 8 weight rows and reuses one A load. `ID_NOAF` drove +12.2% on A770
coder @4K (1,915 -> 2,150 t/s). Correction: the 1,344.4 t/s @4K number is
Qwen3.6-27B-A3B-Coder (not 35B): ub512, mixed quant, q8_0:q4_0 KV, MTP4.

Adapted in `/tmp/opencode/t2c-arcint/adapted/`: XeBit3 3b/4b group-16 SG8
decoder, MoE row-sets `mul_mm_id_xebit3_i8_sg8.cl`, dense/quant template
`mul_mm_xebit3_i8_sg8.cl`, route tiles. CPU ocloc for `dg2-g10-a0`: all
NR1-4/TMM8-64/3b/4b configs 0 spill, grf=256, SIMD8 (MoE 3b NR2 TMM32:
8 static dpas; dense 32 dpas). Without 256-GRF flag spill 1376 B; full
subblock unroll spill 3584 B. GDN `gated_delta_net_intel.cl` A770 form:
0 spill, 256 GRF, 49,408 B SLM, 0 dpas (head dim 128). Flash-attn:
`flash_attn_port.cl`/`flash_attn_dec27.cl` are Xe2 SG16 + 2D block IO (0 dpas
on DG2); DG2 SG8 prompt attention is `flash_attn_dpas.cl`; at `5648aab` it
needs `const int bkv0 = 0;` at line 683 to compile SG8 (then 0 spill,
96/48 dpas, SLM 46,080/25,600 B). No GPU timings in the static phase.

## Remaining open questions

- XeBit3 3b/4b group-16 decoder is not in any reference; implement in T3
  (`moe_rg` / arcint NR=2) and validate on A770M.
- Attention: OpenVINO SG8 prefill is macro-coupled; decide own rewrite vs
  extraction in T5.
- GDN: inferzero SG8 GDN compiles with SLM 61,696 B and spill 5664 B; needs
  spill/tile work in T5.
- `ucor-xe` has no license; ask the author for a license before considering
  its W4A8/MoE code.
