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
| 1 | [`marfrit/arcint`](https://github.com/marfrit/arcint) | Apache-2.0 (llama.cpp patches also MIT) | C++ / llama.cpp `ggml-opencl`, OpenCL C | SG8 int8 DPAS GEMM `mul_mm_q40_i8_sg8.cl`, Q4_K int8 DPAS, MoE row-sets `mul_mm_id_i8_sg8.cl`; `gated_delta_net_intel.cl`; SG8 flash-attn; `docs/a770-reference.md` | A770: Llama2-7B Q4_0 pp512 2,813 t/s; Qwen3.6-35B-A3B prefill 1,344 t/s @4K, decode 76.4 t/s served | Port kernels; A770 paths untested after 1.7.0 |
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

## Open questions (must be verified on A770M, not assumed)

- Do inferzero/arcint SG8 kernels emit `dpas` on our IGC 2.28.4/2.43.9 and
  pass numeric parity on A770M?
- Which of `gemm_xw8` (`dpasw`) vs `gemm_x8` (dpas) is fastest/safest on
  A770M for XeBit3 M=29 prefill?
- Does 256-GRF survive `xe-serve`'s AOT load path, or need
  `-ze-opt-large-register-file`/runtime property checks?
- Attention: is openvino/arcint SG8 prefill attention worth porting before
  shipping T3/T4/T5, or is our own SG8 rewrite simpler?
- `ucor-xe` has no license; if its W4A8/MoE design is valuable, ask the
  author for a license rather than copying.
