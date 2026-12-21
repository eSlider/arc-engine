# Qwen4 ViT weight prepack audit (#111)

Research slice for epic #101 (external scan lead H5): can a one-time 16-bit
weight prepack reduce cold-image ViT encode latency? **Result: clean negative.**
The raw row-major weights reach the XMX GEMM through one hardware 2D LSC
transpose load per 16x16 tile, which is already cheaper than a prepacked
contiguous block load on this tower. Prepacking is bit-exact but regresses
encode wall time by 3.8–5.7 % and adds ~0.23 s of host load time, so
`B70_VIT_PREPACK` stays opt-in and off by default. Attention and FFN
(`up`/`down`) dominate encode time, not weight transpose.

## Audit

- `b70-engine/src/models/qwen35_vision.hpp`: `Encoder` uploads every GGUF ViT
  matrix once with `put()` and keeps the raw row-major bytes on the encoder
  card. `matmul()` dispatches 16-bit matrices with `rows % 16 == 0 &&
  cols % 16 == 0` to the XMX kernel; everything else uses the scalar
  `detail::Matmul` fallback.
- `shared/xe2_vit_ops.hpp`: `Gemm<WT, FAST_FP16>` loads the B operand with
  `esx::lsc_load_2d<uint32_t, 8, 16, 1, true>` (16 channels x 16 K, hardware
  transpose into DPAS VNNI-2 order) during every encode. Exact mode splits FP32
  activations into hi+lo 16-bit halves and runs two DPAS per sub-tile;
  `FAST_FP16` (1-pass) rounds once and runs one DPAS. Attention has its own K/V
  prepack per encode; LayerNorm, RoPE and the merger use the same launchers.
- `shared/xe2_vit_preproc.hpp`: GPU patchify/resize (Bicubic) and the tap cache
  are unchanged. Patchify is <1 % of encode time.
- `docs/vision-picture-cache.md`: picture cache hit/refresh/eviction and
  projector identity semantics are untouched. A cache hit performs no encode;
  the measurements below cover only the encode path for a new picture.

## Measurement setup

Arc B580 (third card, isolated run with the production engine stopped),
`mmproj-F16.gguf` (27-block `qwen3vl_merger` tower), synthetic RGB input:

- 1024x768 screenshot-like crop -> 540 merged rows (2160 patches);
- 512x512 crop -> 256 merged rows (1024 patches).

`b70-engine/tests/vit_encode_bench.cpp` loads only the mmproj, encodes once
cold (geometry upload / tap setup) and then reports the median of 15 warm
same-geometry encodes. "Raw" is the default path; "prepack" is
`B70_VIT_PREPACK=1` with one-time host packing to DPAS B tiles at model load.

### Encode latency

| case | raw | prepack | delta |
| --- | ---: | ---: | ---: |
| 1024x768 exact, cold geometry | 115.99 ms | 119.30 ms | +2.9 % |
| 1024x768 exact, warm median | 113.50 ms | 117.85 ms | +3.8 % |
| 1024x768 `FAST_FP16`, warm median | 103.27 ms | 108.61 ms | +5.2 % |
| 512x512 exact, cold geometry | 45.07 ms | 48.00 ms | +6.5 % |
| 512x512 exact, warm median | 45.87 ms | 47.84 ms | +4.3 % |
| 512x512 `FAST_FP16`, warm median | 41.13 ms | 43.50 ms | +5.7 % |
| model load (`mmproj-F16`) | 0.37–0.39 s | 0.60–0.61 s | +~0.23 s |
| encoder device bytes | 1,032,950,720 B | 1,032,950,720 B | 0 B |

Prepack replaces the raw upload rather than duplicating it, so steady-state
VRAM is unchanged (1,032,950,720 B for weights plus scratch with the default
tower dimensions and 576 max merged rows). The cost is host packing time at
load. `B70_VIT_PREPACK=1` fails closed at load if `B70_VIT_XMX=0`.

### Phase profile (`B70_PROF=1 B70_VIT_PROF=1`, 1024x768 exact)

`B70_VIT_PROF=1` inserts queue barriers between encode phases; use it only for
phase attribution (unprofiled A/B numbers are from the table above; the
profiled total includes a few milliseconds of barrier overhead).

| phase | raw ms | raw share | prepack ms |
| --- | ---: | ---: | ---: |
| geometry (cold) | 1.92 | 1.6 % | 1.42 |
| GPU preproc + patchify | 0.59 | 0.5 % | 0.54 |
| patch projection | 2.27 | 1.9 % | 0.52 |
| LayerNorm (2/block + post) | 3.98 | 3.4 % | 3.93 |
| qkv | 13.03 | 11.1 % | 15.94 |
| RoPE | 2.74 | 2.3 % | 2.73 |
| attention | 30.28 | 25.8 % | 29.26 |
| out | 5.59 | 4.8 % | 6.32 |
| FFN up | 25.56 | 21.7 % | 28.98 |
| FFN down | 29.32 | 24.9 % | 27.83 |
| merger (mm.0 + mm.2) | 1.40 | 1.2 % | 1.42 |
| output D2H | 0.89 | 0.8 % | 0.85 |
| total | 117.56 | 100 % | 119.72 |

At 512x512 the same split is attention ~15 %, FFN up+down ~54 %, qkv ~15 %,
LayerNorm ~3.9 %, out ~6.5 %. The prepacked kernel moves work between GEMM
shapes (qkv/up slower, down faster) without reducing the total; attention and
FFN remain the dominant phases. A contiguous block load does not beat the
hardware transpose load for this tower.

## Parity and fallback

- `b70-engine/tests/vit_prepack_gpu_test.cpp`: 14 GPU cases covering F16 and
  BF16 weights, exact and `FAST_FP16`, bias-only, GELU (`tanh`/`erf`) and
  residual epilogues over `rows x cols` = 32x32, 96x128 and 64x64 with
  non-tile-multiple token counts. Every packed output is bitwise identical
  (`memcmp`) to the raw path.
- Full encode outputs for the 1024x768 and 512x512 pictures are bitwise
  identical between raw and prepack builds in both exact and `FAST_FP16` modes
  (same per-picture SHA-256: exact `517bcf7f...a5fdef` /
  `29ea3a15...c31ee8f8`, fast `8a4eba0c...204eb9c` /
  `1ad25ded...fe526bf`).
- `shared/test_shared_cpu.cpp` (`test_vit_prepack_layout`) checks the host
  tile order, VNNI pair placement and dimension guards without a device.
- `shared/vit_pack.hpp` implements the host-only bit-exact reorder: tiles are
  `[row_block][k_block][k_pair 0..7][channel 0..15][2 halfs]`.
- Raw and packed paths instantiate separate AOT kernels. Standalone AOT
  encoder binaries pass the spill gate with 0 spilling kernels. The full engine
  AOT G21 build adds four packed `Gemm<..., PACKED=true>` instantiations, all at
  0 B spill; the only spilling kernels remain the pre-existing
  `GqaFlashAttn256Fa2Kernel` (f16/q8) and `QsaSparseAttn256XmxQ8Kernel`
  (3 kernels / 63,488 B total).

## Reproduce

```bash
source /opt/intel/oneapi/setvars.sh
eval "$(OCLOC_DIR=.ocloc bash scripts/bootstrap-ocloc.sh)"
icpx -fsycl -O2 -std=c++20 -fsycl-targets=intel_gpu_bmg_g21 -I shared \
     b70-engine/tests/vit_prepack_gpu_test.cpp -o /tmp/vit_prepack_gpu_test
icpx -fsycl -O2 -std=c++20 -fsycl-targets=intel_gpu_bmg_g21 -I shared \
     b70-engine/tests/vit_encode_bench.cpp -o /tmp/vit_encode_bench

/tmp/vit_prepack_gpu_test 2
/tmp/vit_encode_bench /path/mmproj-F16.gguf 2
B70_VIT_PREPACK=1 /tmp/vit_encode_bench /path/mmproj-F16.gguf 2
B70_PROF=1 B70_VIT_PROF=1 /tmp/vit_encode_bench /path/mmproj-F16.gguf 2
```

`B70_VIT_PROF=1` requires `B70_PROF=1` (profiling queue); without it the flag
prints a warning and disables phase barriers. `B70_VIT_PREPACK` is kept as an
opt-in research switch for reproducing this negative; defaults are unchanged.

The follow-up attention tiling / K-V reuse audit (#135) is also a clean
negative: the existing prepacked attention kernel remains the hot path, an
SLM-shared prototype regressed encode wall by 9–21 %, and the 256-GRF
two-query-block variant spills under IGC 2.28.4. Baseline numbers, parity and
measurements are in [benches.md](benches.md).
