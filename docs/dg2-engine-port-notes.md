# DG2 (A770M) port notes — what others already found

Research for bringing `arc-engine` (Xe2/Battlemage) to DG2/Xe-HPG, plus pointers to
projects that already walked this road. Keep this current: it decides which DG2
paths are worth writing and which are known dead ends.

## Same-direction projects found on GitHub

**Strata** (a B70 SYCL engine ported to A770, several forks: `samsonnguyen/Strata_B70`,
`simplexai-labs/PolyStrata`, `orca-zhang/Strata-A770`, `Niko1221/Strata`) is the closest
prior art: same shape of engine, same class of kernels, explicit note "A770 port".

From `Strata_B70/docs/INTEL_A770_ISSUES.md`:

- **IGC crashes on `joint_matrix` (XMX) kernels for DG2.** `ocloc` dies with a floating
  point exception on `xmx_gemm_iq`, `qsa_prompt_attn_xmx`, `xmx_int8_bench`; "fp16
  `joint_matrix` was the common factor". Their port builds with
  `-DSTRATA_SYCL_NO_XMX=ON`.
- The three int8 XMX variants that did compile were **1.4-3x slower than scalar DP4a**,
  and one **hung the GPU**. No reproducible win recorded.
- **No fp64 on A770.** AOT builds using `double` fail with "Double type is not supported
  on this platform"; the workaround is `IGC_EnableDPEmulation=1
  OverrideDefaultFP64Settings=1` at build and run time. Our engine accumulates some norms
  in double, so this will matter.
- Runtime env they settled on: `UR_L0_ENABLE_RELAXED_ALLOCATION_LIMITS=1`,
  `ZES_ENABLE_SYSMAN=1`, `SYCL_CACHE_PERSISTENT=0`, `ONEAPI_DEVICE_SELECTOR=level_zero:0`.
- `docs/INTEL_A770.md`: GPU-only run of a much larger model (125B MoE with streamed
  experts) reaches 9.75 tok/s; host+GPU plan 8.0-8.7 tok/s. Not directly comparable to our
  35B-A3B, but it shows the non-XMX SYCL path on DG2 is not fast by itself.
- `Niko1221/Strata` issue #5505: on A770 `matrix_combinations` reports s8 shapes as
  `nsize=8, ksize=32`; relaxing the gate to run `8x16x32` **executed but produced wrong
  results** (1e4-1e7 relative error). Their conclusion: on Alchemist the shape must be
  validated **numerically**, not only through `matrix_combinations`.

From llama.cpp (DG2-relevant PRs/issues):

- **#32003** (QSA + SYCL/XMX tuning, measured on B60 + A770):
  - "sg8 mmvq for Alchemist: compiles and dispatches on A770 but the kernel does not
    complete" - SG8 matvec is not usable.
  - "sg8 fattn-dpas for Alchemist: sub-group 8 duplicate of the fattn-dpas body" **works**:
    tensor tg128 +5.4% at depth 32768, greedy output bit-identical.
- **#31574**: oneDNN fused SDPA was gated off for Alchemist at head_dim=64 for years;
  un-gating it gives pp2048 +49-64% and pp4096 +106% on A770. So DG2 prefill wins come
  from oneDNN SDPA, not from hand-written XMX tiles.
- **#32322**: SYCL MoE decode on A770 is host/launch-bound (~90 MUL_MAT_ID/token,
  ~0.96 ms submit interval, ~800 graph nodes); graph replay only +9.7%. Explains why our
  Vulkan path (26-31 tok/s) beats the SYCL one (3-4 tok/s) on this box.
- **#29245 / #30156 / #31428**: Xe-HPG XMX combinations are `f16 8x8x16` and
  `bf16 8x8x16` only, sub-group 8; AOT builds must not instantiate the SG16 tiles at all.

Independent reference: `dkhaldi/sycl_joint_matrix_kernels` documents DG2 GEMM tuning
(`-DSG_SIZE=8 -DSLM`), i.e. DG2 XMX is possible through `joint_matrix` with 8-wide
sub-groups.

## What this changes in our plan

1. **Correctness first means no XMX on DG2.** `B70_HAS_XMX=false` in the DG2 profile, and
   the `joint_matrix` kernels must not be instantiated for an `acm_g10` AOT build. The
   non-XMX path is the milestone; XMX is a later, risky optimisation.
2. **XMX, if we ever try it, is int8 `8x8x32` with numeric validation**, not fp16 16-wide
   tiles: fp16 `joint_matrix` is what crashed IGC for the Strata port, and their int8
   forms were slower than DP4a.
3. **Build flags to add for the DG2 target**: `IGC_EnableDPEmulation=1
   OverrideDefaultFP64Settings=1` (fp64 emulation) and, at run time,
   `UR_L0_ENABLE_RELAXED_ALLOCATION_LIMITS=1`.
4. **Expect the win to come from non-XMX code quality** (ESIMD/DP4a GEMV, grouped MoE,
   cache-friendly layouts), not from tensor cores. Compare against llama.cpp Vulkan
   (**26–31 tok/s** decode, **400–435 tok/s** prefill) before investing in XMX.
5. **Do not chase SG8 matvec** (hang on A770). SG8 DPAS for attention is the one SG8 path
   with a published win.

## Status of our port

- `shared/arch_config.hpp` + `DeviceCaps` (`shared/device.hpp`) exist; `B70_ARCH_DG2`
  is set by `scripts/build.sh` for `acm`/`dg2` AOT targets **and** for JIT via
  `B70_ARCH=dg2` (spir64) so the non-XMX profile can be exercised without AOT.
- **XMX launch sites are compile-time gated** (`if constexpr (B70_HAS_XMX)` in
  `xe2_gemv` / `xe2_ops` / `xe2_xebit4`); DG2 builds no longer instantiate the Xe2
  `joint_matrix` tiles.
- **Standalone DPAS on A770M** (`tools/xmx_test.cpp`): correctness hf **4.8e-08**,
  bf16 **3.2e-08**, s8 exact; naive throughput **5.8–6.0 TFLOPS** (tiling does not
  help). Same-card oneDNN f16 GEMM (`tools/dnn_gemm_bench.cpp`): **39.9–56.2 TFLOPS**
  — a hand-rolled dense GEMM is not worth chasing vs oneDNN.
  `docker/xmx-test.Dockerfile` ships a minimal oneAPI+IGC2 image that only runs
  that binary (for a second A770M host).
- **DG2 AOT link still fails** in IGC with a floating-point exception on several
  modules even after the XMX gates (so the crash was not only `joint_matrix`).
  The full engine runtime path on DG2 is **not usable yet**; keep serving A770M
  via llama.cpp Vulkan ([llama-sycl-dg2.md](llama-sycl-dg2.md)).
