# xe-serve review: XeBit quants, claimed speeds, and DG2

Reviewed `SergiioB/xe-serve` @ `7673686` (v0.14.x, Apache-2.0) on 2026-12-13:
what it is, what its quantization formats are, what its speed numbers mean, and
whether it runs on the A770M. Built and probed in Docker on this box.

**Verdict: it does not run on DG2/Xe1.** The engine is Xe2-only by construction,
and the gap is a hardware ISA feature, not a flag. Everything below is either
measured here or cited from the repo.

## What it is

A standalone C++20 inference engine on Intel Level Zero with prebuilt Xe2
kernels (`bmg_g21` = B570/B580/Pro B50/B60, `bmg_g31` = B65/B70), an
OpenAI/Anthropic/Responses API server, MoE expert streaming
(`VRAM -> RAM -> O_DIRECT NVMe`), PLE n-gram tables, n-gram drafting
("MTP-K") and a DFlash-2 drafter. No oneAPI, no SYCL, no Python at runtime.

## Quants: XeBit

The tier names are **effective bits per weight**, not bit widths:
`8 · decoder_weight_bytes / decoder_params` (`tools/xe_census.py:9,833`), i.e.
XeBit4.3 = 4.293 bpw, 4.9 = 4.906, 6.1 = 6.113, 8.6 = 8.555.

- Two-stage group-16: `Ŵ[n,k] = d_row[n] · q[n,k] · u[n,k/16]`, `q ∈ [-8..7]`
  (3-bit variant `[-4..3]`), `u ∈ 1..16` stored as 4-bit, `d_row` FP32 per row.
  Symmetric only, no mins/zero points, `GROUP_SIZE=16`, `HAD_BLOCK=128`
  (`tools/quantize_qwen4_xebit.py:43-45,289-323`). Cost 4 + 0.25 + 32/K ≈
  **4.26 bpw** (XeBit4) / **3.255 bpw** (XeBit3).
- Mixed precision is per module role, not per layer: dense + shared expert
  `int8_had128` (8.008 bpw), routed MoE gate/up/down at 3/4/8 bits, embed BF16,
  lm_head BF16.
- Kernels: decode M=1..8 is FP32 FMA GEMV; prefill M>8 is W4A8 int8 DPAS; int8
  tiers use BF16 DPAS (`kernels/qwen4_i8_tiers.cl:16-27`). 0-spill is an
  enforced build gate (`kernels/build_all.sh:236`).
- **GGUF is rejected fail-closed** (`src/main.cpp:144-148`); the quantizer takes
  HF BF16/FP8 safetensors. Our IQ2_S cannot be converted, and there is no
  IQ2-class tier by design (lowest shipped 3.78 bpw; the docs choose MoE
  caching "rather than destructive 2-bit quantization").
- PLE tables: 160 003 584 rows × 128 values; `int8_row128` = 130 B/row
  (8.125 bpw, 19.4 GiB), `lm4` = 64 B/row (4.0 bpw, 9.54 GiB, 20.12 dB SQNR).
  Our llama.cpp `--ple` IQ4_NL table is 11.52 GB, so theirs is ~6–11 % smaller
  at similar precision.
- KV: `int8` (I8 + FP32 scale per token/head) and `k8v4` (INT8-K + 4-bit
  manifold V) — no BF16-KV baseline or PPL published; only `kl_p99` deltas.

## Speed claims: real, but Xe2 and mostly 32 GB

All author numbers come from **one Arc Pro B70 (32 GB)**, and the v0.14.0
headline (132.1 serial / 174.1 MTP-K2 / 183.3 DFlash-7) is sampled T=1.0 on a
~60-token prompt with 160–256 output tokens and BF16 KV
(`tools/xe_release_bench.py:45-50,740-742`).

The rows that matter for a 16 GB card:

| card | config | result | note |
|---|---|---|---|
| B580 12 GB | XeBit4.3, INT8 KV, 118.7K ctx | **59.2 tok/s** | closest analogue to our regime (greedy, plain) |
| B50 16 GB | XeBit4.3, MTP-K2, 64K | 39–44 plain, **77.9** with MTP | 16 GB forces MoE streaming |
| B50 16 GB | 82-request RAG workload | 42.3 | real workload, 128K configured but not filled |
| B65 32 GB, 1M ctx | k8v4 + DFlash-7 | 78.2 | 27.7 GiB VRAM for 1 048 320 tokens |

Genuine engineering: `96/96 ndiff=0` parity receipts, self-retractions in the
changelog, explicit "not live silicon" boundaries. Marketing artefacts to
discount: TP=2 values bolded next to 1× rows, `536.1 tok/s` quoted without the
word "aggregate" (32 streams), duplicate `C=32` values 536.14 vs 593.37, and a
2.2× DFlash outlier in the changelog. Depth penalty on native cards is ~15 %
(B580 69.4 → 59.2 at 118.7K), not the 3× some rows imply.

## DG2/Xe1: builds and starts, cannot load a model

Built from source in Docker here (no GPU needed for the build):

```
docker build -t xe-serve:local .        # 411 MB runtime image, kernels built by ocloc for bmg_g21+g31
docker run --rm --device /dev/dri ... xe-serve:local --list-devices
  [0] Intel(R) Arc(TM) A770M Graphics | pci=0x5690 | ip=12.55.8 | arch=spirv-jit | VRAM=15.11 GiB
  [1] Intel(R) Iris(R) Xe Graphics     | pci=0x46a6 | ip=12.3.0  | arch=spirv-jit
```

`arch=spirv-jit` is the fallback: `src/l0_runtime.cpp:197-210` accepts only
Xe2 IPs (20.1/20.2 or PCI `0xE20x/E21x/E22x`) and clears the arch tag otherwise.
The SPIR-V path then dies at model load, because the kernels use Xe2's LSC 2-D
block reads. Compiling the repo's own 27 kernel modules for `dg2_g10` with the
project's documented toolchain (ocloc 26.05 / IGC 2.28.4) gives **19/27 modules
failing, 960 of 1062 kernels (90 %)**, all on
`intel_sub_group_2d_block_read_16b_32r16x2c` being undeclared
(`kernels/xe2_ops.cl:3314`, `qwen4_ops.cl:405`, `qwen4_moe_kernels.cl:129`).
The A770M's `clinfo` does not expose `cl_intel_subgroup_2d_block_io`. At runtime
`zeModuleCreate` returns `0x70000004` with "LSC not supported on this platform".
The 8 modules that do compile then trip the 0-spill gate
(`src/l0_runtime.cpp:485-505`).

Not the blockers: DPAS int8/BF16, subgroup 16, 256 GRF, 64 KiB SLM — all legal
on DG2. A port means rewriting ~497 2-D block-I/O sites across ~108 kernels
into per-lane `block_read8` + SLM staging and re-tuning against DG2's 16-EU
Xe-cores: an Xe1 re-port, not a patch.

## What we take from it

- The format idea (group-16 two-stage scale, FP32 row scale) is a cheaper
  decode than IQ2's LUT gather, which matches our own finding that the IQ
  mat-vec is LDS-address-divergence bound. But it needs XMX-friendly packing
  *and* an ISA we can program; DG2 has DPAS, so the packing idea is portable
  even though their kernels are not.
- Their B50 16 GB numbers (39–44 plain, 78 with MTP) are a plausible ceiling
  for a 4.3 bpw model streamed on 16 GB — our IQ2_S at 2.5 bpw already runs
  30.6 tok/s plain / 70 with n-gram on DG2 at 128–256K context, so there is no
  regime where switching engines wins for us today.
- Nothing to adopt in llama.cpp beyond what we already do (n-gram drafting,
  MoE-aware mat-vec, KV int8-equivalent q8_0).

## Fork status: `eSlider/xe-serve`, branch `dg2`

Started 2026-12-13, first commit `9d77eaa` (pushed, not upstreamed).

Working already:
- DG2 detected as `arch=acm_g10` (`ip 12.55/56/57`, PCI `0x5690-0x56CF`) instead
  of `spirv-jit`; `--list-devices` on the A770M shows `arch=acm_g10`.
- `KERNEL_DEVS`/`KERNEL_GATE_FREE_DEVS`/`ALLOW_MISSING_KERNELS` build knobs and
  `-DXE_TARGET_DG2` for the DG2 pass; the Dockerfile forwards them.
- 8 of 27 kernel modules compile for `acm_g10` unchanged; the DG2 emulation of
  the 2-D block IO API (`kernels/dg2_block_io.h`, per `SPV_INTEL_2d_block_io`
  mapping, per-lane loads, prefetch as no-op) compiles standalone for all six
  helper forms.
- Integrated GPUs are refused in `L0Runtime` and in `main` (empty arch tag
  requires `--force-spirv`), so an iGPU cannot be selected by `--device 0`.

Blocker at this commit: compiling a whole module with the helpers inlined
(`xebit3_kernels.cl`) crashes ocloc/IGC with `malloc(): invalid size` — a
compiler bug, not a source error (the same file compiles for `bmg_g21`). Next:
bisect the entry point, try `noinline`, split the module, then port
`qwen4_ops`/`qwen4_moe_kernels`/`qwen4_i8_tiers`/`hf_int4_kernels`.

Prior art: `p3psi-boo/ucor-xe` is a DG2-targeted engine whose 18 kernel files
all compile for `dg2_g10` because it avoids 2-D block IO entirely (weights laid
out for 1-D `intel_sub_group_block_read*` + SLM staging). No license, so the
idea is reusable, not the code.

## Fork update: all 27 kernel modules build for DG2

Commit `ce1e621` on `eSlider/xe-serve` branch `dg2`: **27/27 modules build for
`acm_g10`**, and the two Xe2 targets still build 27/27. What fixed IGC's
`malloc(): invalid size (unsorted)`:

1. the emulation helpers are `noinline` — inlining them into a whole module
   reproduces the crash;
2. kernels written directly against the Xe2 LSC *flat* block-read builtins crash
   DG2 codegen even when unreachable, so they are guarded out for `acm_g10`
   (`xebit3` 256M prefill, and the flat-only prefill kernels in `hf_int4`,
   `qwen4_i8_tiers`, `qwen4_moe_kernels`);
3. the `#if` guard must include the kernel's `intel_reqd_sub_group_size`
   attribute line, or the attribute lands on the next declaration.

Remaining spills on DG2 (throughput, not correctness): `xe2_ops` 8/64 (4192 B),
`qwen3_verify_shared_kv` 1/1 (8192 B), `qwen4_dflash2` 2/29 (1376 B),
`xebit3_kernels` 2/11 (3168 B), `qwen4_moe_kernels` 12/86 (12896 B),
`hf_int4_kernels` 12/74 (7456 B), `qwen4_i8_tiers` 3/31 (8064 B); the XeBit DPAS
decode kernels are 0-spill.

Still unproven: loading a real XeBit checkpoint and producing a token, plus
numeric parity. That is the next milestone.

## Final outcome (2026-12-15)

The DG2 port is complete on the native OpenCL C + Level Zero stack: 31 modules
with native SG8 DPAS kernels for XeBit3 MoE, HC, QSA/GDN, LMH/PLE/dense,
DFlash2 and grouped verify. On the A770M, XeBit3 full-resident + DFlash K=3
reaches **100–121 t/s decode** (29–4096 tokens) and full-resident plain prefill
**835–889 t/s**; long prompts up to 4096 tokens are stable. PLE is host-RAM
`ram-pinned, mlock=yes`. Details and tables: `docs/xe-serve-dg2-progress.md`;
history: `docs/xe-serve-dg2-verdict.md`. llama.cpp remains the serving stack.
