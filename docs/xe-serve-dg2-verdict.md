# xe-serve on DG2/Xe1: outcome

## Final outcome (2026-12-15)

The FMA-shim stage below is the historical bring-up record. The DG2 port is
now complete on `origin/dg2` @ `01eb10a`: native SG8 XMX DPAS kernels for
XeBit3 MoE, HC, QSA/GDN, LMH/PLE/dense, DFlash2 and grouped verify, 31
modules, numeric oracles and 0-spill gates. Best A770M XeBit3 results:
full-resident + DFlash K=3 decode **100–121 t/s** at 29–4096 tokens
(prefill 225–719 t/s); full-resident plain prefill **835–889 t/s** / decode
51–69 t/s; long prompts up to 4096 tokens stable (no DEVICE_LOST); PLE
`ram-pinned, mlock=yes`. Details and full tables:
`docs/xe-serve-dg2-progress.md`. llama.cpp remains the serving stack.

**Verdict: xe-serve produces correct output on the A770M with a DG2 FMA shim
for DPAS.** It loads, serves, generates coherent tokens, and can be benchmarked
on short prompts. It is still far slower than llama.cpp, and long prompts can
lose the device.

Tested 2026-12-13/14 on the local Arc A770M (pci `0x5690`, `ip=12.55.8`,
`arch=acm_g10`, 15.11 GiB), Docker only, fork `eSlider/xe-serve` branch `dg2`,
checkpoint `SergiioB/Qwen4-35B-A3B-XeBit3` (16.24 GiB).

**Correction (2026-12-14):** an earlier version of this document said IGC
"does not emit DPAS for DG2". That was wrong. IGC drops DPAS for the Xe2 SG16
`short`/`short8` overloads on DG2, but emits it for the XeHP SG8 `int`/`int8`
overloads. The details are below.

## What works

- All 27 kernel modules build and load for `acm_g10` (commits `e762e56`,
  `07122e2`). The device is detected as the dGPU; the iGPU is refused.
- The 2-D block-I/O emulation in `kernels/dg2_block_io.h` is spec-correct
  (`coord` in elements, `width`/`pitch` in bytes, out-of-bounds = 0), proven by
  a committed numeric oracle (`tests/dg2_block_io_oracle.*`, commit `7917c3b`).
- The FMA DPAS shim in `kernels/dg2_dpas.h` (active only for `XE_TARGET_DG2`)
  gives numerically correct SG16 DPAS results on the A770M (commit `5cea419`).
- The server boots, `/v1/models` answers, prefill and decode complete, and the
  model returns coherent, deterministic text.

## DPAS on DG2: what the compiler actually does

### The Xe2 SG16 overloads emit zero DPAS

The engine calls the Xe2 SG16 overloads
(`intel_sub_group_bf16_bf16_matrix_mad_k16(short8, int8, float8)` and the fp16 /
int8 friends). On `bmg_g21` they compile to a real instruction:

```
dpas.8x8 (16|M0)  r7:f  null:f  r19:bf  r15.0:bf
```

On `dg2-g10-a0` they compile to **zero** `dpas`, and the value is produced by
`send.dc1 ... dword scattering write` from registers nothing wrote. The result
is poison; in the engine it surfaced as `NaN`, the router emitted its
no-candidate sentinel `9999`, and the server failed closed.

Disassembly of all 27 `*_acm_g10.bin` modules (1038 kernels) shows **zero
`dpas` instructions anywhere**.

The cause is the overload, not the compiler version: the `short*` A-operand
overloads map to `__builtin_IB_sub_group16_fdpas_*`, which is gated to
`hasExecSize16DPAS()` (`IGFX_XE_HPC_CORE`, PVC only). Intel IGC 2.28.4
(ocloc 26.05.37020.3) and the latest published IGC 2.43.9 (ocloc
26.44.40734.8) behave the same. Device strings `dg2`, `dg2-g10`, `dg2-g10-a0`,
`dg2-g11`, `dg2-g12`, `acm_g10`, `-cl-std=CL2.0/CL3.0`, 128/256 GRF and SG8/SG16
do not change it. `-enableDPASBFHF` is accepted but only toggles a workaround
(`replaceHFBFwithFloat`); it does not lower these overloads. `pvc` and
`bmg-g21` emit it.

### The XeHP SG8 overloads do emit DPAS, but only work in SG8 kernels

The `int`/`int8` A-operand XeHP overloads (two bf16/fp16 packed per 32-bit int)
emit real `dpas` on DG2 in both IGC versions:

```
bf16: dpas.8x1 (8|M0) r16:f null:f r4:bf r13.0:bf
      dpas.8x8 (8|M0) r20:f null:f r12:bf r4.0:bf
fp16: dpas.8x1 (8|M0) r16:f null:f r4:hf r13.0:hf
      dpas.8x8 (8|M0) r20:f null:f r12:hf r4.0:hf
```

A numeric oracle on the A770M (`tests/dg2_dpas_xehp_oracle.*`, commit
`e4b9a62`) confirms exact correctness for SG8 kernels: bf16/fp16 M=1 and M=8,
and int8 k32 M=8, all pass against a CPU reference (`-384` and `+3` cases,
64/64 slots, plus layout checks). Exact SG8 layouts are documented in
`docs/dg2-xehp-dpas-audit.md` in the fork.

Inside a 16-wide subgroup the same overloads emit one `(8|M0)` instruction that
writes only half the result: lanes 0..7 or slots 0..3 are right and the rest
are zero. So the XeHP SG8 API helps only after porting kernels to
`intel_reqd_sub_group_size(8)`. The audit lists the affected kernel families
(`xebit3_kernels`, `qwen4_moe_kernels`, `qwen4_ops`, `qwen4_kv_manifold`,
`xe2_ops` and others) and estimates ~10-15 kernel bodies to port. That port was
not done.

Safe non-DPAS decode paths already existed for XeBit3 dense M=1, MoE decode
with `XE_NO_MOE_DEC_FAST=1`, GDN decode, attention/indexer and LM head.

## The working workaround: FMA DPAS shim

`kernels/dg2_dpas.h` (commit `5cea419`) replaces the DPAS builtins on DG2 with
FMA helpers. It is active only under `XE_TARGET_DG2`; bmg_g21 and bmg_g31
builds are unchanged. It is included by the 14 kernel sources that mention
`intel_sub_group_*_matrix_mad_*`.

Covered overloads, preserving SG16 lane layout:

- bf16/fp16 `matrix_mad_k16`: M=1, M=4, M=8, N=16, K=16.
- int8 `matrix_mad_k32`: M=8, N=16, K=32.

The helpers are `noinline` and the accumulation loops disable unrolling
(`opencl_unroll_hint(1)`). IGC 2.28.4 miscompiles unrolled constant-lane
`sub_group_broadcast` in this code and corrupts byte extraction.

Numeric oracle `tests/dg2_dpas_shim_oracle.*` on the A770M (CPU full-GEMM
reference, exact-layout and random-bit passes): bf16/fp16 M=1 (16/16), M=4
(64/64), M=8 (128/128), int8 k32 M=8 (128/128) all PASS. It also passes with
`-cl-mad-enable -cl-intel-256-GRF-per-thread` and `FP_CONTRACT OFF`.

All 27 modules build for `bmg_g21`, `bmg_g31`, `acm_g10` with 0 `[SKIP]`.
`acm_g10` needs `XE_ALLOW_KERNEL_SPILLS=1`; worst spills are
`qwen4_moe_kernels` 17/86 kernels (max 24096 B), `qwen4_ops_decode128` 23/120
(max 5792 B), `xebit3_kernels` 3/11, `qwen4_multislot` 4/14. No compile blowups;
the server loads the 14 model-needed modules without errors.

## Measured (correct output, FMA shim, default flags)

Prompt `"Say hello in one short sentence."` (29 tokens), `max_tokens=32`,
`--kv-quant int8 --max-seq 8192 --moe-cache-slots auto --moe-host-gb 14`, 3
consecutive requests on the A770M:

| run | prompt ms | prefill t/s | decode t/s | completion |
|---|---|---|---|---|
| cold | 1718.03 | 16.88 | 13.58 (23 tok) | `"Hello! It's great to meet you."` |
| warm | 738.68 | 39.26 | 15.67 (23 tok) | same |
| warm | 731.37 | 39.65 | 15.61 (23 tok) | same |

All three are coherent, deterministic and `finish_reason=stop`. Warm profile:

```
[PROFILE M=29 b=0] tot=731.12ms | PLE=9.20 HC=217.37 GDN=72.38 QSA=23.74 MoE=406.03 LMH=2.41
```

For comparison, llama.cpp on the same card: 540-640 t/s prefill at 256K
context, ~26-30 t/s decode plain, ~70 t/s with the n-gram table. About 55% of
warm xe-serve prefill is MoE expert streaming from host RAM, because the
16.24 GiB checkpoint does not fit 15.11 GiB of VRAM. The FMA shim is a
correctness workaround, not a performance path.

## What is still broken

A 2556-character prompt still fails: `Level Zero error 0x70000001` in sync
(`ZE_RESULT_ERROR_DEVICE_LOST`, HTTP 500) after ~15 s, then the next request
fails with `0x70000003` (`OUT_OF_DEVICE_MEMORY`) in `memset_zero`. The 29-token
prompt is stable. This is not fixed by the DPAS shim and its trigger is not
isolated. No 1-2k context benchmark was done.

## Why llama.cpp stays the serving stack

Even with correct output, xe-serve is ~10-15x slower than llama.cpp on prefill
and ~2x slower on decode on this card, and the 16 GiB VRAM limit forces expert
streaming. The fork stays as a research artifact with a working correctness
workaround and DPAS/SG8 findings. The serving stack remains llama.cpp.

## Reusable DG2 XMX references

Permissively licensed DG2 SG8 OpenCL C kernels exist for prompt GEMM, MoE,
attention and GDN; none is a drop-in for XeBit3. The ranked shortlist,
licences, measured numbers and task mapping are in
`docs/xe-serve-dg2-xmx-reuse.md` (Gitea epic #63).

## Reproduce

```bash
# kernels (inside ocloc container with intel-ocloc + libigc2)
cd /media/ano/3TB/ai/src/xe-serve
KERNEL_DEVS=bmg_g21,bmg_g31,acm_g10 KERNEL_GATE_FREE_DEVS=acm_g10 \
  ALLOW_MISSING_KERNELS=1 bash kernels/build_all.sh

# 2-D block IO oracle
bash tests/dg2_block_io_oracle.sh

# DPAS oracles
bash tests/dg2_dpas_m1_oracle.sh          # Xe2 SG16 short8 path: zero DPAS on DG2
bash tests/dg2_dpas_xehp_oracle.sh        # XeHP SG8 int/int8 path: numeric pass
bash tests/dg2_dpas_shim_oracle.sh        # FMA shim: numeric pass
```

Server run needs `XE_ALLOW_KERNEL_SPILLS=1` on DG2. Minimal compiler probe:

```bash
ocloc compile -file dpas_probe.cl -device dg2-g10-a0 -64 --format zebin
ocloc disasm -file dpas_probe_dg2.bin -device dg2-g10-a0 -dump out
grep -c dpas out/.text.probe.asm      # 0 for short8; 2 for int/int8 XeHP overloads
```

Fork commits on branch `dg2`: `9d77eaa` (target plumbing, iGPU refusal),
`e762e56` (27/27 modules), `ce1e621` (docs), `07122e2` (SLM limit fix),
`7917c3b` (2-D block IO fix + oracle), `e2722b8`, `710556d`, `55c04f2` (first
DPAS oracle and diagnosis), `e4b9a62` (XeHP SG8 oracle + kernel audit),
`5cea419` (FMA DPAS shim + oracle).
