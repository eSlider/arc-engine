# xe-serve on DG2/Xe1: outcome

**Verdict: xe-serve does not produce correct output on the A770M with the current
Intel compiler stack.** It loads, serves, and generates tokens, but the numbers
are wrong. The cause is outside our code: IGC emits no DPAS for DG2 float types,
and the int8 DPAS it does emit is wrong for 16-wide subgroups.

Tested 2026-12-13/14 on the local Arc A770M (pci `0x5690`, `ip=12.55.8`,
`arch=acm_g10`, 15.11 GiB), Docker only, fork `eSlider/xe-serve` branch `dg2`,
checkpoint `SergiioB/Qwen4-35B-A3B-XeBit3` (16.24 GiB).

## What works

- All 27 kernel modules build and load for `acm_g10` (commit `e762e56`,
  `07122e2`). The device is detected as the dGPU; the iGPU is refused.
- The 2-D block-I/O emulation in `kernels/dg2_block_io.h` is spec-correct
  (`coord` in elements, `width`/`pitch` in bytes, out-of-bounds = 0), proven by
  a committed numeric oracle (`tests/dg2_block_io_oracle.*`, commit `7917c3b`).
- The server boots, `/v1/models` answers, prefill completes all 40 layers, and
  the engine can generate tokens with the fallback flags.

## What is broken

Three independent defects, all in the compiler output, not in the engine source:

### 1. Float DPAS is not emitted for DG2

A minimal kernel with `intel_sub_group_bf16_bf16_matrix_mad_k16` compiles for
`bmg_g21` to a real instruction:

```
dpas.8x8 (16|M0)  r7:f  null:f  r19:bf  r15.0:bf
```

For `dg2-g10-a0` the same source compiles with **zero** `dpas`, and the value is
produced by `send.dc1 ... dword scattering write` from registers nothing wrote.
The result is poison; in the engine it surfaces as `NaN`, the router emits its
no-candidate sentinel `9999`, and the server fails closed.

The same probe with `intel_sub_group_f16_f16_matrix_mad_k16` behaves the same
way: `bmg_g21` emits `dpas.8x8 ... r19:hf r15.0:hf`, DG2 emits none. So it is
not a bf16-specific path.

Tested with `intel-ocloc 26.05.37020.3` / `libigc 2.28.4` (ubuntu 26.04) and
`23.43.27642.40` (ubuntu 24.04), `-cl-std=CL2.0` and `CL3.0`, 128 and 256 GRF,
sub-groups 8 and 16, and every DG2 device string (`dg2`, `dg2-g10`,
`dg2-g10-a0`, `dg2-g11`, `dg2-g12`, `acm_g10`). All zero-DPAS. `pvc` and
`bmg-g21` emit it.

### 2. int8 DPAS is wrong for 16-wide subgroups

The XeBit linears use `intel_sub_group_i8_i8_matrix_mad_k32` with
`intel_reqd_sub_group_size(16)`. The instruction is emitted, but only half of
each accumulator is written:

```
t_i8_m8      (SG16) lane 0 slots 0..7: 32 32 32 32 0 0 0 0   -> 64/128 slots wrong
t_i8_m8_sg8  (SG8)  lane 0 slots 0..7: 32 32 32 32 32 32 32 32 -> PASS
```

Dispatch is not the bug: `zeKernelGetProperties.requiredSubgroupSize=16` and the
enqueued local size are correct, and a control kernel proves the buffers are
read.

### 3. Long prompts can lose the device

One request with a 2556-character prompt returned
`Level Zero error 0x70000001` (`ZE_RESULT_ERROR_DEVICE_LOST`), followed by
`0x70000003` (`OUT_OF_DEVICE_MEMORY`) for every later request in that context.
A 29-token prompt is stable. The trigger is not isolated; it may share a cause
with the DPAS poison.

## Measured (fallback flags, output degenerate)

`XE_QWEN4_XMX_DENSE=0 XE_NO_MOE_DEC_FAST=1`, 29-token prompt, `max_tokens=32`,
3 consecutive requests:

| run | prefill t/s | decode t/s |
|---|---|---|
| cold | 41.4 | 19.88 |
| warm | 44.8 | 19.86 |
| warm | 45.2 | 19.90 |

Output for both test prompts: `"!"`, then `"!!!!…"` for 32 tokens. **These
numbers describe a numerically wrong model and are not a benchmark.**

For reference, llama.cpp on the same card: 540-640 t/s prefill at 256K context,
30 t/s decode plain, ~70 t/s with the n-gram table. About 88% of xe-serve's
prefill time is MoE expert streaming from host RAM, because the 16.24 GiB
checkpoint does not fit 15.11 GiB of VRAM.

## Why this stops here

Fixing it needs one of:

1. an IGC build that emits DPAS for DG2 - not available in any version tested,
2. rewriting the DPAS paths as FMA (correct, much slower), or
3. moving the linears to 8-wide subgroups, where int8 DPAS is correct (kernel
   family rewrite, and the XeBit layouts assume 16 lanes).

Even a fully correct version would not beat llama.cpp on this card: the MoE
streaming cost dominates and the engine has no answer for it at 16 GiB. The
fork stays as a research artifact; the serving stack is llama.cpp.

## Reproduce

```bash
# kernels
cd /media/ano/3TB/ai/src/xe-serve
KERNEL_DEVS=bmg_g21,bmg_g31,acm_g10 KERNEL_GATE_FREE_DEVS=acm_g10 \
  ALLOW_MISSING_KERNELS=1 bash kernels/build_all.sh     # in the ocloc container

# 2-D block IO oracle
bash tests/dg2_block_io_oracle.sh

# DPAS oracle
bash tests/dg2_dpas_m1_oracle.sh

# minimal compiler probe
ocloc compile -file dpas_probe.cl -device dg2-g10-a0 -64 --format zebin
ocloc disasm -file dpas_probe_dg2.bin -device dg2-g10-a0 -dump out
grep -c dpas out/.text.probe.asm      # 0
```

Fork commits on branch `dg2`: `9d77eaa` (target plumbing, iGPU refusal),
`e762e56` (27/27 modules), `ce1e621` (docs), `07122e2` (SLM limit fix),
`7917c3b` (2-D block IO fix + oracle), `e2722b8`, `710556d`, `55c04f2` (DPAS
oracle and root cause).
