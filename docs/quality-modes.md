---
type: reference
status: current
subject: engine
---

# Quality modes (`--mode lossless|balanced|speed`)

`b70_engine` trades arithmetic for speed through one mode switch. `lossless`
never quantizes TP partial sums: on TP > 1 it runs the exact FP32 allreduce on
both decode and prefill, rather than the Q16_64/Q12_64 D2H transports used by
the faster modes.

## Contract

| mode | KV | TP decode allreduce | TP prefill allreduce | Levers | Output guarantee |
|---|---|---|---|---|---|
| `lossless` (default) | `f16` | `f32` | `f32` (`B70_TP_PREFILL_Q16` forced `0`) | every expert, exact greedy acceptance | exact FP32 arithmetic; `--mtp 0` == `--mtp N` == DFlash-2; matches the exact-FP32 reference path |
| `balanced` | `q8_0` | `auto` (`f32`) | `Q16_64` (`q16=1`, D2H+H2D) | ESIMD `hc_up` prefill | near-lossless, not bit-exact |
| `speed` | `q8_0` | `auto` (`f32`) | `Q12_64` (`q16=3`, D2H + FP32 H2D) | balanced + MoE top-k pruning + relaxed acceptance | lossy by design |

- An explicit `--kv q8_0` cannot run `lossless` (the CLI reports it as
  balanced). An explicit `--decode-wire bf16` is refused with `lossless`.
- `B70_TP_PREFILL_Q16=-1|0|1|2|3` (`-1` auto, `0` FP32, `1` Q16 D2H+H2D,
  `2` Q16 D2H+FP32 H2D, `3` Q12_64 D2H+FP32 H2D) is honoured in `balanced` and
  `speed`. In `lossless` the transport always resolves to `0` regardless of an
  explicit non-zero env (a warning is printed) so an environment override
  cannot make the mode lossy.
- On TP > 1 the descriptor printed by `quality_desc()` / `@@READY` / logs is
  `mode=lossless prefill=fp32 wire=f32`; `balanced`/`speed` keep `mode=...`
  plus `topk=`/`delta=` in speed.

## Scope of exactness

`lossless` removes the Q16_64/Q12_64 allreduce quantization on both TP
transports. The pipeline still segments prefill into micro-batches
(`B70_TP_PIPE_MB_CAP`, default 512) and all ranks use the same schedule for
base, MTP and DFlash-2, so their greedy token streams match bit-for-bit. A
non-pipelined flat run (`B70_TP_PIPELINED_PREFILL=0`, 256-row chunks) uses a
different segmentation; on short/repeating fixtures its tokens match, while a
long natural prompt can diverge on batch-size-sensitive low-order arithmetic
even with FP32 allreduce. Compare exactness against the exact-FP32 reference
(`parity-lossless.sh`); use `--strict-flat` if a specific fixture must also
match the non-pipelined 256-row path.

## Cost (#579)

Exact FP32 TP prefill allreduce replaces the Q16_64 D2H+H2D transport that
`lossless` auto-selected before #579 (`balanced` still uses Q16_64). E11
measured 883 vs 888 tok/s prefill at 766 prompt tokens (2 cards, ctx 4096,
`UD-IQ4_XS`), about **0.2 %**. Decode is unchanged (the decode wire was already
`f32` in lossless).

Measured on the prod XeBit3 model (2 cards, f16 KV, `--mtp 0`, 3 runs, median;
new `lossless` q16=0 vs the previous binary's lossless q16=2):

| prompt | tokens | prefill old → new (tok/s) | prefill delta | decode old → new (tok/s) |
|---|---:|---:|---:|---:|
| 4K | 6 342 | 3 214.1 → 3 162.0 | **−1.62 %** | 105.9 → 105.8 |
| 32K | 39 224 | 2 747.0 → 2 725.2 | **−0.79 %** | 99.9 → 99.9 |
| 128K | 153 549 | 1 923.5 → 1 914.5 | **−0.47 %** | 83.1 → 83.5 |

The XeBit3 prefill is ~3× faster than the E11 `UD-IQ4_XS` run, so the fixed
FP32 D2H share is larger in relative terms; the previous binary with an
explicit `B70_TP_PREFILL_Q16=0` reproduces the new speed at 4K (3 163.5 tok/s),
confirming the delta is only the prefill transport.

## Verification

- Host CPU: `shared/test_shared_cpu.cpp` checks `prefill_q16_mode_for()`:
  lossless resolves to `0` for every request, balanced/speed keep auto and
  explicit values.
- Engine parity (GPU, 3 fixtures): `b70-engine/scripts/parity-lossless.sh`
  compares `--mode lossless` (default env, hostile non-zero
  `B70_TP_PREFILL_Q16`, MTP 1/2 and DFlash-2) against the explicit exact-FP32
  reference and requires identical `TOKENS`; the non-pipelined flat path is
  reported alongside. Verified on rep/nat/short: lossless == exact-FP32 ==
  MTP1 == MTP2 == DFlash-2 in every fixture; the non-pipelined 256-row flat
  path also matches rep/short and differs on nat 1695 (schedule, not Q16).
