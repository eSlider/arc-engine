# Measured benches (2× Arc B580)

Natural / agent text only. An earlier repeating 766-token prompt pushed DFlash2
acceptance ~96% and overstated throughput by ~2× — those peaks are **not**
performance claims. Unmeasured cells say `not measured`.

Unless noted: Qwen4-35B-A3B, TP=2, AOT **v0.9.0** (`55.3 MiB`, 17×
`intel_gpu_bmg_g21`). Dates: 2026-12-06 / 12-07.

## Decode — natural English (`UD-IQ4_XS`, ctx 4096, f16)

Prompt: 1 695 tokens natural English; greedy, `--gen 128`; medians of 2–3 runs.

| Mode | Decode | Notes |
|------|-------:|-------|
| `--mtp 0` | 87.1 tok/s | base |
| `--mtp 1` | **147.3 tok/s** | best for this text (+69% vs base) |
| `--mtp 2` | 99.8 tok/s | |
| `--mtp 3` | 84.0 tok/s | |
| DFlash2 `--spec 7` | 110.3 tok/s | +27% vs base; slower than MTP1 here |

Prefill `UD-IQ4_XS`: ~867–869 tok/s.

## Decode — code / prose DFlash2 (`GSQ IQ3_S`, ctx 4096, `q8_0`)

Balanced, `--spec 7`, gen 512–900:

| Prompt | Decode | Acceptance |
|--------|-------:|-----------:|
| Go code | 84.5 tok/s | 51.3% |
| long prose | 101.9 tok/s | 67.5% |
| Go code on `UD-IQ4_XS` | 93.5 tok/s | 50.6% |

## Decode — agent & allocated ctx (`GSQ IQ3_S`, DFlash2 `--spec 7`, `q8_0`)

| Prompt | Decode | Acceptance | Notes |
|--------|-------:|-----------:|-------|
| long free-form agent answer | **50–75 tok/s** | 35–45% | range; 700+ gen; ~18K ctx |
| same via `arc-engine-serve` | 63 tok/s | — | chat template; 761 gen |

Fixed 900-tok prompt at ctx 4 096 / 32 768 / 65 536 / 131 072 / 262 144:
**69.5 / 73.8 / 73.2 / 73.2 / 73.9 tok/s** at **42.2%** acceptance — KV
reservation, not filled 262K natural decode (`not measured`).

DFlash2 wins on highly repetitive text (~96% accept). On natural English,
`--mtp 1` is the practical default (147.3 vs 110.3). **MTP1 on code /
MTP on `IQ3_S` / other `--spec` / MTP on `IQ2`:** `not measured`.

## Prefill — `GSQ IQ3_S` (q8_0; E31 medians)

| Prompt length | Prefill (E31) | E14 | Was (pre-E14) |
|---------------|--------------:|----:|--------------:|
| 11.5K | **1093.4 tok/s** | 765.1 | 370.8 |
| 30K | **1050.3** | 744.8 | 365.3 |
| 185K | **847.6** (219 s) | 633.1 (293 s) | 336.6 |

Exact prompt sizes in that run: 11501 / 29835 / 185480 tokens. E31 and E14 are
the same prompt set, same flags (`--cards 0,1 --ctx 262144 --kv q8_0 --mode
balanced --mtp 7 --mtp-adaptive` + cvec), 2 runs each (185K once). The older
11.5K/30K "E14" cells used a different prompt file, so compare columns within a
row, not the absolute 765 vs 751 baseline of E31.

### E31 — IQ4_XS joins the dense XMX GEMM family

`IQ4_XS` was the one quantised type absent from `launch_gemm`'s
`launch_gemm_xmx_dpas` list, so every `IQ4_XS` projection fell through to the
row-chunked GEMV path even at prefill widths. On this model that is 12/30 GDN
`attn_qkv_gate` tensors, 4/30 `ssm_out` and 6/10 QSA `attn_q`:
at M=512 those kernels ran ~0.5–1 TFLOP/s while `Q4_K` neighbours on the same
rows ran 5–7 TFLOP/s.

The new branch in `XmxExactGemmKernel` decodes an IQ4_XS 32-value group into
MatB exactly (`int_to_elem` keeps the 16-entry codebook integers) and folds
`dl = d * (ls - 32)` into the fp32 accumulator once per group — the same
contract `Q4_K` uses for `d`/`dmin`. Prefill 11.5K: `gdn_qkv_gate` 549 → 77 ms,
`qsa_qkv` 275 → 22 ms, `gdn_out` 116 → 33 ms; wall 2568 → 1762 ms per 2048-token
chunk.

Lossless is unchanged where it is observable: f16 KV token ids are identical to
the previous binary and to `--mtp 0` on three prompts (natural, repetitive,
2K-token id stream), and `b70-engine/tests/gemm_iq4xs_xmx_gpu_test.cpp` bounds
the new kernel at 2.9e-7 relative drift from the SIMD dot it replaces.


## Adaptive draft depth (E16)

`--spec 7` is a cap; default host policy is Wave-8C EWMA of accepted drafts.
`B70_DF2_DEPTH_WINDOW=N` uses a window mean + hysteresis
(`B70_DF2_DEPTH_HYST`, default 0.35); `window 0` keeps EWMA byte-identical.
Depth only changes draft count; in f16 every policy stays bit-identical to
`--mtp 0`.

Measured (`GSQ IQ3_S`, balanced, `q8_0`, ctx 32 768, prose; medians
3×256 / 2×768). **Not** the 4K Go/prose table above.

| policy | 256 tok | accept | nd | 768 tok | accept | nd |
|--------|--------:|-------:|---:|--------:|-------:|---:|
| legacy EWMA (default) | 87.13 tok/s | 47.6% | 5.67 | **82.29 tok/s** | 47.7% | 4.95 |
| window 8 | **89.93 tok/s** | 52.3% | 4.50 | 79.60 tok/s | 47.5% | 4.23 |
| window 16 | 88.10 tok/s | 51.9% | 4.37 | 75.81 tok/s | 45.6% | 3.90 |

Repetitive 11.5K: 137.28 / 137.58 / 137.97 tok/s (77.9 / 78.5 / 78.5%) — no
effect. Window-8 is at most **+3.2%** @ 256 and loses up to **~8%** @ 768 →
default stays EWMA. Per-slot accept (0.84, 0.62, 0.52, 0.52, 0.44, 0.32, 0.27);
fixed `--spec 3` is +5.8% on that natural text.

## Serve vs `--prompt` — same engine, same step (E26 / #618)

`arc-engine-serve` is not a slower path. It runs the same
`decode_step_mtp` on the same binary. Compare like with like: the wrapper
templated the prose prompt and served it at **185 tok/s** (256 tok, 36 steps,
7.11 tok/step, 88.3% accept, 37.5 ms/step), the direct `--prompt` on the raw
README text gives 153 (63 steps, 4.05 tok/step, 74.4%).

The same conversation text driven through both paths costs the same per step:
echo-continuation (prose + own 16-tok echo + "Продолжи развёрнуто.") is
**108 tok/s via serve** (108 steps, 2.37 tok/step, 47.4% accept, 21.6 ms/step)
and **103 tok/s via `--prompt`** (111 steps, 2.30 tok/step, 46.8%). The 153 vs
108 gap that read as a serve regression was the prompt's MTP acceptance, not
the collective path: `B70_TP_DIAG=1` shows every decode collective in
`local_attn`/`local_moe` (15.6 KiB avg) on both, with identical per-call cost
(≈146/262 µs). Prefill chunks are `part_*` (1.4 MiB) as designed.

`B70_TP_DIAG=1` now also prints one `serve_gen` line per request
(`tok`, `steps`, `tok/step`, `avg_nd`, `accept`, `ms/step`), and the bucket
labels name the path taken (`local_*` ≤ `local_max`, `part_*` above it).

## Parity (greedy)

- **DFlash2** bit-exact vs `--mtp 0` on natural/short/64K `q8_0`
  (`parity-df2.sh`), at `--spec 7` and `--spec 3`. Degenerate repeating prompt
  can flip first argmax when the drafter is attached; verify stays exact.
- **`q8_0` KV is not batch-invariant:** E16 prose (256 tok) put
  plain+adaptive on one md5 and fixed-7+window on another (diverge @ token 63).
  Lossless f16: four runs bit-identical. Cross-depth `TOKENS` only meaningful
  in lossless.
- **MTP vs `--mtp 0`:** prompt-sensitive under `q8_0`. Repeating 766-tok keeps
  MTP0/1/2 together after `VerifyScope` revert; natural Go can split MTP0.
  Lossless: MTP0/1/2/3 + DFlash2 agreed on three E14 prompts.

## Long context — capacity

| Model / quant | ctx / KV | VRAM (mode) | Fits 2×12 GB |
|---------------|----------|-------------|--------------|
| `UD-IQ4_XS` | 32K / f16 | 21.40 GiB (DFlash2) | yes |
| `UD-IQ4_XS` | 64K / q8_0 | 21.51 GiB (DFlash2) | yes |
| `GSQ IQ3_S` | 128K / q8_0 | 17.68 GiB (MTP0), 18.40 GiB (DFlash2) | yes |
| `GSQ IQ3_S` | 262K / q8_0 | 20.01 GiB (DFlash2) | yes |

`UD-IQ4_XS` tops ~8K f16 / ~64K `q8_0`. 128K/262K need denser `IQ3_S` (E12 load
**15.2 s** for 17.68 GiB).

One long-prompt run (not a median): `IQ3_S`, ctx 262144, DFlash2 `--spec 7`,
16.8K prompt → **157.6 tok/s** @ **100%** accept — prompt-specific upper bound
(prefill predates E14). Filled 64K/128K/262K natural/agent decode systematically:
`not measured`.

## Agent / checkpoints

~17.6K system prompt ≈ **~16 s** cold prefill on `IQ3_S` (≈17.6K/1093) or
**~20 s** on `UD-IQ4_XS` (~870). `--serve` is one engine slot (serialized).

Checkpoints (`--ckpt-slots`, default 4; `--ckpt-budget-mb` default **1536**):
~**151 MiB/ckpt** at TP=2; root id 0 pinned. Measured restore **8 ms** vs
**64.98 s** cold prefill after compaction 228 083 → 23 959 (in-process only).

## Low-bit IQ / VRAM

| Checkpoint | Cards | ctx / KV | VRAM | Natural-text decode |
|------------|------:|----------|-----:|---------------------|
| GSQ-RCO `IQ3_S` | 2 | 4K / q8_0 | 16.12 GiB | DFlash2 Go / prose **84.5 / 101.9** |
| GSQ-RCO `IQ3_S` | 2 | ~18K / q8_0 | — | agent **50–75** |
| GSQ-RCO `IQ3_S` | 2 | 32K / q8_0 | 16.47 GiB | filled natural: `not measured` |
| GSQ-RCO `IQ3_S` | 2 | 128K / q8_0 | 17.68 GiB | filled natural: `not measured` |
| GSQ-RCO `IQ3_S` | 2 | 262K / q8_0 | 20.01 GiB | filled natural: `not measured` |
| Unsloth `UD-IQ2_XXS` | 1 | 1K / q8_0 | 11.1 GiB | `not measured` |

Grouped MoE prefill: 0/30720 act + 0/20480 out diffs vs scalar (7 IQ types).
`UD-IQ2_XXS` needs `B70_MEM_RESERVE_MB=128`, ctx ≤ 1K; `--kv` only `f16`/`q8_0`.
