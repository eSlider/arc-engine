# Measured benches (2× Arc B580)

Natural / agent text only. An earlier repeating 766-token prompt pushed DFlash2
acceptance ~96% and overstated throughput by ~2× — those peaks are **not**
performance claims. Unmeasured cells say `not measured`.

## Current production profile (public main `b236e31` / v0.36.1)

Qwen4-35B-A3B XeBit3, TP=2, ctx 262144, `q8_0`, MTP4 adaptive, balanced, cvec,
greedy; medians of 3 runs on public main (issue #64, deploy measurement):
prefill **4,834.9 tok/s** at 3,926 tokens (TTFT 814.7 ms) and **4,197.4 tok/s**
at 58,191 tokens (TTFT 13,996.8 ms); decode **190.2 tok/s** over 192 tokens;
cold TTFT 1,652.8 ms vs warm prefix-restore TTFT 57.4 ms (6,743-token prompt).
AEB1 disk load + CRC32C 124.3 ms, base restore 31.7 ms, total AEB1 restart
TTFT 220.6 ms. The same profile fits in 21.99 GiB at 262144 (see
[ctx-memory.md](ctx-memory.md)).

## Historical baseline (2026-12-06 / 12-07)

Unless noted below: Qwen4-35B-A3B, TP=2, legacy AOT **v0.9.0** (`55.3 MiB`,
17× `intel_gpu_bmg_g21`). These early numbers are historical; the current
release is v0.36.1 (AOT G21, 18 images / 1,876 kernels). Later dated sections
in this file are separate measurements on newer binaries.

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


## DFlash2-v2 checkpoint (opt-in)

Checkpoint `omkardamame/Qwen4-35B-A3B-DFlash2-v2` (HF revision
`7887737`, `config.json` sha256 `a4c2da2f…`, `model.safetensors` sha256
`2bf6c0c3…`) was evaluated in the existing opt-in DFlash2 harness on public
main `7a9dc5d` (AOT G21). On CPU it is byte-identical in config to DFlash2-v1,
has the same 81-tensor BF16 manifest/geometry (395,158,784 parameters), and
passes `validate_dflash2_set`. No engine change was needed.

Setup: `Qwen4-35B-A3B` XeBit3, TP=2, ctx 262144, `q8_0`, balanced, cvec,
vision on card3; isolated serve, prefix/base caches disabled. Sampled workload:
3 Go coding-agent tasks × 3 seeds (`max_tokens 512`, T=1.0, top_p=0.95, top_k=20)
plus 2 natural/prose prompts × 3 seeds. Results are medians of two symmetric
order runs per arm (6 arm runs total) to cancel GPU clock/order drift.

| workload | metric | MTP4 adaptive | DFlash2-v1 (k=7) | DFlash2-v2 (k=7) |
|---|---|---:|---:|---:|
| VRAM | GiB | 20.21 | 19.69 | 19.69 |
| load | s | 14.6 | 15.9 | 15.7 |
| coding (9 jobs) | decode tok/s | 184.00 | 193.29 | 191.33 |
| coding | accept / AL | 0.655 / 2.16 | 0.516 / 3.32 | 0.511 / 3.30 |
| coding | TTFT ms | 92.9 | 97.1 | 99.4 |
| natural (6 jobs) | decode tok/s | **171.48** | 143.70 | 145.03 |
| natural | accept / AL | 0.569 / 1.76 | 0.351 / 1.97 | 0.355 / 2.00 |
| natural | TTFT ms | 70.0 | 70.2 | 70.0 |

DFlash2-v2 is within ±1% of DFlash2-v1 on the sampled workload (coding −1.0%,
natural +0.9%); vendor +7% mixed coding/reasoning claims were not reproduced
on B580/XeBit3. Both DFlash2 checkpoints remain ~15% slower than MTP4 adaptive
on natural/prose and ~4% faster on sampled coding-agent 512-token prompts.

Lossless f16 parity (`mode lossless`, `kv f16`, ctx 8192, gen 128) was exact
`no-spec == MTP4 == DFlash2-v1 == DFlash2-v2` on 6/6 jobs, including long
prompts of 5,245 and 6,223 tokens (greedy + sampled seed 1). Production `q8_0`
greedy text matched DFlash2-v1 vs v2 3/3; MTP4 vs v2 1/3 (known q8_0
verify-batch non-invariance). Sampled same-seed repeat determinism was exact
for every arm.

Long-context (`ctx 262144`, `q8_0`, 118,233-token prompt, greedy 256 tokens,
single run per arm): TTFT ~31.1–31.4 s, VRAM 20.21 / 19.69 / 19.69 GiB;
decode **161.96 / 139.31 / 139.89 tok/s** (MTP4 / v1 / v2), accept
0.605 / 0.355 / 0.355, AL 1.99 / 2.38 / 2.36. No long-context memory regression
and no v2 speed win; filled 262K decode remains `not measured`.
Production default stays **MTP4 adaptive**; DFlash2 (v1 or v2) stays strictly
opt-in and off by default.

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

Opt-in calibrated cost-aware MTP depth (#153, `B70_MTP_COST_POLICY=1`, default
off): mixed single-repeat long-context wins but repeatable short prose/sampled
regressions on balanced `q8_0`; clean negative with the full 4K/60K/184K
matrix, lossless f16 parity and profile evidence in
[mtp-depth-audit.md](mtp-depth-audit.md#153--opt-in-calibrated-cost-aware-adaptive-draft-depth-clean-negative).

#164 extends this evaluation with an opt-in per-step `B70_MTP_TRACE=1`
capture and Go offline fitter (`tools/mtp-depth-audit -fit`), plus verbatim
and 60K needle quality cells. Production-profile A/B (4K/60K/184K greedy and
sampled, code/prose/agent/verbatim): existing `cost4` sampled regresses on
every cell (−4.3% to −19.1%), greedy loses prose 60K −12.8% and verbatim 60K
−8.5% despite isolated 4K code/60K agent gains; a trace-fitted calibration
over-drafts and regresses further. Lossless f16 token MD5 is identical across
`mtp0/adaptive4/cost4/fixed1/fixed2`, q8_0 per-policy repeats are deterministic,
verbatim match is 99.2% everywhere and 60K needle recall is 100% for both
arms. **Verdict: clean negative; default remains adaptive MTP4, cost toggle
stays opt-in default off**; full tables and fit in
[mtp-depth-audit.md](mtp-depth-audit.md#164--per-step-mtp-trace-fit-and-calibrated-cost-aware-depth-re-audit-clean-negative-2026-12-22).

## Marginal per-slot draft depth (E17, opt-in)

`B70_DF2_MARGINAL=1` replaces the accepted-drafts table with per-slot survival:
`slot_q[s]` is an EWMA (0.70/0.30) of P(the first s+1 drafts are accepted), and
slot s+1 is drafted only while `slot_q[s] >= B70_DF2_MARGINAL_MIN` (default
**0.50**, the measured verify-slot cost in expected tokens). Undrafted slots
forget an old failure toward the preceding slot at 0.05/step; `window > 0`
still selects the Wave-8K window policy. Default stays the Wave-8C EWMA
(`B70_DF2_MARGINAL` unset), so unflagged behaviour is unchanged.

Measured with the same binary (`GSQ IQ3_S`, 2 cards, ctx 32 768, --spec 7;
fixtures `nat.txt`, `prose.txt`, `rep.txt`). Controlled lossless f16
(`--mode lossless --kv f16`), 256 generated tokens, medians of 3 for nat/prose
(rep single run), **identical `TOKENS` across policies**:

| policy | nat tok/s | accept | nd | prose tok/s | accept | nd | rep tok/s | accept | nd |
|--------|----------:|-------:|---:|------------:|-------:|---:|----------:|-------:|---:|
| legacy EWMA (default) | 128.85 | 52.6% | 4.56 | 102.11 | 38.0% | 3.01 | 235.66 | 96.9% | 6.94 |
| marginal min 0.50 | **134.51 (+4.4%)** | 64.1% | 2.50 | **109.74 (+7.5%)** | 54.3% | 1.21 | 235.36 (−0.1%) | 96.9% | 6.94 |

Production profile (`--mode balanced --kv q8_0`), medians 3×256 / 2×768;
each policy is deterministic, cross-policy `TOKENS` differ by the known
M non-batch-invariance of q8_0 KV:

| length | policy | nat tok/s | accept | nd | prose tok/s | accept | nd | rep tok/s | accept | nd |
|---:|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 256 | legacy EWMA | 149.24 | 53.5% | 4.66 | 111.60 | 35.9% | 2.94 | 280.24 | 96.9% | 6.94 |
| 256 | marginal 0.50 | **156.10 (+4.6%)** | 65.6% | 2.94 | **113.92 (+2.1%)** | 53.4% | 1.09 | **281.55 (+0.5%)** | 96.9% | 6.94 |
| 768 | legacy EWMA | 166.83 | 61.8% | 5.20 | 112.75 | 36.7% | 2.95 | 287.39 | 99.0% | 6.98 |
| 768 | marginal 0.50 | **174.56 (+4.6%)** | 71.3% | 3.75 | **115.16 (+2.1%)** | 51.1% | 1.45 | **287.14 (−0.1%)** | 99.0% | 6.98 |

Lossless f16 768 prose on the same `TOKENS` stream is +16% (94.27 → 109.35
tok/s, accept 37.4% → 54.6%); nat 768 diverges at generated token 378 on the
current engine (f16 M near-tie), so that cell is not cross-policy comparable.

Decision: `nat` is +4.4–4.6%, below the +5% default gate; the default remains
the legacy EWMA and the policy stays opt-in. `rep` has no regression and long
answers do not drop. Parity: `rep/nat/short` 128-token lossless parity is green
vs plain and at depths 7 and 3 under `B70_DF2_MARGINAL=1`; under q8_0 only
per-policy determinism holds (cross-policy comparison is not meaningful).

## Serve vs `--prompt` — same engine, same step (E26)

`arc-engine-serve` is not a slower path. It runs the same
`decode_step_mtp` on the same binary. Compare like with like: the wrapper
templated the prose prompt and served it at **185 tok/s** (256 tok, 36 steps,
7.11 tok/step, 88.3% accept, 37.5 ms/step), the direct `--prompt` on the raw
README text gives 153 (63 steps, 4.05 tok/step, 74.4%).

The same conversation text driven through both paths costs the same per step:
echo-continuation (prose + own 16-tok echo + "Continue in detail.") is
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
  Lossless f16 ctx 8192: `--mtp 0`, MTP4, DFlash2-v1 and DFlash2-v2 agreed on
  6/6 short/long prompts (greedy + sampled seed 1).
- **`q8_0` KV is not batch-invariant:** E16 prose (256 tok) put
  plain+adaptive on one md5 and fixed-7+window on another (diverge @ token 63).
  Lossless f16: four runs bit-identical. Cross-depth `TOKENS` only meaningful
  in lossless.
- **MTP vs `--mtp 0`:** prompt-sensitive under `q8_0`. Repeating 766-tok keeps
  MTP0/1/2 together after `VerifyScope` revert; natural Go can split MTP0.
  Lossless: MTP0/1/2/3 + DFlash2 agreed on three E14 prompts.

### Arithmetic-invariance matrix (2026-12-17)

`tools/invariance-matrix` on `GSQ IQ3_S`, TP=2, ctx 4096, `--gen 64`, AOT G21;
profiles `lossless-f16` and `q8_0`, fixture prompts `short` and `nat`. `exact`
means identical greedy tokens (or `WIDE_PARITY ... [EXACT PASS]` for all slots);
`DIFF` gives the first differing token index and values (baseline vs variant).

| case | lossless f16 | q8_0 |
|---|---|---|
| repeat `short` / `nat` | exact | exact |
| `--slots 4` `short` | exact | exact (reported) |
| `--slots 4` `nat` | DIFF @50 (279 vs 15153) | DIFF @47 (494 vs 539) |
| `--wide-bench` B=1 `short` | exact, WIDE_PARITY EXACT PASS | exact, WIDE_PARITY EXACT PASS (reported) |
| `--wide-bench` B=4 `short` | exact, WIDE_PARITY EXACT PASS | DIFF slot 3 step 58 (98418 vs 112412) |
| `--wide-bench` B=8 `short` | exact, WIDE_PARITY EXACT PASS | DIFF slot 4 step 0 (11455 vs 13) |
| `--mtp 2` `short` | exact | exact (reported; q8_0 MTP is prompt-sensitive) |
| `B70_PREFILL_CHUNK` 1 / 4 / 16 `short` | exact | exact (reported) |
| `B70_PREFILL_CHUNK` 64 `nat` | DIFF @47 (494 vs 539) | DIFF @47 (494 vs 539) |
| `B70_PREFILL_CHUNK` 128 `nat` | DIFF @50 (279 vs 15153) | DIFF @47 (494 vs 539) |
| flat 256 rows `nat` | DIFF @50 (279 vs 15153) | DIFF @47 (494 vs 539) |

The 64/128/256-row splits are all 64-row aligned yet still differ from the
512-row pipeline on `nat`, so chunk alignment alone does not make prefill
arithmetic M-invariant. The contract and non-guaranteed cases are in
[docs/quality-modes.md](quality-modes.md).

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

## 512K long context — opt-in `q4v` KV (2026-12-17, #66 + #71)

Setup: Qwen4-35B-A3B XeBit3, TP=2, AOT G21, ctx 524288, `--kv q4v --mode balanced --mtp 0`,
`B70_MEM_RESERVE_MB=64`, `B70_QSA_SCORE_CHUNK=65536`, `B70_IDX_POOL_FP8=1`, `B70_QSA_IDX_XMX=1`, plus the
production sparse-attention env flags. Vision off unless noted. `q4v` is opt-in and lossy on the V side; the
default stays `q8_0` MTP4 at 262144. Same-host A/B = same fixture and env, baseline `d990348` vs #71 binary.

| measurement | #71 baseline | #71 after (XMX flags on) | after (flags off) |
|---|---:|---:|---:|
| VRAM banner, static KV (`B70_VMM_KV=0`) | 21.76 GiB | **21.76 GiB** (272 MiB free/card) | — |
| VRAM banner, paged KV (`auto`) at load | 18.01 GiB | **18.01 GiB** (2152 MiB free/card) | — |
| 4K prefill (tok/s) | 4538.3 | **5288.5** | 4530.3 |
| 4K decode 64 tok (ms / tok/s) | 694 / 92.2 | **542 / 118.1** | 542 / 118.1 |
| 412,485-token needle prefill (tok/s) | 2558.6 | **2678.3** | 2560.1 |
| 412,485-token needle decode 40 tok (ms / tok/s) | 983 / 40.69 | **890 / 44.94** | 882 / 45.35 |
| same needle, paged KV decode / recall | 39.64* / 3/3 | **44.99 / 3/3** | — |
| vision on card3 (`/health`, vision+text) | — | `ok`, ctx 524288, `vision:true`, `restarts:0`; 200/200 | — |

`*` historical #66 paged figure (banner 18.01 GiB; paged #71 prefill 2674.7 tok/s). The earlier #66 session
reported 4K 3633.9 tok/s / 86.2 tok/s and 418,452-token needle 2245.2 tok/s / 39.68 tok/s with a smaller env
flag set; #71 uses the full production flag set on both arms, so compare the same-host A/B columns. `q8_0`
control on the same host: 4K 5033.3 tok/s / 552 ms (115.9 tok/s); at ctx 393216, 296,923 tokens it gives
prefill 3171.7 tok/s, decode 745 ms / 53.69 tok/s, 3/3 facts, 21.60 GiB banner / 275 MiB free per card;
q4v at the same ctx/prompt gives 3186.2 tok/s, 739 ms / 54.13 tok/s, 3/3, 20.66 GiB / 835 MiB per card.
So the long-context factor 4K->~297K is ~2.16x (q8_0) / ~2.18x (q4v), and q4v is at parity with q8_0 there.

Profile at 412K (`B70_PROF`): baseline `qsa_attn` 3.881 ms/step -> 1.506 ms at 4K, and 4.002 -> 1.550 ms
at 412K; 412K decode is now `qsa_indexer` 14.24 ms (64% of 22.09 ms GPU busy), sparse attention 1.55 ms
(7%), dense trunk 6.31 ms (29%). The indexer dominates long-context decode and is independent of the KV
codec. `B70_GQA_DECODE_TILED=1` measured the same 4K q4v time (542-543 ms, same md5); `B70_QSA_ATTN_XMX_GRF=128`
is q8_0-only, q4v uses 256 GRF (0 new spills). The 4K greedy md5 `865c992b88a3d1f86d56d8f2825fd644` is
unchanged for q4v/q8_0 and for flags on/off; the read-only path also keeps the 412,485-token md5
`1be5b9db671f47351f73c4fe200fcea8` identical with flags off. Flags on stays 3/3 facts but can change the
long continuation tokens (FP16 XMX dequant path); it is still opt-in.

MTP at 512K q4v does not fit: see [docs/ctx-memory.md](ctx-memory.md) for the exact per-rank breakdown
(MTP layer weights 344.95 MiB/rank duplicated on both cards; MTP KV 416 MiB/rank for q4v vs 544 for q8_0;
draft shortlist 42.81 MiB/rank; scratch, replay and 31.69 MiB/rank per extra state slab). `--mtp 1` adds
~909 MiB/rank (~1.77 GiB total); `--mtp 1/2/4` all fail at 512K (short ~0.50 GiB/card guard for MTP1), and
even `B70_TP_LOCAL_MTP=0 B70_MTP_SHORTLIST=0` fails (still ~0.20 GiB/card over guard). MTP0's 4K ceiling is
the structural limit at 512K (~107 tok/s q8_0 MTP0 in #66; 118 tok/s q4v here).

Not measured / limits: V is block-32 4-bit (error <= 0.5 quantisation step in the CPU codec test); no PPL/KL
gate was run for q4v in this measurement, so keep it opt-in/experimental. `--kv q4` / `q4_0` (4-bit K) is
rejected. Vision smoke: tiny WebP HTTP 200 and text HTTP 200; card3 free memory 11605 -> 10421 MiB (~1.16 GiB),
card0/1 2149 MiB free with paged KV. See [docs/ctx-memory.md](ctx-memory.md) for the codec and budget details.

### M=1 indexer decode optimization (2026-12-17, #74)

Same setup as the #71 512K profile (`--kv q4v --mtp 0`, `B70_QSA_SCORE_CHUNK=65536`,
`B70_IDX_POOL_FP8=1`, `B70_QSA_IDX_XMX=1`, `B70_QSA_IDX_DECODE_SCALAR=1`). Same-host A/B, baseline public
main `6f405f7` vs #74 binary.

At 412,485 tokens the M=1 decode indexer (`qsa_indexer` 14.239 ms/step of 22.094 ms GPU busy) was dominated
by the legacy 4-bit chunk top-k. Per-layer microbench (one B580, 103,122 pooled blocks -> 2 chunks):

| part (M=1, per layer) | baseline | #74 |
|---|---:|---:|
| E4M3 pool score (2 chunks) | 0.1694 ms | **0.1398 ms** |
| chunk top-k (2 chunks) | 1.0958 ms | **0.2506 ms** |
| chunk merge | 0.0221 ms | 0.0221 ms |
| score + top-k + merge (x10 layers) | 12.87 ms/step | **4.13 ms/step** |
| engine `qsa_indexer` (`B70_PROF`) | 14.239 ms/step | **4.633 ms/step (−67.5 %)** |
| engine `gpu_busy` (`B70_PROF`) | 22.094 ms/step | **13.138 ms/step (−40.5 %)** |

The remainder (~1.37 ms baseline) is the indexer projections/norm/rope/pool plus chunk launches: the 2-chunk
path adds 30 launches/step over single-shot (launch floor ~52.5 us/step). The score kernel preloads the
4-head Q row into registers once per subgroup and uses a bitwise E4M3 decoder (bit-identical to the `ldexp`
reference for all 256 codes). The chunk top-k for M <= 8 uses 512 threads/row with one 256-bin histogram per
subgroup (4 x 8-bit radix, same threshold/tie budget, ascending candidates), gated by
`B70_QSA_IDX_DECODE_SCALAR=1`. Prefill keeps the legacy chunk kernel; `B70_QSA_IDX_XMX=1` remains prefill-only
(M >= 32), and `M=1` falls back to the scalar path. No default or production config changed.

A/B (`B70_PROF=0`; 4K decode is 64 generated tokens, needle decode is 40):

| measurement | baseline `6f405f7` | #74 |
|---|---:|---:|
| 4K q4v prefill (tok/s) | 5242.0 | 5256.7 |
| 4K q4v decode (ms / tok/s) | 542 / 118.1 | 543 / 117.9 |
| 4K q8_0 paged prefill / decode | 4901.9 / 553 ms | 5022.4 / 553 ms |
| 412,485-token needle prefill (tok/s) | 2662.3 | 2677.4 |
| 412,485-token needle decode (ms / tok/s) | 889 / 44.99 | **504 / 79.37 (+76.4 %)** |
| 412,485 needle facts / greedy md5 | 3/3, `a3d7633a…` | **3/3, `a3d7633a…`** |
| 393,216-ctx q8_0 needle prefill (tok/s) | 3146.8 | 3173.1 |
| 393,216-ctx q8_0 needle decode (ms / tok/s) | 743 / 53.84 | **470 / 85.11 (+58.1 %)** |
| 393,216 q8_0 facts / greedy md5 | 3/3, `f4e5e8bc…` | **3/3, `f4e5e8bc…`** |
| static q4v banner / free per card | 21.76 GiB / 272 MiB | **21.76 GiB / 272 MiB** |
| paged q8_0 banner / free per card | 18.01 GiB / 2072 MiB | **18.01 GiB / 2072 MiB** |

4K q4v and 4K q8_0 greedy md5 are identical between arms (`865c992b88a3d1f86d56d8f2825fd644`). The 393K
q8_0 control improves with the same kernels (its visible block count also crosses the 65536 chunk cap).
Exactness: the full chunk pipeline (E4M3 score -> chunk top-k -> merge) is bit-identical old vs new for
M=1,2,3,5,8 (350,288 bytes, 0 diff), and a tie-heavy/non-positive GPU case matches the host chunked reference
(`bad=0`).

`B70_QSA_SCORE_CHUNK` sweep on the #74 binary, 189,450-token needle (all caps 3/3 facts, same greedy md5
`abbc4532…`):

| cap | active chunks | prefill tok/s | decode 40 tok (ms / tok/s) | free per card |
|---:|---:|---:|---:|---:|
| 8192 | 6 | 3269.8 | 454 / 88.11 | 371 MiB |
| 16384 | 3 | 3322.3 | 421 / 95.01 | 370 MiB |
| 32768 | 2 | 3446.0 | 418 / 95.69 | 342 MiB |
| **65536** | **2** | **3660.7** | **403 / 99.26** | **272 MiB** |
| 131072 | 1 | 3664.6 | 404 / 99.01 | 131 MiB |

At 189K, cap 65536 is already single-shot for the active range; 131072 gives no decode gain and cuts free
VRAM by 141 MiB/card. At 412K cap 65536 exercises two chunks (the measured profile above); a 131072 cap would
raise the score buffer from 128 to 256 MiB/rank (+0.25 GiB static banner), so the 512K profile keeps 65536.
Upstream `long_qsa.hpp` (`B70_M7_LONG_QSA`, kept default off upstream after a neutral/slightly slower
hardware ABBA) was reviewed as an exact coarse-to-fine selector oracle; it expects a full-row score buffer
and is left as a future per-chunk candidate, not enabled here.

## Fused single-launch GDN decode/verify (#76, opt-in `B70_GDN_FUSED`)

Public main `3a0e52b` vs the Wave-8X single-launch GDN step port
(`shared/xe2_gdn_fused.hpp`; opt-in flag, default off). Same host/fixture/env;
2x Arc B580, Qwen4-35B-A3B XeBit3, TP=2, AOT G21, static KV unless noted.
512K profile: `--ctx 524288 --kv q4v --mode balanced --mtp 0` with prod flags
plus `B70_QSA_SCORE_CHUNK=65536 B70_IDX_POOL_FP8=1 B70_QSA_IDX_XMX=1
B70_QSA_IDX_DECODE_SCALAR=1`; 4K decode is 64 generated tokens, needle decode
40 tokens. `B70_GDN_FUSED=1` was passed only to the new arm.

| measurement | baseline `3a0e52b` | fused GDN |
|---|---:|---:|
| 4K q4v prefill (tok/s) | 5281.8 | 5261.4 |
| 4K q4v decode 64 tok (ms / tok/s) | 542 / 118.08 | **538 / 118.96 (+0.7 %)** |
| 4K q4v decode, fused=0 fallback (ms / tok/s) | 542 / 118.08 | 542 / 118.08 |
| 4K q8_0 paged prefill / decode | 5012.1 / 553 ms (115.73) | 5027.3 / **549 ms (116.58, +0.7 %)** |
| 412,485 needle q4v prefill (tok/s) | 2676.7 | 2680.9 |
| 412,485 needle q4v decode 40 tok (ms / tok/s) | 505 / 79.21 | **501 / 79.84 (+0.8 %)** |
| 412,485 needle facts / greedy md5 | 3/3, `a3d7633a…` | **3/3, `a3d7633a…`** |
| 393,216-ctx q8_0 needle prefill (tok/s) | 3175.4 | 3175.6 |
| 393,216-ctx q8_0 needle decode 40 tok (ms / tok/s) | 471 / 84.93 | **465 / 86.02 (+1.28 %)** |
| 393,216 q8_0 facts / greedy md5 | 3/3, `f4e5e8bc…` | **3/3, `f4e5e8bc…`** |
| static q4v banner / free per card | 21.76 GiB / 272 MiB | 21.76 GiB / 272 MiB |
| paged q8_0 banner / free per card | 18.01 GiB / 2072 MiB | 18.01 GiB / 2072 MiB |
| 393K q8_0 banner / free per card | 21.60 GiB / 275 MiB | 21.60 GiB / 275 MiB |

4K q4v and 4K q8_0 greedy md5 are identical between arms
(`865c992b88a3d1f86d56d8f2825fd644`); `B70_GDN_FUSED=0` is bit-identical to
baseline and does not allocate counters. Prefill uses the M >= 16 chunked
chain, so its buckets and launches are unchanged (`gdn_step` 20.76 vs 20.82 ms,
`gdn_conv1d` 8.37 vs 8.38 ms, launches 5967.5/step at 4K profiled).

`B70_PROF=1` decode breakdown (ms/step):

| bucket | 4K base | 4K fused | 412K base | 412K fused |
|---|---:|---:|---:|---:|
| `gdn_step` (recurrence+norm+sigmoid) | 0.190 | — | 0.189 | — |
| `gdn_conv1d` | 0.067 | — | 0.069 | — |
| `gdn_fused` | — | **0.212** | — | **0.212** |
| GDN total (step + conv) | 0.257 | **0.212** | 0.258 | **0.212** |
| `gpu_busy` total | 8.669 | **8.394** | 13.388 | **13.208** |
| `qsa_indexer` | 0.457 | 0.457 | 4.633 | 4.633 |
| `qsa_attn` | 1.505 | 1.505 | 1.549 | 1.549 |
| launches/step | 968.0 | **938.0** | 998.6 | **968.6** |
| profiled decode 40 tok (ms / tok/s) | — | — | 917 / 43.62 | **891 / 44.89** |

The fused step removes 30 launches/step (one per GDN layer) and 0.046 ms/step
of GDN kernel time; the measured unprofiled gain is ~0.10 ms/step (0.8 % at
412K) because the GDN kernel share is small next to the QSA indexer (4.633
ms/step) and dense trunk. Profiled `qsa_indexer`/`qsa_attn` are identical;
profiled needle md5 is identical between arms (`abbc4532…`). Profiled prefill
is unchanged (188.1 vs 188.2 s; 2192.6 vs 2191.7 tok/s).

262,144 q8_0 MTP4 temp engine (prod-profile flags, `--ctx 262144 --kv q8_0
--mode balanced --mtp 4 --mtp-adaptive --mtp-tau 0.9 --mtp-tau-cum 0.10
--mtp-depth-decay 0.95`, loopback child process; prod unit untouched):

| measurement | baseline `3a0e52b` | fused GDN |
|---|---:|---:|
| 4K adaptive MTP4 decode 64 tok | 254 ms (251.97 tok/s) | 253 ms (252.96, +0.4 %) |
| 4K fixed MTP4 decode 64 tok | 258 ms (248.06 tok/s) | 256 ms (250.00, +0.8 %) |
| greedy md5 (both modes) | `865c992b…` | **`865c992b…`** (== MTP0) |
| profiled adaptive steps / tokens | 6 / 15 (2.50 tok/step) | 6 / 15 (2.50 tok/step) |
| profiled `gpu_busy` (ms/step) | 11.772 | **11.458 (−2.7 %)** |
| `gdn_step` + `gdn_conv1d` (ms/step) | 0.258 + 0.116 = 0.374 | — |
| `gdn_fused` (ms/step) | — | **0.324** |
| launches/step | 1119.0 | **1089.0** |
| profiled decode wall (ms/step) | 18.850 | 18.458 |

GPU parity gate `b70-engine/tests/gdn_fused_gpu_test.cpp` (precise FP flags):
**494/494 cases, 0 mismatches, max_ulp 0**, self-checks ok (M = 1..16,
plain/ring/DC-GDN/DDTree, FWHT signs on/off, TP=1/2/4 grouped/tiled, S=128/64,
one-reader layouts, replay rows, wide B=1..64 fresh/reused/restarted slots,
repeated-run determinism). CPU host suite passes; warm-state determinism gate
passes with the flag on (repeat, A->B->A, checkpoint/base restore, adaptive
MTP vs MTP0, wide-slot reuse).

AOT G21 spill gate vs `3a0e52b`: baseline 18 images / 1903 kernels / 3 spilling
/ 63,488 B; new 18 images / 1909 kernels / 3 spilling / 63,488 B (same
pre-existing Fa2 f16/q8 35,520 + 26,816 B and QsaSparseAttn256Xmx 1,152 B; the
six new fused kernels add 0 B spill; no pre-existing spill was eliminated).
`scripts/verify-aot.sh` passes (`intel_gpu_bmg_g21`).

Limitations: default off; no default, unit, `/etc` or `dist` change. Falls back
to the legacy chain for M >= 16 prefill, the XeBit4 FWHT fp16 prefill operand
(`gdn_xe_fuse_prf`), and ranked TP geometries without uniform readers per K
head (grouped TP without Q/K sharding). The win is small because GDN is a
small share of decode; the larger 512K share remains the QSA indexer.

## MTP dead-work skips (#78)

Defaults preserve public `main` behaviour (`B70_MTP_SHARE_QSA_INDEX` and
`B70_SKIP_SPLIT_INJECT` default on, `=0` rollback); `B70_SKIP_DEAD_ARGMAX` is
opt-in default off. Details and audit in [docs/mtp-deadwork.md](mtp-deadwork.md).
2x Arc B580, AOT G21, Qwen4-35B-A3B XeBit3, 262144 `q8_0` balanced, MTP4
adaptive/fixed, 4K = 6,342 prompt tokens and 60K = 89,525 prompt tokens, 128
decoded tokens per request.

| arm (MTP4 adaptive) | 4K greedy ms | 4K sample ms | 60K greedy ms | 60K sample ms |
|---|---:|---:|---:|---:|
| baseline `6473e01` | 591.5 | 725.5 | 642.2 | 715.3 |
| new default (share+inject on, argmax off) | 591.0 / 591.2 | 724.6 / 726.1 | 642.2 | 714.2 |
| legacy rollback (share+inject+argmax off) | 580.5 | 718.5 | 658.5 | 727.1 |
| `SHARE_QSA_INDEX=1` only (inject/argmax off) | 591.5 | 725.4 | 642.3 | 718.9 |
| `SKIP_SPLIT_INJECT=1` only (share/argmax off) | 580.5 | 717.5 | 656.1 | 726.7 |
| `SKIP_DEAD_ARGMAX=1` only (share/inject off) | 580.5 | 721.5 | 656.5 | 727.5 |
| all on (default + dead argmax) | 591.5 | 724.5 | 642.8 | 718.0 |

- Index reuse (`B70_MTP_SHARE_QSA_INDEX`) saves 4.8 launches/step and 0.086
  ms/step in `mtp_layer` at 60K (legacy rollback 658.5 -> share on 642.3 ms,
  +2.5% greedy; 727.1 -> 718.9 ms, +1.1% sampling, same MTP steps). At 4K the
  changed draft trajectory adds one adaptive step, so rollback is slightly
  faster there (581 vs 591 ms greedy). Default keeps reuse on, matching main.
- Dead sampling argmax (`B70_SKIP_DEAD_ARGMAX`) is default off and neutral with
  `B70_SPEC_VERIFY_FAST=1` (already logits-only); on the non-fast sampled path
  it removes 3 launches/step and ~0.011 ms/step (profiled wall 21.36 -> 21.09
  ms/step at 4K, 20.92 -> 20.81 at 60K, within noise), md5 unchanged.
- Split inject skip (`B70_SKIP_SPLIT_INJECT`, default on) removes 2.0
  launches/step (`mtp_layer` 100.7 -> 98.7) and 0.003 ms/step; wall delta below
  noise.
- Parity vs `6473e01` with defaults (flags unset): md5 identical on 4K/60K,
  MTP4 adaptive/fixed, greedy/sampling; lossless f16 fixed rollback/default/base
  md5 identical; warm-state determinism gate passes with defaults (and rollback
  / all-on). 512K q4v MTP0 needle control: 79.05 -> 79.37 tok/s, same md5
  `a3d7633a…`, facts 3/3, prefill 2679.5 vs 2679.4 tok/s, VRAM 21.76 GiB.

## 512K QSA prefill optimization (#80)

Setup: Qwen4-35B-A3B XeBit3, TP=2, 2x Intel Arc B580, AOT G21, `--ctx 524288
--kv q4v --mode balanced --mtp 0`, `B70_MEM_RESERVE_MB=64
B70_QSA_SCORE_CHUNK=65536 B70_IDX_POOL_FP8=1 B70_QSA_IDX_XMX=1
B70_QSA_IDX_DECODE_SCALAR=1` plus the production sparse-attention env flags.
Baseline is public main `4db9ff7` (`c99e8323…`); the change is bit-exact on
selection and greedy tokens. Needle prompt is 412,485 tokens (`target=418000`);
decode is 40 generated tokens.

### Profile (`B70_PROF=1`, 202 prefill steps of 2,048 tokens, ms/step)

| bucket | baseline `4db9ff7` | #80 |
|---|---:|---:|
| wall | 887.961 | **721.152** (−18.8 %) |
| `gpu_busy` | 741.573 | **546.399** (−26.3 %) |
| `qsa_indexer` (baseline aggregate) | 291.983 (32.9 % wall) | — |
| — `qsa_idx_score` | — | 26.857 |
| — `qsa_idx_topk` | — | 62.257 |
| — `qsa_idx_qproj` | — | 3.725 |
| — `qsa_idx_merge` | — | 1.466 |
| — `qsa_idx_kproj` | — | 1.397 |
| — `qsa_idx_pool` | — | 0.417 |
| indexer total | 291.983 (32.9 %) | **96.119 (13.3 %)** |
| `qsa_attn` | 149.707 (16.9 %) | 149.812 (20.8 %) |
| MoE (gate_up/down/router/shexp) | 107.8 | 107.9 |
| HC (up/combine/down_inject/norm) | 103.2 | 103.2 |
| GDN (step/qkv/conv/out/beta/norm) | 67.7 | 67.9 |
| PLE | 6.3 | 6.3 |
| launches/step | 6,219.8 | 6,219.8 |

The baseline indexer was dominated by the 4-bit, 8-pass chunk top-k over the
score row (full-row copy on both TP ranks). Same-shape single-card microbench
(M=512 rows × 65,536 columns): chunk top-k old 4-bit 8-pass **8.977 ms** →
per-SG 8-bit **2.807 ms** (3.20x, bit-identical output on random and tie-heavy
rows); chunk merge 0.004 ms both. E4M3-pool score is already XMX-tiled
(1.568 ms total at M=512 × 65,536 columns = 43.8 TFLOP/s two-plane; Q-plane
convert 0.004 ms + E4M3→F16 convert 0.095 ms), so no score-kernel port was
needed. The sparse prefill fast kernel (F16-only scalar/SG) was not ported:
upstream's Q8 candidate measured 0.82–0.86x, and q4v/q8_0 prefill already uses
the tile8-union XMX V2 kernel. The score chunk cap stays 65,536.

Prefill `B70_PROF` now reports the indexer sub-buckets above (decode keeps its
`qsa_indexer` bucket). TP row-shard host staging shows `qsa_idx_gather`
204.1 ms/step (37.6 calls × 5.43 ms) on the host bucket; that wall time
includes waiting for the in-order queue's preceding top-k completion and the
peer barrier, not pure transfer (512 KiB pageable D2H/H2D microbench: 0.058 /
0.116 ms). Net measured sharding gain at 412K is 12.6 s.

### A/B (same host / fixture / env, unprofiled)

| measurement | baseline `4db9ff7` | #80 |
|---|---:|---:|
| 412,485 needle prefill tok/s (s = TTFT) | 2,678.7 (153.99 s) | **3,489.3 (118.22 s, −23.2 %)** |
| 412,485 needle decode 40 tok (ms / tok/s) | 504 / 79.37 | 505 / 79.21 (same tokens, noise) |
| 412,485 facts / greedy md5 | 3/3, `a3d7633a…` | **3/3, `a3d7633a…`** |
| 412K q4v static banner / total free | 21.76 GiB / 12,149 MiB | 21.76 GiB / 12,149 MiB |
| 4K q4v prefill tok/s | 5,284.4 | 5,304.5 (repeat; first pair within noise) |
| 4K q4v decode 32 tok ms / md5 | 266 / `a0b0ad1f…` | 267 / `a0b0ad1f…` |
| 393K ctx q8_0 needle (296,923 tok) prefill | 3,171.1 | **3,621.2 (+14.2 %)** |
| 393K ctx q8_0 needle decode 40 tok | 471 ms / 84.93 | 469 ms / 85.29 |
| 393K facts / greedy md5 | 3/3, `f4e5e8bc…` | **3/3, `f4e5e8bc…`** |
| 393K q8_0 banner / total free | 21.60 GiB / 12,155 MiB | 21.60 GiB / 12,155 MiB |
| 60K ctx q8_0 needle (59,467 tok) prefill | 4,315.5 | 4,329.8 (+0.3 %) |
| 60K facts / md5 | 3/3, `0dee9b1a…` | **3/3, `0dee9b1a…`** |
| 393K ctx q8_0 needle (384,661 tok) prefill | 2,765.9 | 3,505.7 (+26.8 %) |

Flags / defaults:
- `B70_QSA_TOPK_FAST` default on: prefill M>8 chunk top-k uses the existing
  per-SG 8-bit radix kernel and chunk merge uses 4x8-bit radix (same threshold,
  tie budget and ascending output); `=0` restores the legacy 4-bit 8-pass
  paths. Decode M<=8 keeps its existing kernels.
- `B70_TP_QSA_SHARD` default on (<code>TP>1</code>): prefill score/top-k rows
  are split across TP ranks and sparse top blocks are exchanged through a
  shared 1 MiB host staging buffer (prefill_mb_cap 512 × 512 × 4 B; host RAM,
  no VRAM change). `B70_TP_QSA_SHARD_MIN_BLOCKS` default 6144 (~24.5K ctx);
  requires M >= tp×16 and >= 32 rows/rank, prefill only (decode/verify, DDTree,
  wide, MTP/KV-only paths stay full-row). `=0` restores duplicate full-row
  compute. Forced sharding at 4K is slightly slower (772 vs 759 ms), confirming
  the threshold gate; 60K is neutral (+0.3 %).

Gates: host CPU suite PASS (new shard-plan geometry/threshold test); Go tools
`go test -race ./...` + `go vet ./...` PASS; AOT G21 build + verify-aot PASS;
spill gate unchanged vs `4db9ff7` (18 images, 1,909 kernels, 3 spilling,
63,488 B; 0 new spills); warm-state determinism PASS on lossless f16 ctx8192
with long ~3K prompts and `B70_TP_QSA_SHARD_MIN_BLOCKS=1` forcing the shard
path (repeat, A→B→A, checkpoint/base restore, adaptive MTP vs MTP0, MTP
restore); 60K/393K/4K/412K greedy md5 parity; prod default unit/config
unchanged.

## QSA decode/verify fast path and radix top-512 (#82)

Opt-in `B70_QSA_FAST=1` (default off) ports the Wave-8Y tiled QSA decode/verify
attention and register-resident 4x8-bit radix top-512 selector for rows
`<= 131072` tokens (attention) / `<= 32768` pooled blocks (top-k), from public
`steveseguin/b70-optimization-lab` commit `7018787e5` (Unlicense), adapted to
B580 AOT G21, TP=1/2/4, XeBit3, F16/Q8_0/q4v, DDTree and the production QSA
flags. Default/unset keeps the previous dispatch; production config/unit/etc
are unchanged. See `docs/qsa-decode-pipeline.md` for the kernel/gate details.

Composition with the production flags: when `B70_QSA_ATTN_DECODE_XMX` (or
`_PIPE`) selects the small-M (M=2..8, non-tree, q8_0/q4v) sparse XMX decode
kernel for a launch, `B70_QSA_FAST=1` leaves that launch on XMX, so
prod-env outputs stay identical. M=1 sparse drafts, tree rows, dense rows and
M=9..15 sparse rows use the fast attention; single-shot top-k uses the fast
selector whenever visible blocks `<= 32768` (exact output); chunked top-k
(`B70_QSA_SCORE_CHUNK`) and `> 32768` blocks stay legacy. q4v attention
returns false and keeps its existing templated XMX/legacy route (the top-k
selector is KV-codec independent).

### Prod-profile A/B (262144 q8_0 balanced MTP4, TP=2)

Same host/fixture/env: Qwen4-35B-A3B XeBit3, 2x Arc B580, AOT G21, ctx
262144, q8_0, balanced, MTP4 adaptive or fixed, production env flags; prompt is
public repo docs text (4096 / 60000 tokens), 128 generated tokens; sampling
T=1.0 top_p=0.95 top_k=20 seed=12345. Baseline `859bdb6` (md5 `28bb4801…`) vs
#82 binary (md5 `77fceedf…`) with `B70_QSA_FAST=1`. All 8 cells have identical
greedy/sampled token md5 between arms:

| cell | base ms (tok/s) | fast ms (tok/s) | delta |
|---|---:|---:|---:|
| 4K adaptive greedy | 661 (193.65) | 635 (201.57) | −3.9 % ms / +4.1 % tok/s |
| 4K adaptive sampling | 930 (137.63) | 900 (142.22) | −3.2 % / +3.3 % |
| 4K fixed greedy | 759 (168.64) | 714 (179.27) | −5.9 % / +6.3 % |
| 4K fixed sampling | 1116 (114.70) | 1061 (120.64) | −4.9 % / +5.2 % |
| 60K adaptive greedy | 660 (193.94) | 595 (215.13) | −9.8 % / +10.9 % |
| 60K adaptive sampling | 729 (175.58) | 670 (191.04) | −8.1 % / +8.8 % |
| 60K fixed greedy | 733 (174.62) | 660 (193.94) | −10.0 % / +11.1 % |
| 60K fixed sampling | 799 (160.20) | 731 (175.10) | −8.5 % / +9.3 % |

md5 parity: 4K adaptive greedy `6bfb5a30…`; 4K adaptive sampling `49506c5d…`;
4K fixed greedy `38abd6a1…`; 4K fixed sampling `7ccdad30…`; all four 60K cells
`90e7153c…` (on this repeated-docs 60K prompt the sampled stream coincides
with greedy; the sampling path is active and visibly slower). Prefill is
parity/noise at 4K (4897/4844/4908/4892 -> 4880/4898/4894/4914 tok/s) and
+0.6..1.5 % at 60K (4225/4263/4259/4263 -> 4288/4287/4290/4290 tok/s) from the
fast single-shot top-k.

`B70_PROF=1` decode (adaptive greedy, 64 tokens; ms/step):

| bucket | 4K base | 4K fast | 60K base | 60K fast |
|---|---:|---:|---:|---:|
| `qsa_indexer` (score + top-k) | 0.608 | **0.437** (−28 %) | 1.924 | **1.126** (−41 %) |
| `qsa_attn` | 0.451 | 0.451 | 0.725 | 0.723 |
| `gpu_busy` | 11.622 | 11.276 | 13.811 | 13.523 |
| launches/step | 1086.1 | 1087.3 | 1159.5 | 1162.0 |
| profiled md5 | `9c027a5a…` | identical | `7b3d289a…` | identical |

Profiled wall is dominated by the profiler's submit/idle-gap artifact (see
`docs/launch-overhead.md`); unprofiled decode ms above is authoritative.
`qsa_attn` is unchanged in prod env because sparse M=2..8 launches compose to
the existing XMX decode path; the gain is the fast top-k selector (separate
microbench 2.1-6.5x vs the legacy single-shot kernel; see
`docs/qsa-decode-pipeline.md`) plus fast attention on M=1 drafts/tree/dense rows.

### Controls

| control | base `859bdb6` | #82 `B70_QSA_FAST=1` |
|---|---:|---:|
| 4K q4v static (ctx 524288, prod env + 512K flags), decode 64 tok | 543 ms / 117.86 tok/s | 539 ms / 118.74 tok/s |
| 4K q4v md5 / banner | `865c992b…` / 21.76 GiB | **same** / 21.76 GiB |
| 512K q4v MTP0 needle 412,485 tok prefill | 3488.4 tok/s (118.24 s) | 3503.4 tok/s (117.74 s) |
| 512K q4v MTP0 needle decode 40 tok | 504 ms / 79.37 tok/s | 505 ms / 79.21 tok/s (noise) |
| 512K needle facts / md5 | 3/3, `a3d7633a731e8ca2ac3dc5665bc64c3e` | **3/3, identical** |
| 512K static banner | 21.76 GiB | 21.76 GiB |

The 412K control exercises `> 131072` tokens: attention and chunked top-k fall
back to the legacy kernels, and q4v attention is legacy/XMX either way; the
4K q4v run differs only by the exact fast top-k selector and keeps the md5.

### Gates / recommendation

- CPU host suite PASS (Wave-8Y row/launch plans, 131K boundaries, XMX
  composition predicate, 1M unified-update cases); Go `tools` tests `-race` +
  `vet` PASS.
- GPU parity gate (`b70-engine/tests/qsa_decode_gpu_test.cpp`): `GATE
  cases=2460 failed_cases=0 total_mismatch=0 max_ulp=0 row_invariance=0
  determinism=0 nonfinite=0`; `TOPK cases=1656 failed=0 refused_over_cap=183
  mismatching_entries=0`; covers M=1..15, dense/sparse, F16/Q8_0, TP1/2/4,
  DDTree, dense/sparse boundary and positions 131071/131072/131073
  (boundary_refused=198).
- Warm-state determinism (`tools/serve-determinism`, lossless f16 ctx 4096,
  MTP4 adaptive, slots 2, `B70_QSA_FAST=1`): all 12 cases OK (repeat,
  A->B->A, B->A->B, checkpoint/base prefix restore, adaptive vs MTP0, MTP
  option restore, wide slot reuse).
- AOT G21 `scripts/build.sh` + `scripts/verify-aot.sh` PASS; spill gate vs
  `859bdb6`: 18 images, 1909 -> 1979 kernels, 3 spilling, 63,488 B both;
  **0 new spills** (pre-existing Fa2 f16/q8 and 128-GRF QSA-XMX spill images
  unchanged; none eliminated).
- Recommendation: keep `B70_QSA_FAST` opt-in default **off** for this slice
  (prod defaults/configs untouched); it is safe to enable when the exact
  behaviour and prod-env parity are wanted. Caps remain explicit: attention
  `<= 131072` tokens, top-k `<= 32768` pooled blocks, q4v attention legacy,
  chunked top-k legacy, `B70_FLASH_DECODE=0` refuses. The fast path changes
  straddling multi-row verify rows toward serial M=1 invariance (0 ULP vs the
  per-row legacy kernel; legacy multi-row sparse launches ran dense rows in
  sparse-dense mode and differed for 1416 gate rows).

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
`UD-IQ2_XXS` needs `B70_MEM_RESERVE_MB=128`, ctx ≤ 1K; non-qwen4exp models support only `--kv f16`/`q8_0`
(`q4v` is qwen4exp-only).

## 512K q4v revision 1 — V FWHT-256 rotation and BF16 attention sinks (#84, 2026-12-18)

Setup: Qwen4-35B-A3B XeBit3, TP=2, 2x Arc B580, AOT G21, ctx 524288, `--kv q4v --mode balanced
--mtp 0`, production env flags plus `B70_QSA_SCORE_CHUNK=65536` and `B70_IDX_POOL_FP8=1`; static KV uses
`B70_VMM_KV=0`, paged uses `auto`. Revision 1 rotates V with orthonormal FWHT-256 before the block-32 q4
quantizer, un-rotates the attention output, and keeps exact BF16 K/V sinks for positions 0..3 per layer
(KV row bytes and VMM geometry unchanged; no FP32 per-row scale layout change). `q8_0` and `f16` remain
byte-identical to `ae25db7` on the 4K greedy fixture (md5 `4995c342ba91608c2293f0bb1209ac81` for q8_0,
`a0b0ad1f753f2011717aea4ee9c4c2ec` for f16).

Performance / VRAM / determinism (same-host, baseline `ae25db7` where noted):

| measurement | pre-revision / baseline | q4v rev1 |
|---|---:|---:|
| 512K static banner / free per main card | 21.76 GiB / 272 MiB | **21.76 GiB / 268 MiB** |
| 512K paged banner / free per main card | 18.01 GiB / 2152 MiB | **18.01 GiB / 2148 MiB** |
| 4K q4v static decode 64 tok (ms / tok/s) | 543 ms / 117.9 | **544-546 ms / 117.2-117.6** |
| 4K q4v static prefill (tok/s) | 5284.0 | **5210-5256** |
| 4K q4v paged decode 64 tok (ms) | — | **544** (prefill 5252.9 tok/s) |
| 4K q4v repeat greedy md5 | `4995c342...` | **identical repeat** (`4995c342...`, same as q8_0) |
| 412,485-token needle prefill (tok/s) | 3489.3 | **3412.8** (-2.2 %) |
| 412,485-token needle decode 40 tok (ms / tok/s) | 505 ms / 79.21 | **506 ms / 79.05** |
| 412,485-token needle facts / static banner / free | 3/3 / 21.76 GiB / 272 MiB | **3/3 / 21.76 GiB / 268 MiB** |
| 4K q8_0 paged control md5 / decode 64 tok | `4995c342...` / 552 ms | `4995c342...` / 553 ms |
| 4K f16 exact md5 / decode 32 tok | `a0b0ad1f...` / 263 ms | `a0b0ad1f...` / 263 ms |

Quality gate (Wikitext-2 raw test split; engine `--ppl-file`, scored M=1 cached positions; reference
`q8_0` logits dumped as fp32 and compared with `--ppl-ref-logits`; paired NLL delta gives PPL point and
normal 95 % upper bound):

| tier | model | PPL | NLL delta vs q8_0 | PPL point % | upper95 % | top-1 match | mean KL | max KL |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| 4K (4096 rows, pos 2048..6143) | q8_0 ref | 8.2954 | 0 | — | — | — | — | — |
| 4K | q4v old | 8.2780 | -0.002102 | -0.2100 | +0.4920 | 94.067 % | 0.016883 | 0.877029 |
| 4K | **q4v rev1** | 8.2841 | -0.001365 | **-0.1364** | **+0.5993** | **94.263 %** | **0.015637** | 1.066969 |
| 60K (256 rows, pos 60000..60255) | q8_0 ref | 8.5287 | 0 | — | — | — | — | — |
| 60K | q4v old | 8.4913 | -0.004389 | -0.4379 | +1.9229 | 92.578 % | 0.013749 | 0.365155 |
| 60K | **q4v rev1** | 8.5488 | +0.002354 | +0.2357 | +2.4753 | **94.531 %** | **0.012621** | **0.349159** |
| 190K (256 rows, pos 190000..190255) | q8_0 ref | 7.6123 | 0 | — | — | — | — | — |
| 190K | q4v old | 7.6129 | +0.000078 | +0.0078 | +2.7382 | 95.312 % | 0.024421 | 1.339507 |
| 190K | **q4v rev1** | 7.5936 | -0.002458 | **-0.2455** | +2.9775 | 92.969 % | **0.020985** | **0.383558** |

Verdict: the 4K tier passes the suggested acceptance gates (point <= +0.2 %, upper <= +1.0 %). The 60K
and 190K tiers have near-zero point deltas (+0.24 % / -0.25 %) and mean KL improves over old q4v on
every tier, but their 95 % upper bounds (+2.48 % / +2.98 %) exceed +1.0 % because only 256 rows were
scored; q4v remains opt-in/experimental until a larger long-tier sample is run. Revision 1 also keeps
the 412,485-token needle at 3/3 facts and recovers the decode/4K parity after fusion of the unrotation
into the decode attention kernels; prefill at 412K is 2.2 % below the pre-revision run.

Tests/gates: CPU host suite PASS (including `test_kv_q4_rotation_sinks_snapshot`); GPU oracle
`b70-engine/tests/kv_q4v_quality_gpu_test.cpp` PASS (rotation/unrotation max error 2.4e-7, sink
capture/address, fused prep, dense decode/prefill, split-K, sparse generic/XMX V1/V2, edge positions
0..4, repeat determinism); AOT G21 `scripts/build.sh` + `scripts/verify-aot.sh` PASS; spill gate vs
`ae25db7`: 18 images, **1983** kernels (+4), 3 spilling, 63,488 B total — same three pre-existing
spills, **0 new spills**.

## Async TP PLE staging (#86, 2026-12-18)

Audit (`B70_PROF=1`, prod env, 2x Arc B580 TP=2): the XeBit3 model uses the
separate host ngram int8 PLE table (`ngram_int8_row128.bin`, 130 B/row,
16 heads x 128 values, layer index 2), decoded into pageable host staging and
uploaded to `d_ple_emb`. PLE GPU work is `ple_key_val` + `ple_gate_norm` +
`ple_conv_add`: ~5.2 ms/step at 4K prefill (0.98 % wall), ~5.0 at 60K (0.84 %),
~5.1 at 412K (0.71 %), and ~0.12-0.13 ms/step on decode (0.7-1.4 % wall/busy).
Legacy TP>1 already overlapped PLE slices inside Layer-0 attention allreduce,
MTP draft callbacks, and the prefill async pool; io_uring existed only on TP=1.
PLE is therefore small and already mostly hidden, not the 412K bottleneck.

Opt-in `B70_PLE_ASYNC_TP=1` (default **off**) ports the adapted Wave-9N/9O/16J
idea: for TP>1 small-M decode (`forward_chunk` M<=8) and MTP verify suffix, rank
0 submits the remaining rows to `PLEUringReader` after `embed_init` while both
ranks queue Layer 0, finishes after Layer 0, synchronizes, and uploads the
shared host buffer with tracked completion. Legacy sync overlap is the fallback
(flag off, TP=1, wide slots, prefill pipeline, M>8, `B70_PLE_URING=0`). Pure
host plan/slice helpers are covered by the CPU suite; no VRAM or snapshot
format change.

A/B (same host, baseline `8c81250` vs new with `B70_PLE_ASYNC_TP=1`, unprofiled;
4K = 4096 and 60K = 60000 prompt tokens, 128 generated; sampling T=1.0 top_p=0.95
top_k=20 seed=12345):

| cell (262K q8_0 MTP4) | base decode ms (tok/s) | new decode ms (tok/s) | delta | base -> new prefill tok/s |
|---|---:|---:|---:|---:|
| 4K adaptive greedy | 609 (210.18) | **604 (211.92)** | -0.8 % / +0.8 % | 4885 -> 4900 |
| 4K adaptive sampling | 748 (171.12) | **745 (171.81)** | -0.4 % / +0.4 % | 4875 -> 4884 |
| 4K fixed greedy | 784 (163.27) | **778 (164.52)** | -0.8 % / +0.8 % | 4897 -> 4897 |
| 4K fixed sampling | 1160 (110.34) | **1147 (111.60)** | -1.1 % / +1.1 % | 4882 -> 4887 |
| 60K adaptive greedy | 650 (196.92) | **645 (198.45)** | -0.8 % / +0.8 % | 4276 -> 4272 |
| 60K adaptive sampling | 733 (174.62) | **727 (176.07)** | -0.8 % / +0.8 % | 4275 -> 4283 |
| 60K fixed greedy | 756 (169.31) | **751 (170.44)** | -0.7 % / +0.7 % | 4236 -> 4278 |
| 60K fixed sampling | 828 (154.59) | 829 (154.40) | +0.1 % / -0.1 % | 4268 -> 4266 |

512K q4v MTP0 / 393K q8_0 control: 4K q4v decode 552 -> 546 ms (115.94 ->
117.22 tok/s), prefill 5188.2 -> 5187.8 tok/s; 412,485-token q4v needle
prefill 3416.5 -> 3414.7 tok/s, decode 506 ms / 79.05 tok/s both, facts 3/3,
md5 `1be5b9db671f47351f73c4fe200fcea8` identical; 296,923-token q8_0 needle
prefill 3622.3 -> 3623.4 tok/s, decode 470 -> 469 ms, facts 3/3, md5
`f4e5e8bc25f62addb0d4bb915db82b8d` identical. All 8 prod-profile cells md5
identical; warm-state determinism 12/12 OK; AOT G21 + verify-aot PASS; spill
gate 18 images / 1983 kernels / 3 spilling / 63,488 B both -> 0 new spills.
Verdict: small consistent ~0.4-1.1 % decode gain on 4K/60K prod and 4K q4v;
412K/393K parity (PLE not bottleneck); keep opt-in default off. Details:
[async-ple.md](async-ple.md).

## QSA long sparse decode attention and M=1 chunked indexer TP split (#88, 2026-12-18)

Baseline `d0602f4` (md5 `f64a0c8f4d67f6ef21f05940447ebb4f`) vs new binary
(md5 `9061470646f4aae2900e56372416b7f0`). Two opt-in changes, both default
**off**; production config/unit/etc are unchanged:

- `B70_QSA_FAST=1` (existing flag, default off) now also covers sparse rows
  longer than 131K up to 524288 tokens (top blocks come from the existing
  single-shot/chunked selector; top-k fast cap stays 32768 pooled blocks) and
  sparse q4v attention (K q8_0 + V 4-bit + exact BF16 sinks, output left
  rotated for the existing unrotation pass; 256 GRF, 0 new spills). Dense rows
  keep the 131K cap; dense q4v and q4v DDTree stay legacy/XMX; legacy fallback
  is unchanged.
- `B70_QSA_IDX_TP_SPLIT=1` (new, default off) splits M=1 non-tree chunked
  indexer score + chunk top-k chunks across TP ranks, exchanges the exact
  candidate slices through shared host staging and runs the unchanged exact
  merge (bit-identical top blocks).

512K q4v MTP0, 412,485-token needle (ctx 524288, prod env + 512K flags,
2x Arc B580 AOT G21 TP=2, unprofiled):

| measurement | base `d0602f4` | new + fast attn | new + index split | new + both |
|---|---:|---:|---:|---:|
| prefill ms / tok/s | 120,700.6 / 3417.4 | 120,453.1 / 3424.4 | 120,679.0 / 3418.0 | 120,409.7 / 3425.7 |
| decode 40 tok ms / tok/s | 506.0 / 79.05 | 465.0 / 86.02 (+8.8 %) | 453.0 / 88.30 (+11.7 %) | **411.0 / 97.32 (+23.1 %)** |
| facts / md5 | 3/3 / `1be5b9db671f47351f73c4fe200fcea8` | 3/3 / identical | 3/3 / identical | **3/3 / identical** |
| static VRAM banner | 21.76 GiB | 21.76 GiB | 21.76 GiB | 21.76 GiB |

`B70_PROF=1` decode at 412,485 tokens (profiled, same env; base and new profiled
needle md5 both `9cb2f2c4bc2a471a1e544498fb8ef12e`, facts 3/3):

| bucket (ms/step) | base | new + both | delta |
|---|---:|---:|---:|
| `qsa_indexer` | 4.632 | **3.074** | −33.6 % |
| `qsa_attn` | 1.569 | **0.341** | −78.3 % |
| `gpu_busy` | 13.094 | **11.133** | −15.0 % |
| launches/step | 998.6 | 998.6 | unchanged |

Controls (same host/env):

| control | base `d0602f4` | new default | new + both |
|---|---:|---:|---:|
| 393K ctx q8_0 needle 296,923 tok prefill tok/s | 3622.2 | — | 3637.7 |
| 393K q8_0 needle decode 40 tok ms / tok/s | 434.0 / 92.17 | — | **377.0 / 106.10 (+15.1 %)** |
| 393K q8_0 facts / md5 | 3/3 / `d10c60feab5f4e8eec0028c2e26906e3` | — | 3/3 / identical |
| 4K q4v static (ctx 524288, 6,342-token docs prompt, 64 tok) prefill tok/s | 4829.1 | 4826.0 | 4837.2 |
| 4K q4v decode ms / tok/s | 545.0 / 117.43 | 544.0 / 117.65 | **474.0 / 135.02 (+15.0 %)** |
| 4K q4v md5 | `2240f8c77a2b37aac0a5eb5bfd1affd8` | identical | identical |

Prod-profile 262144 q8_0 balanced MTP4 adaptive greedy, 128 generated tokens
(4K docs prompt 6,342 tok; 60K docs prompt 89,525 tok), same flags/env:

| cell | base ms (tok/s) | new default ms (tok/s) | new + both ms (tok/s) |
|---|---:|---:|---:|
| 4K prefill tok/s | 4659.1 | 4659.4 | 4676.2 |
| 4K adaptive greedy | 586 (218.43) | 586 (218.43) | **565 (226.55)** (+3.7 %) |
| 60K prefill tok/s | 4126.0 | 4121.6 | 4140.8 |
| 60K adaptive greedy | 654 (195.72) | 653 (196.02) | **632 (202.53)** (+3.5 %) |

Token md5 identical across all three arms: 4K
`a99c63ceec91143a0bb49bdee3d7e6eb`, 60K
`75308427679225fe95d0238f862ab4f6`.

Gates: CPU host suite PASS (row plans, dense 131K / sparse 524288 bounds,
q4v sparse-only eligibility, chunk-split plan); Go `tools` tests `-race` +
`vet` PASS; GPU parity gate `GATE cases=2676 failed_cases=0 total_mismatch=0
max_ulp=0 row_invariance_mismatch=0 determinism_mismatch=0 nonfinite=0`
(rows=13536 dense/sparse/tree, boundary_refused=102), `Q4V cases=90 failed=0
refused=12 rows=390 mismatch=0 max_ulp=0 det=0 nonfinite=0`, `TOPK
cases=1656 failed=0 refused_over_cap=183 mismatching_entries=0`; warm-state
determinism 12/12 OK with both flags; AOT G21 `scripts/build.sh` +
`scripts/verify-aot.sh` PASS; spill gate vs `d0602f4`: 18 images, 1983 -> 1995
kernels, 3 spilling, 63,488 B both -> **0 new spills** (same pre-existing
`GqaFlashAttn256Fa2Kernel` f16/q8 and 128-GRF `QsaSparseAttn256XmxQ8Kernel`
images). Verdict: both opt-in flags are exact (0 ULP/md5 identical) and
combined give +23.1 % decode at 412K q4v (+15.1 % at 393K q8_0, +15.0 % 4K
q4v) with prefill/VRAM parity and no default/prod-profile regression; keep
defaults off in this slice. Details: [qsa-decode-pipeline.md](qsa-decode-pipeline.md).

## Serve system-base snapshots: pinned map and startup AEB1 preload (#90, 2026-12-18)

Audit of the existing serve snapshot paths (baseline `3320027`, final binary
md5 `5a12825597e713d3202bb447fd2cfdae` after the slice):

- `shared/checkpoint.hpp` (`--ckpt-slots`, default 4) stores only the
  non-positional running state (GDN conv/SSM, PLE conv, QSA raw-key tail,
  MTP last hidden); positional KV/pooled cells stay in place, so a checkpoint
  is only valid for a prefix of the current session. Host RAM budget
  `--ckpt-budget-mb` (default 1536); root id 0 is pinned.
- `shared/base_snapshot.hpp` (`--base-slots`, default 0/off; AEB1 added in
  #761) stores full system-prefix bases: token history, running state,
  per-layer KV rows/scales/sinks (f16 tag 0, q8_0 tag 1, q4v rev1 tag 3) and
  pooled QSA indexer blocks; `BSN1` 80-byte header CRC32C + payload CRC32C;
  AEB1 512-byte container with SHA-256 base key/fingerprint, inner header,
  payload/header CRC32C, atomic tmp+0600+fsync+rename+dir-fsync write,
  `O_DIRECT` 1 MiB bounce with buffered fallback. Geometry compatibility
  (max_ctx, TP, KV tag, layer counts, kpool, idx_pool_fp8, running/KV/pooled
  sizes) is checked fail-closed on restore/load. Server-side keying,
  fingerprint, LRU/pinning, disk quota/TTL and vision/constrained policy live
  in the serve process; the engine protocol is `BS`/`BL`/`BU` + `BP`/`BR`.
- Gap vs public xe-serve `feat/system-prefix-map` and
  `feat/qwen4-slab-131k` branches: the engine had no token/geometry hash map
  or pinned protection (any base was plain LRU), no startup/background disk
  load (each `BR` read+CRC32C'd synchronously after model construct), and no
  COW 1024-token block dedup. This slice adds the first two, clean-room and
  opt-in; COW/dedup is deferred (our canonical snapshot layout is per-layer
  P-dependent and the server already keys whole system bases by token hash, so
  different bases share little and a chunked representation would touch the
  save/restore hot path).

New opt-in flags (defaults unchanged: off / LRU only):

- `--base-pin 0..16` (requires `--base-slots > 0`, `<= --base-slots`): up to N
  bases are pinned against LRU. Pinned entries still count toward
  `--base-slots`/`--base-budget-mb`; a new pinned base beyond N releases the
  oldest pinned entry (stays resident, becomes LRU-evictable). Eviction picks
  unpinned LRU first, then the oldest pinned only if nothing else remains.
- `--base-dir <dir>` (requires `--serve` and `--base-slots > 0`): scans
  `<dir>/*.aeb1` (regular files only, no symlinks; newest mtime first, bounded
  by `--base-pin`/`--base-slots` and `--base-budget-mb`) and starts background
  reader/CRC threads **before** model construction. After construct the graph
  adopts only geometry-compatible snapshots fail-closed; a later `BR <id>
  <path>` promotes the preloaded entry without copying or re-reading payload
  when the file identity (dev/ino/size/mtime) and 512-byte header are
  unchanged, then re-pins it under the pin limit. A changed, corrupt, truncated,
  foreign-version or geometry-mismatched file is dropped and `BR` falls back to
  the strict disk read (or the caller falls back to cold prefill).
- Hash map key: SHA-256 over a domain tag, snapshot geometry (ctx/TP/KV tag/
  layers/indexer flags/kpool/pos) and token ids; every lookup re-verifies
  geometry and full token bytes, so collisions cannot hit another snapshot.

Gates (all PASS): CPU host suite (`test_base_snapshot_pinned_map_and_preload`
plus existing CRC/AEB1/store tests; `ALL SHARED CPU UNIT TESTS PASSED`);
Go `tools` `go test -race ./...` + `go vet ./...`; warm-state determinism
`tools/serve-determinism` 12/12 OK with `--base-pin 0` and `--base-pin 1`
(lossless f16 ctx 4096, MTP4 adaptive, slots 2); AOT G21 `scripts/build.sh` +
`scripts/verify-aot.sh` (`intel_gpu_bmg_g21`); spill gate 18 images / 1995
kernels / 3 spilling / 63,488 B = unchanged vs `3320027` -> 0 new spills
(no device kernel changed).

GPU measurements (2x Arc B580, AOT G21 TP=2, prod env flags, XeBit3 GSQ
262144 q8_0 balanced MTP4 adaptive + cvec, and opt-in 524288 q4v MTP0; prompt
was a synthetic tokenized public docs text; `4096`/`60k` system tokens plus a
64-token suffix, greedy 32 tokens; base budget 4096 MiB; `save` = `BS`,
`write` = `BP`, `restore` = `BL`, disk BR = `BR` in a fresh engine, preload BR
= `BR` after `--base-dir` startup preload; RSS from `/proc/status`):

| measurement | 4K q8_0 (4096) | 60K q8_0 (60000) | 190K q4v (190000) |
|---|---:|---:|---:|
| cold prefill ms | 3,171.1 | 48,522.9 | 158,384.3 |
| base save ms / bytes | 73.5 / 125,813,840 | 517.4 / 934,632,912 | 968.3 / 1,771,626,224 |
| AEB1 write ms / disk bytes | 38.0 / 125,814,272 | 286.9 / 934,633,344 | 568.5 / 1,771,626,656 |
| disk BR ms (cold engine) | 94.1 | 697.3 | not measured |
| preload BR ms (startup preloaded) | **9.0** | **64.5** | **121.9** |
| BL restore ms | 23.3 (preload 23.5) | 169.8 (preload 191.6) | 469.0 (preload 363.2) |
| suffix prefill ms | 96.1 | 116.0 | 120.1 |
| warm TTFT ms (BL + suffix) | **119.4** | **285.8** | **589.1** |
| cold / warm md5 parity | true (`cb4e1eb8…`) | true (`a207c875…`) | true (`131ec14a…`) |
| RSS cold / saved / restored (MB) | 935 / 1060 / 1072 | 1229 / 2276 / 2286 | 1340 / 3483 / 3947 |
| preload startup adopt ms / bytes | 73.5 / 1,060,446,752 (both files) | — | 123.4 / 1,771,626,224 |

Preload startup logs: `base preload: planned=2 scanned=2 loaded=2 rejected=0
skipped=0 bytes=1060446752 pinned=2 adopt_ms=73.48` (ready 13.29 s vs 14.29 s
without preload; the 1.06 GiB disk read+CRC overlapped model construct and
only 73 ms adoption remained after construct). Disk BR vs preload BR saved
85.1 ms at 4K and 632.7 ms at 60K; total warm TTFT was 96.2 % / 99.4 % below
the same-process cold prefill at 4K/60K and 589 ms at 190K q4v. Greedy token
md5 matched cold prefill for every base restore and preload promotion
(4K, 60K, 190K), including after a 4K distractor overwrote the KV prefix.
The 190K q4v snapshot was 1.77 GB and restored in 0.59 s (preload BR 0.12 s +
BL 0.36 s + suffix 0.12 s). 393K/512K q4v restore was not measured in this
timebox (190K q4v is the long-profile representative; the same layout covers
all P <= max_ctx and is geometry-checked fail-closed). Vision/constrained
behavior was not changed: the engine snapshot path is only invoked by
explicit `BS`/`BL`/`BR` commands and the server keeps its existing
vision-reset/no-base policy; no vision code or snapshot layout was modified.
The synthetic-token cold prefill is slower than prose benchmarks on this
host; warm-vs-cold comparisons are within the same process/prompt.

Windows: `snap90-gpu1` (202 s), `snap90-gpu-q4v` (511 s), `snap90-gpu-disk`
(17 s), all via `arc-window.sh`, prod restored healthy after each (active,
`/health` ok, ctx 262144, q8_0, MTP4, vision true, restarts 0).

Limitations / follow-ups: engine preload has no disk quota/TTL/LRU of its own
(server owns the AEB1 directory; engine preload is bounded by slots/budget and
scans `.aeb1` regular files); promotion is by path + header identity, so a
renamed or concurrently rewritten file misses and loads strictly; COW 1024-
token dedup was not implemented (documented above); pinned map is engine-side
and independent of the server's own base cache; default production schema
remains opt-in off.

## TP2 P2P QSA index-split exchange (#92, 2026-12-18)

Audit of the TP=2 transport/synchronization paths and one minimal opt-in
slice: exact peer-VRAM exchange for the #88 M=1 chunked QSA indexer split.
Default off (`B70_QSA_IDX_TP_P2P=1` opt-in, requires
`B70_QSA_IDX_TP_SPLIT=1` and `B70_TP_P2P=1` on TP=2); flag off or any
initialization failure keeps the #88 host staging path bit-for-bit.
Production defaults/config/unit/dist are unchanged, no prod binary was
deployed. Baseline public main `28bbc73` AOT G21 md5
`5a12825597e713d3202bb447fd2cfdae`; slice AOT G21 md5
`860f36b2da49381f677a50aa134409ee`.

### Audit (2x Arc B580, TP=2, AOT G21)

Setup: Qwen4-35B-A3B XeBit3, production env flags + `B70_QSA_FAST=1
B70_QSA_IDX_TP_SPLIT=1`; 512K q4v adds `B70_QSA_SCORE_CHUNK=65536
B70_IDX_POOL_FP8=1 B70_VMM_KV=0`. `B70_PROF=1` baseline `ms/step`:

| profile | wall | gpu_busy | tp_sync | launches | tp_allreduce attn GPU / host | qsa_idx_gather host |
|---|---:|---:|---:|---:|---:|---:|
| 262K q8_0 MTP4 4K prefill | 456.0 | 309.3 | 372.4 | 5,085.5 | 187.2 / 166.1 | — |
| 262K q8_0 MTP4 60K prefill | 642.0 | 456.5 | 467.3 | 6,322.0 | 233.9 / 200.8 | 92.9 |
| 512K q4v MTP0 4K prefill | 439.4 | 298.7 | 364.9 | 4,958.2 | 182.2 / 160.5 | — |
| 512K q4v MTP0 412K needle prefill | 768.3 | 555.8 | 479.2 | 6,259.7 | 239.8 / 206.6 | 207.7 |

Decode at 412K (`B70_PROF=1`): wall 20.33, gpu_busy 12.76, qsa_indexer
3.074, qsa_attn 0.341, launches 998.6, and a `qsa_indexer -> qsa_indexer`
GPU gap of **1.636 ms/step** (46.3 gaps/step, 35.34 us avg) — the #88 host
staging D2H + host barrier + H2D + barrier sits on the serial M=1 decode
critical path. Prod-profile decode: qsa_indexer 0.497 (4K) / 1.452 (60K),
qsa_attn 0.507 / 0.767, launches 1,118 / 1,143.3; TP allreduce GPU buckets
1.203+1.058 (4K) and 1.415+1.072 (60K) ms/step.

Comparison with public `steveseguin/b70-optimization-lab` (Unlicense):

- Wave-9L GPU-side P2P mailbox barrier replaces host `cl_sync`/barrier in
  their direct GPU P2P allreduce. Our decode `B70_TP_P2P` already is a
  one-kernel GPU flag-mailbox BF16 allreduce (prod on); prefill still uses
  the host-staged BCS D2H/H2D pipeline with Q16/Q12 quantization in
  balanced/speed. The profile shows its host buckets are large but overlap
  GPU work; Wave-11A's flat M=2048 P2P prefill changes the prefill schedule
  and balanced arithmetic, so it cannot pass the exact md5/0-ULP parity gate
  and is deferred.
- Wave-9M Qwen4 BF16 P2P wire is already present as our `B70_TP_P2P` decode
  wire (bit-exact vs the host BF16 wire; GPU and CPU parity tests cover it).
- Wave-16X QSA P2P AllGather targets the #80 prefill row shard. Our host
  `qsa_idx_gather` bucket (207.7 ms/step at 412K, 92.9 at 60K) includes
  blocked wait for the preceding top-k completion and peer barrier, not pure
  copy (512 KiB pageable copy microbench: 0.058 ms D2H / 0.116 ms H2D).
  Upstream measured +1.63% at 2x P10240; a P2P stage would add 1-2 MiB/rank
  VRAM. Deferred in favour of the smaller exact decode exchange.
- Chosen slice: replace the #88 M=1 split host staging copy and its two host
  barriers with one in-order GPU mailbox kernel (`TpP2PQsaIdxExchangeKernel`,
  `shared/tp_allreduce.hpp`). Each rank publishes its owned chunk candidate
  slices (float score + int32 block id) into its own ping-pong peer-VRAM
  stage, signals with a system-scope release store, waits for the peer epoch
  on an acquire load, then copies the peer-owned slices into its local
  candidate buffers; the unchanged exact merge follows. Stage: 24 KiB/rank
  (48 KiB total) at 3 chunks x 512 candidates, allocated only with both
  flags; no arithmetic change (byte-exact, 0-ULP).

### A/B and parity (unprofiled)

512K q4v MTP0, ctx 524288, prod env + `B70_QSA_SCORE_CHUNK=65536
B70_IDX_POOL_FP8=1 B70_VMM_KV=0`:

| arm | 4K prefill tok/s | 4K decode 64 tok ms / tok/s | 412K prefill ms / tok/s | 412K decode 40 tok ms / tok/s | facts / md5 |
|---|---:|---:|---:|---:|---|
| base `28bbc73` (host split) | 4,740.2 | 477.2 / 134.10 | 122,188.8 / 3,375.8 | 418.6 / 95.57 | 3/3, `1be5b9db…` |
| new + P2P flag | 4,774.0 | 479.1 / 133.57 | 121,439.5 / 3,396.6 | **414.4 / 96.53** | 3/3, identical |
| new + flag off fallback | 4,799.1 | 476.6 / 134.27 | 121,811.0 / 3,386.3 | 420.4 / 95.15 | 3/3, identical |

Longer 200-token 412K decode (same binary, flag off vs on): 2,128.9 ms /
93.94 tok/s (10.644 ms/step) -> **2,095.0 ms / 95.46 tok/s (10.475 ms/step,
−1.59% ms / +1.62% tok/s)**, facts 3/3, md5
`d0f868e27a83849a4d26b349215cf520` identical. 4K q4v changes are within
±0.6% noise; 412K prefill is parity within noise. Profiled 412K decode:
`qsa_indexer -> qsa_indexer` gap 1.636 -> **0.540 ms/step (−67%)**, idle_gaps
7.459 -> 4.396, profiled wall 20.33 -> 18.27; profiled `qsa_indexer` 3.074 ->
3.076, `qsa_attn` 0.341 -> 0.343, prefill buckets unchanged (`qsa_idx_gather`
207.7 -> 206.4, launches 6,259.7/step). `B70_PROF launches` counts
`prof_emit` kernels (998.6 unchanged); the direct-submitted mailbox adds 10
kernels/step replacing the host staging copies/barriers (same convention as
`B70_TP_P2P`). Profiled needle md5 `9cb2f2c4…` identical base/new; VRAM
banner 21.76 GiB both arms.

Prod-profile 262144 q8_0 balanced MTP4, 128 tokens, prompts 6,342 / 89,525
tokens, 4K/60K x adaptive/fixed x greedy/sampling (8 cells, new flag set but
inactive with the default single-chunk plan): all 8 md5 identical between
base and new — 4K adaptive greedy `a99c63ce…`, 4K adaptive sampling
`a364aa35…`, 60K adaptive/fixed greedy `75308427…`, 60K sampling
`7d46b437…`, 4K fixed greedy `06be4f16…`, 4K fixed sampling `803ea2b3…`.
Decode base -> new ms: 4K adapt greedy 576.2 -> 572.9, adapt sampling 711.7
-> 719.4, fixed greedy 684.7 -> 686.8, fixed sampling 829.4 -> 823.0; 60K
adapt greedy 633.5 -> 626.5, adapt sampling 703.5 -> 694.0, fixed greedy
679.9 -> 693.5, fixed sampling 773.5 -> 772.5 (within noise, flag inactive);
prefill 4K 4,579-4,619 -> 4,548-4,616 tok/s, 60K 4,055-4,080 ->
4,059-4,076 tok/s. VRAM banner 18.99 GiB both arms (A/B env).

### Gates

- CPU host suite: `ALL SHARED CPU UNIT TESTS PASSED!` including
  `[PASS] TP P2P QSA index-split exchange stage geometry (3x512 -> 24 KiB,
  2 slots)`.
- Go tools: `go test -race ./...` + `go vet ./...` PASS.
- GPU P2P gate (`b70-engine/tests/tp_p2p_gpu_test.cpp`, JIT, 2x B580):
  existing BF16 wire parity PASS; new `[PASS] TP P2P QSA index-split
  exchange: 8 rounds + 64 queue-ahead, mismatches=0` (byte-exact floats and
  block ids, ping-pong stage reuse).
- Warm-state determinism (`tools/serve-determinism`): default lossless f16
  ctx 4096, MTP4 adaptive, slots 2 with the flags: 12/12 OK; long-prompt
  split-exercising lossless f16 ctx 8192, slots 1, MTP4 adaptive,
  `B70_QSA_SCORE_CHUNK=256` + flags: 7/7 OK (repeat, A->B->A, B->A->B,
  checkpoint/base prefix restore, adaptive MTP vs MTP0, MTP restore).
- AOT G21 `scripts/build.sh` + `scripts/verify-aot.sh` PASS both binaries
  (`intel_gpu_bmg_g21`).
- Spill gate vs `28bbc73`: 18 images / 1,995 kernels / 3 spilling / 63,488 B
  baseline; new 18 images / 1,996 kernels (+1 mailbox kernel) / 3 spilling /
  63,488 B -> **0 new spills** (same pre-existing Fa2 f16/q8 and 128-GRF
  QSA-Sparse-XMX spills).
- Parity: prod-profile 8/8 md5 identical; 4K and 412K q4v facts 3/3 and md5
  identical for base, new P2P, and new fallback; profiled needle md5 identical;
  VRAM banner unchanged across arms (new stage 24 KiB/rank).

### Verdict / limitations

Small consistent **+1.2-1.6%** 412K q4v decode gain from cutting the serial
host-staging sync gap; prefill and 4K parity within noise; exact 0-ULP/md5
parity and stable queue-ahead. Keep `B70_QSA_IDX_TP_P2P` default **off** and
production config/unit/dist untouched; enable only for this long-context
profile if the small gain is wanted. Limitations: TP=2 only (TP=4 plan remains
host-tested/unchanged), requires `B70_TP_P2P=1` shared Level Zero context,
24 KiB/rank peer-VRAM stage, single A/B host, prefill P2P allreduce / QSA
prefill P2P AllGather deferred (balanced Q16 parity and 1-2 MiB/rank VRAM).

## Vision ViT weight prepack audit — clean negative (#111, 2026-12-21)

Setup: Arc B580 (third card, isolated window), `mmproj-F16.gguf` Qwen3-VL
`qwen3vl_merger` tower (27 blocks), synthetic 1024x768 -> 540 merged rows and
512x512 -> 256 merged rows; `b70-engine/tests/vit_encode_bench.cpp` median of
15 warm same-geometry encodes. Raw = default row-major weights with hardware
2D transposed B loads; prepack = opt-in `B70_VIT_PREPACK=1`.

| case | raw | prepack | delta |
| --- | ---: | ---: | ---: |
| 1024x768 exact warm | 113.50 ms | 117.85 ms | +3.8 % |
| 1024x768 `FAST_FP16` warm | 103.27 ms | 108.61 ms | +5.2 % |
| 512x512 exact warm | 45.87 ms | 47.84 ms | +4.3 % |
| 512x512 `FAST_FP16` warm | 41.13 ms | 43.50 ms | +5.7 % |
| model load | 0.37–0.39 s | 0.60–0.61 s | +~0.23 s |
| encoder device bytes | 1,032,950,720 B | 1,032,950,720 B | 0 B |

Phase profile (1024x768 exact, `B70_PROF=1 B70_VIT_PROF=1`): attention 25.8 %,
FFN up+down 46.6 %, qkv 11.1 %, out 4.8 %, LayerNorm 3.4 %, RoPE 2.3 %,
preproc/patch/merger <3 %. Full encode rows are bitwise identical between raw
and prepack in exact and `FAST_FP16` modes; GPU parity test has 14 bit-exact
cases. Verdict: keep raw transposed-load path as default; prepack adds load
time and regresses wall time. Details: [vision-vit-prepack.md](vision-vit-prepack.md).

## Qwen4 MTP-layer prompt-prefill audit — honest negative (#115, 2026-12-21)

Setup: public `main` `57cea5b`, 2× Arc B580 AOT G21, Qwen4-35B-A3B XeBit3,
TP=2, `--ctx 262144 --kv q8_0 --mode balanced --mtp 4 --mtp-adaptive
--mtp-depth-decay 0.95 --mtp-tau-cum 0.10 --mtp-tau 0.9`, production-like
`B70_*` flags, prefill-only `--serve` `F` requests on prompts of 5,957 /
94,796 / 183,762 tokens. `B70_PROF=1` kernel budget (ms/step, 2048-token
chunks):

| bucket | 4K MTP4 | 60K MTP4 |
|---|---:|---:|
| `mtp_layer` (HC mix + KV-only QSA) | 2.684 | 2.715 |
| `mtp_eh` (embed + MTP projection) | 2.590 | 2.623 |
| MTP total | 5.275 | 5.339 |
| launches/step | 6,236.7 (MTP0 6,033.0) | 6,252.6 (MTP0 6,052.2) |
| MTP share of `gpu_busy` | 1.38 % | 1.19 % |

MTP kernel time is 15.8 ms at 4K, 251 ms at 60K, ~486 ms at 190K:
**1.15 % / 1.00 % / 0.91 %** of prefill wall. Same-process unprofiled A/B
medians: 4K 1,460.5 → 1,493.0 ms (+2.2 %), 60K 28,189.9 → 28,388.2 ms
(+0.7 %), within ±2–3 % shared-host noise. MTP adds only **4 B/token/rank**
H2D (token-id re-upload; 0.72 MiB total both ranks at 60K) and no per-chunk
weight H2D. The work is required for Layer-40 KV/indexer alignment
(`mtp_pos == cur_pos`), already skips Q/attention/Wo/MoE/LM-head/allreduce;
a token-reuse prototype and superchunk/overlap ideas had no resolved
material win. Verdict: keep unchanged (below the ~1–2 % threshold).
Details: [mtp-prefill-audit.md](mtp-prefill-audit.md).

## Posted TP P2P completion flags audit and QSA exchange (#119, 2026-12-21)

Part of epic #101. Audits the existing opt-in `B70_TP_P2P_POSTED=1` branch
for the TP=2 decode BF16 allreduce, extends the same opt-in completion path
to the exact QSA index-split P2P exchange (`TpP2PQsaIdxExchangeKernel`), and
measures same-binary A/B on 2× Arc B580. Defaults, production configuration,
unit and release artifacts are unchanged; `B70_TP_P2P_POSTED` remains **off**
by default.

### Protocol audit

`TpP2PArBf16Kernel` and `TpP2PQsaIdxExchangeKernel` now share one inline
completion-flag protocol in `shared/tp_allreduce.hpp`:

- **Publication / ordering.** Each rank writes its payload, executes a
  system-scope group barrier, then publishes a monotonic per-rank uint32 epoch
  into the peer's flag slot. Non-posted uses a system-scope release
  `atomic_ref` store. Posted uses an ordinary `volatile` store bracketed by
  system-scope release fences (one before and one after the store). The waiter
  spins with a system-scope acquire load; a system-scope group barrier after
  the wait (plus the explicit acquire fence in the QSA kernel) makes the peer
  payload visible to every work-item in the group. AOT `ocloc disasm` of the
  G21 binary confirms the difference: non-posted emits
  `atomic_store.ugm.d32.a64`, posted emits `store.ugm.d32x1t.a64` between
  system-scope fence operations; the waiter remains an acquire atomic loop.
  The posted flag path deliberately uses the hardware posted store rather
  than `atomic_ref` release, so it relies on the system-scope fences and
  uncompressed resident peer allocations; it stays opt-in and default off.
- **Epoch reuse / queue-ahead.** Epochs start at 1 and are per rank and per
  kernel (allreduce and QSA epochs are separate); payloads use two ping-pong
  slots selected by `epoch & 1`. The wait condition is the signed modular
  difference `(int32_t)(flag - epoch) < 0`, so it waits through 32-bit wrap.
  Queue-ahead slot reuse is safe: both ranks submit the same epoch sequence on
  in-order queues; rank A can only start epoch `e+2` (same slot as `e`) after
  epoch `e+1` completes on A's queue, and epoch `e+1` completes only after the
  peer's flag `e+1` is observed; the peer publishes flag `e+1` only after its
  in-order queue completed epoch `e`, so the peer has finished reading slot
  `e` before A can overwrite it. No host round trip or per-epoch allocation is
  added.
- **Error / timeout fail-closed.** The 50,000,000-spin limit sets the
  rank-local sticky error word. The kernel then returns before reading the
  peer payload or writing the result; later collectives on that rank observe
  the same error and take the same early return, so a timed-out rank never
  consumes a stale peer payload. The error is not host-visible and the peer
  may still complete its side of the timed-out exchange; a timeout requires a
  process restart. The QSA exchange keeps the same timeout path and the exact
  candidate copy layout (byte-exact floats and int32 block ids), only choosing
  the posted publication when `B70_TP_P2P_POSTED=1`.
- **Initialization.** `p2p_posted` is read once in `init_p2p`; the QSA stage
  reuses the existing 160-word resident flags allocation and 24 KiB/rank
  stage, with no new kernel symbols or flags. The engine's ready banners now
  print `posted=0/1` for both P2P paths.

### GPU stress gate (2× Arc B580, JIT)

`b70-engine/tests/tp_p2p_gpu_test.cpp` now runs every parity and stress case
for both `B70_TP_P2P_POSTED=0` and `=1`:

| check | posted=0 | posted=1 |
|---|---|---|
| BF16 parity M=1,2,3,5,8 × 3 epochs incl. NaN/Inf/-0 | PASS (15 collectives) | PASS (15 collectives) |
| BF16 queue-ahead stress | 4,320 collectives, 0 mismatches, 7.13 µs/collective | 4,320 collectives, 0 mismatches, 6.03 µs/collective |
| QSA exchange 8 rounds + 128 queue-ahead | 0 mismatches (byte-exact) | 0 mismatches (byte-exact) |

### A/B measurements (same binary)

Setup: public `389b015` + this change, AOT G21, Qwen4-35B-A3B XeBit3 + int8
PLE, TP=2, `--ctx 262144 --kv q8_0 --mode balanced --mtp 4 --mtp-adaptive
--mtp-tau 0.90 --mtp-tau-cum 0.10 --mtp-depth-decay 0.95`, production `B70_*`
environment flags (`B70_TP_P2P=1`) with only `B70_TP_P2P_POSTED` toggled.
Unprofiled decode, deterministic prose prompt, single-slot serve protocol,
128 generated tokens (64 at 190K). 5 runs per 4K/60K cell across two windows
with arm order reversed in the second window (2+3); 3 runs per 190K cell.
Medians with observed `[min..max]`; shared-host noise is reported honestly.

| case | posted=0 tok/s | posted=1 tok/s | Δ tok/s | ITL ms 0 → 1 | token md5 (both) |
|---|---:|---:|---:|---:|---|
| greedy 4K | 175.33 [168.68..180.06] | 180.24 [176.04..186.97] | +2.8 % | 5.704 → 5.548 | `95d9baa1a7` |
| greedy 60K | 144.83 [134.84..146.93] | 149.10 [148.07..151.14] | +2.9 % | 6.904 → 6.707 | `7512c7fd64` |
| greedy 190K | 134.19 [120.88..135.48] | 143.20 [118.77..144.69] | +6.7 % (noisy) | 7.452 → 6.983 | `1d85653285` |
| sampled 4K | 137.50 [135.86..147.81] | 139.09 [135.60..142.10] | +1.2 % | 7.273 → 7.190 | `bea0129921` |
| sampled 60K | 134.06 [129.55..139.60] | 137.08 [120.26..143.05] | +2.2 % | 7.460 → 7.295 | `438b217df9` |

Greedy 4K/60K acceptance counters are identical between arms (4K 61/90 =
67.78 %, 60K 53/97 = 54.64 %, 190K 29/46 = 63.04 %); sampled counters are
also identical (4K 56/97 = 57.73 %, 60K 57/94 = 60.64 %). The 4K/60K gain is
small and consistent in medians (60K greedy ranges do not overlap), while the
190K spread is wide (±10 %, including the slowest run in the posted=1 arm) and
is treated as unresolved rather than a firm gain. The prefill path is not
modified by the flag.

`B70_PROF=1` `tp_allreduce` decode bucket (single run per cell, host-starved
run: use it for kernel bucket only; profiled wall is not a speed metric):

| size | posted=0 `tp_allreduce_attn`+`_moe` ms/step | posted=1 ms/step | launches/step |
|---|---:|---:|---:|
| 4K | 3.520 + 3.444 = 6.964 | 3.935 + 3.543 = 7.478 | 1,065.9 both |
| 60K | 3.922 + 3.723 = 7.645 | 3.771 + 3.404 = 7.175 | 1,068.0 both |
| 190K | 2.465 + 2.124 = 4.589 | 1.967 + 1.889 = 3.856 | 1,068.1 both |

The profiled bucket swings in both directions across sizes (and disagrees
with the unprofiled 4K direction), consistent with single-run event timing and
peer-skew noise; prefill `tp_allreduce` buckets are the host-staged path and
are unchanged within noise.

### QSA index-split exchange A/B and needle parity

QSA exchange setup: `--ctx 393216 --kv q8_0 --mode balanced --mtp 0`,
production `B70_*` flags + `B70_QSA_IDX_TP_SPLIT=1 B70_QSA_IDX_TP_P2P=1
B70_QSA_SCORE_CHUNK=65536 B70_IDX_POOL_FP8=0 B70_QSA_IDX_XMX=1`, 292,822-token
prompt (two active index chunks; ready banner reports the exchange stage with
`posted=0/1`, 32 KiB total at two chunks), 40 generated tokens, 2 interleaved
repeats per arm:

| arm | decode ms | tok/s | md5 |
|---|---:|---:|---|
| posted=0 r1 / r2 | 406.37 / 430.74 | 98.43 / 92.86 (median 95.65) | `87cda9032324ce2e` |
| posted=1 r1 / r2 | 441.90 / 423.07 | 90.52 / 94.55 (median 92.54) | `87cda9032324ce2e` |

The QSA posted path is byte-exact and functional, but shows no measurable
decode gain at this profile (delta within ±4 % run noise, median slightly
lower); VRAM banner 18.05 GiB both arms. Needle parity at 59,711 prompt tokens
(24 greedy generated tokens, MTP4 adaptive) is identical: both arms return the
same token ids, md5 `e80f4e9078daa6a0`, decoded text `ALPHA-7419, BRAVO-2836,
CHARLIE-9152` (3/3 facts), decode 137.9 vs 141.7 ms (noise).

### Gates

- Host CPU suite (`g++ -std=c++20 -O2 -DB70_SHARED_HOST_ONLY
  shared/test_shared_cpu.cpp`): PASS, including TP P2P QSA stage geometry and
  BF16 wire math.
- Go tools: `go test -race ./...` and `go vet ./...` in `tools/`: PASS.
- GPU P2P gate (above): PASS for both posted paths, 0 mismatches.
- AOT G21 build (`scripts/build.sh`) + `scripts/verify-aot.sh`: PASS
  (`intel_gpu_bmg_g21`).
- Spill gate: 18 images, 2,003 kernels, 3 spilling, total 63,488 B. The three
  spilling kernels are the pre-existing GqaFlashAttn256Fa2 (f16/q8) and
  128-GRF QsaSparseAttn256XmxQ8 kernels; both changed P2P kernels report 0 B
  spill (128 GRF, SIMD32). The change adds no kernel symbols, so there are 0
  new spills. (The kernel count differs from earlier release binaries because
  of unrelated main-branch kernels already present in `389b015`.)
- Parity: greedy and sampled token md5 identical across arms for every cell
  measured; 60K needle 3/3 with identical token ids; QSA exchange md5 identical
  across all four runs; decode acceptance counters identical.

### Verdict / limitations

Posted completion flags give a small consistent median decode gain of about
**+1-3 %** at 4K/60K with exact bit parity and no new spills, while the 190K
observation is noisy and unresolved and the QSA exchange at 393K q8_0 MTP0
shows parity with no clear gain. Keep `B70_TP_P2P_POSTED` default **off** and
production configuration/unit/dist unchanged; it remains an opt-in lever with
the posted path now also available to the QSA exchange behind the same flag.
Limitations: TP=2 only; posted publication relies on system-scope fences around
an ordinary posted store rather than an `atomic_ref` release store; the
timeout error is rank-local and not host-visible (process restart required);
the shared-host measurements have order/thermal variance, especially at 190K
and 393K.

## Base snapshot restore coalescing (#121, 2026-12-21)

Part of epic #101. Public `main` `ec7e515` base restore (`BL`) copies the
canonical per-rank snapshot payload into many per-layer/per-state device
destinations. This slice measures that path, then adds an opt-in bounded
coalesced restore (`B70_BASE_COALESCE=1`, default **off**) that preserves the
snapshot format, AEB1 container, header/tag/geometry checks and full payload
CRC32C validation.

### Baseline audit (public main, 2x Arc B580, TP=2, AOT G21)

Profiled with `B70_BASE_PROFILE=1` on regenerated snapshots (q8_0 at 4K/60K,
q4v at 190K; synthetic token-id prefix + 64-token suffix, 32 greedy tokens,
1024-token distractor overwriting the KV prefix between repeated restores).
Steady `BL` rows had the VMM pages already committed; the first `BR`-loaded
restore pays page-commit preparation separately (`prep_ms`).

| profile | payload bytes | steady BL ms | validate CRC ms | copy phase ms | segments/rank | copies/rank | launches/rank | rank bytes |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| 4K q8_0 | 125,813,840 | 25.2-27.6 | 9.5-9.7 | 15.7-18.0 | 92 | 92 | 44 | 62,898,688 |
| 60K q8_0 | 934,632,912 | 186.0-216.3 | 69.8-71.3 | 115.5-145.0 | 92 | 166 | 118 | 467,196,416 |
| 190K q4v | 1,891,326,224 | 370.1-433.7 | 140.5-146.5 | 229.6-289.6 | 103 | 263 | 200 | 945,283,072 |

Per-rank copy phase bandwidth was asymmetric (rank 0 ≈8-12 GB/s, rank 1
≈5-7 GB/s end-to-end submit+wait), and the payload CRC32C alone was about
37-39 % of steady restore time. Fresh `BR`-loaded restores also paid VMM page
commit preparation (≈18-38 ms at 60K/190K); whole-restore effective bandwidth
including CRC was ≈4.4-5.0 GB/s. Plain coalescing alone only changed the
copy phase by a few percent because pageable H2D throughput dominates; the
gain comes from bounded coalesced staging/scatter plus overlapping both ranks
and hiding the still-required payload CRC check behind the copies.

### Opt-in coalesced restore

- `shared/base_restore_plan.hpp`: pure host planner. Splits any segment larger
  than the staging bound, sorts by source address, merges only exact
  byte-adjacent ranges into batches ≤ `B70_BASE_STAGE_MB` (default 16 MiB per
  rank, allowed 1-128), and never bridges a gap between allocations. Host CPU
  tests cover bounded splitting, exact destination placement, non-adjacent
  sources and determinism.
- Per rank, one bounded staging upload per batch is followed by a single
  `BaseScatterKernel` launch with a descriptor/prefix table; word granularity is
  used only when every placement in the batch is 4-byte aligned, otherwise the
  byte path preserves exact placement for odd tails. Snapshot payload vectors
  stay ordinary pageable host RAM: no bulk pinned/USM-host memory and no format
  or AEB1/header/CRC/tag changes.
- `B70_BASE_COALESCE=1` (opt-in; default off) enables the coalesced plan, rank
  copy overlap (TP>1; `B70_BASE_RANK_OVERLAP=0` disables it for diagnostics) and
  concurrent payload CRC32C validation. The payload CRC is still computed on
  every restore; a mismatch fails the restore before host sequence state is
  updated, so the caller's fail-closed fallback still resets and cold-prefills.
- Device budget is bounded: 16 MiB staging + 256 KiB descriptor buffer per
  rank (≈32.5 MiB total VRAM at TP=2). Host RSS is unchanged (4K/60K/190K after
  restore: ≈1,031 / 1,772 / 2,685 MiB in both arms).

### Steady A/B (medians/ranges over 3-5 restores per arm)

| profile | baseline BL ms | coalesced BL ms | delta | baseline → coalesced per-rank copies / launches | greedy md5 |
|---|---:|---:|---:|---|---|
| 4K q8_0 | 26.9 (25.2-27.6) | 13.5 (11.6-16.8) | **-50 %** | 92/44 → 7/6 (6 batches) | `94ff971e…` both |
| 60K q8_0 | 203.9 (186.0-216.3) | 95.0 (89.3-99.3) | **-53 %** | 166/118 → 33/32 (32 batches) | `2c001b55…` both |
| 190K q4v | 387.3 (370.1-433.7) | 179.2 (177.2-183.3) | **-54 %** | 263/200 → 64/63 (63 batches) | `510b74e2…` both |

Fresh `BR`-loaded first restores (including VMM page commit preparation):
60K baseline 233.5-344.2 ms vs coalesced 104.3-115.0 ms; 190K baseline
433.0-656.1 ms vs coalesced 202.0-202.2 ms. Suffix prefill stayed in the same
range (4K ≈92-111 ms, 60K ≈105-124 ms, 190K ≈122-153 ms). Warm TTFT
(restore + suffix, same-process pairs): 4K 127.0 → 114.4 ms (-10 %); 60K
291.5 → 214.7 ms (-26 %); 190K 560.5 → 305.7 ms (-45 %), with the 190K
baseline BL itself showing ±8 % run-to-run spread. The greedy md5 was
identical to the reference continuation from the saved state and to the other
arm for every profile, including after the 1024-token distractor overwrote the
KV prefix.

### Gates

- Host CPU suite (`g++ -std=c++20 -O2 -DB70_SHARED_HOST_ONLY
  shared/test_shared_cpu.cpp`): PASS, including `test_base_restore_plan` and
  structure-vs-CRC validation coverage; Go `tools` `go test -race ./...` +
  `go vet ./...`: PASS.
- Exact byte readback (`B70_BASE_VERIFY=1`, restored device bytes copied back
  and compared to the snapshot): 4K 125,797,376 bytes, 60K 934,392,832 bytes,
  190K q4v 1,890,566,144 bytes verified with **0 mismatches** per rank,
  covering KV data, scales, q4v sinks, pooled indexer blocks and all running
  state (conv/SSM/PLE/indexer tail/last_h). The q4v run covers BF16 sinks and
  V FWHT-256 packed KV.
- Warm-state determinism (`tools/serve-determinism`, lossless f16 ctx 4096/8192,
  MTP4 adaptive, checkpoints + base slots, pinned base): 9/9 cases with
  `--slots 1` and 16/16 with `--slots 2` (including `base prefix restore` and
  wide slot reuse) for both `B70_BASE_COALESCE=1` and default off.
- AOT G21 build (`scripts/build.sh`) + `scripts/verify-aot.sh`: PASS
  (`intel_gpu_bmg_g21`). Spill gate: 18 images, 2,004 kernels, 3 spilling,
  total spill 63,488 B; the only new kernel (`BaseScatterKernel`) has 0 B
  spill, and the three spilling images are the pre-existing GqaFlashAttn256Fa2
  f16/q8 and QsaSparseAttn256XmxQ8 kernels → **0 new spills**.
- Off-peak GPU windows only; production service restored healthy after every
  window. No production config, unit, dist or container changes.

### Verdict / limitations

Keep `B70_BASE_COALESCE=1` opt-in and default **off** (defaults unchanged);
the coalesced path cuts steady `BL` restore by about half (-50/-53/-54 % at
4K/60K/190K) and warm TTFT by -10/-26/-45 %, with exact byte placement, full
CRC validation still enforced and bounded device memory. Limitations: the
greedy parity prompts are synthetic token-id prefixes with a suffix (no
separate NIAH needle prompt was run); rank bandwidth asymmetry makes 190K
baseline runs noisy; the coalesced path adds one scatter kernel symbol (CPU
compile/launch cost is negligible at these sizes); VMM first-restore page
commit preparation is still paid on a fresh preload load.

## QSA radix top-k subgroup-aggregated histograms (#131, 2026-12-21)

Part of epic #101. The chunked/legacy QSA radix top-k kernels issue a SLM
`atomic_ref` per active score element into a 256-bin (or 16-bin) histogram.
This slice measures the histogram concentration on deterministic engine-like
QSA score rows, adds an opt-in subgroup-aggregated histogram atomic path
(`B70_QSA_TOPK_AGG=1`, default **off**; legacy fallback unchanged), proves exact
selection parity, and tests whether the atomic reduction pays off in the
chunk-persg and legacy single-shot kernels and in the engine.

### Histogram concentration census

`b70-engine/tests/qsa_topk_census.cpp` (host-only, kpool=4, k=512) generates
the deterministic engine-like QSA score row: four 128-dim Gaussian query/key
dot products, per-head ReLU, sum, 1/sqrt(128) scale, one normalized pooled key
per block. It reports the row-wide and per-16-lane-subgroup max-bin fraction
on the only heavy 8-bit radix pass (pass 0): engine-like rows put 45-52 % of
scores in one top-byte bin and the top two bins cover 84 % (`0x3e` 45 %,
`0x3d` 39 % at 412K), with 4.9-6.6 % non-positive scores; the 4-bit first
pass is 93-95 % concentrated. Tie-heavy rows reach 71-72 % in one pass-0 bin,
all-zero rows 100 %, and uniform-positive rows 50 % (`0x3f`), with a second
bin `0x3e` 38 %. NaN/inf rows behave as non-positive for ranking and show
48 % pass-0 concentration.

| row (412K tokens, 103,000 blocks) | zero/nonpos | pass-0 8-bit max bin | pass-0 8-bit SG max bin | 4-bit pass-0 max bin |
|---|---:|---:|---:|---:|
| engine-like | 0.064 | 0.453 | 0.477 | 0.936 |
| uniform positive | 0.000 | 0.502 | 0.518 | 1.000 |
| tie-heavy | 0.142 | 0.716 | 0.731 | 0.858 |
| all-zero | 1.000 | 1.000 | 1.000 | 1.000 |
| NaN/inf | 0.031 | 0.478 | 0.498 | 0.953 |

### Opt-in kernel and exactness

- `B70_QSA_TOPK_AGG=1` (default off; read at launch) selects a
  subgroup-aggregated pass-0 histogram in `qsa_radix_select_wg<8>` (single-shot
  legacy and merge) and in the per-SG 8-bit `chunk/block decode-persg` kernels;
  the 16-bin `qsa_radix_select_wg<4>` path aggregates all passes. Each subgroup
  step (32 lanes for M > 8 and the shared-histogram kernels, 16 lanes for
  per-SG M <= 8 decode/verify) finds the two highest distinct active bins with
  two subgroup max reductions, adds each bucket's lane count with one leader
  atomic, and falls back to one atomic per remaining lane. The group is the
  same for all elements, so the integer histogram is identical; later radix
  passes keep the original per-element atomic loop (their active bins are
  spread and do not concentrate).
- The per-SG M > 8 agg path uses 32-lane hardware subgroups (16 x 256-bin SLM
  histograms, 16 KiB/WG instead of 32 KiB), matching the native SIMD32 width;
  the 16-lane M <= 8 agg path keeps the 32 x 256-bin layout. The legacy
  kernels, `B70_QSA_FAST` register-resident `QsaTopkKernel`, production
  defaults/config/unit and chunk/merge order are unchanged.
- GPU parity gate (`b70-engine/tests/qsa_decode_gpu_test.cpp agg`): `TOPKAGG
  cases=136 failed=0 rows=1554 mismatching_entries=0 => PASS`, covering
  uniform, tie-heavy, all-zero, NaN/inf and engine-like rows, M=1/4/5/8/64,
  single-shot/chunk/merge and DDTree paths, both bit widths and both 16/32-lane
  agg layouts, byte-identical to the legacy kernels and the host
  `qsa_topk_global_ref`/`qsa_topk_chunked_ref` references.

### Microbench (one B580, exact kernels, event GPU us)

Warm event-profiled GPU time per launch (30 iterations after warmup), legacy
(`B70_QSA_TOPK_AGG=0`) vs agg (`=1`) on the same binary and rows:

| kernel / shape | M | legacy us | agg us | speedup |
|---|---:|---:|---:|---:|
| chunk-persg n=65,500 engine-like | 1 | 157.71 | 152.45 | 1.03x |
| chunk-persg n=65,500 tie-heavy | 1 | 174.23 | 162.75 | 1.07x |
| chunk-persg n=65,500 uniform | 1 | 162.97 | 159.66 | 1.02x |
| chunk-persg n=65,500 engine-like | 256 | 1364.96 | 1013.13 | **1.35x** |
| chunk-persg n=65,500 tie-heavy | 256 | 1647.33 | 1182.32 | **1.39x** |
| chunk-persg n=65,500 uniform | 256 | 1359.13 | 1111.04 | **1.22x** |
| `qsa_radix_select_wg<8>` n=32,750 engine-like | 1 | 152.48 | 123.82 | **1.23x** |
| `qsa_radix_select_wg<8>` n=32,750 tie-heavy | 1 | 221.15 | 166.39 | **1.33x** |
| `qsa_radix_select_wg<8>` n=32,750 uniform | 1 | 134.14 | 127.94 | 1.05x |
| `qsa_radix_select_wg<8>` n=32,814 engine-like | 256 | 857.07 | 515.54 | **1.66x** |
| `qsa_radix_select_wg<8>` n=32,814 tie-heavy | 256 | 1312.54 | 866.52 | **1.51x** |
| `qsa_radix_select_wg<8>` n=32,814 uniform | 256 | 716.54 | 591.73 | **1.21x** |

### Engine A/B

Same-binary A/B with `B70_QSA_TOPK_AGG=0` vs `1` on 2x Arc B580 TP=2 AOT
G21, `B70_QSA_FAST=1 B70_QSA_IDX_TP_SPLIT=1` plus production env flags
(off-peak windows, production restored after each window). The 262K q8_0
MTP4 cells (4K/60K prompts, 64 greedy tokens; 4K=4,014 tokens, 60K=60,706
tokens) exercise the unchanged fast register single-shot top-k, so they are
parity controls:

| cell | arm 0 | arm 1 | delta | token md5 |
|---|---:|---:|---:|---|
| 262K q8_0 MTP4 4K prefill | 913.96 ms / 4,391.9 tok/s | 938.83 ms / 4,275.5 tok/s | −2.7 % tok/s (noise, unchanged path) | `c650782e…` both |
| 262K q8_0 MTP4 4K decode 64 tok | 429.63 ms / 148.97 tok/s | 373.53 ms / 171.34 tok/s | run noise (unchanged path) | same |
| 262K q8_0 MTP4 60K prefill | 16,951.0 ms / 3,593.1 tok/s | 16,469.1 ms / 3,698.3 tok/s | +2.9 % tok/s (noise, unchanged path) | `77c41f6e…` both |
| 262K q8_0 MTP4 60K decode 64 tok | 438.25 ms / 146.04 tok/s | 400.54 ms / 159.78 tok/s | run noise (unchanged path) | same |

Long-context 512K q4v MTP0 (`--ctx 524288 --kv q4v --mode balanced
--mtp 0`, plus `B70_QSA_SCORE_CHUNK=65536 B70_IDX_POOL_FP8=1 B70_VMM_KV=0`),
434,371-token three-code needle prompt (3/3 facts, identical token md5
`199e9ca4…`), two interleaved A/B rounds, 40 greedy decode tokens:

| round | arm | prefill ms / tok/s | decode 40 tok ms / tok/s | facts / md5 |
|---|---|---:|---:|---|
| 1 | 0 | 139,667.1 / 3,110.0 | 433.55 / 92.26 | 3/3, `199e9ca4…` |
| 1 | 1 | **134,268.4 / 3,235.1** | 426.52 / 93.78 | 3/3, same |
| 2 | 0 | 140,988.9 / 3,080.9 | 439.18 / 91.08 | 3/3, `199e9ca4…` |
| 2 | 1 | **134,872.5 / 3,220.6** | 419.67 / 95.31 | 3/3, same |
| median | 0 -> 1 | 140,328.0 -> 134,570.4 ms (**−4.1 %**, 3,095.5 -> 3,227.9 tok/s, **+4.3 %**) | 436.37 -> 423.10 ms (**−3.0 %**, 91.67 -> 94.55 tok/s) | identical |

`B70_PROF=1` buckets (profiled wall is host/sync dominated; compare bucket
ms/step only; profiled token md5 was also identical across arms in each cell):

| profiled bucket | 262K q8_0 60K arm 0 -> 1 | 512K q4v 434K needle arm 0 -> 1 |
|---|---:|---:|
| prefill `qsa_idx_topk` | 11.613 -> 11.609 (−0.03 %, unchanged fast path) | 61.127 -> **38.964** (−36.3 %) |
| prefill `qsa_idx_score` | 4.630 -> 4.632 | 28.168 -> 28.172 |
| prefill `qsa_idx_merge` | — | 1.649 -> 1.183 |
| prefill `gpu_busy` | 437.491 -> 437.543 | 557.397 -> 534.699 |
| decode `qsa_indexer` | 0.890 -> 0.890 | 3.095 -> **2.758** (−10.9 %) |
| decode `gpu_busy` | 14.237 -> 16.200 (run noise) | 12.339 -> 10.782 |

The long-context prefill speedup is accounted for by the chunk-persg
`qsa_idx_topk` bucket drop (−22.2 ms/step of the 1,039.7-1,048.7 ms/step
profiled wall); the 262K q8_0 4K/60K cells stay on `B70_QSA_FAST`'s register
selector and show unchanged `qsa_idx_topk`/`qsa_indexer` buckets. The
profiled long-context token stream differs from the unprofiled stream as in
earlier profiled runs (both profiled arms identical `045d75ac…`); the
unprofiled run is the quality reference (3/3 facts, `199e9ca4…` identical).

### Gates / verdict

- Host CPU suite (`g++ -std=c++20 -O2 -DB70_SHARED_HOST_ONLY
  shared/test_shared_cpu.cpp`): PASS; census compiles/runs; Go `tools`
  `go test -race ./...` + `go vet ./...`: PASS.
- AOT G21 (`scripts/build.sh` + `scripts/verify-aot.sh`): PASS
  (`contains intel_gpu_bmg_g21 (AOT G21)`). Spill gate: 19 images, 2,019
  kernels, 3 spilling, total 63,488 B; the three spilling kernels are the same
  pre-existing `GqaFlashAttn256Fa2Kernel` x2 and 128-GRF
  `QsaSparseAttn256XmxQ8Kernel<128,false>` as the production baseline (18
  images, 1,996 kernels, 3 spilling, 63,488 B) => **0 new spills**.
- GPU parity gate `TOPKAGG cases=136 failed=0 rows=1554 mismatching_entries=0
  => PASS`; engine token md5 identical across arms in every measured cell
  (4K/60K q8_0 and 434K q4v needle, facts 3/3 in both arms).
- Off-peak GPU windows only; production restored healthy after every window;
  no production config/unit/dist changes. Keep `B70_QSA_TOPK_AGG` opt-in
  default **off**; the legacy fallback and fast register top-k are unchanged.

## HC prefill traffic profile and write-fusion audit (#133, 2026-12-21)

Part of epic #101. Profiles the Qwen4 HC/GatedResidual prefill chain on 2×
Arc B580 TP=2 (AOT G21), evaluates the existing opt-in `B70_HC_TRAFFIC=1`, and
audits whether further residual/P-plane/write-fusion or packed-weight traffic
can be removed bit-exactly.

### Sub-bucket profiler and byte ledger

`B70_PROF=1` prefill now reports explicit HC sub-buckets
(`hc_combine`, `hc_down_split_x`, `hc_down_gemm`, `hc_down_reduce`, `hc_norm`,
`hc_up`) instead of folding the down launches into `hc_down_inject`, and adds
`[B70_PROF:prefill:bytes]` with logical issued read/write byte buckets. The byte
ledger is exposed from the same HC traffic formulas used by the launchers
(`hc_combine_traffic`, `hc_down_gemm_traffic`, `hc_down_reduce_traffic`,
`hc_up_prefill_traffic` in `shared/hc_plan.hpp`, host-tested in
`shared/test_shared_cpu.cpp`). It counts issued bytes, including weight re-reads
per M tile (`gm = Mpad / m_tile`) and in-register Q8 -> FP16 unpack expansion;
it is not a hardware DRAM counter. Decode buckets and the existing `hc_*`
aggregate are unchanged; the new split is prefill-only.

### A/B `B70_HC_TRAFFIC=0` vs `1` (same binary, unprofiled)

Setup: Qwen4-35B-A3B XeBit3 + int8 PLE, TP=2, production-profile flags
(`--ctx 262144 --kv q8_0 --mode balanced --mtp 4 --mtp-adaptive
--mtp-depth-decay 0.95 --mtp-tau-cum 0.10 --mtp-tau 0.9`, cvec layers 1 39),
greedy 64 tokens. 4K = 4,032 tokens, 60K = 58,385 tokens. Same-binary A/B; no
production defaults changed:

| cell | `=0` | `=1` | delta | token md5 (both) |
|---|---:|---:|---:|---|
| 262K q8_0 MTP4 4K prefill | 881.43 ms / 4,574.4 tok/s | **853.48 ms / 4,724.2 tok/s** | −3.2 % ms / +3.3 % tok/s | `a72f6cdb7069c7c958b6b978861614bf` |
| 262K q8_0 MTP4 4K decode 64 tok | 199.63 tok/s | 202.35 tok/s | noise (unchanged path) | same |
| 262K q8_0 MTP4 60K prefill | 15,356.88 ms / 3,801.9 tok/s | **14,518.28 ms / 4,021.5 tok/s** | −5.5 % ms / +5.8 % tok/s | `5961e06b649b6c7f8ce119f4cbc56302` |
| 262K q8_0 MTP4 60K decode 64 tok | 176.34 tok/s | 175.97 tok/s | noise (unchanged path) | same |

`B70_PROF=1` bucket comparison (ms/step; profiled wall is host/sync dominated,
so compare buckets, not wall):

| bucket | 4K `=0 → =1` | 60K `=0 → =1` | 512K q4v 413K `=0 → =1` |
|---|---:|---:|---:|
| `hc_combine` | 46.44 → **32.89** (−29.2 %) | 46.28 → **32.89** (−28.9 %) | 46.55 → **32.97** (−29.2 %) |
| `hc_up` | 36.53 → 37.09 | 36.55 → 36.97 | 36.98 → 37.53 |
| `hc_down_gemm` | 25.93 → 25.54 | 27.05 → 26.67 | 27.30 → 27.09 |
| `hc_down_reduce` | 1.953 → 1.925 | 1.960 → 1.929 | 1.942 → 1.943 |
| `hc_norm` + `hc_down_split_x` | 1.288 → 1.297 | 1.294 → 1.293 | 1.316 → 1.316 |
| HC total (`hc_*`) | 112.14 → **98.75** (−11.9 %) | 113.14 → **99.76** (−11.8 %) | 114.08 → **100.85** (−11.6 %) |
| `gpu_busy` | 400.40 → 386.95 | 449.12 → 436.06 | 576.88 → 563.88 |
| `qsa_idx_topk` control | 2.048 → 2.047 | 11.385 → 11.385 | 59.471 → 59.462 |

Profiled token streams were identical across arms per cell (`4K`
`a72f6cdb…`; `60K` `89f38dea…`, which differs from the unprofiled stream as
documented for `B70_PROF`; `413K` `97bd578a…`). The profiled 413,530-token run
is a control for token-md5 parity; unprofiled 512K q4v MTP0 needle run below is
the quality reference.

### 512K q4v MTP0 413K needle A/B (unprofiled)

Setup: `--ctx 524288 --kv q4v --mode balanced --mtp 0`, production env flags
plus `B70_QSA_SCORE_CHUNK=65536 B70_IDX_POOL_FP8=1 B70_QSA_IDX_XMX=1
B70_QSA_FAST=1 B70_QSA_IDX_TP_SPLIT=1 B70_VMM_KV=0`. Needle prompt 413,526
tokens, three passcodes; 24 greedy tokens (decode timing is not a gate here):

| arm | prefill ms / tok/s | facts | decoded text | token md5 |
|---|---:|---:|---|---|
| `B70_HC_TRAFFIC=0` | 140,654.35 ms / 2,940.0 tok/s | 3/3 | `ALALPHA-7419, BRAVO-2836, CHARLIE-9152` | `21de13a8d6515d0d59bdd78ee1a8784d` |
| `B70_HC_TRAFFIC=1` | **137,770.37 ms / 3,001.6 tok/s** | 3/3 | identical | same |

Delta **−2.1 % prefill ms / +2.1 % tok/s**, with bit-identical token ids and
3/3 needle facts in both arms. The smaller gain at 413K than at 60K is expected:
long-context attention/indexer work dominates prefill, while `hc_combine` is a
fixed per-token saving (−13.6 ms/step).

### Byte ledger at 60K (58,385 tokens/step)

`=1` unless noted; MB/step and share of total logical bytes:

| byte bucket | MB/step | share |
|---|---:|---:|
| `hc_down_weight_unpack` | 21,446 | 22.2 % |
| `hc_up_weight_unpack` | 21,151 | 21.9 % |
| `hc_down_weight_read` | 11,393 | 11.8 % |
| `hc_up_weight_read` | 11,236 | 11.6 % |
| `hc_combine_residual_rw` | 10,291 | 10.7 % |
| `hc_combine_norm_read` | 5,146 | 5.3 % |
| `hc_up_residual_read` | 5,146 | 5.3 % |
| `hc_combine_p_write` | 2,573 | 2.7 % |
| `hc_down_act_read` | 2,639 | 2.7 % |
| `hc_combine_block_read` | 1,286 | 1.3 % |
| `hc_up_cur_write` | 1,319 | 1.4 % |
| `hc_down_partial_write` / `_read` | 670 / 670 | 1.4 % |
| `hc_up_p_rot_write` | 661 | 0.7 % |
| `hc_down_split_x` | 198 | 0.2 % |
| `hc_down_lo_write` | 165 | 0.2 % |
| `hc_up_p_lo_read` / `hc_down_p_lo_write` | 82 / 82 | 0.2 % |
| `hc_down_inject_write` | 2.6 | 0.0 % |

With `B70_HC_TRAFFIC=0` the ledger instead shows `hc_combine_xn_write`
5,146 MB/step and `hc_up_xn_read` 5,278 MB/step; `=1` removes the FP32 Xn write
and replaces the Xn read with `hc_up_residual_read` (5,146 MB/step) plus a
2.5 MB/step `hc_combine_inv_write`. The P-plane write/read and residual
read/write remain.

### Audit: OpenVINO #41357 analogy and verdict (no new flag)

- **Residual / P-plane traffic.** There is no separate OpenVINO-style `R'`
  write/read pass. `res_hc` is the persistent residual state updated by
  combine and read by `hc_up`; the FP16 P-plane is the down GEMM input and is
  already shared via `reuse_xn_p` without a split_x launch on most calls
  (`hc_down_split_x` is ~0.6 ms/step, 0.2 % of bytes, and only ~2.5 % of down
  calls where P-plane reuse does not apply). Recomputing the down input from FP32 `res_hc` in-kernel would
  replace 16 KB/token P-write + 16 KB/token P-read with a 32 KB/token residual
  read plus norm reads and change the FP16 activation rounding path; it is not
  bit-exact and does not reduce bytes.
- **Weight unpack / packing.** `W_up` and down weights are Q8_0_P planar
  row-major; both prefill kernels use coalesced 2D LSC block loads and
  in-register `int8 * scale -> FP16` unpack (the repeated per-M-tile logical
  reads/unpacks above are L2-served; `hc_up`/`hc_down_gemm` stay ~37/~27
  ms/step). Packing pre-dequantized FP16 weights would double weight bytes and
  require extra storage (~2.23 MB/mix × 80 mixes), which does not fit the 262K
  production profile's tight VRAM margin (~58 MiB/card free). A loader-only
  layout repack would not reduce the coalesced read pattern or the FP32
  rounding contract.
- **Verdict.** No bounded bit-exact opt-in write-fusion/packed-`W_up` variant
  beat the current chain, so this slice adds no new `B70_HC_*` flag and records
  this clean negative with the sub-bucket/byte evidence above. `B70_HC_TRAFFIC`
  remains opt-in default **off** (its unprofiled A/B is bit-identical and
  positive on every measured cell); production defaults/config/unit/dist are
  unchanged. Decode/QSA/MTP/vision paths are untouched.

### Gates

- Host CPU suite (`shared/test_shared_cpu.cpp`): PASS, including new
  `hc_combine_traffic` / `hc_down_*_traffic` / `hc_up_prefill_traffic`
  invariants; `serve_control_cpu_test`, `prefill_backend_cpu_test`, QSA eval
  compiles PASS; Go `tools` `go test -race ./...` + `go vet ./...` PASS.
- AOT G21 (`scripts/build.sh` + `scripts/verify-aot.sh`): PASS.
  Spill gate: 19 images, 2,019 kernels, 3 spilling, total 63,488 B — same
  pre-existing three spilling kernels as baseline #131 (19/2,019/3/63,488 B)
  => **0 new spills**.
- `git diff --check` clean; GPU windows off-peak only; production restored
  healthy after every window.

## Vision ViT attention tiling / K-V reuse audit — clean negative (#135, 2026-12-21)

Research slice for epic #101 (external scan lead H4): can cold-image Qwen4 ViT
attention be reduced by tiling query rows and reusing K/V tiles for HD=72?
**Result: clean negative.** An opt-in workgroup-shared SLM K/V prototype is
bit-exact but regresses encode wall time by 9–21 %, and the proposed 16-query
256-GRF variant is blocked by the toolchain: IGC 2.28.4 keeps `grf_count=128`
for `SYCL_ESIMD_KERNEL` despite `grf_size<256>` and spills 1,344 B (HD=64) /
2,944 B (HD=72). No flag, kernel, or production-default change was kept;
picture-cache and projector identity are unchanged.

### Baseline (Arc B580, third card, isolated window)

Setup: `mmproj-F16.gguf` Qwen3-VL `qwen3vl_merger` tower (27 blocks, 16 heads,
HD=72), synthetic pictures 1024x768 -> 540 merged rows (2,160 patches) and
512x512 -> 256 merged rows (1,024 patches); `vit_encode_bench.cpp` unprofiled
exact and `FAST_FP16` modes, three independent runs x 15 warm same-geometry
encodes (median of medians); model load 0.36–0.39 s, encoder device bytes
1,032,950,720 B. The encoder scratch (`ff_bytes`) fits the prepacked attention
buffers, so `PackQkvAttnKernel` + `FullAttentionPrepacked` is the production
hot path; isolated attention timing at n=2160, nh=16, HD=72 is 1.106 ms/layer
prepacked vs 2.62 ms/layer for the legacy `FullAttention` SLM path.

| case | exact warm | `FAST_FP16` warm |
| --- | ---: | ---: |
| 1024x768 | 112.97 ms (112.89–113.15) | 102.59 ms (102.52–102.63) |
| 512x512 | 45.69 ms (45.68–45.71) | 40.81 ms (40.77–40.84) |

Unprofiled cold-geometry wall medians: exact 113.69 ms / 44.98 ms and
`FAST_FP16` 104.51 ms / 40.95 ms for 1024x768 / 512x512.

Phase profile (`B70_PROF=1 B70_VIT_PROF=1`, profiled barriers included):
attention is the named bucket's wall share, not the unprofiled total.

| case | total | attention | attention share |
| --- | ---: | ---: | ---: |
| 1024x768 exact | ~113.6 ms | 29.5–29.9 ms | ~26 % |
| 1024x768 `FAST_FP16` | ~103.2 ms | 29.1–29.2 ms | ~28 % |
| 512x512 exact | ~45.8 ms | 6.95–7.13 ms | ~15 % |
| 512x512 `FAST_FP16` | ~41.4 ms | 6.91–6.95 ms | ~17 % |

Attention time is the same in both quality modes (attention always uses FP16
probabilities); `FAST_FP16` saves time in the ViT GEMMs (qkv/up/down/out).

### Prototype 1: workgroup-shared SLM K/V tiling (rejected)

`B70_VIT_ATTN_TILED` prototype: four 8-query items (32 query rows) per
workgroup cooperatively copy four prepacked K/V key blocks (64 keys) into
20,480 B (HD=72) / 16,384 B (HD=64) SLM once per batch, then each item runs the
same FP32 DPAS/softmax sequence (`AttentionRows<HD>`) with 128 GRF. No new
spills in standalone AOT G21 builds (0 spilling kernels, 0 B spill).

| case (unprofiled warm median) | baseline | tiled | delta |
| --- | ---: | ---: | ---: |
| 1024x768 exact | 112.97 ms | 134.38 ms | +19.0 % |
| 1024x768 `FAST_FP16` | 102.59 ms | 124.44 ms | +21.3 % |
| 512x512 exact | 45.69 ms | 49.94 ms | +9.3 % |
| 512x512 `FAST_FP16` | 40.81 ms | 45.90 ms | +12.5 % |

Profiled 1024x768 exact attention rose from ~29.5 ms to 51.2 ms (+74 %) and
the total from ~113.6 ms to ~134.6 ms; the explicit SLM copy + barriers cost
more than cached `FullAttentionPrepacked` loads.

### Prototype 2: 16 queries (two query blocks) per work-item at 256 GRF (spill-blocked)

Two 8-query blocks sharing each K/V load in one work-item require two sets of
Q tiles and `AttentionRows` accumulators. `grf_size<256>` is not honoured for
`SYCL_ESIMD_KERNEL` by IGC 2.28.4 (the same limitation recorded in
[moe-w3a8-prefill.md](moe-w3a8-prefill.md)); the compiled kernel reports
`grf_count=128` with 1,344 B / 2,944 B private scratch spill for HD=64 / HD=72
(both with Q in GRFs and with Q re-loaded per key block). Rejected at the
0-spill / 256-GRF gate.

### Parity and gates

- Kernel parity of prototype 1 against the legacy prepacked kernel: bit-exact
  (`memcmp`) for HD=64 and HD=72 over n = 1, 7, 8, 9, 15, 16, 17, 31, 33, 64,
  100, 127, 512, 1024, 2160 (30 cases), including odd/partial query-block tails.
- Full tower parity of prototype 1: bit-exact rows for 512x512, 1024x768,
  320x224, 672x480, 401x257, 96x64, 480x832 in exact and `FAST_FP16` modes
  (14 cases, identical row SHA-256; the 1024x768/512x512 runs also match the
  unprofiled bench raw-output files in both modes).
- Baseline prepacked kernels: 128 GRF, 0 spills. No production default,
  `B70_VIT_PREPACK`, `B70_VIT_FAST_FP16`, picture-cache or projector identity
  was changed. Attention remains on `PackQkvAttnKernel` +
  `FullAttentionPrepacked` with `FullAttention` as the no-scratch fallback.

## Current all-flags production configuration (2026-12-21)

Production profile (`262144 / q8_0 / balanced / MTP4 adaptive / TP=2 / vision
on card3`) with all shipped opt-in accelerations enabled, including the new
`B70_BASE_COALESCE=1` (#121), `B70_QSA_TOPK_AGG=1` (#131),
`B70_TP_P2P_POSTED=1` (#119), `B70_QSA_IDX_TP_SPLIT=1` and
`B70_QSA_IDX_TP_P2P=1` (#88/#92). The same flag set is documented in
[performance.md](performance.md) and `docker-compose.yml`.

Setup: deployed `b70_engine` built from public main `aa3a43d` / release
v0.45.2 on 2× Arc B580 (TP=2), live `--serve` endpoint, greedy
(`temperature=0`), prompts built from the public repo docs corpus (exact token
counts from `usage`), no concurrent traffic during the runs. Decode rate is
`completion_tokens / (seconds - prefill_seconds - restore_seconds)`.

| Prompt tokens | Generated | Runs | Prefill | Prefill tok/s | Decode tok/s |
|---:|---:|---:|---:|---:|---:|
| 4,229 | 192 | 5 | 0.915-0.922 s (median 0.918 s) | **4,607 median / 4,622 peak** | **213.3 median / 216.5 peak** |
| 60,452 | 128 | 4 cold | 14.690-15.328 s (median 14.775 s) | **4,092 median / 4,115 peak** | **166.0 median / 168.6 peak** |
| 60,452 | 512 | 1 cold | 20.126 s | 3,004 | 177.4 |
| 184,533 | 64 | 1 cold | 55.720 s | 3,312 | 63.6 (short interval) |
| 184,533 | 256 | 1 | 64.024 s | 2,882 | 128.8 |

Warm-state observations on the same configuration:

- 4,241-token same-system repeat: 4,224 reused, checkpoint 0, restore 8 ms,
  prefill 49 ms, total 68 ms (~57 ms TTFT).
- 68,213-token repeat: 65,536 reused, checkpoint 11, restore 8 ms, suffix
  prefill 0.723 s, total 1.410 s for 128 tokens (188.5 tok/s decode).
- Live base snapshots (6,082 / 6,715-token system bases) with
  `B70_BASE_COALESCE=1`: 24 restores after restart, `restore_seconds`
  0.014-0.019 s (14-19 ms), suffix prefill 0.10-0.15 s.

The live HTTP numbers use a different prompt/response distribution than the
earlier controlled A/B fixtures; the historical A/B tables above remain the
before/after source for individual flag deltas, and the 262K context still fits
in the production 21.99 GiB budget (`B70_QSA_IDX_TP_P2P=1` adds only
24 KiB/rank).

## LCP-aware checkpoint root retention and history-prefix helper (#139, 2026-12-21)

Part of epic #101 (H2). Public baseline `1084b41`. This is a host-only,
opt-in helper and trace audit: no default `--serve` behavior, production
configuration, checkpoint/snapshot format, or GPU kernel changed. Existing
`CheckpointStore` behavior (single pinned root id 0, plain LRU for all other
ids) is preserved exactly when the opt-in policy is off.

### Deterministic host trace replay

A deterministic 12-request agent/subagent trace was replayed on host through
the current `S/L` checkpoint and `BS/BL` base-snapshot semantics
(`shared/test_shared_cpu.cpp::test_lcp_checkpoint_trace`):

- Shared system+tools root 4,096 tokens (root id 0); project A root 6,144
  tokens; task/subagent root 8,192 tokens; project B root 8,192 tokens
  (diverging after the 4,096-token system+tools root).
- Divergent short subagent branches, long 24,576-token turns (which save
  rolling checkpoints at every 2,048-token boundary and prompt end), project-A
  compaction to project root + 2,048-token summary, and A -> B -> A project
  switches.
- 4 checkpoint slots (slot count binding, analogous to the production default
  of 4 slots under the 1,536 MiB cap); checkpoint saves at 2,048-token
  boundaries and prompt end; server drops non-prefix checkpoints after
  divergence and restores the longest valid prefix.
- Opt-in LCP policy pins root id 0 plus shared project/task roots
  (`max_pinned=3`); BS/BL uses the existing pinned base map (`pin_slots=2`)
  with bases saved at the two project roots (6,144 and 8,192 tokens).
- Token/restore/eviction totals are host-modeled counts; host selection time
  is measured on CPU. Device checkpoint/base restore latency is not
  re-measured here: prior measured production checkpoint restore is ~8 ms and
  live base restore is 14-19 ms (with coalesced restore enabled).

| replay policy | prompt tokens | reused | re-prefilled | ckpt restores | base restores | checkpoint evictions | shared-root evictions | pin events | host select total / max |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| S/L baseline (single root + LRU) | 160,768 | 67,584 | 93,184 | 11 | 0 | 21 | 6 | 0 | n/a |
| S/L opt-in LCP + multi-root pins | 160,768 | **73,728** | **87,040** | 11 | 0 | 22 | **0** | 7 | 0.13 ms / 20 us |
| S/L baseline + BS/BL pinned map | 160,768 | 77,824 | 82,944 | 6 | 5 | 19 | 4 | 0 | n/a |
| S/L opt-in LCP + BS/BL pinned map | 160,768 | **79,872** | **80,896** | 9 | 2 | 22 | **0** | 5 | 0.09 ms / 12 us |

- Opt-in LCP checkpoint retention reuses 6,144 more prompt tokens
  (67,584 -> 73,728, +9.1%) and re-prefills 6,144 fewer tokens
  (93,184 -> 87,040, -6.6% of baseline re-prefill) with zero shared-root
  evictions (baseline: 6) and negligible host matching cost (~0.13 ms across all
  12 requests). Eviction counts include rolling tail churn and are not lower
  under pinning because pinned roots occupy slots; the relevant change is that
  shared project/task roots survive long-turn churn and are dropped only when
  genuinely invalidated by divergence/compaction.
- Adding the existing pinned BS/BL map covers cross-project A -> B -> A
  switches: combined opt-in LCP + BS/BL re-prefills 80,896 tokens (-12,288 vs
  baseline, -2,048 vs LCP checkpoints alone) while keeping checkpoints as the
  low-cost branch/compaction path.
- Replaying the same policy twice produces identical reused, re-prefilled,
  restore, eviction and pin totals. Every restore in the trace passes the
  fail-closed prefix validation.

### Helper contract and verification

`shared/checkpoint.hpp` adds the opt-in host API: `lcp_history_length`,
`LcpRetentionPolicy`, `validate_checkpoint_state`,
`validate_checkpoint_prefix_restore`, `LcpCandidate`,
`CheckpointStore::pin`/`unpin`/`pinned_count`,
`CheckpointStore::select_lcp_candidate`/`find_lcp`/`history_lcp_boundary`.
Matching remains server-owned and no engine/protocol command changed; the
caller contract is documented in [warm-state-determinism.md](warm-state-determinism.md).

Host CPU coverage (`shared/test_shared_cpu.cpp`, compiles with
`g++ -std=c++20 -O2 -DB70_SHARED_HOST_ONLY`): empty/identical/divergent/
prefix/limited LCP cases, negative-token and history/geometry/tag/size
fail-closed rejection, non-prefix restore rejection, longest-prefix selection
with smallest-id tie-break, LRU-untouched pure queries, max-history/max-context
caps, multi-root pin cap release, pinned-root protection from LRU, all-pinned
`put` refusal, slot/byte budget accounting (including root-over-budget
compatibility), and policy-off backward compatibility. The full host suite and
Go tools tests/vet pass; CI static + G21 AOT gates verify the unchanged build.

## Persistent incremental session snapshot cache (#141, 2026-12-21, host-only)

Host-only evaluation of the existing full-rewrite AEB1 base-snapshot disk path
and the opt-in `AES1` incremental session-snapshot helper
(`shared/session_snapshot_cache.hpp`). No GPU/SYCL run and no production
config/serve/AEB1 change; synthetic snapshot buffers match the public #90/#121
shapes (Qwen4 TP=2 running state 66,552,832 B; q8_0 KV 13,760 B/token; F16
pooled indexer 2,816 B per 4 tokens; 190K q4v matches the published
1,771,626,656 B AEB1 file). Reproducible harness:
`b70-engine/tests/session_cache_bench.cpp` (`--smoke` is run by CI; full run
below used 3 reps per cell, host filesystem, fsync per write; `AEB1` reads use
its O_DIRECT path and `AES1` reads use buffered pread after fadvise drop).

| measurement | 20K q8_0 | 60K q8_0 | 190K q4v |
|---|---:|---:|---:|
| snapshot payload bytes | 355,912,832 | 934,632,832 | 1,771,626,144 |
| AEB1 full write ms / file bytes | 175.0 / 355,913,344 | 442.4 / 934,633,344 | 640.2 / 1,771,626,656 |
| payload CRC32C ms | 25.5 | 66.4 | 122.8 |
| AEB1 read + CRC (restart load baseline) ms | 378.8 | 920.3 | 1,815.0 |
| AES1 full create ms / file bytes | 177.3 / 355,914,112 | 446.3 / 934,634,112 | 605.8 / 1,771,627,424 |
| AES1 load + validate ms | 241.4 | 784.5 | 1,156.1 |
| AES1 append 8,192 new tokens: bytes / ms | 185,074,944 / 87.1 | 185,074,944 / 92.2 | 140,068,669 / 73.9 |
| append bytes saved vs full snapshot | **48.0 %** | **80.2 %** | **92.1 %** |

The append includes the full updated running state (66.55 MiB) plus new
history tokens, KV rows and pooled blocks (the helper assumes the caller can
append new KV/pooled rows; canonical `BaseSnapshot` KV is layer-major and
needs an engine adapter before direct device restore — out of scope here). At
20K the fixed running state caps the saving near half; at 60K/190K the gap is
80–92 % per save.

Repeated-save trajectory (q8_0 session growing 20K → 60K in 8K-token saves,
6 saves):

| policy | total bytes written | total write ms |
|---|---:|---:|
| full AEB1 rewrite each save | 3,871,640,064 | 1,712.7 |
| AES1 create + 5 incremental appends | 1,267,399,552 | 571.0 |
| savings | **67.3 %** | **66.7 %** |

Validation and policy coverage in `shared/test_shared_cpu.cpp`:
`test_session_snapshot_file_and_validation` (create/append/load exact stream
round-trip, chunk CRC32C + manifest/header CRC32C + cumulative SHA-256 chain,
delta rejection, cross-model/geometry/KV/indexer-tag/session-key rejection,
corrupt/truncated latest-commit previous-copy fallback, corrupt metadata-slot
fallback, uncommitted trailing-byte cleanup, BaseSnapshot bridge and unchanged
AEB1 read/write) and `test_session_snapshot_bytes_and_lru` (incremental bytes
below full rewrite, cumulative savings, bounded directory LRU/byte/entry
budgets, touch-on-load, oversized refusal, re-init scan, foreign `.aeb1`
coexistence). All host CPU tests and Go tools tests/vet pass; CI static smoke
builds/runs the benchmark harness and the G21 AOT build is unchanged.

Verdict: the full-rewrite gap is confirmed on host disk (write bytes/time);
the opt-in `AES1` helper is landed default-off with fail-closed validation,
previous-copy fallback, bounded LRU and backward-compatible AEB1 bridge. No
serve flag/protocol/default integration in this slice; ownership and caller
contract are documented in [warm-state-determinism.md](warm-state-determinism.md).

## Opt-in transparent huge pages for snapshot/checkpoint host buffers (#143, 2026-12-21)

Part of epic #101 (H1 from external scan 4, inspired by llama.cpp PR #32758).
Public baseline `c384211`. Host-only opt-in helper and benchmark; no
production defaults/config/unit/dist, snapshot/checkpoint format, header/CRC,
arithmetic or GPU scheduling change.

- `shared/host_buffer.hpp` adds `HostBytes` with default-off
  `B70_SNAP_HUGEPAGE=1`: ordinary pageable heap storage when off or below
  2 MiB; when on and size >= 2 MiB, a 2 MiB-aligned anonymous private `mmap`
  with `madvise(MADV_HUGEPAGE)` (no `MAP_HUGETLB`/`MAP_LOCKED`/mlock/USM/pinned
  memory), page-rounded retained VMA with deterministic `munmap` release, and
  clean fallback to ordinary storage on any `mmap`/`madvise` failure.
- Integrated for the large host payload vectors only: checkpoint
  `RunningState::bytes` and base-snapshot `RunningState`/`kv`/`pooled` fields
  (`BaseSnapshot::running`, `kv`, `pooled`); encoded headers and token history
  remain ordinary vectors, and `AES1`/wide-prefix vectors are unchanged in
  this slice. Byte interface, AEB1/BSN1 headers, CRC32C/SHA-256 identity,
  checks, geometry, LRU/pin/preload/promotion and restore semantics are
  unchanged.
- Host benchmark harness: `b70-engine/tests/snapshot_thp_bench.cpp` (standard
  library/`getrusage`; `--smoke` is run by CI). Public payload shapes match
  #90/#121/#141: 4K q8_0 = 125,813,760 B, 60K q8_0 = 934,632,832 B, 190K q4v
  = 1,771,626,144 B. One process per arm, `getrusage(RUSAGE_SELF)` `ru_minflt`
  deltas per operation and peak `ru_maxrss`; median of 3 reps for 4K, 2 reps
  for 60K and 1 rep for 190K, host tmpfs scratch.

| measurement (ordinary -> hugepage) | 4K q8_0 | 60K q8_0 | 190K q4v |
|---|---:|---:|---:|
| alloc+touch ms | 63.18 -> **10.25** | 447.14 -> **122.47** | 805.60 -> 3324.53 |
| alloc+touch minor faults | 30,717 -> **1,075** (-96.5 %) | 228,125 -> **11,461** (-95.0 %) | 432,344 -> 419,058 (-3.1 %) |
| payload CRC32C ms / minor faults | 9.21 -> 9.36 / 0 | 70.44 -> 70.88 / 0 | 131.75 -> 132.54 / 0 |
| full copy ms / minor faults | 71.74 -> **18.37** / 30,010 -> **1,075** | 507.94 -> **194.07** / 228,184 -> **11,520** | 915.71 -> 3271.49 / 432,528 -> 418,731 |
| AEB1 write ms | 72.40 -> 70.34 | 524.61 -> 512.76 | 803.82 -> 784.69 |
| AEB1 read+validate ms / minor faults | 90.70 -> **39.65** / 30,268 -> **1,332** | 631.08 -> **500.80** / 228,382 -> **11,718** | 1119.12 -> 3962.04 / 432,785 -> 418,988 |
| peak RSS KB | 249,872 -> 250,712 | 1,829,396 -> 1,830,224 | 3,464,460 -> 3,464,288 |

Host results: at 4K/60K payload sizes, THP cuts allocation/copy/read minor
faults by ~95-96 % and cuts alloc/copy/read wall time (CRC and AEB1 format
bytes unchanged, RSS essentially unchanged). The 4K/60K minor-fault count
includes ordinary 4 KiB tail pages below each 2 MiB boundary and some
`madvise`-defrag partial huge-page allocation failures; the reduction is
still ~95 %. At the 1.77 GB 190K q4v payload on this host (THP enabled=madvise,
defrag=madvise, heavily fragmented free order-9 blocks), most 2 MiB faults
failed and fell back to 4 KiB pages, making allocation/copy/read slower:
**clean negative for 190K under this host state**. The flag stays opt-in and
default off; the 190K q4v base also exceeds the default 1536 MiB base budget,
so default production behavior is unchanged.

GPU parity and save/restore check (off-peak window on 2× Arc B580, AOT G21,
GSQ IQ3_S lossless f16, ctx 4096, MTP4 adaptive, TP=2, `--slots 1`, one run
per arm, `B70_SNAP_HUGEPAGE=0` vs `1`; a 128-token prefix gave a base payload
of 68,216,144 B and checkpoint running state of 66,552,832 B; production
service stopped and restored healthy by the window wrapper):

| measurement (ordinary -> hugepage) | arm 0 | arm 1 |
|---|---:|---:|
| checkpoint `S` save ms / bytes | 39.86 / 66,552,832 | **12.73** / 66,552,832 |
| checkpoint `L` restore ms | 8.44 | 8.68 |
| base `BS` save ms / bytes | 43.84 / 68,216,144 | **19.15** / 68,216,144 |
| base `BL` restore ms | 14.72 | 14.90 |
| suffix prefill ms (64 tokens) | 123.56 | 140.48 |
| warm TTFT ms (`BL` + suffix) | 138.28 | 155.38 |
| greedy token md5 (cold / checkpoint / base) | `387ef7d3…` / same / same | `387ef7d3…` / same / same |

GPU result: the first host allocation of a 63.5 MiB checkpoint/base buffer is
substantially cheaper with THP (checkpoint save -68 %, base save -56 %), while
steady `L`/`BL` restore is essentially unchanged and warm TTFT did **not**
improve in this one-run lossless fixture (suffix prefill noise; clean negative
for live TTFT/restore latency). Exact snapshot bytes and greedy token md5
match across arms and restoration paths. `tools/serve-determinism` live gate
(lossless f16, ctx 8192, MTP4 adaptive, checkpoints + 2 base slots, 9 cases)
passed 9/9 with both `B70_SNAP_HUGEPAGE=0` and `=1`, including repeat,
`A->B->A`/`B->A->B`, checkpoint prefix restore, base prefix restore, adaptive
MTP parity, MTP option restore, and cancel prefill/decode recovery.

Host tests (`shared/test_shared_cpu.cpp`, CI static):
`test_host_buffer_thp` (default-off ordinary path, 2 MiB alignment/overhead,
zero-initialized resize and vector-like assign/push/pop/clear/copy/move,
bounded mapping span, deterministic munmap release, injected mmap/madvise
failure fallback preserving old bytes), `test_host_buffer_snapshot_roundtrip`
(AEB1 file bytes and payload CRC identical on/off, checkpoint RunningState
bytes/CRC identical), and `test_host_buffer_concurrent_preload` (background
preloader + concurrent checkpoint churn + store eviction/promotion with
hugepage payloads, leak-free release). AOT G21 build (`scripts/build.sh`) +
`scripts/verify-aot.sh` PASS; spill gate 19 images / 2,019 kernels / 3
spilling / 63,488 B = unchanged vs baseline (the same three pre-existing
spilling kernels, **0 new spills**). `git diff --check` clean; host CPU suite
passes; Go tools tests/vet pass; CI static + G21 AOT verify the unchanged
build.

## Prompt-boundary checkpoint retention for reasoning-stripped turns (#145, 2026-12-21)

Part of epic #101 (H2). Public baseline `0e6d2b6`. Host-only opt-in helper and
deterministic trace audit: no default `--serve` behavior, production
configuration, checkpoint/snapshot format, protocol command or GPU kernel
changed. With the prompt-boundary policy off, `CheckpointStore` keeps the
original single-root/LRU and #139 LCP/pinning behavior exactly.

### Deterministic host trace replay

Four deterministic multi-turn agent transcripts were replayed on host through
the `S/L` checkpoint and `BS/BL` base-snapshot semantics
(`shared/test_shared_cpu.cpp::test_prompt_boundary_checkpoint_trace`), with
4 checkpoint slots (slot count binding) and periodic saves every 2,048 tokens:

- **Reasoning-stripped nested:** 12 turns, shared system+tools root 4,096,
  project/task roots 6,144/8,192; each next prompt keeps the visible answer and
  new user turn but strips the generated reasoning (12 requests, 126,976 prompt
  tokens).
- **Tool-transcript stripped:** 12 turns alternating a clean prompt (task root
  + 3,072-token user prompt) and a long tool-result prompt (6,144-8,192-token
  tool transcript); the following prompt strips the tool transcript and keeps
  the pre-tool prefix + visible answer + new user (12 requests, 218,304 prompt
  tokens). This is the main churn case where a prompt-boundary checkpoint is
  evicted by the tool-result prefill.
- **Mixed compaction:** 14 turns mixing reasoning-stripped turns, tool calls of
  1,024/4,096 tokens, a tool-transcript strip and project compaction to project
  root + 2,048-token summary (14 requests, 134,496 prompt tokens).
- **Project switch + tool churn:** 12 turns across two projects with two tool
  churns and a project-A compaction (12 requests, 109,888 prompt tokens), with
  and without the existing pinned BS/BL base map (bases saved at the 6,144-token
  project A root and 8,192-token project B root).

Every policy saves checkpoints at periodic boundaries and at the pre-decode
prompt end; the "periodic LRU (server)" row keeps the current serve loop's
save boundaries (periodic points below prompt end, deferred turn-end tail
skipped when the next prompt cannot use it) as the baseline. The #139 rows use
`LcpRetentionPolicy` with `max_pinned=3` or `2`; the prompt-boundary (PB) rows
add `PromptBoundaryPolicy` with `max_anchors=1` and/or `neighbor_eviction` at
`max_pinned=2` (root + one extra pinned root + one anchor + one rolling slot).
All restores pass fail-closed `validate_checkpoint_prefix_restore` and base
validation; every replay reports zero refused saves; replaying the opt-in
policy twice produces identical reused, re-prefilled, restore, eviction, anchor
and drop totals.

| variant / bases | replay policy | reused | re-prefilled | ckpt/base restores | evictions | shared-root evictions | host select total / max |
|---|---|---:|---:|---:|---:|---:|---:|
| nested, no bases | periodic LRU (server) | 104,448 | 22,528 | 11 / 0 | 1 | 1 | 0.15 ms / 19 us |
| nested, no bases | prompt-end LRU | 114,176 | **12,800** | 11 / 0 | 13 | 2 | 0.18 ms / 18 us |
| nested, no bases | #139 LCP pin3 | 114,176 | **12,800** | 11 / 0 | 13 | 0 | 0.15 ms / 18 us |
| nested, no bases | #139 LCP pin2 | 114,176 | **12,800** | 11 / 0 | 13 | 1 | 0.17 ms / 17 us |
| nested, no bases | PB anchor1 + pin2 | 114,176 | **12,800** | 11 / 0 | 13 | 1 | 0.17 ms / 17 us |
| nested, no bases | PB neighbor + pin2 | 114,176 | **12,800** | 11 / 0 | 13 | 1 | 0.16 ms / 20 us |
| nested, pinned bases | PB anchor1 + pin2 | 114,176 | **12,800** | 11 / 0 | 13 | 1 | 0.24 ms / 27 us |
| tool strip, no bases | periodic LRU (server) | 98,304 | 120,000 | 11 / 0 | 33 | 12 | 0.14 ms / 26 us |
| tool strip, no bases | prompt-end LRU | 105,728 | 112,576 | 11 / 0 | 44 | 12 | 0.15 ms / 25 us |
| tool strip, no bases | #139 LCP pin3 | 126,208 | 92,096 | 11 / 0 | 44 | 0 | 0.16 ms / 23 us |
| tool strip, no bases | #139 LCP pin2 | 126,208 | 92,096 | 11 / 0 | 39 | 1 | 0.18 ms / 33 us |
| tool strip, no bases | **PB anchor1 + pin2** | **153,344** | **64,960** | 11 / 0 | 33 | 1 | 0.19 ms / 23 us |
| tool strip, no bases | PB neighbor + pin2 | 132,352 | 85,952 | 11 / 0 | 37 | 1 | 0.16 ms / 22 us |
| tool strip, no bases | PB anchor1+neighbor + pin2 | **153,344** | **64,960** | 11 / 0 | 33 | 1 | 0.19 ms / 23 us |
| tool strip, pinned bases | periodic LRU (server) | 108,544 | 109,760 | 6 / 5 | 28 | 7 | 0.14 ms / 23 us |
| tool strip, pinned bases | prompt-end LRU | 115,968 | 102,336 | 6 / 5 | 39 | 7 | 0.16 ms / 35 us |
| tool strip, pinned bases | #139 LCP pin2 | 126,208 | 92,096 | 11 / 0 | 39 | 1 | 0.28 ms / 39 us |
| tool strip, pinned bases | **PB anchor1 + pin2** | **153,344** | **64,960** | 11 / 0 | 33 | 1 | 0.32 ms / 40 us |
| mixed compaction, no bases | periodic LRU (server) | 104,448 | 30,048 | 13 / 0 | 1 | 1 | 0.12 ms / 17 us |
| mixed compaction, no bases | prompt-end LRU | 104,576 | 29,920 | 13 / 0 | 12 | 6 | 0.15 ms / 18 us |
| mixed compaction, no bases | #139 LCP pin3 | 112,768 | 21,728 | 13 / 0 | 12 | 0 | 0.15 ms / 17 us |
| mixed compaction, no bases | #139 LCP pin2 | 110,720 | 23,776 | 13 / 0 | 11 | 2 | 0.15 ms / 17 us |
| mixed compaction, no bases | PB anchor1 + pin2 | 110,720 | 23,776 | 13 / 0 | 11 | 2 | 0.15 ms / 15 us |
| mixed compaction, no bases | PB neighbor + pin2 | 112,768 | 21,728 | 13 / 0 | 12 | 0 | 0.18 ms / 17 us |
| mixed compaction, pinned bases | periodic LRU (server) | 106,496 | 28,000 | 12 / 1 | 1 | 1 | 0.12 ms / 16 us |
| mixed compaction, pinned bases | prompt-end LRU | 110,720 | 23,776 | 10 / 3 | 9 | 3 | 0.14 ms / 18 us |
| mixed compaction, pinned bases | #139 LCP pin2 | 112,768 | 21,728 | 11 / 2 | 9 | 1 | 0.19 ms / 31 us |
| mixed compaction, pinned bases | PB anchor1 + pin2 | 112,768 | 21,728 | 11 / 2 | 9 | 1 | 0.24 ms / 31 us |
| project switch, no bases | periodic LRU (server) | 77,824 | 32,064 | 11 / 0 | 0 | 0 | 0.09 ms / 14 us |
| project switch, no bases | prompt-end LRU / #139 / PB | 81,056 | 28,832 | 11 / 0 | 10 | 4 / 1 | 0.11 ms / 16 us |
| project switch, pinned bases | periodic LRU (server) | 83,968 | 25,920 | 7 / 4 | 0 | 0 | 0.07 ms / 14 us |
| project switch, pinned bases | prompt-end LRU / #139 / PB | 87,200 | 22,688 | 9 / 2 | 8 | 3 / 1 | 0.10 ms / 16 us |

- **Material, repeatable gain on tool-transcript stripping:** retaining the
  pre-tool prompt-boundary anchor cuts re-prefilled tokens from 92,096 (#139
  LCP/pin2 or pin3) to **64,960** (**-29.5 %**, -27,136 tokens) with and without
  pinned BS/BL bases, and from 120,000/112,576 periodic/prompt-end LRU to 64,960
  (-45.9 % / -42.3 %). Anchor release/eviction counts remain bounded
  (12 marks, 6 releases, zero anchor evictions in the winning row); all
  restores are fail-closed. Neighbor-closeness eviction alone cuts the same
  trace from 92,096 to 85,952 (-6.7 %) and improves the mixed-compaction
  no-base pin2 case from 23,776 to 21,728 (-8.6 %, matching pin3 while keeping
  one more slot free for an anchor).
- **Reasoning-stripped nested turns:** saving a checkpoint at the pre-decode
  prompt end cuts re-prefilled tokens from 22,528 to 12,800 (-43.2 %); the
  prompt-boundary policy adds no regression on nested, compaction or
  project-switch variants (identical or lower re-prefill against #139 with the
  same pin cap).
- **Selection cost at 4 slots:** host `select_lcp_candidate` is 0.07-0.32 ms
  total over 12-14 requests (max 14-51 us per request) across all variants,
  negligible against the previously measured ~8 ms checkpoint restore and
  8.7K-15.4K-token suffix prefills (seconds class); no GPU/SYCL window was
  required for this host-only helper and trace.

### Helper contract and verification

`shared/checkpoint.hpp` adds the default-off `PromptBoundaryPolicy`
(`enabled`, `max_anchors`, `neighbor_eviction`) and the optional fifth
`CheckpointStore` constructor argument, plus
`mark_prompt_boundary`/`unmark_prompt_boundary`, `anchored_count`,
`is_prompt_anchor`, `prompt_boundary_policy` and `prompt_boundary_enabled`.
Matching and restore authorization remain the server/caller's job through
`select_lcp_candidate`/`find_lcp` and `validate_checkpoint_prefix_restore`; the
caller saves at the pre-decode prompt end, marks the anchor, passes incoming
history and drops invalidated/evicted ids. The full contract is in
[warm-state-determinism.md](warm-state-determinism.md).

Host CPU coverage (`shared/test_shared_cpu.cpp`, compiles with
`g++ -std=c++20 -O2 -DB70_SHARED_HOST_ONLY`):
`test_prompt_boundary_checkpoint_helper` (default-off compatibility,
fail-closed state/tag/size/history validation on mark, deterministic bounded
anchor release and refresh, pinned-root separation, slot/byte budgets,
anchor-last eviction, deterministic neighbor-closeness tie-breaks, non-prefix
rejection) and `test_prompt_boundary_checkpoint_trace` (the four variants
above with/without pinned BS/BL bases, server/prompt-end/#139/PB rows,
deterministic repeat checks). The full host CPU suite passes; Go tools tests/vet
pass; `git diff --check` clean; CI static + G21 AOT verify the unchanged build.

## Base-snapshot second-chance retention (#147, 2026-12-21)

Part of epic #101 (H4). Public baseline `8a1e718`. Host-only opt-in helper and
deterministic trace audit: no default `--serve` behavior, production
configuration, protocol command, AEB1/BSN1 format, restore payload, coalesced
restore or GPU kernel changed. With the retention policy off,
`BaseSnapshotStore` keeps its original LRU/pin/byte-budget path exactly.

### Deterministic host trace replay

The host trace (`shared/test_shared_cpu.cpp::test_base_snapshot_second_chance_trace`)
replays base access/lookup/save/restore/eviction at the public
`--base-slots 4 --base-budget-mb 1536` budget with Qwen4 TP=2 logical sizes
(66,552,832 B running state + 6,528 B/KV token + pooled/history):
system/tools base 6,144 tokens (~102.1 MiB) and one-off bases of 60,000 tokens
(~440.9 MiB) or 20,000 tokens (~189.3 MiB). Payloads are compact stubs for
budget/eviction accounting; keys, header/CRC validation, pinning and eviction
use the real `BaseSnapshotStore` paths. Two warm-up system requests are
followed by five cycles of four unique one-off bases and a system-base request
(27 requests). Rows compare baseline LRU, existing `--base-pin` rolling pin
caps, second-chance, and second-chance combined with `--base-pin 1`.

| scenario / policy | hits | misses | sys hits / misses | evictions | restored MiB | saved / evicted MiB | sys cold tokens | select total / max ms |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| periodic sys + 4x60K, LRU | 1 | 26 | 1 / 6 | 22 | 102.1 | 9,430.6 / 8,005.8 | 36,864 | 0.021 / 0.003 |
| periodic sys + 4x60K, pin1 | 1 | 26 | 1 / 6 | 22 | 102.1 | 9,430.6 / 8,005.8 | 36,864 | 0.017 / 0.003 |
| periodic sys + 4x60K, pin2 | 1 | 26 | 1 / 6 | 22 | 102.1 | 9,430.6 / 8,005.8 | 36,864 | 0.019 / 0.003 |
| periodic sys + 4x60K, **second-chance** | **6** | **21** | **6 / 1** | **17** | **612.7** | **8,920.0 / 7,495.2** | **6,144** | 0.028 / 0.003 |
| periodic sys + 4x60K, second-chance+pin1 | 6 | 21 | 6 / 1 | 17 | 612.7 | 8,920.0 / 7,495.2 | 6,144 | 0.036 / 0.003 |
| periodic sys + 4x20K, LRU | 1 | 26 | 1 / 6 | 22 | 102.1 | 4,398.3 / 3,728.3 | 36,864 | 0.010 / 0.002 |
| periodic sys + 4x20K, pin1 | 1 | 26 | 1 / 6 | 22 | 102.1 | 4,398.3 / 3,728.3 | 36,864 | 0.009 / 0.003 |
| periodic sys + 4x20K, pin2 | 1 | 26 | 1 / 6 | 22 | 102.1 | 4,398.3 / 3,728.3 | 36,864 | 0.011 / 0.003 |
| periodic sys + 4x20K, **second-chance** | **6** | **21** | **6 / 1** | **17** | **612.7** | **3,887.7 / 3,217.7** | **6,144** | 0.019 / 0.002 |
| periodic sys + 4x20K, second-chance+pin1 | 6 | 21 | 6 / 1 | 17 | 612.7 | 3,887.7 / 3,217.7 | 6,144 | 0.018 / 0.002 |
| one-off stream (16 unique), LRU | 0 | 16 | 0 / 0 | 12 | 0.0 | 5,544.6 / 4,284.3 | 0 | 0.009 / 0.001 |
| one-off stream (16 unique), second-chance | 0 | 16 | 0 / 0 | 12 | 0.0 | 5,544.6 / 4,284.3 | 0 | 0.009 / 0.001 |

- **Material, repeatable gain on periodic system-base reuse:** second chance
  keeps the restored system base across four interleaved one-off saves, taking
  system hits from 1/7 to **6/7**, system misses from 6 to 1 (warm-up only),
  avoided cold system tokens from 36,864 to **6,144 (-83.3 %)**, evictions from
  22 to 17, and saved/evicted bytes down by ~5.4 % / ~6.4 %. Restored system
  bytes rise from 102.1 MiB to 612.7 MiB (five avoided ~102 MiB cold base
  saves/prefills). The win is identical at 60K (budget-bound) and 20K
  (slot-bound) one-off sizes, and identical with `--base-pin 1` combined.
- **Explicit pin comparison:** existing `--base-pin` pins the newest saved bases
  via `bind_key(id, true)`; pin1/pin2 release older pins as subsequent one-off
  saves arrive, so the older system base became unpinned and was still the LRU
  victim at pressure. Explicit selective pinning of a known system key is an
  alternative when the caller knows that key; second chance needs no key
  selection knowledge.
- **No one-off-stream regression:** 16 unique one-off bases never restored have
  zero bits set, so second chance produces the exact same hit/miss/eviction
  counts, saved/evicted bytes and evicted-id sequence as baseline LRU
  (asserted in the host test).
- **Selection cost at 4 slots:** store/victim selection is 0.009-0.036 ms total
  over the 27 requests (max 3 us), negligible against the production base
  restore (14-19 ms coalesced, 34 ms live median) and ~1.5 s cold prefill for a
  6K-token base. Trace restore path time (find + stub validation + mark) is
  0.002-0.016 ms total; the restored-bytes column is the logical 102.1 MiB
  payload size per hit, with actual host payload transfer/validation cost
  unchanged from the existing AEB1/coalesced restore benchmarks. Lookup time
  (4.6-14.8 ms total, <= 1.1 ms max) is SHA-256/geometry verification over the
  history and is unchanged by the policy.
- **Trade-off / default off:** a restored old base can outlive a newer
  unprotected one-off base under pressure, which is why the policy is opt-in
  and off by default, why no serve flag/default changed, and why explicit
  `--base-pin` remains the tool for known hot roots. No GPU/SYCL window was
  required for this host-only helper and trace; all snapshot payload bytes,
  headers, CRCs and coalesced restore semantics are untouched.

Host CPU coverage (`shared/test_shared_cpu.cpp`, compiles with
`g++ -std=c++20 -O2 -DB70_SHARED_HOST_ONLY`):
`test_base_snapshot_second_chance_helper` (default-off parity, tracking,
one-shot refresh, deterministic tie-break, pins and all-protected fallback,
slot/byte budgets, preload identity and changed-file rejection) and
`test_base_snapshot_second_chance_trace` (the rows above plus deterministic
repeat checks). The full host CPU suite passes; Go tools tests/vet pass;
`git diff --check` clean; CI static + G21 AOT verify the unchanged build.

## GDN FP16 recurrent-state evaluation (#149, clean negative, 2026-12-21)

Part of epic #101 (H3). Isolated evaluation of deterministic FP16 GDN SSM
state (`shared/xe2_gdn_fused.hpp` template + `b70-engine/tests/gdn_f16_state_gpu_test.cpp`)
against the production FP32 state; no engine default, flag, kernel path,
snapshot layout or configuration was changed. Full method and tables are in
[gdn-fusion.md](gdn-fusion.md#evaluation-opt-in-fp16-recurrent-state-storage-149-clean-negative).

- **Isolated fused kernel (2x B580, TP=2, 30 layers):** M=1 decode 0.2614 ->
  0.1646 ms/step (-0.0967 ms, 1.588x); M=5 MTP verify 5-slab ring 0.6540 ->
  0.5898 ms/step (-0.0642 ms, 1.109x). FP16-vs-FP32 output rel-L2 0.000085,
  cosine 1.00000000, state rel-L2 0.000218, cosine 0.99999998, 0 NaN/Inf,
  0 repeat mismatch over 64 steps. SSM slab halves 31,457,280 -> 15,728,640 B
  per rank (62.9 -> 31.5 MB two ranks); host memcpy+FNV32 proxy 26.29 ->
  13.18 ms per rank (-49.8 %); checkpoint running state 66,552,832 B would
  project to ~36.6 MB (-45 %).
- **Same-binary production A/B (prod env, ctx 262144, q8_0, balanced, MTP4
  adaptive, cvec):** two opposite-order runs; mean tok/s 4K greedy 191.29 vs
  192.72 (+0.75 %), 4K sampled 149.23 vs 140.41 (-5.91 %), 60K greedy 144.76
  vs 164.63 (+13.73 %, driven by different MTP token streams), 60K sampled
  130.94 vs 126.49 (-3.40 %). No repeatable >= 1 % decode gain.
- **Quality:** PPL 16.4178 -> 16.5679 (+0.9139 % point, 95 % upper +2.8243 %),
  mean KL 0.006694, max 0.069064, top-1 242/256 (94.531 %); needle 60K/190K
  3/3 facts in both arms (token md5 differs). Exceeds the 0.3 % PPL gate class;
  clean negative, no flag shipped. Long-copy/tool-call fixtures absent.
- Host CPU suite: `shared/test_shared_cpu.cpp` adds deterministic FP16
  conversion (RNE/known encodings/subnormal round trip) and FP16 launch-arg
  checks; full suite PASS; AOT spill gate unchanged (3 pre-existing spills,
  63,488 B, new 0 B).

## QSA sparse-decode occupancy/SLM headroom probe (#151, clean negative, 2026-12-21)

Part of epic #101 (H5). Isolated one-B580 probe of the production sparse q8_0
decode/verify XMX kernel (`QsaSparseAttn256XmxQ8Kernel<256,true>`, opt-in PIPE
variant, and a bounded lower-SLM V1 variant reusing `k_slm` for Q staging;
`b70-engine/tests/qsa_sparse_occupancy_gpu_test.cpp`, no production dispatch or
default change). Full occupancy table and method are in
[qsa-decode-pipeline.md](qsa-decode-pipeline.md#sparse-decode-occupancyslm-headroom-probe-151-clean-negative-2026-12-21).

- **Occupancy (B580, TP=2 rank-local H=8/KV=1, 32 splits, M=1/5 @ 60K/262K):**
  AOT `.ze_info` 256 GRF, SIMD16, `eu_thread_count: 4` => 32 hardware thread
  slots per Xe core / 16 SG per WG = **2 WGs per Xe core register limit**.
  Source SLM/WG: V1 31,744 B (4 WGs/core), PIPE 40,192 B (3 WGs/core),
  lower-SLM V1 27,650 B (4 WGs/core). All are register-limited at 2 WGs/core;
  grid is 32 WGs in a 40-WG (20 Xe-core x 2) wave = 0.8 wave (1 wave).
  SLM used at 2 WGs/core: 62,240 B (47.5 %) V1, 80,384 B (61.3 %) PIPE,
  55,300 B (42.2 %) lower-SLM. SLM is not the occupancy limiter.
- **Microbench (kernel-only event us / unprofiled full-path us):** V1 kernel
  23.9 us (M=1 60K) and 93.1 us (M=5 262K random), PIPE 22.8 / 87.2 us,
  lower-SLM 23.8 / 92.0 us. Unprofiled full path (union+kernel+reduce) V1
  47.7 / 86.4 us (M=1 60K/262K), 99.4 / 164.1 us (M=5 shared/random 262K);
  lower-SLM +0.05..+0.97 % (max M=5 random), no repeatable >= 5 % gain.
- **Parity/gates:** V1 == PIPE == lower-SLM 0-ULP on output, `part_o`, `part_ms`
  for q8_0/q4v, M=1/2/5/8, 60K/262K, including q4v sinks and repeats. Existing
  `qsa_decode_gpu_test gate` PASS (2676 cases, 0 mismatch, 0 ULP); AOT spill
  gate unchanged (19 images, 2019 kernels, 3 pre-existing spilling, 63,488 B;
  lower-SLM/PIPE/q4v decode variants 0 spills). Host CPU suite, Go tests/vet
  and `git diff --check` PASS. **Verdict: clean negative; no flag shipped.**

## Edit-aware prompt lookup on the MTP path (#155, opt-in, clean negative, 2026-12-22)

Part of epic #101 (H2). Opt-in default-off `B70_MTP_LOOKUP=1` proposal source:
bounded suffix tables (lengths 2..n, 16,384 keys x 4 MTF/recent candidates,
append-only incremental sync) and a shadow-calibrated yield gate; when a
lookup proposal has >= 2 tokens and its calibrated yield beats MTP drafting,
the Layer-40 draft pass is skipped and the lookup tokens enter the unchanged
exact verify path. No default/config/unit/dist/DFlash2 change. Full method,
tables and limitations are in
[mtp-depth-audit.md](mtp-depth-audit.md#155--edit-aware-prompt-lookup-on-the-mtp-path-opt-in-clean-negative).

- **Host trace (`tools/mtp-lookup-trace`, 4K/60K code/agent/natural/random-edit):**
  edit-aware suffix+MTF vs current exact n-gram raises accepted drafts/step
  23-64% on synthetic repeat/edit streams at 0.34-0.74 us/step host cost and
  bounded entries (max 18,880 observed; one-time 60K sync 14 ms); natural
  trace gain is synthetic and not a production claim.
- **Same-binary production A/B (2x B580, AOT G21, XeBit3, TP=2, ctx 262144,
  q8_0 balanced, MTP4 adaptive, 4K/60K reps=2, greedy+sampled):** no
  repeatable coding-agent win without regression. Greedy deltas off→on:
  code 4K +1.65%, prose 4K +2.01%, agent 4K −4.80%, code 60K +0.79%, prose
  60K −1.60%, agent 60K −6.12%; sampled: code 4K +1.98%, prose 4K +2.34%,
  agent 4K −5.97%, code 60K −4.01%, prose 60K +1.80%, agent 60K −1.89%.
  Lookup fired on 0-5 steps per 128-token request; fires on agent cells often
  accepted 0/4-0/8 drafts and widened verify.
- **Parity/gates:** lossless f16 fixed-MTP4 4K token MD5 identical off/on
  (code `d259fba53b`, prose `242101704f`, agent `b112418b92`); q8_0 repeats
  deterministic per arm; 10/12 cross-arm MD5 match (differences only on cells
  where lookup skipped drafting). AOT G21 + verify-aot pass; spill gate
  unchanged (19 images, 2,019 kernels, 3 pre-existing spills, 63,488 B, 0 new);
  host CPU + Go tests/vet + `git diff --check` pass. **Verdict: clean
  negative; keep opt-in helper default off; production adaptive MTP4
  unchanged.**

## QSA sparse prefill attention SLM/staging/barrier probe (#157, clean negative, 2026-12-22)

Part of epic #101 (H3). Isolated one-B580 profile and bounded prototype for
production QSA sparse prefill attention V1/V2 (`b70-engine/tests/qsa_prefill_probe_gpu_test.cpp`
at baseline `49860b1`; no production kernel/dispatch/default/config change).
Full tables and method are in
[qsa-decode-pipeline.md](qsa-decode-pipeline.md#sparse-prefill-attention-slmstagingbarrier-probe-157-clean-negative-2026-12-22).

- **Occupancy:** V1 31,744 B and V2 55,040 B SLM/WG both run at the 256-GRF
  register limit of 2 WGs per Xe core (40 WGs machine-wide; M=2048 grid = 256
  WGs = 6.4 waves). V2 SLM is not the occupancy limiter; a full 2x32-key V
  buffer is 71,936 B/WG and drops to 1 WG/core.
- **Profile/ablation (M=2048, H=8/KV=1, kpool=4, n_top_pool=512, event kernel
  us):** V2 is 11-14 % faster than V1 (412K shared 4,022.2 -> 3,467.9 us;
  412K random 30,389.2 -> 27,193.2 us; unprofiled union+kernel full path
  -11.75 % random / -12.85 % shared). q4v V2 is 0.90x V1, full path -9.49 to
  -12.26 %. Union builder is 55-333 us (1.2 % of 412K random kernel, ~9 % of
  412K shared). Skipping loop K/V staging saves 29-34 % of V2 kernel time
  (global loads 21-27 points, dequant/SLM store the rest); removing in-loop
  barriers saves 8-10 %.
- **Bounded prototype:** reduced-SLM partner-half score exchange (8 KiB
  `s_slm`, 3,072 B AOT private memory) + double-buffered V + 2 barriers is
  0-ULP exact for q8_0/q4v but 1.18-1.22x slower q8_0 (1.01-1.02x q4v) and
  fails the 0-private memory gate; the full-SLM control (71,936 B, 1 WG/core)
  is 1.64-1.81x slower. Zero-SLM/2D block-read K/V cannot transfer to
  q8_0/q4v XMX `joint_matrix` operands plus dequant/union gather without
  register spill or occupancy loss.
- **Gates:** `qsa_prefill_probe_gpu_test gate` PASS (V1 == V2 == prototype
  bit-exact, q8_0/q4v); `qsa_sparse_attn_xmx_gpu_test` PASS;
  `qsa_decode_gpu_test gate` PASS (2676 cases, 0 mismatch/0 ULP), TOPK 1656
  PASS, Q4V 90 PASS; AOT G21 harness build PASS (10 images, 129 kernels, 0 B
  spill; production V1/V2 0 B spill/private/scratch); host CPU suite,
  Go `tools` tests `-race` + `vet`, and `git diff --check` PASS. **Verdict:
  clean negative; V2 dispatch/default unchanged; no flag shipped.**

## Narrow MTP verify-step M=2..5 profile and opt-in DC-GDN (#159, clean negative, 2026-12-22)

Part of epic #101 (H5). Production MTP4 `B70_PROF` profile at 60K agent
(M=2..5, fixed MTP1..4; sampled within ~1-3 %): at M=5, MoE + shared expert
4.185 ms/step (22 % of profiled `gpu_busy` 19.074), QSA 2.277, HC 1.659,
GDN 1.599, `lm_head` 0.639; verify launch counts are constant across M=2..5
(1045.2/1097.2/1154.9/1209.5 total launches/step, the increase is draft
passes, not verify rows). Unprofiled baseline 4K/60K agent: greedy 154.28 /
160.25 tok/s, sampled 128.18 / 134.13 tok/s. Opt-in default-off
`B70_MTP_DCGDN=1` extends the existing 2-slab deferred-commit GDN path to all
MTP verify widths (full accept flips slab, partial accept replays accepted
rows; VRAM 18.99 -> 18.82 GiB; 0 new spills; no kernel/default/config/dist
change). Lossless f16 MD5 identical across baseline/default-off/on for five
policies x code/prose/agent; q8_0 greedy/sampled MD5 and acceptance identical
off/on all cells. Same-binary production-profile A/B (4K/60K/184K
greedy+sampled, code/prose/agent + verbatim-copy; 4K reps=2, 60K/184K reps=1;
full tables in `docs/mtp-depth-audit.md`): process-order-confounded first
window flips sign between greedy and sampled; warm-up/alternating confirmation
is mixed-sign (code 60K +4.8/+5.1 %, prose 60K −5.9 %, agent 60K −1.5 %,
verbatim 60K −7.9/−4.3 %). No repeatable >=2 % decode/ITL gain without
natural/verbatim regression. **Verdict: clean negative; flag stays opt-in
default off; production adaptive MTP4 unchanged.**

## Wide dense M=16..32 profile and blocker (#161, clean negative, 2026-12-22)

Part of epic #101 (H4). Public main `28ccfc0`, AOT G21, 2x Arc B580 TP=2,
Qwen4-35B-A3B XeBit3 + int8 PLE, `--ctx 2048 --mtp 0`. Lossless f16 short
fixture (`--slots 2 --wide-bench 2 --tokens 11,22,33,44 --gen 32`):
`WIDE_PARITY slots=0..1 steps=32/32 | tokens=66/66 (100.00%) | exact_slots=2/2
[EXACT PASS]`, `WIDE_DECODE 13.36 ms/step` (149.71 agg tok/s). Chunked prefill
at `--slots 16` (`--wide-chunk-prefill`, f16 lossless, `B70_PROF=1`):
M=16 rows `hc_down_gemm` 1.314 ms, `gdn_beta_alpha` 0.301 ms, `moe_router`
0.720 ms, `moe_ffn_xmx` 8.871 ms, 1687 launches/step; M=32 rows 1.530 / 0.517 /
1.187 / 16.209 ms, 1687 launches/step. Wide token-by-token decode B=2 f16
profile: `hc_down_inject` 0.562 ms/step, `moe_router` 0.351, `gdn_beta_alpha`
0.076, 896 launches/step.

Required wide decode cells at `--slots 16 --wide-bench 16` (M=16..32) are
blocked on public main: the engine takes a GPU pagefault on both cards during
the first wide forward (`dmesg`: `PAGEFAULT: Unsuccessful response`,
`Timedout job ... in b70_engine`). The fault reproduces with parity skipped,
async PLE disabled, `B70_XMX_PREFILL=0`, `B70_SIMD_WIDE_MAX=8`, BF16 GDN
beta/alpha and BF16 LM head; `--slots 9 --wide-bench 9 --gen 2` and
`--slots 16 --wide-bench 2 --gen 2` complete. No batched-row prototype was
kept because f16 parity, spill and >=2 % A/B gates could not be measured on
the required cells. Full evidence in
[wide-dense-fast-ops.md](wide-dense-fast-ops.md). **Verdict: clean negative /
blocker; no engine, default, config, unit, protocol or `dist/` change.**

## Wide dense M=16..32 pagefault fix (#163, 2026-12-22)

Part of epic #101 (H4). Public main `1f2fc7d` + fix, AOT G21, 2x Arc B580
TP=2, Qwen4-35B-A3B XeBit3 + int8 PLE, `--ctx 2048 --mtp 0`. Root cause: at
`--slots 16` f16 KV the paged-KV auto path (2 MiB pages, 320 MiB VA/rank) was
committed only to `pos0 + M` flat rows, not to the wide `slot * slot_ctx + pos`
bound, so slot 2 faulted on the first wide forward. Slots 9 stayed below the
256 MiB auto threshold; B=2 (slots 0..1) fit in the first 2 MiB page. Fixed by
committing `max(slot * slot_ctx + pos + 1)` over active wide rows for both wide
decode and wide chunked prefill; non-wide commits are unchanged.

Gate (`--tokens 11,22,33,44 --gen 2`, `--ctx 2048 --mtp 0`): lossless f16
`--slots 16 --wide-bench 16` 38.68 ms/step (413.69 agg tok/s, VMM 320.0
MiB/rank), `--slots 32 --wide-bench 32` 87.81 ms/step (364.41 agg tok/s);
balanced q8_0 `--slots 16 --wide-bench 16` 76.97 ms/step (207.87 agg tok/s),
`--slots 32 --wide-bench 32` 79.56 ms/step (402.22 agg tok/s, VMM 320.0
MiB/rank). Short-fixture parity unchanged: `WIDE_PARITY slots=0..1 steps=32/32
| tokens=66/66 (100.00%) | exact_slots=2/2 [EXACT PASS]`; non-wide `--slots 1`
tokens match slot 0; chunked `--slots 16 --wide-bench 16` f16 parity 48/48
exact. Token-by-token f16 parity at M=16/32 reported a slot-4 step-0 diff
(45/48, 93/96) left outside this VMM commit-bound fix; wide q8_0 remains
non-guaranteed. Spill gate unchanged: 19 images, 2019 kernels, 3 spilling,
63488 B. **Verdict: wide M=16..32 decode pagefault fixed; opt-in wide only,
no production defaults/config/unit/dist/snapshot/protocol changes.**

## TP P2P all-reduce workgroup/fence probe (#168, clean negative, 2026-12-22)

Part of epic #101 (H1). Isolated 2× Arc B580 microbenchmark of the existing
`TpP2PArBf16Kernel` (`shared/tp_allreduce.hpp`) with the probe harness
`b70-engine/tests/tp_p2p_wg_probe_gpu_test.cpp` (JIT SPIR-V, baseline
`2d14813`). No production kernel, dispatch, default, config, unit or dist
change; no flag shipped.

Production all-flags already runs direct peer-VRAM `B70_TP_P2P=1` +
`B70_TP_P2P_POSTED=1`. This kernel has no per-work-item host-memory store, so
CrocInfer's host-USM fence-fan-out mechanism does not map directly: each
work-item packs BF16 RNE and writes uncompressed peer VRAM, then a system-scope
group barrier, one leader monotonic-epoch publish/wait, and a second
system-scope group barrier release the rank-ordered FP32 sum and unpack. The
probe measures 64/128/256 work-items for counts
2048/3840/4096/6144/8192/10240/16384 (M=1..8 x hidden 2048, plus the
3840-element decode-sized point), both posted=0 and posted=1, with K=512
back-to-back collectives queued ahead per arm and 15 interleaved rotated reps
(median µs/collective). Every config x count x 3 epochs (147 checks per posted
path) matched `tp_p2p_bf16_wire_ref` bit-for-bit (0 ULP, including
NaN/Inf/-0/subnormal specials); no device fault occurred.

Posted=1 (production-opt-in completion path), median µs/collective:

| elements | 64 WI | 128 WI | 256 WI (current) | 512 WI (exploratory) |
|---:|---:|---:|---:|---:|
| 2048 | 5.965 | 6.312 | 6.698 | 5.537 |
| 3840 | 9.228 | 6.127 | 6.178 | 6.322 |
| 4096 | 9.168 | 6.179 | 5.651 | 5.597 |
| 6144 | 12.596 | 8.143 | 6.520 | 7.065 |
| 8192 | 16.010 | 10.124 | 7.792 | 6.766 |
| 10240 | 19.464 | 12.095 | 9.142 | 8.093 |
| 16384 | 29.785 | 18.004 | 13.225 | 11.048 |

Posted=0 (non-posted release-atomic path), median µs/collective:

| elements | 64 WI | 128 WI | 256 WI (current) | 512 WI (exploratory) |
|---:|---:|---:|---:|---:|
| 2048 | 7.509 | 6.307 | 5.882 | 6.401 |
| 3840 | 10.983 | 7.902 | 6.789 | 6.566 |
| 4096 | 10.917 | 7.991 | 7.023 | 6.607 |
| 6144 | 14.357 | 9.965 | 8.263 | 7.795 |
| 8192 | 17.803 | 11.936 | 9.648 | 8.606 |
| 10240 | 21.244 | 13.905 | 10.979 | 9.911 |
| 16384 | 31.533 | 19.790 | 15.039 | 12.868 |

Lowering the workgroup does not reduce a fence fan-out at decode sizes: 64
work-items regress at every count on both paths (at 3840 elements +49.4 %
posted=1 and +61.8 % posted=0 vs 256), and 128 is slower at 3840 posted=0
(+16.4 %), 8192 (+30.0 %/+23.7 %) and most large counts, while at 3840 posted=1
128 and 256 are tied within noise (6.127 vs 6.178 µs). The 256 work-items current
kernel is the best or tied of the requested 64/128/256 set across decode and
large counts. The exploratory 512 point is mixed at 3840/4096 (posted=1 +2.3 %
/−1.0 %, posted=0 −3.3 %/−5.9 %) and at 6144 posted=1 is +8.4 % slower; it
helps only at the largest posted=1 widths (8192-16384, −13..−17 %) and does not
meet the >=5 % 3840 gate. The posted completion path remains faster than
non-posted at 256 WI (3840 6.178 vs 6.789, 8192 7.792 vs 9.648, 16384 13.225
vs 15.039 µs).

Fence/ordering variants were also probed at 256 WI: relaxed spin load plus one
system-scope acquire fence after success (`relaxed_256`), and a second barrier
with device or work-group scope instead of system scope (`b2_dev_256`,
`b2_wg_256`). At 3840 elements medians were 7.084/5.895 µs (relaxed),
6.801/6.386 (device second barrier), 6.745/6.556 (work-group second barrier)
vs baseline 6.789/6.178 (posted=0/1); at 8192 and above all variants were
within 0.1 µs of baseline. No variant gave a repeatable >=5 % gain; the weaker
barrier scopes also discard cross-device ordering, so no fence variant was
wired. The probe confirms the current 256-work-item, system-scope P2P kernel is
already at the collective floor for decode-sized calls, and the host-USM 64-WI
fallback was not added because peer VRAM is available on the target cards and
the isolated P2P path already beats the smaller-workgroup alternatives.

Baseline AOT G21 `B70_PROF=1` on public main `2d14813` (production all-flags
environment, cvec, 7,483-token public docs prompt, `--gen 64`, greedy) shows
the existing P2P collective remains in the same budget: launches 1,078.4/step,
`tp_allreduce_attn` 4.045 ms/step (40 kernels/step) and `tp_allreduce_moe`
3.752 ms/step (40 kernels/step), 7.797 ms/step profiled bucket (host-starved
profiled run; use bucket/launch counts only). Prefill is untouched by this
slice. AOT G21 spill gate unchanged: 19 images, 2,019 kernels, 3 pre-existing
spilling, 63,488 B, 0 new. Host CPU suite, Go `tools` tests `-race` + `vet` and
`git diff --check` pass; no same-binary production A/B was run because the
isolated 3840-element >=5 % gate did not trigger and no variant was wired.

**Verdict: clean negative; `TpP2PArBf16Kernel` and production defaults stay
unchanged; no flag shipped.**

## M=2..8 shared-expert / HC-up work-split probe (#170, clean negative, 2026-12-22)

Part of epic #101 (H2). Isolated one-card B580 microbenchmark on public main
`98d9df1` with the harness
`b70-engine/tests/shexp_m8_work_split_probe_gpu_test.cpp`: XeBit4 shared-expert
layout (`E=2048`, `sff=128/256/512`), 32 rotating weight banks to emulate cold
per-layer weights, 64 calls x 9 interleaved reps, medians in µs/call. The
comparison uses the public multi-GPU workgroup shapes (`<M, 8, 8>` for
`sff<=256`, `<M, 16, 8>` for `sff=512`, and the public two-launch w8g path for
`sff=512, M=6..8`) against row-group workgroups with the 16 gate-dot partials
and block FWHT distributed over `TPW x KS` threads. All shapes passed exact
bitwise (0-ULP) output comparison against both the public fused kernels and
the w8g path (`SHEXP M8 WORK SPLIT PROBE PASSED`, failures=0); the candidate
kernels report `grf_size<128>` with 0 spill.

Production TP=2 shape (`sff=256`):

| M | gate_up ref -> cand µs (speedup) | down ref -> cand µs (speedup) |
|---:|---:|---:|
| 2 | 6.94 -> 6.92 (1.00x) | 2.89 -> 2.62 (1.10x) |
| 3 | 7.94 -> 7.23 (1.10x) | 3.39 -> 3.02 (1.12x) |
| 4 | 9.81 -> 7.87 (1.25x) | 3.83 -> 3.07 (1.25x) |
| 5 | 10.11 -> 9.00 (1.12x) | 4.60 -> 3.49 (1.32x) |
| 6 | 10.57 -> 8.13 (1.30x) | 5.13 -> 3.53 (1.45x) |
| 7 | 12.03 -> 14.39 (0.82x) | 5.75 -> 4.10 (1.40x) |
| 8 | 14.11 -> 9.26 (1.52x) | 6.26 -> 4.13 (1.52x) |

At `sff=128` the row split gave gate_up 1.05-1.89x and down 1.07-1.48x across
M=2..8; at `sff=512` down gave 1.12-1.67x, while the multi-GPU gate_up
`NT=8, KS=8` row split regressed 0.55-0.92x for M=3..8 and was not wired. The
64-thread HC-up M=5 row-group candidate was slower than public on both paths
(TP=1 fused 8.66 -> 9.90 µs, 0.875x; TP=2 cur-only 7.02 -> 8.87 µs, 0.792x)
and was dropped.

A temporary default-off `B70_QWEN4_M8_WORKSPLIT` build wired gate_up
(`sff=128` M=2..8; `sff=256` M=3..6,8) and down (`sff=128/256/512` M=2..8)
for a same-binary production-profile A/B: 2x Arc B580 TP=2, Qwen4-35B-A3B
XeBit3 + int8 PLE, ctx 262144, `q8_0` balanced, MTP4 adaptive (decay 0.95,
cum 0.10, tau 0.9), cvec layers 1 39, greedy + sampled, 4K/60K
code/prose/agent/verbatim prompts. The AOT G21 spill gate was unchanged in
image count and spills: 19 images, 2,042 kernels (+23), 3 pre-existing
spilling, 63,488 B, 0 new. Every q8_0 greedy/sampled token stream (16/16
cells) and every lossless f16 4K code/prose/agent/verbatim + 60K code stream
(5/5 cells) was md5-identical between flag 0 and flag 1, confirming per-row bit
identity.

The first A/B pass (off then on) showed apparent decode gains of 3-15 % in
all 16 cells, but untouched 60K prefill also drifted by up to 3.1 %, so a
reversed-order confirmation run (on then off; 4K all eight cells + 60K code
greedy) was required. There the sign flipped or collapsed to noise:
code 4K greedy 325.18 (on) vs 322.56 ms (off, 0.8 % slower), code 4K sampled
395.08 vs 413.49 ms (4.5 % faster), prose 4K greedy 433.29 vs 459.85 ms
(5.8 % faster), prose 4K sampled 483.77 vs 485.19 ms (0.3 %), agent 4K greedy
350.56 vs 345.98 ms (1.3 % slower), agent 4K sampled 375.14 vs 384.67 ms
(2.5 % faster), verbatim 4K greedy 360.66 vs 403.37 ms (10.6 % faster),
verbatim 4K sampled 508.39 vs 507.28 ms (0.2 % slower), code 60K greedy
383.58 vs 358.16 ms (6.6 % slower; it had been 5.4 % faster in the first
pass). The process-order / DVFS drift dominates the ~0.6 % expected wall
delta from the ~0.09 ms/step isolated saving; no repeatable >=2 % decode/ITL
gain was observed without natural/verbatim regression. Host CPU suite, Go
`tools` tests `-race` + `vet` and `git diff --check` pass.

**Verdict: clean negative; no engine variant, flag, default, config, unit,
snapshot, protocol or `dist/` change shipped. The probe harness and evidence
above are kept; production MTP4 adaptive and `B70_Q8P_ESIMD_M8` are
unchanged.**

## Fused TP peer barrier with HC reduce/norm profile (#172, clean negative, 2026-12-22)

Part of epic #101 (H3). Production-profile profile/audit of the public TP=2
peer-VRAM decode allreduce (`B70_TP_P2P=1` + `B70_TP_P2P_POSTED=1`,
`shared/tp_allreduce.hpp::TpP2PArBf16Kernel`) and the adjacent Qwen4 HC
reduce/norm chain (`launch_hc_post_combine_and_norm`). No production kernel,
dispatch, default, config, unit, snapshot, protocol or dist change; no flag
shipped. Baseline: public main `24f1129`, AOT G21, 2× Arc B580, production
config (XeBit3 + int8 PLE, TP=2, ctx 262144, q8_0 balanced, MTP4 adaptive,
cvec, all shipped opt-in flags).

Method: one binary, production environment, raw 4,095-token and 60,544-token
public docs prompts, greedy `--gen 48`, each run unprofiled and with
`B70_PROF=1 B70_TP_DIAG=1`.

| profile | steps | unprofiled decode | ms/step | `B70_PROF` launches/step | P2P kernels/step |
|---|---:|---:|---:|---:|---:|
| 4K (4,095 tok) | 23 | 48 tok / 301.47 ms / 159.22 tok/s | 13.11 | 1060.2 | 80 (40 `tp_allreduce_attn` + 40 `tp_allreduce_moe`) |
| 60K (60,544 tok) | 27 | 48 tok / 362.72 ms / 132.33 tok/s | 13.43 | 1063.1 | 80 (40 + 40) |

The profiled runs show the public P2P path has no separate mailbox, wait or
barrier launch on the decode critical path: `tp_allreduce_attn` and
`tp_allreduce_moe` are 40 launches/step each (one `TpP2PArBf16Kernel` per
collective), `tp_wire_pack`/`tp_wire_unpack` are absent (0 launches/step;
`prof_allreduce_rank_overlap` returns after `p2p_bf16_rank` and never enters
the host BF16 wire), and there is no barrier/mailbox bucket. The only separate
device launch immediately after a collective is the HC compute kernel
`hc_combine` (81.0 launches/step) and `hc_norm` (3.0 launches/step). `B70_TP_DIAG` records only prefill host-wire
collectives: 320 `part_attn` + 320 `part_moe` calls at 4K (matching 160
prefill launches/step × 2 prefill steps) and 4,760 + 4,760 at 60K (matching
158.7 × 30); decode P2P contributes zero host mailbox/barrier entries. Profiled
bucket wall times are host-starved (`B70_PROF` drops `discard_events`) and are
used only for launch counts.

Headroom bound: fusing the peer wait into HC reduce/norm can at best remove one
`hc_combine` launch per trunk collective (80 launches/step) on top of the
existing one-kernel P2P collective. At the 1.75 µs dependent-launch floor
([launch-overhead.md](launch-overhead.md)) that is 80 × 1.75 µs = **0.140
ms/step**, i.e. **1.07 %** of the 13.11 ms/step 4K cell and **1.04 %** of the
13.43 ms/step 60K cell even if the fused kernel were free. The peer wait itself
is correctness, not plumbing (the rank-ordered FP32 sum, unpack and HC combine
consume the peer payload), and almost all HC combine work (block read, residual
add, RMS norm, output write) depends on the allreduced result; only small
inject/norm weight loads could overlap the wait. The reference lab result for
2× lossless was +0.92 %, consistent with launch-removal scale and below the
>=2 % production gate. A prototype flag and same-binary production A/B were
therefore not triggered; no engine code was changed.

AOT G21 spill gate unchanged: 19 images, 2,019 kernels, 3 pre-existing
spilling, 63,488 B, 0 new. Host CPU suite, Go `tools` tests `-race` + `vet`
and `git diff --check` pass. QSA index P2P (#92) and production defaults are
untouched.

**Verdict: clean negative; public P2P already has one kernel per collective
with no separate mailbox/barrier launch, and HC launch fusion is bounded below
the 2 % gate.**

## Spill-free AOT attention audit (#174, clean negative on Fa2, 2026-12-22)

Part of epic #101 (H4). Baseline public main `bed8e3d`, AOT G21, 2× Arc B580
TP=2, Qwen4-35B-A3B XeBit3 + int8 PLE, production env (`q8_0` balanced, MTP4
adaptive, cvec, all shipped opt-in flags; `--mtp 0` for lossless parity). No
production default/config/unit/dist change and no arithmetic change.

### Reachability map (CPU-only `.ze_info`/AOT inventory)

- `GqaFlashAttn256Fa2Kernel<false,1>` (35,520 B) and `<true,1>` (26,816 B) are
  in AOT image 001 (65 kernels). Both are reachable in production:
  `launch_gqa_attn_impl` → `launch_gqa_flash_attn_256_xmx` selects Fa2 for
  `KVV == B70_KV_Q8`, `M >= 32`, `head_dim == 256`, `gqa_ratio == 8`, and dense
  rows (visible complete `kpool=4` blocks `<= top_k/4 = 512`, positions
  `<= 2050`). TP=2 prefill micro-batches (`M=512`) at positions 0..2047 invoke
  it in both lossless f16 and balanced q8_0 for 1K/4K/60K prompts. Dense
  decode/verify (`M <= 8`) uses the flash-decode/QSA-fast kernels, sparse
  long-context rows use the 0-spill 256-GRF QSA V1/V2 kernels, and vision uses
  the separate 0-spill ViT kernels (`shared/xe2_vit_ops.hpp`).
- `QsaSparseAttn256XmxQ8Kernel<128,false,1>` (1,152 B) is in AOT image 007
  (82 kernels). It is reached only through
  `launch_qsa_sparse_attn_256_xmx_q8_grf<128>` with
  `B70_QSA_ATTN_XMX_GRF=128`; default is 256, production env never sets it, and
  the V2 branch requires 256. Dead in production.

### Spill gate and rejected dense Fa2 → Xmx route

Baseline gate: 19 images, 2,019 kernels, **3 spilling, 63,488 B** (Fa2 f16/q8
35,520 + 26,816 B; unused QSA 128-GRF 1,152 B). A candidate that also routed
reachable dense rows to the existing 0-spill `GqaFlashAttn256XmxKernel` built
at **19 / 2,016 / 0 / 0 B**, but **failed the 0-ULP fixture gate**:

| fixture | tokens | token MD5 baseline vs Xmx route | first diff (generated token) | prefill tok/s base → Xmx | decode tok/s base → Xmx |
|---|---:|---|---:|---:|---:|
| dense 1K, q8_0 | 1,611 | differ | 1 | 2,768–3,136 → 3,320–3,331 | 148.9–152.0 → 173.6–174.7 |
| 4K, q8_0 | 5,707 | differ | 1 | 3,438–3,603 → 3,456–3,620 | 124.8–137.9 → 139.9–150.1 |
| long sparse, q8_0 | 96,740 | differ | 6 | 2,991 → 2,947 | 125.9 → 152.1 |
| dense 1K, lossless f16 | 1,611 | differ | 21 | — | — |
| 4K, lossless f16 | 5,707 | differ | 3 | — | — |

Per-arm repeats were deterministic, but Xmx sums 4 × 64-dim D-slices while Fa2
accumulates 256 dims sequentially, so the two kernels are not numerically
equivalent (the existing q8_0 note in `device-isa-audit.md` already showed a
token-61 drift; the f16 fixture also diverges). Prefill at 4K was +0.5 % in
both runs (same band as the earlier +1.3 % measurement); f16 decode deltas were
mixed and q8_0 token trajectories/acceptance differed, so no repeatable L0
cross-kernel slow-mode was observed. Vision encode was unchanged: 1024×768
warm median 0.1128 s, 512×512 0.0456 s, digests
`f7e48dc0d5e5…c8016e` / `fdbe4e93a68f…cc8c50`. **Verdict: reject the Xmx
default route; keep Fa2.**

### Final change: prune the unused 128-GRF QSA template

Removed the `B70_QSA_ATTN_XMX_GRF=128` branch and env knob in
`launch_qsa_sparse_attn_256_xmx_q8` (the 256-GRF V1/V2 kernels are unchanged).
Final AOT gate: **19 images, 2,018 kernels, 2 spilling, 62,336 B** (the two Fa2
images; 0 new spills). Same-binary production-profile A/B (single run,
baseline → final):

| fixture | tokens | token MD5 (both arms) | prefill tok/s base → final | decode tok/s base → final |
|---|---:|---|---:|---:|
| dense 1K, q8_0 | 1,611 | `9b3283955ca2` | 3,050.4 → 3,181.9 | 150.6 → 166.9 |
| 4K, q8_0 | 5,707 | `5fc807b14aaf` | 3,460.8 → 3,666.4 | 134.8 → 145.4 |
| 60K sparse, q8_0 | 60,993 | `b835a9cb9f44` | 3,128.3 → 3,160.6 | 176.1 → 174.8 |
| dense 1K, lossless f16 | 1,611 | `7160d5ae4782` | 2,552.4 → 2,428.7 | 93.7 → 92.3 |
| 4K, lossless f16 | 5,707 | `218295a530ea` | 2,417.5 → 2,245.9 | 84.0 → 85.0 |

The shifted code path is dead under production env, so prefill/decode deltas
are clock/order noise; token MD5 is identical on every cell. Vision encoder
harnesses from baseline and candidate trees were byte-identical and produced
the same digests above. Host CPU suite, Go `tools` tests `-race` + `vet`,
`git diff --check`, AOT G21 build + `verify-aot.sh` and the spill-gate report
passed; both GPU windows were off-peak and production was restored healthy.

**Verdict: clean negative on removing the reachable Fa2 spills (Xmx route is
not 0-ULP; no L0 cross-kernel slow-mode observed). The unused spilling 128-GRF
QSA instantiation is removed (3 → 2 spilling images, 63,488 → 62,336 B); no
arithmetic, default, config, unit or dist change.**

## Short-row QSA gather shape and vector-load probe (#178, clean negative, 2026-12-22)

Part of epic #101 (H5). Baseline public main `073aa4e`, AOT G21 (md5
`8b9755ec85b07f53544d1e04c4d68d07`), 2x Arc B580 TP=2, Qwen4-35B-A3B XeBit3 +
int8 PLE, production all-flags environment, ctx 262144, q8_0 balanced, MTP4
adaptive, cvec layers 1 39. No production kernel, dispatch, default, config,
unit, snapshot, protocol or dist change; no flag shipped. Full tables in
[qsa-decode-pipeline.md](qsa-decode-pipeline.md#short-row-qsa-gather-shape-and-vector-load-probe-178-clean-negative-2026-12-22).

`B70_PROF=1` on public main shows `qsa_idx_gather` (82.1 ms/step at 60K, 173.8
ms/step at 262K prefill) is the TP row-shard host staging wait (includes the
queued top-k and peer barrier), not a GPU row-shape gather; prefill
`qsa_idx_score` is already XMX (4.5 / 14.8 ms/step, 0.42% / 1.25% wall) and
`qsa_idx_pool` is 0.29 / 0.30 ms/step (0.03%). The only short-row scalar-load
stage is the decode/verify M<=8 indexer score (`qsa_indexer` 0.873 ms/step at
60K, 2.932 ms/step at 262K): 16x16 workgroups, 8 scalar loads per lane for
each 256-byte 128-wide F16 pool row and 8 scalar FP32 loads per head/row.

The isolated probe `b70-engine/tests/qsa_score_block_load_probe_gpu_test.cpp`
replaces those loads with 16-byte per-lane subgroup block reads (one `us8` for
the F16 row, two `u4` for the FP32 Q row, one `uc8` for E4M3), preserving the
`p[lane + 16 e]` lane layout and dot/reduce order: `GATE cases=116 failed=0
=> PASS` (bit-identical memcmp, F16+E4M3, M=1..8, scan_w 128..65536, positions
up to 262,143; no device faults). F16 16x16 median warm/cold us (9 reps):
60K M=1 7.92 -> 6.98 / 13.12 -> 12.50 (1.13x / 1.05x); M=2 22.40 -> 20.00 /
28.54 -> 25.52 (1.12x / 1.12x); M=5 45.21 -> 42.71 / 56.15 -> 51.35 (1.06x /
1.09x); M=8 68.44 -> 65.52 / 82.50 -> 77.08 (1.04x / 1.07x); 262K M=2 90.42
-> 81.04 / 104.48 -> 91.77 (1.12x / 1.14x); M=5 192.60 -> 179.90 / 206.56 ->
191.46 (1.07x / 1.08x). 32x16 (512-thread) is slower than 16x16; E4M3 gives
1.08-1.26x (opt-in pool).

A temporary default-off opt-in flag (`B70_QSA_SCORE_BLOCK`) wired the block
twins for a same-binary production-profile A/B (AOT with flag: 19 images,
2,021 kernels, 2 pre-existing spilling, 62,336 B, 0 new spills). 60K q8_0
adaptive4, 64 generated tokens, greedy medians of two off/on runs: agent 153.6
-> 149.7 tok/s (−2.5%), prose 150.5 -> 147.0 (−2.3%), verbatim 227.2 -> 234.5
(+3.2%); sampled (T=1.0, top_p 0.95, top_k 20, seed 12345): agent 124.6 ->
116.8 (−6.3%), prose 136.3 -> 131.4 (−3.6%), verbatim 200.1 -> 202.1 (+1.0%).
All greedy/sampled token md5 and acceptance are identical. 261,045-token
prefill feed 96,910 -> 98,960 ms (path unchanged); lossless f16 4K/60K
agent/prose/verbatim md5 identical on all six pairs with mixed-sign/noisy
throughput (60K agent −6.6%, verbatim −12.4% vs prose +24%). No repeatable
>=2% decode/ITL or prefill TTFT gain; temporary flag removed, engine unchanged.
Host CPU suite, Go `tools` `go test -race ./...` + `go vet ./...` and
`git diff --check` pass.

**Verdict: clean negative; the block-read score kernel is exact and 4-14%
faster in isolation, but it is too small a share of a 60K/262K step and the
production A/B shows no repeatable >=2% gain with mixed natural/verbatim
regressions. No flag shipped.**

## Narrow M=3..5 dense GDN QKV work split probe (#180, clean negative, 2026-12-22)

Part of epic #101 (H1). Baseline public main `0f5e996`, AOT G21. The public
issue premise listed planar `Q8_0_P`/`Q6_K`/`IQ4_XS` as production dense types,
but the production XeBit3 safetensors profile packs its dense GDN/QSA
projections as 4-bit XeBit4 (`shared/safetensors.hpp` rejects 3-bit packing
outside `.mlp.experts.`); only routed MoE experts are 3-bit. The probe therefore
targeted the actual production dense path, `launch_xebit4_gemm` ->
`GemvXeBit4EsimdKernel`, not `Q8_0_P`. At TP=2 (`xebit4_is_multi_gpu()`), GDN
QKV gate (`N=6144, K=2048`) dispatches M<=7 to
`GemvXeBit4EsimdKernel<M, 32, 4, 2>` (WG=8, KS=4 ascending sum); GDN out and QSA
out (`N=2048, K=2048`) use `<M, 32, 8, 1>`; QSA QKV uses the fused
`GemvXeBit4QkvEsimdKernel<M, 32, 8, 1>`.

### Isolated one-card B580 microbenchmark

Harness: `b70-engine/tests/gdn_qkv_m3_work_split_probe_gpu_test.cpp`. One B580
with `xebit4_set_multi_gpu(true)` to reproduce the production TP=2 dispatch
geometry, 32 rotating weight banks (6.7 MiB each, cold-DRAM layer emulation),
64 calls x 9 interleaved reps, medians in us/call, two independent runs.

The candidate keeps the public `NT=32, KL=4, TPW=2` (WG=8) tile/K split and the
per-row arithmetic and KS=4 ascending sum tree; it changes only load/work order:
one 64-input activation load per 64-K unit, weight loads with L1 bypass/L2
cache hint, AHEAD prefetch of the next unit, and one thread per output row in
the final sum (plus the runtime zero add that preserves `-0.0 -> +0.0`). Row
split/tile variants (G=2 `NT=32`, or G=1 `NT=16`) regressed 0.72-0.83x and were
dropped.

| M | public us (run1 / run2) | candidate us (run1 / run2) | speedup (run1 / run2) |
|---:|---:|---:|---:|
| 3 | 18.01 / 18.00 | 17.26 / 17.25 | 1.043x / 1.043x |
| 4 | 20.05 / 20.07 | 17.26 / 17.21 | 1.163x / 1.166x |
| 5 | 20.26 / 20.21 | 18.37 / 18.38 | 1.100x / 1.100x |

Parity was bit-identical (0-ULP memcmp) against the public kernel over all 32
weight banks for M=3..5 (32 x M x 6144 floats per case, 0 mismatches, 0 device
faults). The harness AOT G21 `.ze_info` gate is 8 images / 307 kernels / 0
spilling; candidate kernels are GRF=128 with 0 B spill/private/scratch (SLM
3,072 / 4,096 / 5,120 B for M=3/4/5). M=4 and M=5 passed the >=5% isolated
bucket gate; M=3 at +4.3% did not and was excluded from the temporary variant.

### Production-profile A/B (2x B580 TP=2)

A temporary default-off `B70_XEBIT4_M45_WORKSPLIT` build wired only the TP=2
low-WG `N=6144, K=2048, M=4/5` GDN QKV gate. AOT G21 spill gate: 19 images,
2,020 kernels (+2), 2 pre-existing spilling Fa2 images, 62,336 B, 0 new spills.
Production profile: Qwen4-35B-A3B XeBit3 + int8 PLE, ctx 262144, `q8_0`
balanced, MTP4 adaptive (decay 0.95, cum 0.10, tau 0.9), cvec layers 1 39,
code/prose/agent/verbatim deterministic prompts at 4K/60K (2 reps at 4K, 1 at
60K, `gen 128`), greedy and sampled (T=1.0, top_p 0.95, top_k 20, seed 1).
Medians in tok/s; the reversed pass swaps arm order (on then off), and the
"on gain" column is the on-arm relative to the off-arm.

| cell | greedy off -> on | greedy rev on <-> off (on gain) | sampled off -> on | sampled rev on <-> off (on gain) |
|---|---:|---:|---:|---:|
| code 4k | 175.76 -> 173.14 (-1.5%) | 178.06 <-> 175.20 (+1.6%) | 132.47 -> 141.45 (+6.8%) | 143.33 <-> 140.75 (+1.8%) |
| prose 4k | 159.28 -> 159.25 (-0.0%) | 152.61 <-> 155.56 (-1.9%) | 122.98 -> 138.22 (+12.4%) | 140.26 <-> 129.20 (+8.6%) |
| agent 4k | 144.72 -> 149.39 (+3.2%) | 168.21 <-> 145.98 (+15.2%) | 123.78 -> 132.75 (+7.2%) | 125.41 <-> 132.00 (-5.0%) |
| verbatim 4k | 256.37 -> 232.74 (-9.2%) | 230.71 <-> 233.96 (-1.4%) | 209.74 -> 192.17 (-8.4%) | 203.01 <-> 201.73 (+0.6%) |
| code 60k | 166.28 -> 158.21 (-4.9%) | 155.31 <-> 162.27 (-4.3%) | 123.42 -> 125.73 (+1.9%) | 142.49 <-> 142.57 (-0.1%) |
| prose 60k | 155.74 -> 157.94 (+1.4%) | 152.14 <-> 146.63 (+3.8%) | 123.09 -> 135.82 (+10.3%) | 146.50 <-> 140.49 (+4.3%) |
| agent 60k | 139.05 -> 144.35 (+3.8%) | 153.58 <-> 150.39 (+2.1%) | 110.63 -> 128.01 (+15.7%) | 126.93 <-> 131.39 (-3.4%) |
| verbatim 60k | 221.71 -> 235.84 (+6.4%) | 229.91 <-> 222.74 (+3.2%) | 194.61 -> 193.32 (-0.7%) | 188.37 <-> 200.74 (-6.2%) |

Every q8_0 greedy and sampled token stream was md5-identical between flag 0 and
flag 1 (12/12 cells in each pass, 24/24 per mode), with identical acceptance
and step counts; lossless f16 token streams were also md5-identical on 8/8 cells
(4K and 60K code/prose/agent/verbatim) with mixed-sign noisy timing (prose 60K
+7.1%, verbatim 60K -9.3%). The production A/B shows no repeatable >=2%
decode/ITL gain: first-pass sampled gains collapsed or flipped sign in the
reversed pass (agent 4k +7.2% -> -5.0%, agent 60k +15.7% -> -3.4%, verbatim 60k
-0.7% -> -6.2%), while greedy verbatim 4k regressed in the first pass (-9.2%)
and sampled verbatim 4k in both passes (-8.4% / +0.6%). Process-order/clock
drift dominates the isolated ~0.2-0.5% expected wall delta.

**Verdict: clean negative; no engine variant, flag, default, config, unit,
snapshot, protocol or dist change shipped. Only the probe harness and this
evidence are kept. Host CPU suite, Go `tools` tests `-race` + `vet` and
`git diff --check` pass; all GPU windows were off-peak and production was
restored healthy.**

## INT8 XMX sparse prefill attention for balanced q8_0 (#183, opt-in)

Part of epic #101 (H1). Baseline public main `62e2e2a`. New opt-in
`B70_QSA_ATTN_XMX_INT8=1` (default off) selects
`b70::qsa_int8_prefill::Kernel` for flat balanced `q8_0` prefill on the TP=2
local geometry (`H=8, KV=1, kpool=4, n_top_pool=512`), excluding
lossless/f16, speed, tree, wide, q4v, decode, MTP layer/verify and unsupported
shapes. V2 remains the default q8_0 prefill kernel. Full method and tables:
[qsa-decode-pipeline.md](qsa-decode-pipeline.md#int8-xmx-sparse-prefill-attention-for-balanced-q8_0-183-opt-in).

### CPU reference / AOT / isolated B580

Host reference (`b70-engine/tests/qsa_int8_prefill_ref_cpu_test.cpp`, M=2001
geometry, q8_0 KV, 10/10 pass): normal shared/random rel-L2 3.80e-4 / 3.87e-4,
lognormal 1.06e-3, 40x outlier 1.21e-3 / 8.82e-4, negative `v_sc` 3.83e-4,
mixed signs 4.19e-4, dense/sparse boundary 3.87e-4, masked/future blocks
3.89e-4, Inf/NaN query heads cleanly zeroed and finite.

AOT G21 `.ze_info`: INT8 kernel GRF=128, SIMD=1 (ESIMD internal width), SLM
4,096 B, DPAS yes, 0 B spill/private/scratch; full engine spill gate 19 images
/ 2,019 kernels (+1) / 2 pre-existing Fa2 spilling / 62,336 B / 0 new spills;
`verify-aot.sh` PASS. V2 source SLM 55,040 B vs 4 KiB for INT8, both fit the
2-WG/core target.

Isolated one-B580 M=2048 event kernel / unprofiled full path (us; union+V2 vs
INT8 direct), median of 8:

| pos0 | top-k | V2 kernel -> INT8 | kernel x | V2 full -> INT8 full | full x |
|---:|---|---:|---:|---:|---:|
| 4K | shared | 3,451.3 -> 1,751.1 | 1.971x | 3,481.2 -> 1,750.9 | 1.988x |
| 4K | random | 8,037.0 -> 1,463.8 | 5.491x | 8,084.7 -> 1,459.4 | 5.540x |
| 60K | shared | 3,466.0 -> 1,783.1 | 1.944x | 3,524.0 -> 1,783.1 | 1.976x |
| 60K | random | 22,838.9 -> 1,718.6 | 13.289x | 22,903.8 -> 1,717.0 | 13.339x |
| 262K | shared | 3,466.6 -> 1,805.2 | 1.920x | 3,689.2 -> 1,800.8 | 2.049x |
| 262K | random | 26,336.4 -> 2,457.0 | 10.719x | 26,563.2 -> 2,455.5 | 10.818x |

Isolated gates PASS: rel-L2 3.73e-4-3.86e-4 normal, 1.22e-3/1.34e-3 40x
outlier, deterministic repeats, f16 control exact/finite, non-finite query
heads zeroed.

### Same-binary production-profile A/B (2x B580 TP=2)

AOT G21 same binary; production profile XeBit3 + int8 PLE, TP=2, ctx 262144,
q8_0 balanced, MTP4 adaptive (tau 0.9, cum 0.10, decay 0.95), cvec layers
1 39; env differs only by `B70_QSA_ATTN_XMX_INT8=0/1`. `tools/mtp-depth-audit`
greedy (agent/needle) and sampled (agent, T=1.0, top_p 0.95, top_k 20,
seed 12345); feed time is TTFT prefill.

| cell | greedy prefill ms 0 -> 1 | prefill delta | prefill tok/s 0 -> 1 | decode tok/s 0 -> 1 |
|---|---:|---:|---:|---:|
| agent 4K | 849.72 -> 807.05 | +5.0% | 4,740.4 -> 4,991.0 | 179.5 -> 202.9 |
| agent 60K | 14,344.97 -> 11,513.26 | +19.7% | 4,184.8 -> 5,214.1 | 176.8 -> 182.0 |
| agent 262K | 70,804.32 -> 54,502.07 | +23.0% | 3,686.9 -> 4,789.6 | 159.3 -> 156.6 |
| needle 60K | 14,358.40 -> 11,560.65 | +19.5% | 4,194.3 -> 5,209.3 | 147.4 -> 171.8 |
| needle 262K | 69,239.04 -> 54,222.98 | +21.7% | 3,772.7 -> 4,817.5 | 132.0 -> 132.7 |

Reversed-order greedy agent: 60K 14,339.48 -> 11,491.24 ms (+19.9%), 262K
70,850.89 -> 54,504.63 ms (+23.1%). Sampled agent prefill: 4K 846.36 -> 808.16
ms (+4.5%), 60K 14,358.52 -> 11,612.87 (+19.1%), 262K 70,734.64 -> 54,489.84
(+23.0%); sampled decode tok/s 145.8 -> 159.8 / 143.9 -> 142.2 / 127.1 ->
140.7 (mixed acceptance-driven). Per-step decode ms at 262K greedy: 14.41 ->
13.63 (first), 13.67 -> 13.27 (reversed); decode kernels are untouched.
Needle 60K/262K `quality_match_pct=100.0` both arms (md5 `8b20349478` both at
60K/262K); verbatim 60K 14,371.28 -> 11,528.00 ms (+19.7%), match 51.2% both,
identical md5 `780091acb3`.

### Quality / determinism / vision

- Strict JSON (`tools/json-schema-gate`): PASS both arms, 3/3 tool schemas
  complete with identical JSON text, unmasked 3/3 md5 identical, constrained
  ratio 1.05x/1.06x.
- Sparse PPL/KL (public `docs/qsa-decode-pipeline.md` corpus, prefill 4,096,
  512 scored rows, q8_0 balanced, MTP0): PPL 5.8173 -> 5.7870, NLL delta
  -0.005211, point -0.5197%, upper95 +0.3712%, mean KL 0.003649, max KL
  0.214767, top-1 492/512 (96.094%).
- Agent-quality fixtures (math/code/tool JSON) pass identically; vision
  fixture (64x64 solid red, native mmproj-F16) answers `red` in both arms
  (0.032/0.033 s encode).
- q8_0 determinism: flag 1 repeat 4K agent greedy md5 `e6bc386883`, steps=18,
  accept 18/26 identical. Lossless f16 control md5 `c40c5b66ef` identical for
  flag 0/1 (lossless/f16 excluded by mode/KV/tree guards).

**Verdict: retained as default-off opt-in `B70_QSA_ATTN_XMX_INT8=1`.** It
clears the isolated kernel/occupancy gates, repeatable +19.5-23.1%
prefill/TTFT at 60K/262K and +4.5-5.5% at 4K, and JSON/needle/PPL/agent/
vision/determinism/lossless gates. No production default, config, unit,
snapshot, protocol or dist change.

## Exact sketch-screened output head — memory-bounded probe (#185, clean negative, 2026-12-24)

Part of epic #101 (H2). Full audit, attach points and tradeoff:
[launch-overhead.md](launch-overhead.md#exact-sketch-screened-output-head--memory-audit-clean-negative-185-2026-12-24).
Host reference and exactness suite: `shared/lm_head_screen.hpp` and
`b70-engine/tests/lm_head_screen_cpu_test.cpp` (static CI).

| 2-bit sketch (Qwen4 vocab 248,320, hidden 2048, TP=2) | rows/rank | bytes/rank | MiB/rank | fits 58 MiB/card? |
|---|---:|---:|---:|---|
| full target `lm_head` | 124,160 | 71,520,384 | **68.207** | no: over by 10.21 MiB |
| 80K MTP draft shortlist | 40,960 | 23,597,184 | **22.504** | yes: 35.5 MiB margin |

- Target `lm_head` is Q8_0_P planar, 2,176 B/row = 257.66 MiB/rank; the 2-bit
  sketch (68.21 MiB/rank) is below head storage but above the 58 MiB/card
  production headroom at 262144. The fitting 80K shortlist-only sketch can save
  at most 47.4% of the draft-head read, and the entire `mtp_lm_head` bucket is
  0.541 ms/step (~3.5% of the 15.5 ms continuation step), so its optimistic
  ceiling is ~1.7% decode before screen overhead, below the 2% keep gate.
- A 1-bit full-target sketch (320 B/row, 37.90 MiB/rank) is the concrete memory
  tradeoff, but widens the error bound from `[-s/3, s/3]` to `[-s, s]` (9x
  variance, 3x larger slack) and is not the upstream 2-bit format.
- CPU suite: 384 screens / 235 exact screen decisions / 149 fail-closed
  fallbacks / 48,305 kept rows; bound covered every finite logit; greedy and
  top-k ids and logits bit-exact on random/near-tie/masked/penalized/TP-merge/
  overflow/NaN/Inf cases. Host scalar microbench (4096 rows x 2048): ~15.5 ms
  screen vs ~0.11 ms full-row argmax, 1/4096 kept on peaked/flat inputs (CPU
  only, not a GPU timing claim).

**Verdict: clean negative; no engine variant, flag, default, config, unit,
snapshot, protocol or dist change shipped. No GPU window was opened because
the target-head memory gate failed before the isolated B580 stage. Host CPU
suite, Go `tools` tests `-race` + `vet` and `git diff --check` pass; production
remains untouched and healthy.**

## Tiled multi-row GDN conv1d prefill probe (#187, clean negative, 2026-12-26)

Part of epic #101 (H3). Baseline public main `14adeaa`, AOT G21
(`intel_gpu_bmg_g21`), 2x Arc B580 TP=2, Qwen4-35B-A3B XeBit3 + int8 PLE,
production profile (`ctx 262144`, `q8_0`, `balanced`, MTP4 adaptive, cvec
layers 1 39), production `B70_*` environment. No production kernel, flag,
default, config, unit, snapshot, protocol or dist change; no flag shipped.
Full probe harness:
`b70-engine/tests/gdn_conv1d_tiled_probe_gpu_test.cpp`.

### Inventory: Wave-26I components against public production TP=2

| Wave-26I component | public production TP=2 weights / rank-local geometry | public prefill path | existing public fusion? | one-component headroom bound |
|---|---|---|---|---|
| `gdn_conv1d` tiled multi-row | FP32 `ssm_conv1d` `[4096, 4]`; `d_qkvz` `[M, 6144]`; `S=128`, `H_k=8`, `H_v=16` (heads `8+8+16=32`, `qk=1024`, `v=2048`, `conv=4096`) | `Conv1dSiluL2NormSplitPrefillKernel<128>` + separate conv-state tail at `M>=16`, non-ring, non-snapshot | no: `B70_GDN_FUSED` is decode/verify only (`try_gdn_fused_rank` rejects `M>=16`); no prefill tiling | public 4K profile `gdn_conv1d` `8.37 ms/step`; a 1.33x kernel saves `~2.1 ms/step` = `0.4-0.5%` of prefill wall at 4K/60K |
| `moe_router` + `shexp_sig` | BF16 `w_router` `[256, 2048]` | `launch_gemm_normed_xmx` (M>=33) + `launch_moe_route` | `launch_fused_moe_router_topk_bf16_256` exists but is `B70_FUSED_ROUTER` default off and `M<=4`/verify only | lab delta `2.8 ms/step` = `~0.6%` wall |
| `shexp_down` + gate-add | XeBit4 `w_down_shexp` `[2048, sff]` (`E=2048`, `sff` 128/256/512), `w_gate_inp_shexp` `[2048]` | `launch_gemm_normed_xmx` (XeBit4) + `launch_add_sigmoid_gated_shexp` | `launch_xebit4_shexp_down_gate_add_esimd` exists but only `Md<=6` decode/verify (W8G `sff=512`) | lab delta `4.2 ms/step` = `~1.0%` wall |
| `gdn_beta_alpha` | Q8_0_P `w_ba` `[32, 2048]` (`2*hv_local` rows), `ssm_dt_bias`, `ssm_a` | `try_launch_gdn_beta_alpha_xmx_esimd` projection + `launch_gdn_beta_g_merged` | `B70_GDN_FUSION` exists default off after the agent-quality rollback (`docs/gdn-fusion.md`) | lab delta `1.5 ms/step` = `~0.3%` wall |

The lab's `+5.1-5.5%` at 4K/8K came from all four components together
(`-13.74 ms/step`, `-260 launches/step`); no single component has a >=2%
ceiling on public production TP=2. `gdn_conv1d` is format/weight-agnostic and
has the largest single bucket delta (`-3.75 ms/step` in the lab), so it was
the one component probed.

### Isolated one-B580 gate and microbenchmark

The candidate keeps the public per-channel arithmetic, expression order,
subgroup L2 reductions and separate conv-state tail, but tiles `R` consecutive
rows per 128-thread workgroup: `conv_w` is loaded once per tile and the three
causal taps stay in registers across rows (double-buffered `ssum` keeps one
barrier per Q/K row).

Gate: bit-identical (`0` mismatches, `0` ULP) for q/k/v and conv-state at
`M=64/2001/2039/2048/2051/4096`, plus zero/negative/saturated values;
candidate repeat bit-identical; all outputs finite; `R=2/4/8` all exact.
AOT G21 probe `.ze_info`: `11 images, 127 kernels, 0 spilling, 0 B` total
spill; tiled kernels are GRF=128, SIMD=16, SLM=0 B, private/spill/scratch 0 B
(tail helper SIMD=32, 0 B).

Full launcher (conv kernel + state tail), median of 5 interleaved runs,
`old_us -> new_us` (speedup):

| M | R=2 | R=4 | R=8 | R=16 |
|---:|---:|---:|---:|---:|
| 2048 | 288.2 -> 239.0 (1.206x) | 288.1 -> 218.2 (**1.320x**) | 288.3 -> 228.3 (1.263x) | 288.3 -> 233.3 (1.235x) |
| 4096 | 565.6 -> 463.7 (1.220x) | 565.4 -> 424.1 (**1.333x**) | 565.5 -> 454.0 (1.246x) | 565.6 -> 459.6 (1.231x) |

`R=4` clears the isolated `>=1.3x` gate with 0 spills/private/scratch and
exact parity at both required M values.

### Temporary opt-in and production-profile A/B (2x B580 TP=2)

A temporary default-off `B70_GDN_CONV1D_TILED=1` (balanced flat prefill only;
exact geometry, `M>=16`, not wide/tree/snapshot/DC/verify/decode, lossless
excluded) was wired for same-binary A/B. AOT G21 spill gate with the flag:
`19 images, 2,021 kernels (+2: tiled main + tail), 2 pre-existing Fa2
spills, 62,336 B, 0 new spills`; baseline `14adeaa` is `19 / 2,019 / 2 /
62,336 B` (includes the #183 INT8 QSA kernel).

Same binary, production profile, flag 0 -> 1; prefill ms (4K is mean of two
reps, rest one rep), `tools/mtp-depth-audit` deterministic agent/needle
prompts:

| cell | flag 0 prefill ms | flag 1 prefill ms | prefill delta | token md5 |
|---|---:|---:|---:|---|
| agent 4K greedy (4028 tok) | 796.61 | 789.88 | +0.84% | `62dd5ac8f0` both |
| agent 60K greedy (60031 tok) | 11,459.11 | 11,407.00 | +0.45% | `9b70fa92a8` both |
| agent 262K greedy (262056 tok) | 54,450.32 | 54,248.71 | +0.37% | `1922c19701` both |
| agent 4K sampled (T=1.0/top-p 0.95/top-k 20/seed 12345) | 797.10 | 794.64 | +0.31% | `b5e19eace6` both |
| agent 60K sampled | 11,465.03 | 11,413.77 | +0.45% | `04269fdc08` both |
| agent 262K sampled | 54,427.17 | 54,244.79 | +0.34% | `153946f246` both |
| needle 60K greedy (60223 tok) | 11,498.80 | 11,467.69 | +0.27% | `8b20349478` both |
| needle 261K greedy (261221 tok) | 54,056.63 | 53,933.00 | +0.23% | `8b20349478` both |

Every greedy and sampled arm produced identical token md5, generation length,
MTP step count and acceptance; decode kernels are outside the guard and the
decode wall/ITL spread is run-order noise (e.g. agent 4K greedy decode
`162.9/153.6` vs `154.1/153.6 ms` with identical md5 and steps). The
repeatable prefill/TTFT gain is only `+0.23-0.84%`, below the 2% keep gate.

### Quality / determinism / lossless gates

- Strict JSON (`tools/json-schema-gate`, flag 0/1): PASS both arms; 3/3 tool
  schemas complete with identical JSON text, unmasked md5 identical
  (`fe6181945d…`, `82a42839ce…`, `7aeb13a129…`), constrained ratio
  1.05x/1.06x.
- PPL (`--ppl-file docs/qsa-decode-pipeline.md --ppl-prefill 4096
  --ppl-tokens 128`, ctx 8192, q8_0 balanced, MTP0): both arms NLL
  `2.182362`, PPL `8.8672` (identical; prefill path included the candidate in
  flag 1).
- Needle 60K/261K `quality_match_pct=100.0` both arms with identical md5
  `8b20349478`; deterministic agent cells above are bit-identical, so
  agent-quality output is unchanged.
- Lossless f16 control (`--mode lossless --kv f16`, ctx 262144, 4K agent):
  token md5 `b43e7252f9` identical for flag 0 and flag 1 (guard excludes
  lossless).
- Isolated gate covers finite outputs, zero/negative/saturated values,
  deterministic repeat and exact conv-state; all production A/B outputs
  finite.

**Verdict: clean negative; the tiled multi-row `gdn_conv1d` kernel is
bit-exact (0-ULP) and 1.32-1.33x faster in isolation on B580, with identical
JSON/PPL/needle/agent/lossless outputs, but it covers only `0.23-0.84%` of the
full TP=2 prefill/TTFT and the other Wave-26I components individually have
`<1%` ceiling. No flag, engine variant, default, config, unit, snapshot,
protocol or dist change shipped; the temporary integration was removed. Only
the probe harness and this evidence are kept. Host CPU suite, Go `tools` tests
`-race` + `vet` and `git diff --check` pass; all GPU windows were off-peak and
production was restored healthy.**

## Single-launch BT=32 GDN prefill (`B70_GDN_PREFILL_BT32`, #189, opt-in)

Part of epic #101 (H4). Baseline public main `dcaf4e5`, AOT G21
(`intel_gpu_bmg_g21`), 2x Arc B580 TP=2. New opt-in
`B70_GDN_PREFILL_BT32=1` (default off) replaces the balanced flat-prefill GDN
recurrence with `b70::qwen4_gdn_fast::Kernel<32>`
(`shared/gdn_prefill_fast.hpp`): one work-group per v-head (32 XMX threads x
4 rows + 16 tile builders + 8 prep = 56 threads), BT=32 chunk, single-pass
FP16 XMX DPAS with FP32 state/accumulation/decay/beta/triangular inversion,
zero global scratch. Balanced flat prefill only: `M=32..4096`, no snapshots,
ring/DC-GDN, tree, wide, speed mode or MTP verify; lossless/f16, decode and
small/unsupported shapes stay on the unchanged paths. No production default,
config, unit, snapshot, protocol or dist change.

### Dispatch and geometry

Production balanced prefill with `B70_GDN_WY_XMX=1` runs the two-launch
`GdnWyPrepC64XmxKernel` + `GdnWyRecurC64XmxKernel` pair per layer (BF16 XMX,
256 GRF, global/L2 scratch); `B70_GDN_WY_XMX=0` runs the exact
`GdnPrefill128EsimdKernel` chunkwise kernel. TP=2 rank-local GDN geometry is
`S=128`, `H_k=8`, `H_v=16`, `hv_offset=0`, `hv_per_k=2` (HF grouped layout).

### CPU / AOT occupancy gate

- Probe AOT G21 `.ze_info`: candidate `Kernel<32>` GRF=128, SIMD=1, DPAS yes,
  SLM **121,856 B** (<=128 KiB), spill/private/scratch **0 B**. Production WY
  prep/recur are 256 GRF, SIMD=16, DPAS yes, 0 spills; exact ESIMD prefill is
  128 GRF, SIMD=1, SLM 19,456 B, 0 spills.
- Full-engine AOT spill gate (G21): baseline `dcaf4e5` is **19 images / 2,019
  kernels / 2 pre-existing Fa2 spills / 62,336 B**; with the default-off
  opt-in wired it is **19 images / 2,020 kernels (+1 candidate) / the same 2
  pre-existing Fa2 spills / 62,336 B**, 0 new spills. `scripts/verify-aot.sh`
  PASS.

### Isolated one-B580 gate and microbenchmark

Harness: `b70-engine/tests/gdn_prefill_bt32_probe_gpu_test.cpp` (AOT G21).
Accuracy vs the FP32 sequential GDN reference, deterministic repeats, finite
outputs and exact GDN control unchanged before/after candidate (all 4 M
values PASS):

| M | cand-vs-seq out / state rel-L2 | prod WY vs seq out / state | exact-vs-seq out / state | repeat | exact control |
|---:|---|---|---|---|---|
| 512 | 4.486e-4 / 3.534e-4 | 4.846e-3 / 4.606e-3 | 2.499e-6 / 2.812e-6 | bit-identical | bit-identical |
| 1024 | 4.551e-4 / 3.523e-4 | 4.950e-3 / 4.614e-3 | 2.738e-6 / 2.938e-6 | bit-identical | bit-identical |
| 1839 | 4.589e-4 / 3.492e-4 | 5.004e-3 / 4.576e-3 | 2.805e-6 / 2.859e-6 | bit-identical | bit-identical |
| 2048 | 4.586e-4 / 3.531e-4 | 5.004e-3 / 4.603e-3 | 2.828e-6 / 2.879e-6 | bit-identical | bit-identical |

Isolated median us/call (7 interleaved reps, 4 calls each; production WY XMX
prep+recur vs one-launch candidate, exact ESIMD for reference):

| M | WY us | candidate us | gain | speedup | exact us |
|---:|---:|---:|---:|---:|---:|
| 512 | 160.3 | 56.0 | +65.08% | 2.864x | 200.3 |
| 1024 | 336.5 | 108.4 | +67.78% | 3.103x | 395.9 |
| 1839 | 569.3 | 201.9 | +64.53% | 2.819x | 706.6 |
| 2048 | 646.7 | 236.4 | +63.44% | 2.736x | 784.3 |

All isolated gates PASS (>=10% gain vs production WY, 0 spills, accuracy
bound, finite/deterministic repeat, exact lossless control unchanged).

### Same-binary production-profile A/B (2x B580 TP=2)

AOT G21 same binary; production profile XeBit3 + int8 PLE, TP=2, ctx 262144,
q8_0 balanced, MTP4 adaptive (tau 0.9, cum 0.10, decay 0.95), cvec layers
1 39; env differs only by `B70_GDN_PREFILL_BT32=0/1`. Prompt classes from
`tools/mtp-depth-audit` (agent/needle); prefill is feed/TTFT time, 4K mean of
two reps, 60K/260K (262K tier, ctx 262144) one rep.

Greedy:

| cell | prompt tok | prefill 0 -> 1 ms | prefill delta | prefill tok/s 0 -> 1 | decode tok/s 0 -> 1 | token md5 0 / 1 |
|---|---:|---:|---:|---:|---:|---|
| agent 4K | 4,028 | 794.96 -> 757.16 | +4.76% | 5,066.9 -> 5,320.0 | 212.67/212.92 -> 208.19/217.53 | `e6bc386883` / `7b6c451228` |
| agent 60K | 60,031 | 11,460.57 -> 10,899.71 | +4.89% | 5,238.1 -> 5,507.6 | 198.69 -> 200.44 | `9ea21b1bf7` / `4b6773568e` |
| agent 260K | 260,046 | 54,015.92 -> 51,561.75 | +4.54% | 4,814.3 -> 5,043.4 | 164.06 -> 157.23 | `bd46242b46` / `0e5dcab044` |
| needle 4K | 4,055 | 792.57 -> 754.32 | +4.83% | 5,117.0 -> 5,376.0 | 183.49/183.44 -> 183.40/183.99 | `8b20349478` both |
| needle 60K | 60,223 | 11,488.82 -> 10,907.77 | +5.06% | 5,241.9 -> 5,521.1 | 172.60 -> 172.60 | `8b20349478` both |
| needle 260K | 260,206 | 53,783.02 -> 51,348.36 | +4.53% | 4,838.1 -> 5,067.5 | 132.45 -> 132.38 | `8b20349478` both |

Reversed-order greedy agent (arm 1 first, then arm 0): 4K 793.64 -> 764.76 ms
(**+3.64%**), 60K 11,446.75 -> 10,961.70 ms (**+4.24%**), 260K 53,931.34 ->
51,618.46 ms (**+4.29%**). Candidate flag 1 greedy agent md5 is identical
across independent processes/orders (`7b6c451228`, `4b6773568e`, `0e5dcab044`);
flag 0 likewise. Decode kernels are untouched; needle cells have identical
token streams, steps and ITL (`5.45/5.794/7.55 ms` both arms). Agent decode
tok/s differences follow changed token streams/adaptive MTP depth; per-step
decode wall at 260K is 13.50 vs 13.57 ms (+0.5%), no kernel regression.

Sampled (T=1.0, top_p=0.95, top_k=20, seed 12345):

| cell | prefill 0 -> 1 ms | prefill delta | prefill tok/s 0 -> 1 | decode tok/s 0 -> 1 | token md5 0 / 1 |
|---|---:|---:|---:|---:|---|
| agent 4K | 796.82 -> 763.41 | +4.19% | 5,055.1 -> 5,276.3 | 173.55/174.91 -> 156.02/164.27 | `a618db0661` / `eedfaca833` |
| agent 60K | 11,449.71 -> 10,873.44 | +5.03% | 5,243.0 -> 5,520.9 | 160.14 -> 158.24 | `8bff423092` / `432313bd09` |
| agent 260K | 53,897.34 -> 51,573.25 | +4.31% | 4,824.8 -> 5,042.3 | 135.44 -> 115.29 | `2752fb3a79` / `c2f862bee1` |
| needle 4K | 795.73 -> 753.85 | +5.26% | 5,096.0 -> 5,379.0 | 161.84/162.15 -> 169.10/169.35 | `0d18927c85` / `8b20349478` |
| needle 60K | 11,485.71 -> 10,923.72 | +4.89% | 5,243.3 -> 5,513.1 | 159.01 -> 159.49 | `8b20349478` both |
| needle 260K | 53,716.81 -> 51,402.19 | +4.31% | 4,844.0 -> 5,062.2 | 124.80 -> 124.46 | `8b20349478` both |

Needle `quality_match_pct=100.0` in both arms at 4K/60K/260K; sampled flag 1
4K repeat md5 identical (`eedfaca833`). Sampled agent decode tok/s is
acceptance-driven on different token streams; needle 60K/260K ITL is
unchanged (`6.289 -> 6.270`, `8.012 -> 8.035 ms`).

### Quality / determinism / lossless gates

- **Strict JSON** (`tools/json-schema-gate`, same binary, flag 0/1): PASS both
  arms; 3/3 tool schemas complete with identical JSON text, unmasked 3/3 md5
  identical (`fe6181945d…`, `82a42839ce…`, `7aeb13a129…`), constrained ratio
  1.06x in both arms.
- **PPL/KL** (`--ppl-file docs/qsa-decode-pipeline.md --ppl-prefill 4096
  --ppl-tokens 512`, ctx 8192, q8_0 balanced, MTP0): NLL 1.756892 -> 1.752325,
  PPL 5.7944 -> 5.7680; PPL point **-0.4556%**, upper95 +0.5478%; mean KL
  0.004917, max KL 0.081983, top-1 487/512 (95.117%).
- **Agent-quality fixtures** (deterministic math, Go-code, tool-JSON prompts,
  greedy): math returned `391` in both arms; Go-code and tool-JSON prompts
  produced identical token streams and valid code/JSON in both arms.
- **Lossless f16 control** (`--mode lossless --kv f16`, ctx 262144, 4K agent,
  MTP4 adaptive): token md5 `0a4abfc69e` identical for flag 0 and flag 1 (guard
  excludes lossless/f16); finite outputs.
- **Determinism**: repeated flag 1 greedy agent cells are bit-identical across
  independent processes/orders (`7b6c451228`, `4b6773568e`, `0e5dcab044`);
  sampled 4K flag 1 repeat is identical; isolated candidate repeat is
  bit-identical.

**Verdict: retained as default-off opt-in `B70_GDN_PREFILL_BT32=1`.** It clears
the CPU/AOT occupancy gate (128 GRF, 121,856 B SLM, 0 spill/private/scratch,
0 new spills), isolated B580 gain gate (2.74-3.10x vs production WY XMX,
rel-L2 3.5-4.6e-4 vs FP32 sequential), repeatable production prefill/TTFT gate
(+4.19-5.26% both modes, reversed +3.64-4.29%, all >=2%), and JSON/needle/PPL/
agent/determinism/lossless gates with no decode kernel regression. No
production default, config, unit, snapshot, protocol or dist change.

## INT8 Xn / FP32-residual HC prefill chain probe — clean negative (#191)

Part of epic #101 (H5). Public main `d76f023`, AOT G21 (`intel_gpu_bmg_g21`),
2x Arc B580 TP=2. Probe of a public b70-optimization-lab Wave-26O-style HC
prefill chain that keeps the FP32 residual `res_hc` and quantizes normalized
`Xn` and `SiLU(lo)` to signed int8 with per-group scales, consuming exact
Q8_0_P weights in INT8 XMX DPAS. A temporary default-off
`B70_HC_INT8_PREFILL` balanced flat-prefill switch (over production
`B70_HC_TRAFFIC=1`) was evaluated and removed; no flag, kernel or production
default/config/unit/dist/snapshot/protocol change ships. Probe artifacts:
`shared/hc_int8_prefill.hpp` and
`b70-engine/tests/hc_int8_prefill_probe_gpu_test.cpp`.

### CPU quality risk and headroom

Host synthetic rows (`hc=4`, `E=2048`, `hc_lr=256`, Q8_0_P-style weights,
rel-L2 vs current FP32 Xn):

| rows | FP16 Xn cur / lo | INT8 Xn cur (worst row) / lo | NaN/Inf presence |
|---|---:|---:|---|
| normal | 0.0275 % / 0.0203 % | 1.0247 % (1.1067 %) / 0.7397 % | matched |
| lognormal | 0.0216 % / 0.0205 % | 1.3030 % (1.9404 %) / 1.4058 % | matched |
| 40x outliers | 0.0293 % / 0.0215 % | 1.1690 % (1.7411 %) / 0.9949 % | matched |
| zero / +-Inf / NaN | worst finite row 0.0331 % | worst finite row 1.2154 % | matched row-for-row |

INT8 Xn error is ~30-60x the existing FP16 P-plane error and ~20-45x the
near-lossless rel-L2 of accepted opt-ins (GDN BT=32 3.5-4.6e-4; QSA INT8
sparse prefill 1.8e-4-4.8e-4); the previous public FP16-residual HC variant
failed agent quality (greedy agreement 3 %, needle 60K 0/3).

Headroom audit on current `B70_HC_TRAFFIC=1`: HC is 98.75 / 386.95 ms/step =
25.5 % of `gpu_busy` at 4K and 99.76 / 436.06 = 22.9 % at 60K. The #133 byte
ledger at 60K pays `hc_combine_p_write` 2,573 MB/step, `hc_down_act_read`
2,639 MB/step, `hc_up_residual_read` 5,146 MB/step, and
`hc_up_p_lo_read`/`hc_down_p_lo_write` 82 MB/step each; INT8 layouts cut
~6.5 GB of ~28.6 GB activation/residual logical HC bytes (~23 %), a ~5-6 %
prefill ceiling with weight read/unpack (~42.6 GB/step) unchanged.

### AOT G21 occupancy

Prototype kernels compiled AOT for `intel_gpu_bmg_g21`: `HcNormInt8Base`
GRF=128 SIMD=16 DPAS=no SLM=0; `HcDownInjectInt8Kernel` (4 instantiations)
GRF=128 SIMD=1 DPAS=yes SLM=13,312 / 33,792 / 51,200 / 101,376 B;
`HcUpPreMeanInt8Kernel<true>` GRF=128 SIMD=1 DPAS=yes SLM=4,096 B; all
spill/private/scratch 0 B. Standalone probe spill-gate: 18 images, 1,751
kernels, 0 spilling, 0 B. Temporary full-engine wiring: 19 images, 2,027
kernels (+7 prototype kernels), same 2 pre-existing Fa2 spills, 62,336 B,
0 new spills; reverted tree baseline unchanged (19 / 2,020 / 2 / 62,336 B).

### Isolated B580 gate (M=2,048)

Probe: current `B70_HC_TRAFFIC=1` chain (combine + FP16 P down + FP32-recompute
FWHT up) vs INT8 chain, Q8_0_P weights, 3 warmups + 20 reps, median
(min..max):

| arm | ms/mix | accuracy vs current |
|---|---:|---|
| current `B70_HC_TRAFFIC=1` | 1.0327 (1.0213..1.0790) | reference |
| INT8 Xn / INT8 SiLU(lo) | **0.7805** (0.7768..0.7895) | cur rel-L2 1.0723 % (worst row 1.4348 %), inject 0.8338 %, P_rot 2.2539 % |

Isolated gain **+24.42 %** (1.323x; repeat probe 1.0349 -> 0.7772 ms,
**+24.90 %**), finite outputs, repeat bit-identical; accuracy fails the
<= 5e-4 near-lossless gate by ~21-45x.

### Same-binary production-profile A/B

2x B580 TP=2, XeBit3 + int8 PLE, ctx 262144, q8_0 balanced, MTP4 adaptive,
cvec layers 1 39, greedy; env differs only by the temporary switch
(`B70_HC_TRAFFIC=1` and the rest of production flags unchanged).

| cell | prompt tok | feed ms 0 -> 1 | prefill delta | token md5 0 / 1 | needle match |
|---|---:|---:|---:|---|---:|
| agent 4K | 4,028 | 797.03 -> 760.02 | **+4.64 %** | `e6bc386883` / `61951759ae` | — |
| needle 4K | 4,055 | 794.34 -> 755.55 | **+4.88 %** | `8b20349478` both | 100 % both |
| agent 60K | 60,031 | 11,480.77 -> 10,877.36 | **+5.26 %** | `44c0395e61` / `9673d4650d` | — |
| needle 60K | 60,223 | 11,504.86 -> 10,924.50 | **+5.04 %** | `8b20349478` both | 100 % both |
| agent 260K | 260,046 | 54,027.59 -> 51,523.38 | **+4.64 %** | `bd46242b46` / `230f893752` | — |
| needle 260K | 260,206 | 53,846.99 -> 51,239.05 | **+4.84 %** | `8b20349478` both | 100 % both |

Decode kernels are untouched; needle token streams are identical; agent
decode differences follow changed token streams/adaptive MTP acceptance.

Quality gates:

- **PPL/KL** (`--ppl-file docs/qsa-decode-pipeline.md --ppl-prefill 4096
  --ppl-tokens 512`, ctx 8192, q8_0 balanced, MTP0): NLL 1.755620 -> 1.762731,
  PPL 5.7870 -> 5.8283, **point +0.7137 %, upper95 +2.0098 %**, mean KL
  0.008339, max KL 0.133545, top-1 474/512 (92.578 %). Fails the near-lossless
  gate used by #183/#189 (upper95 +0.37/+0.55 %, mean KL 0.00365/0.00492,
  top-1 96.1/95.1 %).
- **Agent / needle / JSON**: 2,751-2,764-token context prompts answer math
  `**391**` and the same valid JSON object in both arms; the Go-code answer is
  semantically equivalent but token-divergent (`len(key) == 0` vs `key == ""`).
  Needle 4K/60K/260K is 100 % with identical md5. Short-prompt strict JSON
  gate passes both arms but is below the 192-row switch threshold, so it does
  not exercise the INT8 path; long-prompt unconstrained JSON is identical and
  valid.

**Verdict: clean negative; temporary wiring removed.** The chain clears
finite/determinism, AOT occupancy (0 new spills), and isolated speed
(+24.42 % chain) plus production prefill feed (+4.64-5.26 %), but its ~1 % HC
activation error fails the near-lossless PPL/KL and greedy-parity/
agent-quality gate. Wave-26S/26X were not attempted; no production defaults,
config, unit, container, dist, snapshot or protocol changed.

## Dense XeBit4 int8 XMX prefill probe — clean negative (#182)

Part of epic #101 (H5). Baseline public main `489e915`, AOT G21
(`intel_gpu_bmg_g21`), 2x Arc B580 TP=2. Isolated probe and temporary
default-off `B70_DENSE_INT8_PREFILL` balanced flat-prefill wiring (removed
before merge) for a dense XeBit4 W8A8 prefill GEMM: per-row int8 quantisation of
the already FWHT-128-rotated FP16 `P_rot` plane plus an INT8 DPAS kernel with
exact int8 VNNI weight unpack `(q - 8) * (u + 1) in [-128, 112]`.

Inventory and headroom on production `Qwen4-35B-A3B-XeBit3`: dense GDN/QSA
projections are 4-bit XeBit4 and there is no dense int8/W3A8 prefill path. The
production profile (#182 cycle 4) put the dense GDN/QSA projection buckets at
41.465 ms/step (4K) and 40.534 ms/step (60K), 10.95 % / 11.16 % of the
unprofiled balanced prefill wall. Dense projection shapes used here: GDN
QKV+gate `N=6144, K=2048` (TP=2 rank-local), plus QSA QKV / gate-out and
GDN out `N=2048` or smaller.

### Probe artifacts and AOT occupancy

Probe artifacts (not wired into the engine):
`shared/xe2_xebit4_dense_int8.hpp` and
`b70-engine/tests/xebit4_dense_int8_probe_gpu_test.cpp`.

AOT G21 `.ze_info` on the standalone probe: `RotF16QuantKernel` and
`XeBit4DenseInt8XmxKernel` are GRF=128, SIMD=1, DPAS yes (GEMM), 4,096 B SLM on
the GEMM, 0 B spill/private/scratch. The standalone probe binary spill gate is
18 images / 1,736 kernels / 0 spilling. Temporary full-engine wiring gave
19 images / 2,022 kernels (+2) / the same 2 pre-existing Fa2 spills / 62,336 B /
0 new spills; `scripts/verify-aot.sh` PASS. Final tree has no wiring and the
baseline engine spill gate (19 / 2,020 / 2 / 62,336 B).

### Isolated one-B580 probe (GDN QKV+gate shape)

Exact FP16 XMX `launch_xebit4_gemm(reuse_rot=true)` vs quant + int8 DPAS,
8 rotating weight copies (cold-ish L2), batch 16, 10 interleaved reps, median
ms/call:

| M | exact gemm | int8 gemm | quant | cand total | gain gemm | gain with quant | rel-L2 vs exact | max_abs |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 64 | 0.0497 | 0.0344 | 0.0049 | 0.0395 | 30.67 % | 20.40 % | 0.836 % | 0.0990 |
| 128 | 0.0564 | 0.0399 | 0.0049 | 0.0455 | 29.27 % | 19.35 % | 0.823 % | 0.0965 |
| 512 | 0.1849 | 0.1227 | 0.0056 | 0.1337 | 33.66 % | 27.69 % | 0.828 % | 0.0999 |

All outputs finite and deterministic (repeat bit-identical); the isolated
>=10 % gate passes. The ~0.83 % rel-L2 is per-row activation int8 quantisation
error (~20-45x the near-lossless rel-L2 of accepted opt-ins).

### Same-binary production-profile A/B (2x B580 TP=2)

Production env: XeBit3 + int8 PLE, ctx 262144, q8_0 balanced, MTP4 adaptive,
cvec layers 1 39; temporary switch differed only by
`B70_DENSE_INT8_PREFILL=0/1` (GDN QKV+gate/out and QSA QKV/gate-out, balanced
flat prefill only). Prompt classes from `tools/mtp-depth-audit` (agent/needle),
4K reps=2, 60K reps=1, greedy; arm process order reversed in the second pass
(0/1 then 1/0). Feed ms means:

| cell | prompt tok | feed ms 0 -> 1 | prefill delta | token md5 0 / 1 | needle |
|---|---:|---:|---:|---|---:|
| agent 4K | 4,065 | 758.6 -> 763.2 | **-0.60 %** | `58256a731e` / `e07830b4e7` | — |
| needle 4K | 4,114 | 808.9 -> 787.8 | +2.60 % | `8b20349478` both | 100 % both |
| agent 60K | 60,059 | 10,909.1 -> 10,635.1 | **+2.51 %** | `1a5dc56df6` / `f3c95bf25a` | — |
| needle 60K | 60,438 | 10,955.5 -> 10,705.3 | +2.28 % | `8b20349478` both | 100 % both |

Pooled 4K gain is +1.05 % (agent regresses) and 60K is +2.40 %; the 4K >=2 %
gate is not met repeatably. Needle token streams are identical and decode
kernels are untouched; greedy agent streams diverge.

### Quality gates and verdict

PPL/KL (`docs/qsa-decode-pipeline.md`, prefill 4,096, 512 scored rows, ctx
8192, q8_0 balanced, MTP0): PPL 5.7680 -> 5.7756; PPL point **+0.1323 %**,
upper95 **+1.2117 %**, mean KL 0.006239, max KL 0.105588, top-1 481/512
(93.945 %). The upper95 exceeds the +1.0 % suggested gate, and mean KL/top-1
are worse than accepted #183/#189 (0.00365/0.00492, 96.1 %/95.1 %); greedy
agent streams change while needle stays 100 %. JSON/lossless/agent-quality GPU
gates were not run after the 4K performance and PPL/greedy gates failed; the
final tree has no production wiring, so lossless and output paths are
unchanged.

**Verdict: clean negative; temporary wiring removed.** Isolated dense int8
XMX prefill is fast (+20-28 % per projection including quant), but the full
dense GDN/QSA opt-in gives <2 % repeatable 4K gain and degrades PPL/KL
margin/greedy parity. No flag, engine kernel, production default, config, unit,
snapshot or dist change ships; only the standalone probe artifacts and this
evidence are kept. Recommendation: close/park #182; a future dense W8A8 attempt
needs a more accurate activation scheme (finer scales or higher-precision
activations) before a production A/B.

## Host AEB1 unchanged-write skip (xe-serve #688 transfer, 2027-01-01)

Host-only synthetic benchmark of `shared/base_snapshot.hpp` AEB1 writes; no
GPU window, no default/prod config change. x86_64 host, SSE4.2 CRC32C active,
medians of 5 runs. Snapshot payloads match the 4K q8_0 (120.0 MiB payload,
125.8 MB file) and 60K q8_0 (891.3 MiB payload, 934.6 MB file) shapes from the
base-snapshot measurements: `write` = atomic temp+fsync+rename+dir-fsync;
`skip header` = default `write_base_snapshot_aeb1_if_changed` (validates the
in-memory snapshot CRC, reads/validates the 512-byte header, exact size and
payload CRC metadata; no rewrite); `skip deep CRC` = opt-in
`Aeb1SkipPolicy{verify_payload_crc=true}` that also streams and CRCs the
existing file; `read` = `read_base_snapshot_aeb1` (read + payload CRC).
Reproduce with `g++ -std=c++20 -O2 -DB70_SHARED_HOST_ONLY -Ishared
b70-engine/tests/aeb1_skip_bench.cpp -o /tmp/aeb1_skip_bench` and
`/tmp/aeb1_skip_bench <scratch-dir>`.

| payload | storage | write ms | skip header ms | skip deep CRC ms | read ms |
|---|---|---:|---:|---:|---:|
| 120.0 MiB | host tmpfs | 50.86 | **8.81** | 32.43 | 69.35 |
| 891.3 MiB | host tmpfs | 392.63 | **65.23** | 222.39 | 487.03 |
| 120.0 MiB | host NVMe ext4 | 45.69 | **9.40** | 64.97 | 105.75 |
| 891.3 MiB | host NVMe ext4 | 319.89 | **69.53** | 428.23 | 698.73 |

Header identity skips the rewrite for **4.6–5.4×** lower latency in both
filesystems (most remaining time is the mandatory in-memory snapshot CRC32C
validation). Deep payload-CRC verification is slower than a rewrite on NVMe
(65.0 vs 45.7 ms at 120 MiB; 428.2 vs 319.9 ms at 891 MiB), so it stays an
opt-in repair policy: the default identity trusts the on-disk header/size/CRC
metadata like xe-serve #688's unchanged-entry check, and `read`/`BR` still
reject any corrupt payload whole (fail-closed). Engine opt-in
`B70_BASE_SKIP_UNCHANGED=1` (default off) routes `BP` through the helper; the
default write path is unchanged. This helper covers the AEB1 v1 full-base
container; the delta-edge AEB1 v2 sync/async writers are covered by the
next section. Semantics are covered by host CPU test
`test_base_snapshot_aeb1_unchanged_skip` (header/key/fingerprint/created_unix
identity, unchanged inode/mtime on skip, changed/corrupt/truncated/symlink
rewrite, invalid snapshot fail-closed).

## TP prefill QSA row-shard host staging profile + pinned-staging probe — clean negative

Part of epic #101 (cycle 4, prio:p1). Fresh profile-driven pass on public
`gh/main` `48edb4d` (v0.48.1 line) with the same-binary A/B on `b131802`
(which only adds the mixed XeBit MoE tier dispatch #217) plus the production
profile: 2× Arc B580, AOT G21, Qwen4-35B-A3B XeBit3 + int8 PLE, TP=2,
ctx 262144, `q8_0`, balanced, MTP4 adaptive (tau 0.9, cum 0.10, decay 0.95),
cvec layers `1 39`, production `B70_*` environment. No engine, default,
configuration, unit, snapshot, protocol or dist change is shipped.

### Fresh `B70_PROF=1` profile (4K / 60K / 262K)

`tools/mtp-depth-audit` deterministic `agent` prompts, one process per size;
the profile disables the BCS prefill pipeline and reports the TP allreduce
sync-pair buckets as profiler artifacts (see `launch-overhead.md`), so use
bucket times/launches and the unprofiled A/B below for wall time.

| metric | 4K | 60K | 262K |
|---|---:|---:|---:|
| prompt tokens | 4,028 | 60,031 | 262,056 |
| prefill steps (2048-token chunks) | 2 | 30 | 128 |
| profiled prefill wall ms/step | 819.425 | 773.024 | 809.623 |
| prefilled `gpu_busy` ms/step | 359.912 | 334.298 | 371.193 |
| launches/step | 6,015.5 | 6,058.4 | 6,168.6 |
| `qsa_idx_gather` host ms/step (calls/step) | — (<6144 blocks) | 43.458 (23.7) | 95.724 (36.3) |
| `qsa_idx_gather` us/call | — | 1,836.27 | 2,634.98 |
| `qsa_idx_topk` ms/step | 2.118 | 11.446 | 29.312 |
| `qsa_idx_score` ms/step | 0.797 | 4.540 | 14.947 |
| `qsa_attn` ms/step | 53.231 | 20.876 | 23.094 |
| `moe_gate_up` + `moe_down` + `moe_router` ms/step | 107.2 | 99.3 | 101.3 |
| `hc_up` + `hc_combine` + `hc_down_gemm` ms/step | 95.3 | 96.8 | 99.5 |
| `gdn_qkv_gate` + `gdn_conv1d` + `gdn_step` + `gdn_out` ms/step | 43.1 | 42.3 | 43.2 |

Decode at 4K/60K/262K remains dominated by MoE/HC/GDN/QSA indexer (262K
`qsa_indexer` 3.014, `qsa_attn` 1.058, `moe_gate_up` 1.265, `lm_head` 0.618
ms/step); the existing #178/#204 decode-indexer and #151 decode-attention
negatives already cover the bounded small-M paths, so no decode hypothesis
below the 2% bar was carried forward.

### Prototype: per-rank pinned host staging for the row-shard exchange

The only fresh non-overlapped prefill cost is the TP QSA row-shard host
staging (`h_qsa_top_blocks`, ordinary pageable `PageAlignedBuffer`): each
rank D2H-copies its owned sparse rows, both ranks barrier, each rank
H2D-copies the full sparse row set, then a second barrier. A temporary
default-off prototype (`B70_QSA_SHARD_PIN`) allocated per-rank pinned host
buffers (`sycl::malloc_host`), D2H-copied owned rows, copied each peer's
sparse slice into the local pinned buffer between barriers, and issued the
full sparse H2D without a blocking wait; allocation failure falls back to the
pageable buffer. The host-only exchange-plan test covers exact own/peer
slice coverage on TP=1/2/4, odd `M` and clipped `first_sparse`.

Same-binary production-profile A/B (greedy adaptive4, 64 generated tokens,
`tools/mtp-depth-audit`, medians of two interleaved forward/reverse runs;
4K control is one run per arm because the shard threshold is inactive):

| cell | arm 0 prefill ms (runs) | arm 1 prefill ms (runs) | delta | token md5 both |
|---|---:|---:|---:|---|
| agent 4K | 759.46 | 754.71 | −0.6% (noise, path inactive) | `b06c146aa5` |
| agent 60K | 10,884.49 / 10,921.40 (median 10,902.95) | 10,757.46 / 10,842.77 (median 10,800.12) | **+0.94%** | `48dd83cb58` |
| agent 262K | 52,175.30 / 52,136.75 (median 52,156.03) | 51,222.21 / 51,134.54 (median 51,178.38) | **+1.87%** | `4c0b1a467a` |

All cells produced bit-identical token md5 and acceptance between arms;
decode/ITL is unchanged (kernels untouched); AOT G21 spill gate stays 19
images / 2,020 kernels / 2 pre-existing Fa2 spills / 62,336 B (0 new spills),
`scripts/verify-aot.sh` PASS, host CPU suite and Go `tools` `go test -race`
+ `vet` PASS. The gain is ~3.4 ms/step at 60K and ~7.6 ms/step at 262K —
the isolated transport portion of the `qsa_idx_gather` bucket; the rest of
that host bucket is blocked wait for the preceding top-k kernel and the peer
barrier, which a host-memory backing change cannot remove.

**Verdict: clean negative; no flag shipped.** The pinned prototype is
bit-exact and removes ~1–2% of prefill/TTFT (262K 1.87%, 60K 0.94%), below
the ≥2% production A/B keep gate at both sizes, so the temporary flag and
wiring were removed. Reopen only if a bounded shared pinned double-buffered
exchange (removing the peer CPU copy and second barrier), row-shard attention,
or a changed QSA/indexer schedule clears ≥2% prefill/TTFT at both 60K and
262K with identical md5, 0 new spills and the full host/CI gate; do not retry
the host-backing-only change alone.

## Host AEB1 v2 delta unchanged-write skip (2027-01-02)

Host-only synthetic benchmark of the AEB1 v2 delta-edge unchanged-write skip
in `shared/base_snapshot.hpp`; no GPU window, no default/prod config change.
x86_64 host, SSE4.2 CRC32C active, tempspace tmpfs, medians of 5 runs
(`b70-engine/tests/aeb1_skip_bench.cpp`, which now also prints the delta
line). The delta payload matches a representative production session-tree
edge shape: 24,056 delta tokens (`from=8499`, `to=32555`), 66,552,832 B full
running state and delta KV for 414,595,552 B total RAM payload (~395.4 MiB /
414.6 MB), file ~414.6 MB + 432 B container overhead. `write` = atomic
temp+fsync+rename+dir-fsync; `skip header` = default
`write_delta_snapshot_aeb1_if_changed` (validates the in-memory snapshot
CRC32C and the existing 512-byte AEB1/DSN1 header identity, exact size and
payload CRC metadata; no rewrite); `skip deep CRC` = opt-in
`Aeb1SkipPolicy{verify_payload_crc=true}` (streams and CRCs the existing
payload); `read` = `read_delta_snapshot_aeb1` (read + payload CRC). Reproduce
with `g++ -std=c++20 -O2 -DB70_SHARED_HOST_ONLY -Ishared
b70-engine/tests/aeb1_skip_bench.cpp -o /tmp/aeb1_skip_bench` and
`/tmp/aeb1_skip_bench <scratch-dir>`.

| payload | write ms | skip header ms | skip deep CRC ms | read ms |
|---|---:|---:|---:|---:|
| 395.4 MiB delta edge (414,595,552 B) | 186.60 | **31.07** | 104.80 | 266.53 |

Header identity skips the delta rewrite for **6.0×** lower latency (most
remaining time is the mandatory in-memory snapshot CRC32C validation), with
`match_header` 30.45 ms. Deep payload-CRC verification is slower than a write
on this payload, so it stays an opt-in repair policy; `read`/`DR` still
rejects corrupt payloads whole (fail-closed). Engine opt-in
`B70_BASE_SKIP_UNCHANGED=1` (default off) routes sync `DP` and async `DPA`
through the same helper; the async default writer emits `@@DWRITTEN` with
the normal delta RAM bytes on a skip, and the default write path is
unchanged. Semantics are covered by host CPU test
`test_delta_snapshot_aeb1_unchanged_skip` (missing/unchanged inode/mtime,
`created_unix` provenance, changed payload/key/fingerprint/parent/from-to
rewrite, corrupt/truncated/trailing/symlink rewrite, v1/delta cross-kind
rejection, deep payload-CRC repair, invalid snapshot fail-closed, opt-in
async writer skip).

## Delta-edge synchronous capture fast path (#220, 2027-01-02)

Part of epic #101. Profile of sync `DS` on a production-like 414.6 MB q8_0
edge (24,056 tokens, TP=2, ctx 262144, prod env): baseline `DS` median 239.2 ms
= alloc/page-faults ~130 ms + D2H copies 79.8 ms (rank0 ~30 + rank1 ~50,
sequential) + payload CRC32C 29.1 ms + bookkeeping 0.23 ms. Opt-in
`B70_DELTA_SAVE_FAST=1` (default off) adds lazy/THP-zero-skip host payload
allocation, concurrent per-rank capture and deterministic 4-thread CRC32C
combine; `B70_DELTA_PROFILE=1` prints the breakdown. Fast median 198.5 ms
(-17 %; THP mostly unavailable on the test host), all 4 fast reps beat all
baseline reps; on a 522.3 MB edge with THP available the same path measured
80.7-81.8 ms vs baseline median 303.8 ms (-73 %), with a THP-fallback rep at
244.1 ms (-20 %). Payload SHA-256 was identical across all arms; full details,
gates and limitations are in [serve-delta-snapshots.md](serve-delta-snapshots.md).

## Delta-edge restore / AEB1 disk load fast path (#233, 2027-01-02)

Part of epic #101. Profile of the remaining session-switch/restart path on
the same production-like 414.6 MB q8_0 delta edge (8,499 -> 32,555 tokens,
TP=2, ctx 262144, prod env, AOT G21). Baseline `DL` restore median **80.26 ms**
= payload CRC validation ~30.0 ms + per-layer H2D/VMM-bounce copies ~50.3 ms
(92 segments/rank, sequential ranks). Baseline AEB1 v2 `DR` disk load median
**240.31 ms** = zeroed host allocation + O_DIRECT read/CRC ~210 ms + duplicate
full payload CRC validation ~30 ms. Opt-in `B70_DELTA_RESTORE_FAST=1`
(default off) adds deterministic 4-thread pre-write payload CRC validation,
reuses the #121 bounded coalesced staging/scatter plan for delta segments
with TP rank overlap, lazy/THP host allocation for the fully overwritten DR
payload buffers, and skips the duplicate DR payload CRC pass. Results (5 reps
per arm, `B70_DELTA_PROFILE=1`):

| item | baseline median ms | fast median ms | delta |
|---|---:|---:|---:|
| `DL` RAM edge restore | 80.26 | **41.12** | **-48.8 %** |
| `DR` AEB1 v2 disk load | 240.31 | **90.15** (first rep 181.61) | **-62.5 %** |
| `DR` then `DL` | 80.44 | 40.59 | -49.6 % |

Fast `DL` breakdown: CRC 9.4 ms (parallel) + copy 31.5 ms; byte counts
identical (414,595,120 B payload). Host-only bench
`b70-engine/tests/delta_restore_bench.cpp` on the same 395.4 MiB edge: 272.8
-> 113.6 ms (-58 %); sequential CRC 35.2 vs parallel 12.1 ms. Gates: host
CPU O0/O2/O3 PASS incl. `test_delta_restore_helpers`; Go tools race/vet PASS;
AOT G21 build/verify PASS; spill-gate 19 images, 2020 kernels, 2 spilling,
62,336 B (0 new spills); `serve-determinism -delta-gate` with fast flag PASS
(14/14 cases, 24/24 greedy tokens); prod healthy after the window. Defaults/prod config unchanged; details and
limitations in [serve-delta-snapshots.md](serve-delta-snapshots.md).
