# Measured benches (2× Arc B580)

Natural / agent text only. An earlier repeating 766-token prompt pushed DFlash2
acceptance ~96% and overstated throughput by ~2× — those peaks are **not**
performance claims. Unmeasured cells say `not measured`.

Tables below are the historical greedy regime (UD-IQ4_XS, 2026-12-06/07); the live serving regime is faster — see Live serving regime.

Unless noted: Qwen4-35B-A3B, TP=2, AOT **v0.48.0** (kernels precompiled for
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

## Live serving regime (2026-12-31)

Serve: Qwen4-35B-A3B XeBit3, PLE ngram int8 row128, vision mmproj F16 (RAM),
cards 0,1, ctx 262144, kv q8_0, mode balanced, mtp 4 adaptive (tau 0.9,
depth-decay 0.95, tau-cum 0.1), ckpt-slots 4 (1536 MB), base-slots 8
(3072 MB, pin 4), cvec nht layers 1,39.

Decode anchors (README, XeBit3 on 2x B580, lossless): 127-130 tok/s MTP0,
167/215 MTP2, 78-106 MTP7; prefill 3476 tok/s @4K.

End-to-end observed from opencode sessions (output tokens / message duration):
arc/qwen3-30b-a3b n=17 mean 29.8 / p50 35.9 / max 47.6 tok/s; cloud contrast:
deepseek-flash n=1426 mean 57.1 / p50 41.7; deepseek-v4-flash n=516 mean 51.5 /
p50 44.3; mimo-v2.5-free n=58 mean 29.5 / p50 21.5. End-to-end includes
prefill/queue/tool time, hence below decode-only benches. Per-message timings
for the current model (qwen4-35b-a3b): pending.

Same-regime cross-check on B580 vs xe-serve: 59.2 tok/s (118.7K ctx) / 69.4
(shallow), see docs/xe-serve-review.md.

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
default write path is unchanged. Semantics are covered by host CPU test
`test_base_snapshot_aeb1_unchanged_skip` (header/key/fingerprint/created_unix
identity, unchanged inode/mtime on skip, changed/corrupt/truncated/symlink
rewrite, invalid snapshot fail-closed).
