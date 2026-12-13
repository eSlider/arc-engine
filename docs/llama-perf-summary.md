# Perf summary: Qwen4-35B-A3B IQ2_S on the Arc A770M

Final configuration: llama.cpp Vulkan (`build-iqmmq-coop` = IQ-MMQ patch +
coopmat on Alchemist), 256K context (`-ub 1024`), one slot,
KV `q8_0`, `-ub/-b 2048`, `-fa on`, `--spec-type ngram-simple --spec-draft-n-max 8`.
Every number below was taken with the serve stack stopped (see the operating
rule in `llama-sycl-dg2.md`).

## Result table

### Model level (`llama-bench`, 35B IQ2_S, `-p 512 -n 32 -r 3`)

| stage | pp512 t/s | change | tg32 t/s | change |
|---|---|---|---|---|
| stock Vulkan (`build-vk`) | 437.2 ± 1.7 | — | 29.78 ± 0.75 | — |
| + IQ1/IQ2 on the MMQ path | **624.6 ± 17.7** | **+42.9%** | 30.61 ± 0.08 | +2.8% (noise) |
| + coopmat on Alchemist dGPU (#32706) | **635.6–636.7** | +1.9% (A/B: 620.9 → 636.7, +2.5%) | 30.57–30.63 | noise |
| … same build, `-p 8192` | 552.2–553.8 | +1.6% (A/B: 544.1 → 552.2) | 30.3–30.4 | noise |

### Server level (128K ctx, 3 264-token prompt, warm)

| config | prefill t/s | decode, copy task | decode, prose |
|---|---|---|---|
| spec off | 620.8 | 30.09 | 30.10 |
| `ngram-simple` n=8 | 620.2 | **69.56** (2.31×, 263/277 drafts) | 30.04 (0 drafts, byte-identical output) |
| `ngram-simple`, 1 200-token rewrite | 469 | **66.3** (2.24×) | — |
| `ngram-simple`, JSON edit payload (partial matches) | 620 | 24.6–26.7 | — |
| `ngram-simple` + coopmat (current default) | 629–638 | 70.0–70.6 | 29.6–29.8 |

The JSON-edit regime is the one place where n-gram drafting costs: on a
`{old_string, new_string}` task only 24/96 drafts are accepted (25 %), and decode
drops from 30.2 (no spec) to 26.7 t/s, i.e. −11 %. Tuning does not separate the
two regimes — `--spec-ngram-simple-min-hits` 2 and 3 change nothing, `size-n` 16
is slightly worse on both (65.6 t/s on copies), and `--spec-draft-n-max` 2 or 4
generates the same drafts. Net for the agent mix it is still worth it: +130 % on
rewrites versus −11 % on edit payloads, and exactly neutral on prose.

**The penalty grows with depth.** The same edit-style task at a 22k-token
context (one slot, KV `q8_0`, `-ub 2048`, identical elsewhere):

| spec | prefill | decode | drafts |
|---|---|---|---|
| `ngram-simple` n=8 | 324 t/s | **15.7 t/s** | 14/96 accepted (15 %) |
| off | 323 t/s | **23.9 t/s** | — |

−34 % instead of −11 %, because a rejected draft still pays a 9-token
verification pass whose attention cost scales with depth. Long, edit-heavy
sessions (agent tool calls with unique payloads) should therefore run with
`--spec-type none`; keep n-gram drafting for copy/rewrite work at short
context. The decision is a session-level trade, not a global one.

### Client side (opencode2, 2026-12-09)

| run | wall | prompt tokens |
|---|---|---|
| first turn of a session | 27.2 s | 10 126 (21.1 s prefill @ 478 t/s) |
| first turn, coopmat build | 21.8–26.9 s | 10 126 (19.4–20.8 s prefill @ 487–521 t/s) |
| follow-up turn, same session | 2.3–2.8 s | 43 (prefix cache hit) |
| first turn with the 49 skills removed | 27.2 s | 10 126 — identical |

The 10.1k prompt is opencode's own system prompt plus tool schemas; our skills
cost nothing at this size. The whole first-turn cost is that prefill, and the
prefix cache (`--cache-ram 16384`, checkpoints every 2048) makes every later turn
~0.6 s. The config default model is `deepseek/deepseek-flash`, so the local model
must be selected explicitly (`--model arc/qwen4-35b-a3b`).

### Agent level (opencode2, ~10.1k-token prompt)

| stage | wall time |
|---|---|
| stock Vulkan, no spec | 32.0 s |
| + IQ-MMQ | 26.4 s |
| + n-gram spec (short turn) | 25.5 s |

### Backends (same model, same box)

| backend | prefill | decode |
|---|---|---|
| SYCL AOT `dg2` | 200 t/s (4K), 130 t/s (10K) | 3.8–4.3 t/s |
| Vulkan + IQ-MMQ + spec | **620 t/s** | **30 / 70 t/s** |

## Optimization ledger

### Adopted

| change | effect | evidence |
|---|---|---|
| cooperative matrices on the Alchemist dGPU (upstream #32706) | prefill +2.5% (pp512), +1.6% (pp8192); decode unchanged | same-binary A/B with `GGML_VK_DISABLE_COOPMAT`: 620.9 → 636.7, 544.1 → 552.2; 10k agent prompt 21.2 s → 20.8 s |
| IQ1/IQ2 quants on the integer-dot MMQ path (`iq2_s`, `iq2_xs`, `iq2_xxs`, `iq1_s`, `iq1_m`) | pp512 437 → 625 (+42.9%) | upstream PR #34096, `test-backend-ops` 2928/2928 + 1506/1506, PPL within 1% |
| n-gram speculative decoding (`ngram-simple`, n=8) | decode ×2.3 on rewrites, free elsewhere | 30.1 → 69.6 t/s copy, 30.1 → 30.0 prose with identical bytes |
| `-ub/-b 2048` | best prefill; 4096 does not allocate | 546 vs 507 t/s at `-ub 1024` |
| `-fa on`, KV `q8_0` | reference config | f16 KV 308 vs 329 t/s prefill; q4_0 KV +2% only |
| one slot, exclusive GPU (`scripts/llama-bench.sh`) | measurements are valid | a MUL_MAT run beside the server once hung |

### Combinations (2026-12-08)

Stacking strategies was measured as a matrix; only the first is adopted.

| combination | code 300 | prose | long rewrite | opencode2 turn | notes |
|---|---|---|---|---|---|
| `ngram-simple` n=8, q8_0, 128K | 65.4 | 28.8 | 66.3 | **27.9 s** | default |
| MTP+ngram n=2, q8_0, 64K | 71.4 | 38.2 | — | — | needs ctx halved |
| MTP+ngram n=3, q8_0, 64K | 91.2 | 36.8 | — | — | needs ctx halved |
| MTP+ngram n=2, q4_0, 128K | 73.9 | **40.7** | 67.1 | 30.2 s | 15.6 of 15.6 GiB VRAM — too tight |

MTP on top of n-gram buys +25-40% on prose but costs 3-5% on long copies and
fills the card at 128K; on the real agent turn it is *slower* (30.2 vs 27.9 s)
because the short outputs cannot amortize the MTP draft pass. Stacking the two
kernel/layout ideas (+1.7% and +1.4%) would be inside the same noise.

### Rejected (measured, do not retry)

| change | result |
|---|---|
| MTP drafts (`draft-mtp`), any depth | 27.9 → 24.7 / 22.7 / 14.2 / 7.5 t/s (n=2/3/4/7) |
| MTP + n-gram chain | needs KV q4_0 at 128K; prose +10%, copy −3% |
| KV `q4_0` at 128K | +2% on a long rewrite; the 94 t/s on a short copy was perfect-draft luck |
| `GGML_VK_MMVQ_MAX_COLS=8` | nothing — experts use `MUL_MAT_ID` |
| mat-vec-id threshold 8 → 16 | nothing for 9–17-token verify batches |
| `rm_iq` 8 rows/workgroup | +4% IQ2_XXS then `MUL_MAT` hung |
| upstream #34104 (IQ3_S `LOAD_VEC_A=8`) | neutral, our prefill is on `mul_mmq` |
| upstream #33170 (`topk_moe` spill) | neutral |
| `GGML_VK_DISABLE_FA_FLIP` / `FUSION` / `MULTI_ADD`, `-fa auto` | noise |
| `--poll` 0/50/100, `-t` 1/6/12/20 | flat, GPU-bound |
| async/transfer-queue envs | noise |
| n-gram draft depth 4/6/12/16/32 | all ≈65 t/s before the q8_0 recheck; 8 is fine |
| #33745 fused MoE expert kernels (gate+up, down+expert sum) | tg32 30.41–30.60 (same), prose 29.07 vs 29.6–30.0 (−2%), prefill same. Author reports +5–10% on RTX 5090; our decode is weight-bandwidth bound, so the fusion only moves launch overhead. Also unmerged and conflicting upstream |
| #33923 pinned host buffers per device | neutral: pp8192 556–559 vs 552–554 (+1% at most), pp512 within noise, 10.1k agent turn 20.79 s vs 20.76 s |
| #30641 q8/q4 KV on the Xe FA kernel | not applicable: the PR only enables quantized KV for `INTEL_XE2` decode, the A770M is Xe1 |
| #33076 clamp matmul tile to medium | not applicable (Intel Xe2 under ANV) |
| grid layout fixes (broadcast / split u32 arrays / packed u16) | 49.95 / 39.07 / 38.94 vs 38.40 baseline; no-gather bound is 65.05. Padding, splitting and 2-bit packing all land within 2%, because the cost is the divergent LDS transaction itself plus the per-value arithmetic, so none of it is adopted |

## Context / speed profiles (measured 2026-12-13, warm server)

| profile | ctx | `-ub` | prefill 3.2k | prefill 5k | decode | notes |
|---|---|---|---|---|---|---|
| previous default | 128K | 2048 | 640.9 | 628 | 25.7–29.1 | fastest prefill |
| zero-cost +50% | 192K | 2048 | ≈same | ≈same | same | KV +0.7 GiB |
| **current default** | **256K** | **1024** | **540.9** | **576** | 25.1–28.5 | KV 2.7 GiB; 55k prompt OK (202 t/s, 19.2 decode) |
| more ctx, slower | 288K | 512 | — | 272 @23k | 23.1 | −19% prefill at depth |
| max that loads | 320K | 256 | — | — | — | prefill penalty not worth it |

Quality is unchanged at 256K: the same prompt against 128K and 256K returns the
same Go file with a two-character greedy diff (md5 `33a8fd8177` vs `0cdb1066d3`,
identical head and tail, `kv q8_0` in both). The cost is prefill only, ~8–15 %
on agent-sized prompts.

## Context capacity (A770M, 16 GB, IQ2_S, KV q8_0, one slot)

`qwen4exp.context_length` is 1 048 576, so VRAM is the binding limit. Measured by
loading the real build with different `-c` / `-ub` (a failed load exits with
`failed to allocate buffer for kv cache` or `failed to allocate compute pp
buffers`):

| ctx | `-ub 2048` | `-ub 1024` | `-ub 512` | `-ub 256` |
|---|---|---|---|---|
| 131 072 (128K) | ok | ok | ok | ok |
| 196 608 (192K) | ok | ok | ok | ok |
| 229 376 (224K) | fail (pp) | ok | — | — |
| 262 144 (256K) | — | ok | ok | — |
| 294 912 (288K) | — | — | ok | — |
| 327 680 (320K) | — | — | fail (pp) | ok |
| 344 064 (336K) | — | — | — | fail |
| 393 216 (384K) | fail (kv) | — | fail (kv) | — |

So the practical ceiling is **~320K with `-ub 256`**, 288K at 512, 256K at 1024,
and 192K with the tuned `-ub 2048`. The KV cache is 10.6 KiB/token
(`q8_0`: 10 full-attention layers × 2 kv heads × 256 dim × K+V × 1.0625 B),
i.e. 1.36 GiB at 128K, 2.7 GiB at 256K, 3.4 GiB at 320K; the rest of the 16 GB
goes to the 11.3 GiB compute model and the pp compute buffer, which is what the
smaller `-ub` buys back.

Depth costs prefill: a live 68.7k-token prompt prefilled at 427 → 298 t/s
(2.3 min for 42k tokens) and then generated at 16.5 t/s instead of the 27 t/s
at short context. With `--parallel 1` every other request is deferred until
that finishes, which is what makes the service look hung (`/slots` →
`is_processing: true`, `/metrics` → `requests_processing 1`).

## Remaining headroom

The IQ mat-vec is LDS address-divergence bound: removing the gather entirely
gives 38.4 → 65.1 t/s on an 8B IQ2_XXS model. A restructured kernel (int8 grid,
per-workgroup activation quantization, `dotPacked4x8EXT`) is the only remaining
lever, worth up to ~1.3–1.7× on the IQ share of decode. Everything else in this
document has been measured and closed.
