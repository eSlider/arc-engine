---
type: report
status: current
subject: engine
---

# Qwen4 MTP-layer prompt-prefill overhead audit (#115)

Status: **honest negative.** On public `main` `57cea5b`, the Layer-40 MTP
prompt-prefill path costs about **0.9–1.1 %** of prefill wall time at 4K–190K
(profile kernel budget, confirmed by unprofiled A/B within system noise). That
is below the ~1–2 % materiality threshold. The work is required for MTP KV and
indexer alignment; an opt-in token-reuse prototype did not produce a resolved
win and was not landed. No engine, kernel, default, production configuration or
release artifact was changed.

## Setup

- 2× Intel Arc B580, AOT `intel_gpu_bmg_g21`, TP=2.
- Qwen4-35B-A3B XeBit3 safetensors + `ngram_int8_row128.bin` PLE,
  `--ctx 262144 --kv q8_0 --mode balanced --mtp 4 --mtp-adaptive
  --mtp-depth-decay 0.95 --mtp-tau-cum 0.10 --mtp-tau 0.9 --slots 1`.
- Production-like `B70_*` flags: `B70_XEBIT3=1 B70_MEM_RESERVE_MB=64
  B70_IQ_SIGN_XOR=1 B70_IQ3_MOE_DPAS=1 B70_MOE_PREFETCH=1
  B70_QSA_IDX_XMX=1 B70_MOE_W3A8_PREFILL=1 B70_Q8P_ESIMD_M8=1
  B70_QSA_IDX_DECODE_SCALAR=1 B70_QSA_ATTN_XMX=1
  B70_QSA_ATTN_DECODE_XMX=1 B70_GDN_WY_XMX=1 B70_HC_TRAFFIC=1
  B70_MOE_W3A8_OPT=1 B70_QSA_ATTN_XMX_V2=1 B70_MOE_DECODE_EXACT=1
  B70_TP_P2P=1 B70_SPEC_VERIFY_FAST=1 B70_QSA_FAST=1 B70_GDN_FUSED=1
  B70_PLE_ASYNC_TP=1`.
- Prompts: concatenated repository docs truncated to 16,000 / 240,000 /
  480,000 bytes, tokenized by the engine (`E` then `F` over `--serve`) to
  **5,957 / 94,796 / 183,762 tokens**. (Historical 6,342 / 89,525 counts in
  older bench entries came from an older docs corpus.) Prefill-only requests
  with `R` resets between runs; no decode.
- `B70_PROF=1` profiles are taken for kernel time, launch counts and phase
  split only; profiled wall time is not used because `B70_PROF` disables the
  hardware BCS pipeline and adds event cost per launch (see
  [launch-overhead.md](launch-overhead.md)).
- Unprofiled A/B uses one engine process and toggles `O mtp 0` / `O mtp 4`
  between resets, so model load, memory layout and thermal state are shared.
  Run-to-run noise with shared host load was ±2–3 %; the profile kernel budget
  is the robust overhead measure and the unprofiled pairs are reported as a
  cross-check.

## Why the MTP layer prefill work exists

`Qwen4Graph::forward_chunk` runs the trunk for the chunk and then, when
`mtp_draft > 0`, calls `run_mtp_layers_rank` over the chunk with
`compute_last_logit=false`. For every prompt position this keeps Layer-40 KV,
indexer raw keys and the pooled indexer cache aligned (`mtp_pos == cur_pos`),
matching the llama.cpp speculative alignment invariant. MTP draft decode at
`saved_mtp_pos + j` reads those Layer-40 rows and pooled blocks; omitting this
work would leave the draft attention/KV state incomplete for prompt positions.

The path is already reduced to the minimum needed for that alignment:

- `compute_last_logit == false` returns after the KV-only QSA path: no Q
  projection, no attention, no output projection, no MoE/FFN, no LM head, no TP
  AllReduces.
- `B70_SKIP_SPLIT_INJECT=1` (default on) already skips the dead split-inject
  GEMM in this KV-only call.
- The remaining work is `mtp_eh` (embedding lookup + MTP embedding/hidden
  projection), the HC attention mix, K/V and indexer-K projections,
  indexer-K store/pool, and the fused K/V norm+RoPE+write.

## Profile split (`B70_PROF=1`)

`steps` are 2048-token forward chunks (2,000 tok/step average including the
last tail chunk). Trunk buckets match between MTP4 and MTP0 within <0.5 %:
for example at 60K, MoE 116.6 vs 116.9 ms/step, QSA attention 151.3 vs
151.4 ms/step, GDN 67.8 vs 67.5 ms/step, HC 99.5 vs 99.3 ms/step.

| bucket | 4K MTP4 ms/step | 4K launches/step | 60K MTP4 ms/step | 60K launches/step |
|---|---:|---:|---:|---:|
| `mtp_layer` (HC mix + KV-only QSA) | 2.684 | 136.7 | 2.715 | 134.2 |
| `mtp_eh` (embed + MTP projection) | 2.590 | 66.0 | 2.623 | 65.1 |
| `mtp_snapshot_save` | 0.001 | 1.0 | 0.001 | 1.0 |
| **MTP total** | **5.275** | **203.7** | **5.339** | **200.3** |
| **All launches/step** | | **6,236.7** (MTP0 6,033.0) | | **6,252.6** (MTP0 6,052.2) |
| MTP share of profiled `gpu_busy` | 1.38 % | | 1.19 % | |
| MTP kernel us/token | 2.66 | | 2.65 | |

Total MTP kernel time per prompt: **15.8 ms** at 4K (3 steps), **251 ms** at
60K (47 steps), and by the same per-token rate **~486 ms** at 190K (~90 steps).
Against unprofiled MTP4 prefill wall (1.38 s at 4K, 25.1 s at 60K, 53.3 s at
190K in the same baseline window), the kernel-time share is **1.15 % / 1.00 % /
0.91 %**.

Unprofiled same-process pairs (median of 2 MTP0 and 4 MTP4 runs at each size,
with order-balanced arms):

| prompt | MTP0 median | MTP4 median | delta | note |
|---|---:|---:|---:|---|
| 4K (5,957 tok) | 1,460.5 ms | 1,493.0 ms | +2.2 % | ±2–3 % run noise |
| 60K (94,796 tok) | 28,189.9 ms | 28,388.2 ms | +0.7 % | ranges overlap (MTP4 28.06–28.60 s) |

An earlier same-process 190K pair measured 55.0 s (MTP4) vs 54.0 s (MTP0),
+1.9 % on a single run; the kernel budget above is 486 ms (0.9 %). Taken
together the robust overhead is ~1 %, with no evidence for >2 %.

### H2D bytes

MTP-layer weights are resident once at load; no weight H2D happens per chunk.
Per 256-row MTP sub-chunk the only host-to-device copy is the token-id upload
(`sub × 4` bytes per rank), which duplicates the trunk's chunk token upload.
For the whole prompt that is **4 bytes/token/rank** (8 bytes/token across both
ranks):

| prompt | MTP token H2D per rank | both ranks |
|---|---:|---:|
| 4K (5,957 tok) | 23,828 B | 47,656 B |
| 60K (94,796 tok) | 379,184 B | 758,368 B |
| 190K (183,762 tok) | 735,048 B | 1,470,096 B |

The other MTP copies (`d_last_h` → `d_mtp_h_in`, tail of `d_res_hc` → temporary
h_in buffer, and the trailing snapshot) are device-to-device: ~8 MiB/rank per
2048-token chunk for the first-sub-chunk h_in copy plus 32 KiB snapshot,
negligible against the ~16 MiB/step/rank PLE H2D. Trunk PLE upload dominates
prompt H2D (~0.76 GiB/rank at 60K); MTP's added ~0.36 MiB/rank is <0.05 % of
that.

## Optimization assessment

- **No safe material win found.** The GPU kernel floor is 5.3 ms per
  2048-token step (~1 % of prefill). The only MTP-specific host overhead is the
  per-sub-chunk token upload (`q.wait()` on the token staging slot in the
  production `discard_events` path). A prototype that reused the trunk's
  device token buffer to skip that upload was measured in the same-process A/B:
  60K reuse-on vs reuse-off differed by +0.2 % (no win, within noise) and 4K
  moved −2.4 % in the opposite direction; the theoretical ceiling from removing
  8 token-upload launches/step and their waits is ≤~0.2 %. It was not landed.
- **Superchunk / layer-major batching** would need MTP scratch to grow from
  256 rows (32 MiB/rank) to 1024 rows (+96 MiB/rank) or 2048 rows
  (+224 MiB/rank); it also changes GEMM batch shapes, risking bit-level draft
  differences that require full md5/acceptance parity. Even an optimistic
  15–20 % reduction of the 5.3 ms floor is only ~0.15–0.2 % prefill overall.
- **Overlap with the trunk/TP pipeline** is blocked by shared scratch
  (`d_cur`, `d_emb`, HC buffers) and BCS ordering between trunk and MTP; a
  dedicated scratch/synchronization schedule is a large architecture change for
  a ≤1 % ceiling.
- MTP remains worth its VRAM/load cost because decode gains are much larger
  (production MTP4 adaptive decode is ~+56 % vs MTP0, see
  [benches.md](benches.md)); this audit only says the prefill-side tax is small.

## Verdict

Keep the current MTP-layer prefill path unchanged. The measured ~1 % prefill
overhead is below the ~1–2 % threshold, required for exact MTP KV/indexer
alignment, and no small opt-in change produced a resolved win. If this area is
revisited, target the ~2.6 ms/step `mtp_eh` + ~2.7 ms/step `mtp_layer` GPU
budget with a bit-exact parity gate on 4K/60K md5/acceptance and a
0-new-spill gate;
do not trade alignment or MTP KV state for a sub-percent prefill change.

## Reproducing

```sh
# profile (4K/60K prompts; B70_PROF=1 prints per-bucket kernel time and launches)
B70_PROF=1 build/b70_engine --model /path/Qwen4-35B-A3B-XeBit3 \
  --ple /path/ngram_int8_row128.bin --cards 0,1 --ctx 262144 --kv q8_0 \
  --mode balanced --mtp 4 --mtp-adaptive --mtp-depth-decay 0.95 \
  --mtp-tau-cum 0.10 --mtp-tau 0.9 --serve

# unprofiled timing: send "E <hex>" then repeated "F <ids>" / "R" over --serve;
# switch arms with "O mtp 0" and "O mtp 4" between resets
```
