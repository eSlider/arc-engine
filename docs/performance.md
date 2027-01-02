---
type: reference
status: current
subject: engine
related:
  - README.md
  - docs/benches.md
  - docs/ctx-memory.md
---

# Performance scorecard — Qwen4-35B-A3B on 2× Arc B580

All numbers are measured on **2× Intel Arc B580 (TP=2)** with Qwen4-35B-A3B
XeBit3 unless stated otherwise. The **production profile** is `--ctx 262144
--kv q8_0 --mode balanced --mtp 4 --mtp-adaptive` with vision on card3 when
attached. The current deployed configuration additionally enables all shipped
opt-in accelerations (listed below and mirrored in
[`../docker-compose.yml`](../docker-compose.yml)); historical A/B rows keep
their original conditions so before/after deltas stay comparable.

Opt-in load-time prefill rewarm (#228, `B70_PREFILL_WARMUP=1`, default off) was
a clean negative on 2× B580: cold 4K Req-1 -9.6 ms (within noise) for
~105 ms extra load work. See [prefill-warmup.md](prefill-warmup.md).

## Best verified results

| Metric | Best verified result | Conditions |
|---|---:|---|
| Current all-flags config, 4K (live HTTP) | **216.5 tok/s peak** (median 213.3) | 2026-12-21: 4,229-token docs-corpus prompt, 192 generated, 5 greedy runs; prefill 0.918 s median (**4,607 tok/s**, peak 4,622) |
| Current all-flags config, 60K (live HTTP) | **4,115 tok/s prefill peak** (median 4,092) | 60,452-token prompt, 128 generated, 4 cold runs; decode **166.0 tok/s median** (168.6 peak); 512-token run 177.4 tok/s |
| Current all-flags config, 184K (live HTTP) | **3,312 tok/s prefill peak** | 184,533-token prompt (cold 55.72 s; repeat 64.02 s / 2,882 tok/s); decode 256-token 128.8 tok/s (64-token short interval 63.6) |
| Prior deployed A/B decode, 4K / 60K | **200.6 / 199.6 tok/s** | earlier production-profile A/B: 188.25 → 200.60 (+6.6%) / 189.56 → 199.60 (+5.3%), md5 parity 6/6; historical baseline 190.2 tok/s (#64) |
| Peak live `--serve` decode | **228.2 tok/s** | 21,986-token prompt, 254 generated; **194.1 tok/s** at 89K, **181.1 tok/s** at 163K (8,191 generated), **154.5 tok/s** at 212K (4,837 generated), **142.3 tok/s** at 227K cold |
| Peak client-session decode, ≥100K context | **190.2 tok/s** | 102,476-token prompt, 136 generated; 165.5 tok/s at 106,245 (3,537 generated) |
| Prior documented baseline prefill | **4,834.9 / 4,197.4 tok/s** | 3,926 / 58,191 tokens, TTFT 814.7 / 13,996.8 ms (#64); live cold 225–227K prompts: 3,699–3,775 tok/s |
| Context / VRAM | **262,144 / 21.99 GiB** | production profile, 58 MiB/card free; 393,216 `q8_0` MTP0 and 524,288 `q4v` MTP0 are opt-in |
| Warm prefix restore | **57 ms TTFT** | live current config: 4,224 / 4,241 tokens reused, **8 ms restore**, 49 ms prefill (68 ms total); #64 bench 57.4 ms vs 1,652.8 ms cold; A→B→A switch 82.3 / 103.8 ms at 5.9K / 11.3K prompts |
| Checkpoint restore | **~8 ms** | live 68,213-token repeat: 65,536 tokens reused, 8 ms restore, 0.723 s suffix prefill; vs ~65 s cold prefill after compaction; ~151 MiB/checkpoint at TP=2 |
| Base snapshot restore | **14–19 ms live** (119 / 286 / 589 ms warm TTFT bench) | live 6,082 / 6,715-token bases with `B70_BASE_COALESCE=1` (base ids 1/2, 14–19 ms restore); 4K / 60K `q8_0` / 190K `q4v` snapshot bench vs 3.2 / 48.5 / 158.4 s cold (#90) |
| Live prefix-cache reuse | **75.8% of prompt tokens** | 2026-12-20 `--serve` traffic: 14.70M / 19.40M tokens; 64.3% over 2026-12-18..21 (407 requests) |
| Sampled coding-agent workload | **184.0 tok/s coding / 171.5 natural** | MTP4 adaptive; opt-in DFlash2-v1/v2 ~193 coding / ~144 natural |

Deeper chronological measurements live in [benches.md](benches.md); memory
budgets and long-context layout math are in [ctx-memory.md](ctx-memory.md).

## Current production profile

Qwen4-35B-A3B XeBit3, TP=2, ctx 262144, `q8_0`, MTP4 adaptive, balanced, cvec,
greedy; medians of 3 runs (#64):

| Measurement | Value |
|---|---:|
| Prefill, 3,926 tokens | **4,834.9 tok/s** (TTFT 814.7 ms) |
| Prefill, 58,191 tokens | **4,197.4 tok/s** (TTFT 13,996.8 ms) |
| Decode, 192 generated tokens | **190.2 tok/s** |
| Cold TTFT, 6,743-token prompt | 1,652.8 ms |
| Warm prefix-restore TTFT, same prompt | **57.4 ms** |
| AEB1 restart TTFT | **220.6 ms** (disk load + CRC32C 124.3 ms, base restore 31.7 ms) |
| VRAM at 262,144 context | **21.99 GiB** |

### Production-profile A/B (deployed)

| Measurement | Before | After | Delta |
|---|---:|---:|---:|
| 4K decode (tok/s) | 188.25 | **200.60** | +6.6% |
| 60K decode (tok/s) | 189.56 | **199.60** | +5.3% |
| Warm session switch A→B→A, 5.9K prompt | 1,426 ms TTFT | **82.3 ms TTFT** | ~17× |
| Warm session switch A→B→A, 11.3K prompt | 2,663 ms TTFT | **103.8 ms TTFT** | ~26× |

Greedy md5 parity was 6/6 across the deployment A/B.

## Current all-flags production configuration (2026-12-21)

Production profile as above, with all shipped opt-in accelerations enabled.
The same values are in the public [`docker-compose.yml`](../docker-compose.yml)
and the deployment `engine.env`; no default profile values changed.

| Group | Enabled flags |
|---|---|
| XeBit3 / MoE decode | `B70_XEBIT3=1`, `B70_IQ_SIGN_XOR=1`, `B70_IQ3_MOE_DPAS=1`, `B70_MOE_PREFETCH=1`, `B70_MOE_DECODE_EXACT=1` |
| QSA / attention | `B70_QSA_IDX_XMX=1`, `B70_QSA_IDX_DECODE_SCALAR=1`, `B70_QSA_ATTN_XMX=1`, `B70_QSA_ATTN_XMX_V2=1`, `B70_QSA_ATTN_DECODE_XMX=1`, `B70_QSA_FAST=1`, `B70_QSA_TOPK_AGG=1`, `B70_QSA_IDX_TP_SPLIT=1`, `B70_QSA_IDX_TP_P2P=1` |
| Prefill / HC / GDN / MoE | `B70_MOE_W3A8_PREFILL=1`, `B70_MOE_W3A8_OPT=1`, `B70_GDN_WY_XMX=1`, `B70_HC_TRAFFIC=1` |
| Decode / spec / TP | `B70_Q8P_ESIMD_M8=1`, `B70_GDN_FUSED=1`, `B70_PLE_ASYNC_TP=1`, `B70_SPEC_VERIFY_FAST=1`, `B70_TP_P2P=1`, `B70_TP_P2P_POSTED=1` |
| Session restore | `B70_BASE_COALESCE=1` |
| Memory | `B70_MEM_RESERVE_MB=64` |

Newly enabled on 2026-12-21 (each default-off in code, exact/parity-gated):

| Flag | Evidence / expected effect |
|---|---|
| `B70_BASE_COALESCE=1` (#121) | BL restore 4K/60K/190K −50/−53/−54%; warm TTFT 114.4/214.7/305.7 ms; live base restores 14–19 ms; byte/md5 parity |
| `B70_QSA_TOPK_AGG=1` (#131) | 412K needle prefill −4.1% (3,095→3,228 tok/s), decode −3.0%; `qsa_idx_topk` −36.3%, `qsa_indexer` −10.9%; exact parity; 262K 4K/60K unchanged |
| `B70_TP_P2P_POSTED=1` (#119) | greedy 4K/60K +2.8/+2.9%, sampled +1.2/+2.2%; md5 identical |
| `B70_QSA_IDX_TP_SPLIT=1` (#88) | 393K `q8_0` decode +15.1%, 412K `q4v` decode up to +23.1% with `B70_QSA_FAST=1`; exact parity |
| `B70_QSA_IDX_TP_P2P=1` (#92) | peer-VRAM exchange +1.2–1.6% at 412K decode over host staging; byte-exact; +24 KiB/rank VRAM |

### Live HTTP measurements of the current configuration

Measured against the running production `--serve` endpoint on 2026-12-21
(after enabling the flags), greedy (`temperature=0`), prompts built from the
public repo docs corpus (exact token counts from `usage`), no concurrent
traffic during the runs. Decode rate is
`completion_tokens / (seconds - prefill_seconds - restore_seconds)`.

| Prompt tokens | Generated | Runs | Prefill | Prefill tok/s | Decode tok/s |
|---:|---:|---:|---:|---:|---:|
| 4,229 | 192 | 5 | 0.915–0.922 s (median 0.918 s) | **4,607 median / 4,622 peak** | **213.3 median / 216.5 peak** (206.2–216.5) |
| 60,452 | 128 | 4 cold | 14.690–15.328 s (median 14.775 s) | **4,092 median / 4,115 peak** | **166.0 median / 168.6 peak** (163.3–168.6) |
| 60,452 | 512 | 1 cold | 20.126 s | 3,004 | 177.4 |
| 184,533 | 64 | 1 cold | 55.720 s | 3,312 | 63.6 (short interval) |
| 184,533 | 256 | 1 | 64.024 s | 2,882 | 128.8 |

Same-configuration warm-state observations from the same run:

- 4,241-token prompt repeated with the same system prefix: 4,224 tokens
  reused, checkpoint 0, restore **8 ms**, prefill **49 ms**, total **68 ms**
  (~57 ms TTFT), 1 token generated.
- 68,213-token prompt repeated: 65,536 tokens reused, checkpoint 11, restore
  **8 ms**, suffix prefill 0.723 s, total 1.410 s for 128 tokens, decode
  188.5 tok/s.
- Live base snapshots (6,082 and 6,715-token bases, base ids 1/2) restored 24
  times after restart with `B70_BASE_COALESCE=1`: `restore_seconds`
  0.014–0.019 s (14–19 ms), prefix prefill 0.10–0.15 s for ~6.3K suffixes.

The live HTTP numbers are field measurements with a different prompt/response
distribution from the controlled A/B fixtures below; treat them as the current
all-flags production baseline, not as a replacement for the historical
before/after A/B tables.

### Opt-in prod-profile A/B (`B70_QSA_FAST=1`, #82)

Bit-identical output (0-ULP GPU parity, md5-identical on all 8 prod cells);
default off:

| Cell | Baseline | `B70_QSA_FAST=1` | Delta |
|---|---:|---:|---:|
| 4K adaptive greedy | 193.65 tok/s | **201.57 tok/s** | +4.1% |
| 4K adaptive sampling | 137.63 tok/s | **142.22 tok/s** | +3.3% |
| 4K fixed greedy | 168.64 tok/s | **179.27 tok/s** | +6.3% |
| 4K fixed sampling | 114.70 tok/s | **120.64 tok/s** | +5.2% |
| 60K adaptive greedy | 193.94 tok/s | **215.13 tok/s** | +10.9% |
| 60K adaptive sampling | 175.58 tok/s | **191.04 tok/s** | +8.8% |
| 60K fixed greedy | 174.62 tok/s | **193.94 tok/s** | +11.1% |
| 60K fixed sampling | 160.20 tok/s | **175.10 tok/s** | +9.3% |

## Real production traffic (`--serve`)

Measured from completion metadata of **407 requests** served by the production
profile from **2026-12-18 through 2026-12-21**. These are real client sessions,
not a controlled benchmark: workloads, prompt reuse and sampling/greedy modes
vary. Decode rate is derived as `completion_tokens / (seconds -
prefill_seconds - restore_seconds)`; prefill rate is new tokens divided by
`prefill_seconds`.

### Cache, restore and throughput totals

| Metric | 2026-12-20 | 2026-12-18..21 |
|---|---:|---:|
| Completions | 214 | 407 |
| Prompt tokens | 19.40M | 27.22M |
| Completion tokens | 0.33M | 0.43M |
| Prefix-reused tokens | 14.70M (**75.8%**) | 17.50M (**64.3%**) |
| Requests with prefix hit | 189 / 214 (88.3%) | 307 / 407 (75.4%) |
| Reuse among warm requests | **84.8%** | **78.0%** |
| Checkpoint restores | 141 | 211 (median **9 ms**, p90 10 ms) |
| Base-snapshot restores | 40 | 83 (median **34 ms**, p90 37 ms) |
| Total restore time | 2.78 s | 4.81 s |
| Largest prompt | 225,298 tokens | **227,077 tokens** (86.6% of the 262,144 window) |

### Real-session decode peaks

Server-side `--serve` completion records:

| Prompt tokens | Generated | Prompt reused | Prefill | Decode | Context |
|---:|---:|---:|---:|---:|---|
| 21,986 | 254 | 16,384 | 1.236 s | **228.2 tok/s** | 22K, short-response peak |
| 89,436 | 1,153 | 86,882 | 0.695 s | **194.1 tok/s** | 89K warm |
| 162,725 | 8,191 | 153,993 (94.6%) | 2.841 s | **181.1 tok/s** | 163K warm, 8K generated |
| 211,975 | 4,837 | 196,608 (92.8%) | 5.559 s | **154.5 tok/s** | 212K warm |
| 209,964 | 8,191 | 196,608 (93.7%) | 4.916 s | **153.3 tok/s** | 210K warm, 8K generated |
| 227,077 | 5,578 | 0 | 60.17 s (3,775 tok/s) | **142.3 tok/s** | 227K cold |

Cold prompts at 225–227K prefilled at **3,699–3,775 tok/s**; cold 102–131K
prompts prefilled at **3,260–3,570 tok/s**. Warm long-prompt suffix prefill
(8.7K–15.4K new tokens on 163K–212K prompts) ran at 2,700–3,070 tok/s.

### Client-session telemetry (OpenCode, ≥100K context)

Separate client-side timestamps (`firstToken` to last streamed chunk) from
OpenCode sessions using `arc-engine/qwen4-35b-a3b` on 2026-12-07..18:

| Prompt tokens | Generated | Decode | Session date |
|---:|---:|---:|---|
| 102,476 | 136 | **190.2 tok/s** | 2026-12-16 |
| 106,245 | 3,537 | **165.5 tok/s** | 2026-12-16 |
| 170,072 | 90 | 121.8 tok/s | 2026-12-12 |
| 180,894 | 4,095 | 104.0 tok/s | 2026-12-12 |
| 221,677 | 2,057 | 85.2 tok/s | 2026-12-12 |

Short responses reflect the same peak behaviour as the server-side rows; the
3,537-token output at 106,245 prompt tokens is the sustained client-side
measurement. The 2026-12-12 rows predate the later 262K production-profile
and long-context optimizations.

## Warm restore and session switching

System-base snapshots (`--base-slots`, opt-in; AEB1 NVMe tier; #90), same
process/prompt, greedy 32-token suffix:

| Measurement | 4K `q8_0` (4,096) | 60K `q8_0` (60,000) | 190K `q4v` (190,000) |
|---|---:|---:|---:|
| Cold prefill | 3,171.1 ms | 48,522.9 ms | 158,384.3 ms |
| Base save | 73.5 ms / 126 MB | 517.4 ms / 935 MB | 968.3 ms / 1.77 GB |
| AEB1 write | 38.0 ms | 286.9 ms | 568.5 ms |
| Disk BR (cold engine) | 94.1 ms | 697.3 ms | not measured |
| Preload BR (`--base-dir`) | **9.0 ms** | **64.5 ms** | **121.9 ms** |
| BL restore | 23.3 ms | 169.8 ms | 469.0 ms |
| Suffix prefill | 96.1 ms | 116.0 ms | 120.1 ms |
| Warm TTFT (BL + suffix) | **119.4 ms** | **285.8 ms** | **589.1 ms** |
| Cold / warm md5 parity | true | true | true |

With `B70_BASE_COALESCE=1` enabled in the current production configuration,
the coalesced restore path (`#121`: bounded staging + scatter, overlapped TP
ranks, concurrent CRC validation) cuts standalone BL restore to 13.5 / 95.0 /
179.2 ms at 4K/60K/190K (warm TTFT 114.4 / 214.7 / 305.7 ms) and live base
restores measured 14–19 ms for 6,082 / 6,715-token bases.

Checkpoints (`--ckpt-slots`, default 4; `--ckpt-budget-mb` default 1536) store
non-positional running state only, ~151 MiB/checkpoint at TP=2, and restore in
**~8 ms** versus ~65 s cold prefill after compaction. Pinned bases
(`--base-pin`), background startup preload (`--base-dir`, AEB1 hash/CRC
fail-closed) and serve warm-state invariants are documented in
[benches.md](benches.md), [warm-state-determinism.md](warm-state-determinism.md)
and [serve-cancel-progress.md](serve-cancel-progress.md).

## Long context (opt-in)

| Context | KV / speculation | VRAM | Measured |
|---:|---|---:|---|
| 262,144 | `q8_0`, MTP4 adaptive | 21.99 GiB | **production default** (#64) |
| 393,216 | `q8_0`, MTP0 | ~21.8 GiB | 296,923-token needle **3/3**; prefill **3,621 tok/s** (#80), decode **106.1 tok/s** with fast flags (#88) |
| 524,288 | `q4v` rev1, MTP0 | 21.76 GiB static / 18.01 GiB paged | 412,485-token needle **3/3**; prefill **3,426 tok/s** (~118 s), decode **97.32 tok/s** with fast flags (79.05 baseline, #88) |
| 1,048,576 | exact `q8_0` does not fit | — | stretch, not implemented |

`q4v` is opt-in and experimental: lossy V, 4K PPL/KL gate passes, but the
long-tier 256-row upper95 gate remains above +1%. MTP4 maximum static context
is 294,912 tokens (`q8_0`) / 401,408 tokens (`q4v`) with ~5 MiB/card free —
too thin for production. The 512K profile needs `B70_QSA_SCORE_CHUNK=65536`,
`B70_IDX_POOL_FP8=1`, `B70_QSA_IDX_XMX=1`, `B70_MEM_RESERVE_MB=64`, plus
`B70_QSA_FAST=1 B70_QSA_IDX_TP_SPLIT=1` (optional `B70_QSA_IDX_TP_P2P=1`).
See [ctx-memory.md](ctx-memory.md) and [qsa-decode-pipeline.md](qsa-decode-pipeline.md)
for the full flag contract, 1M discussion and quality gates.

## Opt-in experiments and accepted changes

| Change | Result | Status / doc |
|---|---|---|
| `B70_QSA_FAST=1` (#82/#88) | +4.1% 4K / +10.9% 60K adaptive decode, md5 identical; long sparse attention to 524,288 | enabled in production 2026-12-21; [qsa-decode-pipeline.md](qsa-decode-pipeline.md) |
| `B70_QSA_IDX_TP_SPLIT=1` + `B70_QSA_IDX_TP_P2P=1` (#88/#92) | 412K `q4v` decode 79.05 → 97.32 tok/s (+23.1% with fast attention); P2P exchange adds +1.2–1.6%, byte-exact | enabled in production 2026-12-21; [qsa-decode-pipeline.md](qsa-decode-pipeline.md) |
| Prefill top-k + TP QSA row sharding (#80) | 412K prefill 2,679 → 3,489 tok/s (154 → 118 s); 393K `q8_0` prefill +14.2% | default on in 512K opt-in setup; [ctx-memory.md](ctx-memory.md) |
| `B70_QSA_TOPK_AGG=1` (#131) | 412K needle prefill 140.3→134.6 s (−4.1%), decode 436→423 ms (−3.0%), `qsa_idx_topk` −36.3%; exact parity | enabled in production 2026-12-21; [benches.md](benches.md) |
| `B70_BASE_COALESCE=1` (#121) | BL restore 4K/60K/190K −50/−53/−54%; warm TTFT 114/215/306 ms; live base restore 14–19 ms; byte/md5 parity | enabled in production 2026-12-21; [benches.md](benches.md) |
| `B70_GDN_FUSED=1` (#76) | 0-ULP, ~30 fewer launches/step, +0.4–1.3% decode | enabled in production 2026-12-21; [gdn-fusion.md](gdn-fusion.md) |
| `B70_PLE_ASYNC_TP=1` (#86) | md5-identical, +0.4–1.1% decode; long-context parity | enabled in production 2026-12-21; [async-ple.md](async-ple.md) |
| Posted TP P2P completion flags (#119) | greedy 4K/60K +2.8%/+2.9%, sampled +1.2/+2.2%; QSA exchange byte-exact no gain | enabled in production 2026-12-21; [benches.md](benches.md) |
| Cooperative cancel + progress (#103) | prefill cancel ~0.41–0.45 s, decode cancel ~8–9 ms after opt-in | engine capability; [serve-cancel-progress.md](serve-cancel-progress.md) |
| Donor MTP head (`--mtp-head`, #102) | loads refreshed `blk.<N>.*` donor layer without modifying target | opt-in; [mtp-head.md](mtp-head.md) |
| DFlash2 v1/v2 (opt-in) | coding 193.3 / 191.3 tok/s, natural 143.7 / 145.0; natural ~15% slower than MTP4 adaptive | opt-in; [benches.md](benches.md) |
| C-RHT-2b indexer pool (#106) | 2-bit pool; 104K needle 0/3, lower recall | opt-in default off; [ctx-memory.md](ctx-memory.md) |
| Verify-row expert reuse (#109) | slower (+1.9–11.0% ms/step) | rejected; [decode-moe-verify-rowreuse.md](decode-moe-verify-rowreuse.md) |
| ViT weight prepack (#111) | slower (+3.8–5.7% encode) | rejected; [vision-vit-prepack.md](vision-vit-prepack.md) |
| Wide-batch sparse QSA (#113) | feasibility audit only | no engine change; [wide-sparse-qsa.md](wide-sparse-qsa.md) |
| MTP-layer prompt prefill (#115) | ~0.9–1.1% wall overhead, below threshold | no change; [mtp-prefill-audit.md](mtp-prefill-audit.md) |
| Adaptive MTP depth (#117) | adaptive beats fixed3/4; production stays adaptive | default unchanged; [mtp-depth-audit.md](mtp-depth-audit.md) |

## Measurement notes

- Production-profile and A/B numbers use the same host, fixture and env unless
  stated; greedy token md5 parity is called out where measured.
- Live traffic numbers are observational; peak decode rows are single
  high-throughput requests, not medians. Short outputs include client/serve
  framing effects only outside the measured prefill/decode fields.
- Historical baselines (Dec 6–7 legacy AOT `v0.9.0`) remain in
  [benches.md](benches.md) and are not current production claims.
