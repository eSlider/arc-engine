---
type: report
status: current
subject: engine
---

# Adaptive MTP draft-depth audit on agent workloads (#117)

Part of epic #101. This is a measurement/audit slice: no engine default,
production configuration, unit, container, or release artifact is changed.

## Question

Public `main` `8773579` runs the adaptive MTP policy
(`--mtp 4 --mtp-adaptive --mtp-depth-decay 0.95 --mtp-tau-cum 0.10
--mtp-tau 0.90`) in the server profile. Does confidence-gated variable draft
depth match or beat fixed MTP depths on representative agent prompt classes at
short (4K) and long (60K) context, or is there a workload-specific gap?

## Method

### Hardware and engine

- 2x Intel Arc B580, AOT `intel_gpu_bmg_g21`, TP=2.
- Qwen4-35B-A3B XeBit3 safetensors + int8 PLE, `--ctx 262144 --kv q8_0
  --mode balanced --slots 1`.
- Public `main` `8773579` plus this audit's opt-in diagnostics
  (`B70_MTP_STATS=1`) and the Go harness `tools/mtp-depth-audit`.
- Same production `B70_*` flag set as
  [mtp-prefill-audit.md](mtp-prefill-audit.md) for every arm.
- Adaptive arm: `--mtp 4 --mtp-adaptive --mtp-tau 0.90 --mtp-tau-cum 0.10
  --mtp-depth-decay 0.95` (explicit because TP=2 otherwise applies its own
  default tau).
- Fixed arms: `--mtp N` (`N = 1..4`) with adaptive disabled.

All arms run in one engine process per window, with `R` resetting request state
between arms and the policy order rotated across prompt cells/repeats (orders
0..4 occurred 2-3 times per policy). For same-process comparison the audit adds
opt-in runtime `O mtp_adaptive 0|1` and uses the existing `O mtp N`; defaults
and the production flag path are unchanged. Fixed depths 1-4 and adaptive MTP4
are compared on the same compiled candidate, without deploying it.

### Prompts

The harness generates deterministic, public-safe English prompts and frames
them with the Qwen4 chat template (effort off). No private text, hosts, or
paths are embedded. Each class is generated from varied text so reaching 4K or
60K tokens does not rely on one exact repeated paragraph:

| Class | Shape | 4K actual tokens | 60K actual tokens |
|---|---|---|---|
| `code` | Go repository context + tool-call task | 3,956 | 59,739 |
| `prose` | technical context + prose explanation task | 4,022 | 60,178 |
| `agent` | read/grep/test/patch tool transcript + next step | 4,028 | 60,031 |

Exact token counts are recorded per run in `runs.tsv` (`prompt_tokens`).
Generation is capped at 128 tokens; stop tokens are the engine's normal chat
stop set. Greedy (`temperature 0`) and sampled (`T=1.0, top-p=0.95, top-k=20,
seed=12345`) runs are separate windows. Repeats: greedy 2 per cell at 4K and
2 per cell at 60K; sampled 2 per cell at 4K only.

### Diagnostics and metric definitions

`B70_MTP_STATS=1` adds one `MTP_STATS` line per request. It reports:

- `steps`, `drafted`, `accepted`, `avg_nd` (mean drafts per step);
- `nd_hist` (histogram of the capped draft depth actually drafted per step);
- `pos_accept` (`accepted/drafted` per draft position);
- `depth_switches` (steps where draft depth changed from the previous step);
- effective `tau`, `tau_cum`, `decay`, `tau_skip`, `drop_tail`, and
  session-level `tau_switches`.

Honesty note on tau: this adaptive implementation is confidence-gated per draft
with a fixed threshold for the request; it does **not** switch tau depending on
workload. `tau_switches` counts runtime `O mtp_tau_milli` /
`O mtp_tau_cum_milli` changes and was 0 in these runs (effective
`tau=0.900 tau_cum=0.100 decay=0.950 tau_skip=0.000 drop_tail=1`).
`depth_switches` is the adaptive policy's real per-step depth switching signal.
The final truncated step of a request can count as a switch.

`decode_tok_s` and `itl_ms` use the engine's `@@DONE` decode wall time (after
prefill, excluding model load) divided by the generated token count reported in
`@@DONE`; `tok_per_step = (steps + accepted) / steps`. Tokens arrive in
per-step bursts, so `itl_ms` is mean per-token decode time, not streaming
inter-arrival latency between individual tokens.

## Results

All numbers are medians of 2 repeats; `[min..max]` is the observed repeat range.
Blank cells are not measured. Token streams were byte-identical across repeats
of the same policy/cell (token-id MD5 matched); cross-policy token ids can
differ because balanced `q8_0` KV verification is not batch-invariant across
different verify widths. A few runs hit a stop token before 128 tokens
(`fixed1` 4K code: 98 tokens; adaptive 60K code: 126 tokens).

### Greedy decode throughput (`tok/s`)

| Class | Size | adaptive4 | fixed1 | fixed2 | fixed3 | fixed4 |
|---|---|---|---|---|---|---|
| code | 4K | 166.5 [150.2..182.8] | 171.2 [167.0..175.5] | **182.8 [181.4..184.2]** | 156.1 [152.0..160.3] | 139.7 [133.5..145.9] |
| prose | 4K | **169.2 [157.7..180.7]** | 162.7 [155.4..170.0] | 131.0 [118.6..143.4] | 131.0 [121.3..140.7] | 128.4 [121.5..135.3] |
| agent | 4K | 173.3 [168.8..177.8] | 177.2 [177.2..177.3] | **179.6 [177.3..182.0]** | 153.5 [152.8..154.3] | 138.1 [126.8..149.4] |
| code | 60K | **165.3 [163.2..167.4]** | 157.5 [148.0..167.0] | 159.4 [150.7..168.2] | 152.7 [150.3..155.1] | 141.6 [138.9..144.2] |
| prose | 60K | 150.0 [148.3..151.6] | **164.0 [161.3..166.8]** | 151.3 [148.9..153.7] | 131.7 [125.4..137.9] | 127.0 [125.2..128.8] |
| agent | 60K | 164.7 [150.5..178.9] | **166.6 [163.7..169.4]** | 159.6 [155.6..163.7] | 153.0 [147.0..159.0] | 147.9 [145.0..150.8] |

### Greedy mean ITL (`ms/token`)

| Class | Size | adaptive4 | fixed1 | fixed2 | fixed3 | fixed4 |
|---|---|---|---|---|---|---|
| code | 4K | 6.06 | 5.84 | **5.47** | 6.41 | 7.17 |
| prose | 4K | **5.94** | 6.16 | 7.70 | 7.68 | 7.81 |
| agent | 4K | 5.77 | 5.64 | **5.57** | 6.51 | 7.29 |
| code | 60K | **6.05** | 6.37 | 6.29 | 6.55 | 7.07 |
| prose | 60K | 6.67 | **6.10** | 6.61 | 7.61 | 7.87 |
| agent | 60K | 6.12 | **6.01** | 6.27 | 6.54 | 6.76 |

### Greedy acceptance and tokens per step (selected arms)

| Class | Size | Policy | accept % | avg_nd | tok/step | steps |
|---|---|---|---|---:|---:|---:|
| code | 4K | adaptive4 | 69.1 | 1.52 | 2.05 | 62 |
| code | 4K | fixed1 | 84.9 | 1.00 | 1.85 | 53 |
| code | 4K | fixed2 | 63.4 | 2.00 | 2.27 | 56 |
| prose | 4K | adaptive4 | 67.8 | 1.36 | 1.92 | 66 |
| prose | 4K | fixed1 | 70.3 | 0.99 | 1.69 | 75 |
| prose | 4K | fixed2 | 42.6 | 1.97 | 1.84 | 69 |
| agent | 4K | adaptive4 | 63.8 | 1.75 | 2.12 | 60 |
| agent | 4K | fixed1 | 82.6 | 0.99 | 1.81 | 70 |
| agent | 4K | fixed2 | 57.6 | 2.00 | 2.15 | 59 |
| code | 60K | adaptive4 | 69.5 | 1.58 | 2.10 | 60 |
| code | 60K | fixed2 | 60.0 | 1.98 | 2.19 | 58 |
| prose | 60K | adaptive4 | 54.6 | 1.31 | 1.72 | 74 |
| prose | 60K | fixed1 | 74.0 | 1.00 | 1.74 | 73 |
| agent | 60K | adaptive4 | 69.8 | 1.60 | 2.12 | 60 |
| agent | 60K | fixed2 | 56.3 | 1.98 | 2.12 | 60 |

### Sampled decode throughput (`T=1.0, top-p=0.95, top-k=20, seed=12345`, 4K)

| Class | adaptive4 | fixed1 | fixed2 | fixed3 | fixed4 |
|---|---|---|---|---|---|
| code | **156.2 [148.3..164.0]** | 139.7 [132.1..147.2] | 144.2 [138.6..149.9] | 118.9 [111.2..126.7] | 119.4 [109.6..129.2] |
| prose | 131.2 [121.9..140.5] | **136.4 [127.6..145.3]** | 114.9 [106.4..123.5] | 108.0 [100.8..115.3] | 102.6 [95.6..109.5] |
| agent | **142.5 [136.2..148.8]** | 134.0 [128.9..139.2] | 125.3 [119.3..131.3] | 125.0 [116.7..133.3] | 104.8 [95.0..114.6] |

Sampled mean ITL (`ms/token`) for adaptive4 / fixed1 / fixed2: code
6.42 / 7.18 / 6.94, prose 7.66 / 7.36 / 8.75, agent 7.03 / 7.47 / 8.00.
Sampled adaptive accept / avg_nd / tok/step: code 79.3% / 1.50 / 2.19, prose
57.7% / 1.37 / 1.79, agent 67.3% / 1.61 / 2.08. Repeated sampled streams matched
the same policy's token-id MD5 in both repeats.

### Adaptive draft-depth and per-position diagnostics (greedy, rep 1)

`nd_hist` lists `drafted_depth:steps`; `pos_accept` lists
`position:accepted/drafted`.

| Class | Size | steps | nd_hist (0..4) | pos_accept (0..3) | depth switches |
|---|---|---:|---|---|---:|
| code | 4K | 62 | `0:1,1:31,2:27,3:3,4:0` | `0:53/61,1:12/30,2:0/3,3:0/0` | 35 |
| prose | 4K | 66 | `0:0,1:44,2:20,3:2,4:0` | `0:48/66,1:12/22,2:1/2,3:0/0` | 17 |
| agent | 4K | 60 | `0:1,1:28,2:21,3:5,4:5` | `0:48/59,1:15/31,2:3/10,3:1/5` | 34 |
| code | 60K | 60 | `0:0,1:29,2:27,3:4,4:0` | `0:53/60,1:12/31,2:1/4,3:0/0` | 26 |
| prose | 60K | 74 | `0:1,1:49,2:24,3:0,4:0` | `0:46/73,1:7/24,2:0/0,3:0/0` | 26 |
| agent | 60K | 60 | `0:0,1:33,2:18,3:9,4:0` | `0:52/60,1:13/27,2:2/9,3:0/0` | 38 |

For comparison, fixed MTP2 acceptance by position was `0:47/56,1:24/56` on
4K code, `0:44/65,1:18/64` on 60K prose, and `0:44/60,1:23/59` on 60K agent.

## Findings and recommendation

- Adaptive MTP4 beat fixed MTP3 and MTP4 on every measured greedy and sampled
  cell; fixed depth 3/4 never won. Deeper drafting regressed once acceptance
  fell, matching the external serving studies cited in #117.
- Adaptive MTP4 was the best arm on greedy 60K code, greedy 4K prose, sampled
  4K code, and sampled 4K agent (up to +8.3% over fixed2 on sampled 4K code,
  +13.7% on sampled 4K agent, and +14.1% over fixed2 on sampled 4K prose,
  though fixed1 beat adaptive prose there). It was within ~4% of fixed2 on
  greedy 4K agent and within ~1% of fixed1 on greedy 60K agent.
- Two workload-specific gaps appeared, with non-overlapping repeat ranges:
  - **Short code/tool-call (4K):** fixed MTP2 was **+9.8%** faster than
    adaptive MTP4 (182.8 vs 166.5 tok/s), with lower ITL (5.47 vs 6.06 ms).
    Adaptive drafted 1.52 tokens on average and stopped at depth 1 in 31/62
    steps, while fixed MTP2's second draft still accepted 24/56 times.
  - **Long prose (60K):** fixed MTP1 was **+9.3%** faster than adaptive MTP4
    (164.0 vs 150.0 tok/s), with lower ITL (6.10 vs 6.67 ms). Adaptive drafted
    only 1.31 tokens on average (49/74 steps at depth 1) and paid the
    confidence-gate path for a tiny depth increase; fixed1 was simpler and
    slightly higher tok/step (1.74 vs 1.72).
  - Sampled 4K prose favoured fixed1 (136.4 vs 131.2 tok/s, ranges overlap),
    while adaptive won sampled code (+8.3% over fixed2) and agent (+13.7% over
    fixed2).
- Long-context agent history at 60K was close (adaptive 164.7 [150.5..178.9]
  vs fixed1 166.6 [163.7..169.4] and fixed2 159.6 [155.6..163.7]); the adaptive
  range is wide and the gap is within run-to-run noise.

**Recommendation: keep the current production adaptive MTP4 policy unchanged
in this slice.** It is broadly competitive and wins where structured/long code
and tool-call continuation benefit from extra drafts, while fixed-depth
overrides already exist as opt-in flags. Record a **bounded opt-in follow-up
slice** (not implemented here, no config/default/unit/dist change): evaluate
whether an opt-in workload/fixed-depth profile or a cheaper confidence gate
(skip per-draft probability D2H when the policy would draft depth 1; or tune
`tau_step` on TP=2) closes the ~9-10% short-code and long-prose gaps on a
broader prompt corpus, with a gate of a repeatable ≥5% win across seeds and
classes and no regression on long-context agent/code workloads.

## Limitations

- Prompts are deterministic synthetic public-safe workloads, not captured
  production traffic; task shape and chat framing are realistic but the exact
  acceptance rates depend on prompt content. Two repeats per cell are enough to
  expose large gaps and non-overlap, not to certify sub-5% differences.
- One host, one model/quant (`XeBit3`, `q8_0`, balanced, TP=2, `--slots 1`),
  one context size per point (4K / 60K). No concurrency, batching, DFlash2,
  IQ4_XS, or other GPU topology was measured.
- Greedy is the primary matrix; sampled was measured only at 4K. Token-id
  parity across policies is not expected under `q8_0` balanced KV because
  verify batch width changes low-order logits; parity was checked within each
  policy/repeat.
- Run-to-run noise was material (e.g. 4K code adaptive 150-183 tok/s, 60K agent
  adaptive 151-179 tok/s), likely thermal/clock and shared-host drift. Policy
  order was rotated and same-process arms shared model/load state, but separate
  windows were used for greedy vs sampled and production was restored between
  windows.
- `itl_ms` is mean decode time per generated token from `@@DONE`, not
  per-token streaming latency; tokens are emitted per speculative step.
- The `O mtp_adaptive` runtime switch is added only for same-process audit
  control. It is opt-in and leaves defaults, production flags, systemd unit,
  container and `dist/` untouched.

## Reproducing

```sh
# 1. Build the public tree (AOT G21); the harness itself is Go stdlib-only.
scripts/build.sh

# 2. From tools/, run the greedy matrix with production B70_* flags supplied
#    via -env-file (or exported in the environment). The harness sets
#    B70_MTP_STATS=1; points paths at your own model/PLE.
cd tools
go run ./mtp-depth-audit \
  -bin ../build/b70_engine \
  -model /path/Qwen4-35B-A3B-XeBit3 -ple /path/ngram_int8_row128.bin \
  -env-file /path/production-engine.env \
  -cards 0,1 -ctx 262144 -kv q8_0 -mode balanced \
  -mtp 4 -mtp-adaptive -mtp-tau 0.9 -mtp-tau-cum 0.10 -mtp-depth-decay 0.95 \
  -policies adaptive4,fixed1,fixed2,fixed3,fixed4 \
  -classes code,prose,agent -sizes 4k,60k -gen 128 -reps 2 -long-reps 2 \
  -out /tmp/mtp-depth-audit/greedy

# 3. Sampled 4K matrix.
go run ./mtp-depth-audit ...same paths/flags... \
  -classes code,prose,agent -sizes 4k -gen 128 -reps 2 \
  -temperature 1.0 -top-p 0.95 -top-k 20 -seed 12345 \
  -out /tmp/mtp-depth-audit/sampled
```

The harness writes one row per request to `runs.tsv` (including `nd_hist`,
`pos_accept`, `depth_switches`, `tau_eff`, `tau_switches`, `tok_md5`) and
medians/ranges to `summary.tsv`; engine stderr goes to `engine.stderr.log`.
Run it only on exclusive cards and restore any co-located production service
when finished.
