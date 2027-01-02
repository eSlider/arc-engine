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
  -bin ../build/arc-engine \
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

## #153 — opt-in calibrated cost-aware adaptive draft depth (clean negative)

Part of epic #101 (H1 from external scan 5). This slice evaluates an opt-in,
default-off cost-aware MTP depth policy on the same production profile as #117,
extends the audit diagnostics/harness (`pmax_bins`, `cost_policy`, `costN` and
`mtp0` policies, `184k` matrix), and records a **clean negative**: the policy is
kept only as an opt-in evaluation path behind `B70_MTP_COST_POLICY=1`; no
engine default, production configuration, systemd unit, container, `dist/`
artifact, or DFlash2 path was changed.

### Policy under test

`AdaptiveMtpConfig::cost_policy` (host code in `shared/xe2_ops.hpp`, wired in
`decode_step_mtp_impl`; disabled by default, requires adaptive MTP):

- **Calibrated acceptance curve.** Draft `p_max` maps through a monotone
  piecewise-linear 5-knot curve (`q(p_max)` knots at `p = 0, 0.25, 0.5, 0.75,
  1` default `{0.10, 0.28, 0.48, 0.68, 0.95}`) and a per-position conditional
  survival factor `{1.00, 0.60, 0.30, 0.15}` for draft slots `d = 0..3`.
  Calibration was derived from the baseline `B70_MTP_STATS` `pmax_bins`
  histograms and fixed-depth `pos_accept` ratios:
  `bin (p_max) 0..7 = 0:0/9, 1:11/55 (20.0%), 2:42/97 (43.3%), 3:72/137
  (52.6%), 4:46/87 (52.9%), 5:50/88 (56.8%), 6:54/67 (80.6%), 7:294/321
  (91.6%)` on baseline adaptive 4K+60K greedy runs. Fixed-depth conditional
  slot survival falls from ~0.67–0.84 at slot 0 to ~0.43–0.51 at slot 1,
  ~0.17–0.25 at slot 2, and ~0–0.10 at slot 3.
- **Concave verify-row cost vs acceptance.** Marginal verify-row cost is
  `row(d) = cost_row_ms * cost_row_decay^d` (default `1.0 * 0.86^d`); one MTP
  draft pass is `cost_draft_ms = 1.5`, reference per-token step time is
  `cost_token_ms = 6.0`, safety `cost_margin = 1.0`. A draft is kept when its
  expected accepted-token value `P_d * cost_token_ms` covers the marginal
  verify-row cost; drafting continues only when the predicted next slot
  `P_d * q_next * cost_token_ms` covers `draft + next verify row`, bounded to
  `[0, max_nd]` (no depth beyond the MTP cap or remaining tokens).
- **Per-request recovery.** A deterministic EWMA scale (clamped `[0.35, 1.60]`)
  compares observed accepted drafts with the policy's predicted expected
  accepted count: a miss lowers the scale quickly (alpha 0.55) and a hit
  increases it again (alpha 0.40; faster right after a low-acceptance step) to
  retry deeper before staying conservative. State is reset per request, and is
  pure host arithmetic over `p_max` and observed acceptance — no wall-clock or
  random input, so one request/seed is deterministic.
- **Verification contract.** Target verification, sampling, penalties and
  structured-output paths are untouched; the policy only changes draft depth.
  Legacy adaptive behavior is bit-identical when `cost_policy` is off.
- **Opt-in controls.** `B70_MTP_COST_POLICY=1` enables the policy (default
  off); optional calibration overrides are `B70_MTP_COST_CAL` (5 comma values),
  `B70_MTP_COST_POS` (4 values), `B70_MTP_COST_ROW_MS`,
  `B70_MTP_COST_ROW_DECAY`, `B70_MTP_COST_DRAFT_MS`,
  `B70_MTP_COST_TOKEN_MS`, `B70_MTP_COST_MARGIN`; runtime `O mtp_cost_policy
  0|1` exists only for same-process audit control. Host tests cover the curve,
  concave row cost, decisions, bounds, determinism, recovery/reset,
  diagnostics, and legacy compatibility.

### Method

2x Intel Arc B580, AOT `intel_gpu_bmg_g21`, TP=2, Qwen4 XeBit3 + int8 PLE,
`--ctx 262144 --kv q8_0 --mode balanced --slots 1`, production `B70_*` env;
same binary for all arms (`79a8684` + this slice). One production-profile
window per matrix after an off-peak UTC check; production service restored and
health-checked after every window. Same-process policies were rotated per cell
and request state reset between arms (`R`). 4K cells: medians of 2 repeats;
60K/184K cells: 1 repeat (run-to-run noise is material at 60K/184K; see
Limitations). Prompt classes/sizes are the existing deterministic synthetic
code/prose/agent prompts (4K actual 3,956/4,022/4,028; 60K 59,739/60,178/60,031;
184K agent 184,049 tokens). `B70_MTP_STATS=1` was set for every arm.

### Results — production-profile greedy (`tok/s`, median)

| Class | Size | adaptive4 (production) | cost4 (opt-in) | Δ cost vs adaptive | fixed1 | fixed2 | fixed3 | fixed4 |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| code | 4K | **187.31** | 184.45 | −1.53% | 182.38 | 183.47 | 173.06 | 145.36 |
| prose | 4K | **178.80** | 157.54 | −11.89% | 167.22 | 157.86 | 147.06 | 143.47 |
| agent | 4K | 184.22 | 183.15 | −0.58% | **188.37** | 180.55 | 165.45 | 156.81 |
| code | 60K | 170.94 | **181.21** | +6.01% | 174.25 | 170.67 | 151.23 | 145.59 |
| prose | 60K | 156.48 | 157.30 | +0.52% | **158.70** | 151.22 | 136.73 | 131.79 |
| agent | 60K | **179.61** | 170.51 | −5.07% | 169.33 | 164.91 | 157.64 | 154.76 |
| agent | 184K | 128.73 | 131.82 | +2.40% | 140.43 | 132.82 | **140.67** | 135.86 |

Acceptance / depth context (greedy, final greedy matrix; `accept% / avg_nd /
tok_per_step`):

| Cell | adaptive4 | cost4 |
|---|---|---|
| code 4K | 69.15% / 1.516 / 2.048 | 69.57% / 1.460 / 2.016 |
| prose 4K | 67.78% / 1.364 / 1.924 | 57.95% / 1.158 / 1.671 |
| agent 4K | 63.81% / 1.750 / 2.117 | 71.91% / 1.413 / 2.016 |
| code 60K | 69.47% / 1.583 / 2.100 | 75.86% / 1.426 / 2.082 |
| prose 60K | 54.64% / 1.311 / 1.716 | 65.88% / 1.197 / 1.789 |
| agent 60K | 69.79% / 1.600 / 2.117 | 65.96% / 1.446 / 1.954 |
| agent 184K | 72.73% / 1.397 / 2.016 | 65.91% / 1.275 / 1.841 |

### Results — sampled (`T=1.0, top-p=0.95, top-k=20, seed=12345`)

4K medians of 2 repeats; 60K/184K single repeat (60K fixed arms were a separate
window/process; compare within the adaptive/cost pair, not cross-window
absolute times):

| Class | Size | adaptive4 | cost4 | Δ | fixed1 | fixed2 | fixed3 | fixed4 |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| code | 4K | **164.46** | 138.73 | −15.65% | 151.76 | 151.65 | 125.77 | 129.15 |
| prose | 4K | 143.92 | 131.31 | −8.76% | **149.05** | 127.12 | 112.51 | 110.06 |
| agent | 4K | **146.25** | 143.25 | −2.05% | 136.77 | 133.56 | 122.70 | 113.97 |
| code | 60K | 127.32 | **134.20** | +5.40% | 139.60 | 137.71 | 121.28 | 114.76 |
| prose | 60K | **131.96** | 122.47 | −7.19% | 132.07 | 120.01 | 120.53 | 108.37 |
| agent | 60K | 118.92 | **135.34** | +13.81% | 137.89 | 143.47 | 127.58 | 131.87 |
| agent | 184K | 120.23 | **127.38** | +5.95% | — | — | — | — |

The 60K/184K sampled differences are single-repeat and mixed in sign; the
repeatable, consistent regression is short-context natural/prose and sampled
code, where different verify widths change the balanced `q8_0` token stream
and the cost policy's depth schedule lands on lower-acceptance continuations
(e.g. 4K prose cost4 accept 57.95%, tok/step 1.671 vs adaptive 67.78%, 1.924;
4K sampled code −15.65% with non-overlapping repeat ranges).

### Parity, determinism, profiling and build gates

- **Lossless f16 exact parity.** `--mode lossless --kv f16 --ctx 8192`, 4K
  greedy, policies `mtp0`, `adaptive4`, `cost4`, `fixed1`: token-id MD5 identical
  across every policy/class (`code e9971a33d1`, `prose 5f9f5f9ccb`, `agent
  b112418b92`); `mtp0` runs at 104.8–107.4 tok/s vs adaptive 133.0–175.0 and
  cost 138.2–168.5. The policy never changes target verification.
- **q8_0 determinism.** Repeated greedy and sampled 4K runs of each policy
  produced identical `tok_md5` (and identical acceptance/depth histograms);
  cross-policy MD5s differ as expected from balanced `q8_0` verify-width
  non-invariance. The env opt-in check (`B70_MTP_COST_POLICY=1` with the
  `adaptive4` policy name) reported `cost_policy=1` and the same `tok_md5`
  (`2302874c09`) as the runtime-toggled `cost4` agent 4K arm.
- **`B70_PROF` evidence.** 4K agent, profiled single request: adaptive decode
  `mtp_layer 0.530 ms/step` (85.1 launches/step), `mtp_lm_head 0.274`,
  `launches 1094.1/step`, `gpu_busy 13.465 ms/step` (56.2% of GPU span);
  cost decode `mtp_layer 0.518`, `mtp_lm_head 0.260`, `launches 1088.9/step`,
  `gpu_busy 13.158 ms/step` (55.3%). The profiler itself inflates wall/gaps via
  per-launch events, so only launch counts/kernel buckets are compared (see
  `docs/launch-overhead.md`); the draft/verify buckets are a small share and
  do not contain an unexploited cost-model win.
- **AOT G21 and spills.** `scripts/build.sh` AOT G21 succeeded (5m10s);
  `scripts/verify-aot.sh` passed. Spill gate: 19 images, 2,019 kernels, 3
  spilling (`GqaFlashAttn256Fa2Kernel<0/1>` prefill 35,520/26,816 B and
  `QsaSparseAttn256XmxQ8Kernel` prefill 1,152 B), total 63,488 B — all three
  pre-existing prefill kernels; the slice changes no device kernel and adds 0
  new spills.
- **Host tests.** `shared/test_shared_cpu.cpp` adds
  `test_adaptive_mtp_cost_policy` (calibration curve monotonicity/clamping,
  concave row cost, keep/drop/continue decisions, `max_nd` bound, position
  scaling, determinism/recovery/reset, legacy `cost_policy=0` compatibility,
  `pmax_bins`/`cost_policy` diagnostics) and passes. Go tool tests/vet pass.

### Conclusion

**Clean negative.** The calibrated cost-aware policy shows isolated long-context
wins (60K code greedy +6.0%, 60K agent sampled +13.8%, 184K sampled +6.0%,
184K greedy +2.4%), but those are single-repeat mixed-sign cells while short
natural/prose and sampled code regress repeatably (−8.8% to −15.7%) because
the changed verify-width schedule alters balanced `q8_0` continuations. It
does not meet the repeatable >=1% decode gate without natural/verbatim
regression. The baseline still has genuine long-context headroom — at 184K
greedy agent fixed1/fixed3 reach 140.4/140.7 tok/s vs adaptive 128.7 — but
this policy does not capture it; a future slice would need lossless/batch-
invariant verification or a stronger per-position/per-request acceptance model
and a broader prompt corpus before shipping. Keep the opt-in helper, harness
extensions and host tests as default-off evaluation code; production adaptive
MTP4 remains unchanged.

## #155 — edit-aware prompt lookup on the MTP path (opt-in, clean negative)

Part of epic #101 (H2). `B70_MTP_LOOKUP=1` (default off) adds an edit-aware
suffix + MTF/recent-priority prompt-lookup proposal source on the production
MTP path. It builds on public `PromptLookup`/`LookupShadow` and
`lookup_wins()` accounting without changing target verification, protocol,
snapshots or model formats; the existing exact n-gram `PromptLookup` stays
unchanged for the DFlash2 path when the flag is off. Defaults, production
config/unit/container/dist and DFlash2 are untouched.

### Proposal source and MTP integration

- `EditAwarePromptLookup` (`b70-engine/src/models/qwen4_dflash2_host.hpp`):
  suffix tables for lengths 2..n (default n=4 via `B70_LOOKUP_N`), each bounded
  to 16,384 keys; up to four candidate follower positions per key in
  recency/MTF order; append-only incremental sync with rewind rebuild; every
  candidate is fully re-checked against the history, so hash collisions or
  stale entries only lose proposals. Longest available continuation wins
  (ties: longer suffix, then MTF order); acceptance promotes the winning
  candidate (`note_accepted`). Shorter-suffix fallback re-syncs after local
  1-4-token edits, while multi-candidate buckets keep older copies when a newer
  retry overwrote the exact map entry.
- `decode_step_mtp_impl`: when a proposal has >= 2 tokens and its
  shadow-calibrated yield keeps up with MTP drafting
  (`mtp_lookup_calibrated && lookup_wins(lk_nd, mtp_lk_yield, mtp_yield)`, where
  `mtp_lk_yield` starts at 0 and only rises from `LookupShadow` scores on
  ordinary MTP steps), the Layer-40 draft pass is skipped and the lookup tokens
  enter the existing exact verify/commit/resync path. Pictures, JSON/structured
  output, sampling penalties, speed-mode relaxed acceptance and cost-policy
  calibration fall back to normal MTP drafting. `MTP_STATS` appends lookup
  counters only when the flag is enabled.

### Host trace benchmark (`tools/mtp-lookup-trace`, no GPU)

Deterministic public-safe pseudo-token streams: 4K/60K prompt/history shapes,
512-token continuations, n=4, max proposal 4. `code` and `agent` copy/edit
tool-schema/retry spans; `natural` is mostly fresh prose with short phrase
copies; `random-edit` repeats one template with local 1-4-token edits.
`sync ms` is the one-time first-query index build; `host us/step` excludes that
first bulk sync. Values are from one run on the host CPU (median; mean stayed
within 0.08-1.24 us/step).

| class | history | index | steps | avg prop | hit% | useful>=2% | acc/step | acc/draft | sync ms | host us/step | entries |
|---|---:|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| code | 4K | exact-ngram | 204 | 2.23 | 55.9 | 55.9 | 1.50 | 0.676 | 0.18 | 0.10 | 1302 |
| code | 4K | edit-suffix-mtf | 167 | 2.96 | 74.3 | 74.3 | 2.06 | 0.695 | 1.07 | 0.37 | 3133 |
| agent | 4K | exact-ngram | 190 | 2.12 | 53.2 | 53.2 | 1.69 | 0.799 | 0.11 | 0.08 | 1012 |
| agent | 4K | edit-suffix-mtf | 152 | 2.92 | 73.0 | 73.0 | 2.36 | 0.809 | 1.27 | 0.43 | 2469 |
| natural | 4K | exact-ngram | 261 | 1.67 | 42.1 | 41.8 | 0.96 | 0.572 | 0.08 | 0.08 | 869 |
| natural | 4K | edit-suffix-mtf | 199 | 2.99 | 74.9 | 74.9 | 1.57 | 0.524 | 0.45 | 0.34 | 2001 |
| random-edit | 4K | exact-ngram | 176 | 2.38 | 59.7 | 59.7 | 1.90 | 0.801 | 0.11 | 0.13 | 790 |
| random-edit | 4K | edit-suffix-mtf | 152 | 2.99 | 75.0 | 75.0 | 2.36 | 0.791 | 0.76 | 0.43 | 1861 |
| code | 60K | exact-ngram | 199 | 2.16 | 54.3 | 54.3 | 1.57 | 0.726 | 4.84 | 0.08 | 8369 |
| code | 60K | edit-suffix-mtf | 168 | 3.11 | 78.6 | 78.0 | 2.04 | 0.656 | 14.08 | 0.74 | 18880 |
| agent | 60K | exact-ngram | 184 | 2.24 | 56.0 | 56.0 | 1.78 | 0.794 | 0.82 | 0.11 | 1802 |
| agent | 60K | edit-suffix-mtf | 145 | 3.12 | 77.9 | 77.9 | 2.52 | 0.810 | 14.04 | 0.48 | 4208 |
| natural | 60K | exact-ngram | 258 | 1.67 | 41.9 | 41.9 | 0.98 | 0.588 | 0.88 | 0.07 | 2302 |
| natural | 60K | edit-suffix-mtf | 197 | 3.00 | 75.1 | 75.1 | 1.59 | 0.531 | 14.59 | 0.72 | 4606 |
| random-edit | 60K | exact-ngram | 191 | 2.17 | 54.5 | 54.5 | 1.68 | 0.773 | 1.22 | 0.09 | 2239 |
| random-edit | 60K | edit-suffix-mtf | 167 | 2.77 | 69.5 | 69.5 | 2.06 | 0.745 | 13.90 | 0.41 | 4508 |

Host proposal cost is 0.34-0.74 us/step (one-time 1.1-14.6 ms full-history
index build) with bounded memory (max 18,880 entries observed, hard cap
3 x 16,384 at n=4). On these synthetic streams edit-aware suffix+MTF raises
accepted drafts/step 23-64% over exact n-gram (code 4K 1.50->2.06, agent 4K
1.69->2.36, random-edit 4K 1.90->2.36), at similar or better acceptance per
draft on code/agent. The natural stream is synthetic and over-repetitive, so
its trace gain is not a production claim; it only bounds non-repeat host
overhead.

### Same-binary production-profile A/B

2x Intel Arc B580, AOT `intel_gpu_bmg_g21`, Qwen4-35B-A3B XeBit3, TP=2,
ctx 262144, `q8_0` balanced, MTP4 adaptive (`tau 0.90`, `tau_cum 0.10`,
decay 0.95), production `B70_*` env, same binary with `B70_MTP_LOOKUP=0`
(off) vs `=1` (on). Deterministic public-safe code/prose/agent prompts:
4K = 3,956/4,022/4,028 tokens, 60K = 59,739/60,178/60,031 tokens; 128
generated tokens; medians of 2 repeats per cell/arm. Greedy and sampled
(`T=1.0, top-p=0.95, top-k=20, seed=12345`) were separate windows/processes.

| class | size | mode | off tok/s | on tok/s | delta | ITL ms off→on | lookup steps | drafted/accepted | accept% off→on |
|---|---|---|---:|---:|---:|---|---:|---|---|
| code | 4K | greedy | 185.64 | 188.71 | +1.65% | 5.387→5.299 | 0 | 0/0 | 69.15→69.15 |
| prose | 4K | greedy | 181.54 | 185.18 | +2.01% | 5.509→5.401 | 0 | 0/0 | 67.78→67.78 |
| agent | 4K | greedy | 189.91 | 180.80 | −4.80% | 5.268→5.534 | 1 | 4/0 | 63.81→61.47 |
| code | 60K | greedy | 172.88 | 174.25 | +0.79% | 5.791→5.741 | 1 | 4/0 | 69.47→68.04 |
| prose | 60K | greedy | 150.79 | 148.38 | −1.60% | 6.633→6.742 | 0 | 0/0 | 54.64→54.64 |
| agent | 60K | greedy | 177.27 | 166.42 | −6.12% | 5.643→6.011 | 5 | 20/3 | 69.79→60.55 |
| code | 4K | sampled | 163.38 | 166.62 | +1.98% | 6.121→6.002 | 3 | 12/8 | 79.31→78.02 |
| prose | 4K | sampled | 144.00 | 147.37 | +2.34% | 6.945→6.791 | 0 | 0/0 | 57.73→57.73 |
| agent | 4K | sampled | 154.00 | 144.81 | −5.97% | 6.494→6.906 | 2 | 8/0 | 67.35→61.17 |
| code | 60K | sampled | 146.28 | 140.42 | −4.01% | 6.842→7.122 | 0 | 0/0 | 70.00→70.00 |
| prose | 60K | sampled | 134.92 | 137.35 | +1.80% | 7.412→7.282 | 0 | 0/0 | 60.64→60.64 |
| agent | 60K | sampled | 135.30 | 132.74 | −1.89% | 7.393→7.534 | 0 | 0/0 | 57.43→57.43 |

Lookup ran on 0-5 steps per 128-token request: calibrated yield (EWMA from
`LookupShadow` scores, shown in `MTP_STATS`) stayed below the drafting yield
(`mtp_yield` 0.72-1.69 vs lookup yield 0.47-2.25) on most cells. When it did
fire, accepted drafts were low or zero on agent cells (sampled agent 4K: 2
steps, 8 drafted, 0 accepted; greedy agent 60K: 5 steps, 20 drafted, 3
accepted) and the larger verify width lowered acceptance/throughput. The one
positive coding-agent cell (sampled code 4K +1.98%, 3 steps, 8/12 accepted)
is isolated and does not offset repeatable agent regressions; the small
prose/code positive cells are within 2 repeats' timing noise (no lookup steps
fired there).

### Parity, determinism and build gates

- **Lossless f16 fixed-policy-width identity.** `--mode lossless --kv f16
  --ctx 8192`, fixed MTP4 (`--mtp 4`, adaptive off), 4K greedy, off vs on:
  token-id MD5 identical for code (`d259fba53b`), prose (`242101704f`) and
  agent (`b112418b92`). The on arm scored shadow proposals during the run
  (`lookup_yield` 0.20-0.40, `mtp_yield` 0.78-1.49) and declined to skip the
  draft pass because calibrated yield did not beat drafting; target
  verification is unchanged.
- **q8_0 determinism.** Both repeats of every off and on cell produced
  identical `tok_md5` and identical acceptance/depth histograms. Cross-arm
  MD5 matches in 10/12 cells; it differs only in greedy agent 60K
  (`b60f958448` off → `ee23b1a910` on) and sampled agent 4K
  (`2f39792e03` off → `993367a749` on), cells where lookup skipped drafting;
  balanced `q8_0` verify-width non-invariance explains cross-arm differences
  while per-policy determinism holds.
- **AOT G21 and spills.** `scripts/build.sh` AOT G21 succeeded;
  `scripts/verify-aot.sh` passed. Spill gate: 19 images, 2,019 kernels,
  3 spilling (`GqaFlashAttn256Fa2Kernel<0/1>` prefill 35,520/26,816 B and
  `QsaSparseAttn256XmxQ8Kernel` prefill 1,152 B), total 63,488 B — all
  pre-existing prefill kernels; no device kernel changed, 0 new spills.
- **Host tests.** `shared/test_shared_cpu.cpp` adds
  `test_mtp_edit_aware_prompt_lookup` (multi-candidate longest continuation,
  MTF promotion, suffix fallback after edits, bounded append-only index,
  collision/stale safety, reset/shadow contract) and passes. Go `go test
  -race ./...` and `go vet ./...` pass, including new
  `tools/mtp-lookup-trace` tests and extended `tools/mtp-depth-audit` lookup
  accounting tests; `git diff --check` is clean.

### Conclusion

**Clean negative for shipping.** The host trace shows a real proposal-quality
and host-cost headroom for edit-aware suffix+MTF on synthetic repeat/edit
streams, and the opt-in MTP path is lossless and deterministic. On the
production-profile 4K/60K matrix, however, calibrated lookup still fired on
low-evidence agent steps (sometimes with zero accepted drafts), and coding-
agent decode/ITL regressed on the greedy agent cells (−4.8% 4K, −6.1% 60K)
and sampled agent 4K (−6.0%)/code 60K (−4.0%) without a repeatable coding-agent
win; the natural/prose deltas were small and mixed-sign (within repeat noise
where lookup never fired). Keep the opt-in helper, trace tool and tests as
default-off evaluation code; production adaptive MTP4 remains unchanged. A
future slice would need a stricter shadow-calibration gate (more than one
scored proposal / per-step confidence) and a broader real coding-agent corpus
before retrying this proposal source.

## #159 — narrow MTP verify-step M=2..5 profile and opt-in DC-GDN (clean negative, 2026-12-22)

Part of epic #101 (H5 from external scan 5). This slice profiles the
production MTP4 verify widths `M=2..5` (anchor + 1..4 drafts) and evaluates one
bounded, default-off reuse candidate: `B70_MTP_DCGDN=1`, which extends the
existing two-slab deferred-commit GDN (DC-GDN) path from DFlash-2 and legacy
MTP `M=2` to all MTP verify widths `M=2..5`. The flag is opt-in; no engine
default, production configuration, unit, container, `dist/` artifact, DFlash2
path, snapshot/protocol/format or device kernel changed.

### Baseline and profile method

- Public `main` `0ce787a` built as AOT `intel_gpu_bmg_g21`; 2x Arc B580,
  Qwen4-35B-A3B XeBit3 + int8 PLE, `--ctx 262144 --kv q8_0 --mode balanced
  --mtp 4 --mtp-adaptive --mtp-tau 0.9 --mtp-tau-cum 0.10 --mtp-depth-decay
  0.95 --cvec --cvec-layers 1 39`, `--slots 1`, full production `B70_*` env.
- `tools/mtp-depth-audit` now accepts `-cvec`, `-cvec-layers` and a
  deterministic public-safe `verbatim` prompt class (reference block copy
  regression cell) in addition to `code`, `prose`, `agent`.
- `B70_PROF=1` gives per-kernel bucket time and launch counts. The profiler
  disables `discard_events` and inflates profiled wall time, so only bucket
  kernel times and launch counts are compared; step time and throughput come
  from unprofiled runs.
- Unprofiled baseline (`0ce787a`, production env, agent prompt): greedy 4K
  154.28 tok/s / 6.482 ms ITL, 60K 160.25 tok/s / 6.240 ms; sampled 4K
  128.18 tok/s / 7.802 ms, 60K 134.13 tok/s / 7.456 ms. Exact prompts:
  4,028 / 60,031 tokens.

### Verify-step M=2..5 profile (`B70_PROF`, 60K agent greedy)

Fixed MTP caps isolate verify width: `fixed1 -> M=2`, `fixed2 -> M=3`,
`fixed3 -> M=4`, `fixed4 -> M=5`; sampled buckets are within ~1-3 % of the
greedy values.

| Bucket (ms/step) | M=2 | M=3 | M=4 | M=5 |
|---|---:|---:|---:|---:|
| `moe_router` (router GEMM + route/top-k) | 0.342 | 0.358 | 0.372 | 0.431 |
| `moe_gate_up` | 0.925 | 1.515 | 1.678 | 1.868 |
| `moe_down` | 0.611 | 0.959 | 1.043 | 1.085 |
| `shexp_gate_up` / `shexp_down` | 0.389 / 0.190 | 0.433 / 0.227 | 0.527 / 0.225 | 0.546 / 0.255 |
| `qsa_indexer` | 0.832 | 0.928 | 1.023 | 1.099 |
| `qsa_attn` | 0.576 | 0.650 | 0.718 | 0.787 |
| `qsa_qkv` | 0.172 | 0.175 | 0.180 | 0.192 |
| `gdn_qkv_gate` | 0.659 | 0.675 | 0.724 | 0.729 |
| `gdn_fused` (conv + recurrence + norm/gate) | 0.264 | 0.328 | 0.376 | 0.419 |
| `gdn_out` | 0.244 | 0.259 | 0.299 | 0.319 |
| `gdn_beta_alpha` | 0.097 | 0.107 | 0.121 | 0.132 |
| `mtp_gdn_replay` | 0.053 | 0 | 0 | 0 |
| `hc_up` / `hc_down_inject` / `hc_combine` | 0.583 / 0.580 / 0.174 | 0.623 / 0.619 / 0.179 | 0.652 / 0.670 / 0.189 | 0.719 / 0.736 / 0.200 |
| `lm_head` (verify target) | 0.612 | 0.623 | 0.632 | 0.639 |
| `mtp_layer` (draft + resync; launches) | 0.354 (50.4) | 0.599 (88.5) | 0.842 (124.9) | 1.084 (161.2) |
| `mtp_lm_head` (draft; launches) | 0.145 (10.9) | 0.288 (21.8) | 0.434 (33.0) | 0.569 (43.3) |
| `mtp_eh` (MTP embedding/projection; launches) | 0.055 (12.0) | 0.089 (19.6) | 0.120 (26.0) | 0.155 (33.3) |
| decode launches/step | 1045.2 | 1097.2 | 1154.9 | 1209.5 |

`tp_allreduce_attn` + `tp_allreduce_moe` measured 5.89 at M=2, 7.68 at M=3,
8.52 at M=4 and 6.74 ms/step at M=5 in the same runs (the profiled sync pair
is noisy and inflated; unprofiled steps are ~2x faster than profiled wall, so
these are not quoted as a real cost). The clean read from the table is:

- **Verify width adds batched work, not per-row launches.** `moe_router`
  (80 launches/step: 40 router GEMMs + 40 `moe_route` calls), `moe_gate_up`
  (80), `moe_down` (80), HC mixes (81 each), QSA and GDN launch counts are
  constant across M=2..5. The +52..55 launches per extra draft pass
  (`mtp_layer` +37, `mtp_lm_head` +11, `mtp_eh` +7) are the draft loop, not
  the verify trunk. Public `main` has no separate expert-group setup kernel: the
  route ids/weights are written by `moe_router` and consumed directly. The
  duplicate-expert reuse attempt was already closed negative (#109).
- **Verify work is dominated by irreducible MoE/weight traffic, HC/QSA/GDN
  and TP collectives.** At M=5, MoE + shared expert = 4.185 ms/step (22 % of
  profiled `gpu_busy=19.074`), QSA = 2.277, HC = 1.659, GDN = 1.599,
  `lm_head` = 0.639; draft MTP buckets total 1.808. The GDN ring-vs-DC state
  write delta visible between M=2 and M=5 is only 0.155 ms/step in
  `gdn_fused` (0.8 % of profiled `gpu_busy`), before any partial-accept
  replay, so this is a small headroom class rather than a 2 % wall lever.
- **Adaptive MTP4 at 184K (agent greedy):** 56 steps, `nd_hist`
  `0:1,1:29,2:18,3:8,4:0` (verify M=2/3/4/5 weighted mean ~2.3), 1079.8
  launches/step, `qsa_indexer` 2.246, `qsa_attn` 0.897, `moe_gate_up` 1.231,
  `moe_down` 0.788, `gdn_fused` 0.301, `lm_head` 0.618 ms/step. Sampled
  184K had `nd_hist 0:0,1:28,2:6,3:3,4:1`; the split is the same (long-context
  QSA indexer grows, verify MoE remains the largest kernel family).

### Candidate under test: `B70_MTP_DCGDN=1`

Default off. `shared/deadwork.hpp` predicates (`mtp_defer_gdn_enabled`,
`gdn_verify_uses_dc`) gate the existing DC-GDN machinery in
`b70-engine/src/models/qwen4_graph.hpp`:

- With the flag on, MTP verify allocates the 2-slab SSM pair (`n_ssm_slabs=2`
  instead of the `1 + mtp_draft` ring) and routes Q/K/V/g/beta of verify rows
  into the existing replay slice; `gdn_step` writes only the final `S_M` to
  the alternate slab.
- After exact target verification, full acceptance (`k_accept == M_ver`)
  flips the active slab O(1); partial acceptance replays the first `k_accept`
  stored rows on the untouched active slab. This is the same deferred-commit
  contract already used by DFlash-2 and legacy MTP `M=2`; per-row GDN
  arithmetic, target verification, sampling, acceptance and the `M=1` path
  are unchanged. Default-off and DFlash paths are bit-identical to baseline.
- VRAM: `Loaded ... VRAM=18.99 GiB` (off) -> `18.82 GiB` (on), ~0.17 GiB
  lower from the two-slab SSM state pair.

Host tests cover the flag/width/slab predicates and default/DFlash
compatibility; `shared/test_shared_cpu.cpp` passes, Go `go test -race ./...`
and `go vet ./...` pass, `git diff --check` is clean. AOT G21 build and
`scripts/verify-aot.sh` pass; spill gate is unchanged: 19 images, 2,019
kernels, 3 pre-existing prefill spills, 63,488 B total, 0 new spills (no
device kernel changed).

### Parity and determinism gates

- **Lossless f16 exact parity** (`--mode lossless --kv f16 --ctx 8192`, 4K,
  128 tokens, five policies `adaptive4,fixed1..fixed4`, code/prose/agent):
  token-id MD5 is identical for baseline `0ce787a`, candidate default-off and
  `B70_MTP_DCGDN=1` across every policy/class: code `b63925ba15`, prose
  `9ad74306c1`, agent `0a4abfc69e`. This covers MTP verify widths M=2..5 and
  both full-accept and partial-accept GDN commits.
- **Balanced q8_0 parity and determinism:** off vs on token MD5 and
  acceptance/depth histograms are identical in every measured cell (greedy
  and sampled, 4K/60K/184K, code/prose/agent/verbatim); repeats are
  deterministic and the default-off candidate matches baseline MD5s (e.g.
  agent greedy 4K `0876a73bfa`, 60K `89e29f4b7c`; sampled 4K `fbe5ccaa8f`,
  60K `99b983ef64`). Because target verification and arithmetic are
  bit-identical, quality and needle behaviour are unchanged by construction;
  no sampling/verification semantics changed.

### Same-binary production-profile A/B (`0ce787a` + candidate, flag off vs on)

2x B580, AOT G21, XeBit3 + int8 PLE, TP=2, ctx 262144, q8_0 balanced, cvec,
production `B70_*` env; 4K/60K/184K, greedy and sampled, code/prose/agent plus
verbatim-copy; 4K medians of 2 reps, 60K/184K 1 rep. All cells had identical
steps/acceptance/avg_nd and token MD5 between arms. Two windows were run to
separate the flag from process-order drift:

**Full matrix (first window; greedy arms ran off->on, sampled arms on->off,
so later-process warm-up/drift affects absolute deltas):**

| Mode | Class | Size | off tok/s | on tok/s | delta |
|---|---|---:|---:|---:|---:|
| greedy | code | 4K | 188.16 | 192.21 | +2.15% |
| greedy | prose | 4K | 157.42 | 175.78 | +11.66% |
| greedy | agent | 4K | 168.48 | 182.55 | +8.35% |
| greedy | verbatim | 4K | 241.42 | 247.16 | +2.38% |
| greedy | code | 60K | 155.16 | 179.01 | +15.37% |
| greedy | prose | 60K | 152.50 | 165.36 | +8.43% |
| greedy | agent | 60K | 145.25 | 162.55 | +11.91% |
| greedy | verbatim | 60K | 250.17 | 237.64 | −5.01% |
| greedy | code | 184K | 135.81 | 149.86 | +10.34% |
| greedy | prose | 184K | 133.61 | 140.24 | +4.96% |
| greedy | agent | 184K | 147.59 | 152.91 | +3.60% |
| sampled | code | 4K | 145.12 | 138.55 | −4.53% |
| sampled | prose | 4K | 147.88 | 135.20 | −8.58% |
| sampled | agent | 4K | 137.52 | 126.62 | −7.93% |
| sampled | verbatim | 4K | 216.36 | 223.09 | +3.11% |
| sampled | code | 60K | 147.53 | 135.30 | −8.29% |
| sampled | prose | 60K | 151.63 | 134.32 | −11.42% |
| sampled | agent | 60K | 146.10 | 137.24 | −6.07% |
| sampled | verbatim | 60K | 211.88 | 210.75 | −0.53% |
| sampled | code | 184K | 140.84 | 134.59 | −4.44% |
| sampled | prose | 184K | 121.83 | 120.30 | −1.26% |
| sampled | agent | 184K | 120.67 | 113.86 | −5.65% |

The greedy and sampled signs flip with arm order (later process faster),
confirming process-order thermal/cache drift; the full matrix therefore does
not show a consistent flag effect.

**Confirmation window (warm-up run first, 4K/60K, alternating order with
off->on greedy and on->off sampled, all four classes incl. verbatim):**

| Mode | Class | Size | off tok/s | on tok/s | delta |
|---|---|---:|---:|---:|---:|
| greedy | code | 4K | 181.42 | 186.68 | +2.90% |
| greedy | prose | 4K | 173.45 | 175.19 | +1.00% |
| greedy | agent | 4K | 176.63 | 178.95 | +1.31% |
| greedy | verbatim | 4K | 243.82 | 251.54 | +3.16% |
| greedy | code | 60K | 170.23 | 178.43 | +4.82% |
| greedy | prose | 60K | 170.28 | 160.24 | −5.90% |
| greedy | agent | 60K | 157.25 | 154.94 | −1.47% |
| greedy | verbatim | 60K | 241.08 | 222.14 | −7.86% |
| sampled | code | 4K | 146.14 | 146.24 | +0.07% |
| sampled | prose | 4K | 142.37 | 147.17 | +3.37% |
| sampled | agent | 4K | 138.79 | 138.70 | −0.06% |
| sampled | verbatim | 4K | 213.25 | 220.56 | +3.43% |
| sampled | code | 60K | 136.53 | 143.47 | +5.08% |
| sampled | prose | 60K | 145.07 | 148.79 | +2.56% |
| sampled | agent | 60K | 141.41 | 146.93 | +3.90% |
| sampled | verbatim | 60K | 208.89 | 199.85 | −4.33% |

With warm-up and alternating order, the candidate is mixed-sign: some code
60K cells gain ~5 %, but prose 60K (−5.9 %), agent 60K (−1.5 %) and the
verbatim-copy 60K cell regress in greedy and sampled modes (verbatim 60K
−7.9 % / −4.3 %); 4K deltas are mostly ~0-3 %. There is no repeatable
>=2 % decode/ITL gain without natural/verbatim regression, matching the small
profile headroom (the GDN ring-state delta is <1 % of profiled busy time and
partial-accept replay adds back writes/launches). **Verdict: clean negative
for shipping; keep `B70_MTP_DCGDN` opt-in default off (audit/evaluation code
only), production adaptive MTP4 unchanged.**

### Reproduce

```sh
# profile one verify width at 60K (production env; B70_PROF=1 prints buckets)
B70_PROF=1 go run ./mtp-depth-audit -bin <arc-engine> -model <XeBit3 dir> \
  -ple <ngram_int8_row128.bin> -cvec <cvec.gguf>:1.0 -cvec-layers "1 39" \
  -cards 0,1 -ctx 262144 -kv q8_0 -mode balanced -mtp 4 -mtp-adaptive \
  -policies fixed1 -classes agent -sizes 4k,60k -gen 128 -reps 1 -long-reps 1 \
  -env-file <production.env> -out <dir>

# same-binary A/B (run one arm per process; warm-up first and alternate order)
B70_MTP_DCGDN=1 go run ./mtp-depth-audit ... -policies adaptive4 \
  -classes code,prose,agent,verbatim -sizes 4k,60k -reps 2 -long-reps 1 ...
```

## #164 — per-step MTP trace fit and calibrated cost-aware depth re-audit (clean negative, 2026-12-22)

Part of epic #101 (H1 follow-up to #153). This slice reuses the existing
opt-in `B70_MTP_COST_POLICY=1` host policy from #153 (default off; production
adaptive MTP4 unchanged) and completes the missing capture/calibration and
quality gates: per-step `p_max`/acceptance/verify-width/timing trace, an
offline Go fitter for the calibrated acceptance curve and empirical marginal
verify-row cost, a deterministic `verbatim` copy cell, a 60K needle quality
check, lossless f16 exact parity for every policy width, and the production
q8_0 A/B including verbatim-copy. No engine default, production configuration,
unit, container, `dist/` artifact, DFlash2 path, snapshot/protocol/format or
device kernel changed.

### Instrumentation and offline fit (Go/C++ only)

- `B70_MTP_TRACE=1` (default off, requires the request to run MTP) emits one
  `MTP_TRACE` diagnostic per decode step: prompt position, drafted depth `nd`,
  accepted drafts, verify width `M = nd + 1`, total step ms, draft-loop ms,
  verify-host ms, and the per-draft `p_max` sequence. With the flag unset the
  trace is not collected and `MTP_STATS` output is unchanged.
- `tools/mtp-depth-audit -trace` captures those lines into `traces.tsv`;
  `tools/mtp-depth-audit -fit traces.tsv [-fit-policy adaptive4]` fits offline:
  empirical `q(p_max)` bins/knots, per-position acceptance/survival, linear
  verify-width marginal cost, adjacent-width marginals, and draft-pass cost.
  The harness also records `quality_match_pct` for `verbatim` (longest common
  token run against the reference block) and a new `needle` class (60K
  context, hidden access code, 32 generated tokens).
- No Python is used; the fitter is Go stdlib-only and covered by host tests
  (`TestParseTraceLineAndFit`, `TestVerbatimReferenceAndMatch`). Shared C++
  host tests cover the trace accumulator/format and default-off behaviour.

### Baseline trace fit (`adaptive4`, production profile)

Production profile: 2x Intel Arc B580, AOT `intel_gpu_bmg_g21`, TP=2, Qwen4
XeBit3 + int8 PLE + cvec layers `1 39`, `--ctx 262144 --kv q8_0 --mode
balanced --mtp 4 --mtp-adaptive --mtp-tau 0.9 --mtp-tau-cum 0.10
--mtp-depth-decay 0.95`, full production `B70_*` env, `--slots 1`. Public
main `6590125` plus this slice; same binary for every arm.

Greedy `adaptive4` trace over 4K/60K code/prose/agent/verbatim (609 steps,
1,017 drafts, 746 accepted, 73.35% accept, mean 5.347 ms/token):

| Verify width | Steps | Mean step ms | Mean draft ms | Mean verify ms | Accept |
|---:|---:|---:|---:|---:|---:|
| M=2 | 300 | 10.601 | 0.766 | 9.375 | 63.0% |
| M=3 | 217 | 12.708 | 1.264 | 10.903 | 72.6% |
| M=4 | 85 | 13.805 | 1.688 | 11.635 | 84.7% |
| M=5 | 7 | 19.059 | 2.401 | 15.716 | 92.9% |

- Linear fit: verify base 6.70 ms/step, marginal verify-row cost **1.35
  ms/row** (r2 0.25); adjacent-width marginals M2->M3 +1.53 ms, M3->M4 +0.73
  ms (decay ~0.48; M4->M5 +4.08 ms from only 7 noisy steps), draft-pass
  slope **0.48 ms/draft**. The default #153 policy uses `row_ms=1.0`,
  `row_decay=0.86`, `draft_ms=1.5`, `token_ms=6.0`.
- Empirical acceptance bins (`p_max` low to high): 0.143, 0.214, 0.384,
  0.504, 0.628, 0.736, 0.797, 0.975; fitted 5-knot curve
  `{0.143, 0.299, 0.566, 0.767, 0.975}` vs default
  `{0.10, 0.28, 0.48, 0.68, 0.95}`. Conditional position survival fitted
  `{1.00, 0.777, 0.952, 1.00}` vs default `{1.00, 0.60, 0.30, 0.15}`.
- Sampled `adaptive4` trace (708 steps, 1,180 drafts, 799 accepted, 67.71%):
  draft-pass slope 0.52 ms/draft; fitted knots
  `{0.143, 0.295, 0.431, 0.718, 0.959}` and pos factors
  `{1.00, 0.802, 0.846, 1.00}`. Sampled verify-host timing is asynchronous
  in the fast verify path (negative slope, r2 0.004), so the verify-row cost
  fit uses the greedy trace; total `step_ms` and acceptance remain reliable.
- Offline trace rows and fit output are reproducible with the commands below;
  no calibration constants were changed in the default-off policy in this
  slice.

### Same-binary production-profile A/B (median tok/s)

4K medians of 2 repeats; 60K/184K single repeats. `adaptive4` is the
production baseline; `cost4` enables the existing default-off policy via the
runtime `O mtp_cost_policy 1` control (same binary). Best fixed depth per cell
is shown from `fixed1`/`fixed2` (also measured; full rows in `runs.tsv`).

| Mode | Class | Size | adaptive4 | cost4 | Δ cost | fixed1 | fixed2 | best |
|---|---|---:|---:|---:|---:|---:|---:|---|
| greedy | code | 4K | 192.12 | 201.97 | +5.13% | 183.42 | 182.02 | cost4 |
| greedy | prose | 4K | 168.78 | 166.05 | −1.62% | 158.25 | 163.00 | adaptive4 |
| greedy | agent | 4K | 171.24 | 162.41 | −5.16% | 181.45 | 139.18 | fixed1 |
| greedy | verbatim | 4K | 248.38 | 245.89 | −1.00% | 198.28 | 249.33 | fixed2 |
| greedy | code | 60K | 172.37 | 167.50 | −2.83% | 159.41 | 140.35 | adaptive4 |
| greedy | prose | 60K | 165.52 | 144.41 | −12.75% | 156.28 | 148.76 | adaptive4 |
| greedy | agent | 60K | 154.31 | 164.87 | +6.84% | 165.50 | 144.26 | fixed1 |
| greedy | verbatim | 60K | 239.05 | 218.75 | −8.49% | 179.91 | 199.41 | adaptive4 |
| greedy | agent | 184K | 140.52 | 156.99 | +11.73% | 133.76 | 157.92 | fixed2 |
| sampled | code | 4K | 141.73 | 127.12 | −10.31% | 133.43 | 135.26 | adaptive4 |
| sampled | prose | 4K | 144.24 | 132.92 | −7.85% | 141.20 | 124.85 | adaptive4 |
| sampled | agent | 4K | 133.11 | 127.45 | −4.25% | 139.64 | 133.55 | fixed1 |
| sampled | verbatim | 4K | 208.81 | 194.51 | −6.85% | 169.43 | 203.73 | adaptive4 |
| sampled | code | 60K | 139.61 | 126.39 | −9.47% | 136.81 | 138.60 | adaptive4 |
| sampled | prose | 60K | 143.61 | 116.13 | −19.14% | 119.22 | 114.96 | adaptive4 |
| sampled | agent | 60K | 146.25 | 138.30 | −5.44% | 139.06 | 120.69 | adaptive4 |
| sampled | verbatim | 60K | 196.64 | 177.09 | −9.94% | 171.22 | 188.78 | adaptive4 |

Acceptance / depth (`accept% / avg_nd / tok_per_step`):

| Cell | adaptive4 | cost4 |
|---|---|---|
| greedy code 4K | 74.4% / 1.50 / 2.12 | 76.9% / 1.60 / 2.23 |
| greedy prose 4K | 64.5% / 1.39 / 1.90 | 60.4% / 1.26 / 1.76 |
| greedy agent 4K | 67.7% / 1.31 / 1.89 | 65.7% / 1.35 / 1.89 |
| greedy verbatim 4K | 87.0% / 2.70 / 3.35 | 97.6% / 2.00 / 2.95 |
| greedy code 60K | 70.0% / 1.41 / 1.98 | 69.6% / 1.46 / 2.02 |
| greedy prose 60K | 65.6% / 1.41 / 1.92 | 68.2% / 1.23 / 1.84 |
| greedy agent 60K | 60.4% / 1.53 / 1.92 | 71.1% / 1.43 / 2.02 |
| greedy verbatim 60K | 87.9% / 2.68 / 3.35 | 94.2% / 2.00 / 2.88 |
| greedy agent 184K | 70.8% / 1.63 / 2.15 | 79.8% / 1.59 / 2.27 |
| sampled code 4K | 61.0% / 1.51 / 1.92 | 62.9% / 1.25 / 1.79 |
| sampled prose 4K | 62.0% / 1.31 / 1.81 | 61.4% / 1.21 / 1.74 |
| sampled agent 4K | 52.9% / 1.44 / 1.76 | 60.0% / 1.14 / 1.68 |
| sampled verbatim 4K | 87.0% / 2.70 / 3.35 | 97.6% / 2.00 / 2.95 |
| sampled code 60K | 66.7% / 1.52 / 2.02 | 64.8% / 1.34 / 1.87 |
| sampled prose 60K | 68.5% / 1.35 / 1.92 | 58.6% / 1.15 / 1.67 |
| sampled agent 60K | 64.4% / 1.73 / 2.12 | 76.7% / 1.55 / 2.19 |
| sampled verbatim 60K | 87.9% / 2.68 / 3.35 | 94.2% / 2.00 / 2.88 |

Greedy `cost4` has isolated wins (4K code +5.1%, 60K agent +6.8%, 184K
agent +11.7% vs adaptive; fixed2 still edges it at 184K), but loses prose
60K −12.8%, verbatim 60K −8.5%, agent 4K −5.2% and code 60K −2.8%. Sampled
`cost4` loses every measured cell (−4.3% to −19.1%), including all natural
prose, code and verbatim cells. The 4K repeat ranges are non-overlapping
where the effect is large (e.g. sampled code 4K −10.3%), and per-policy
`tok_md5` repeats match in all 16 repeated 4K cells of both modes.

### Fitted-calibration check (same binary, env overrides)

The existing env overrides were used to test one fitted parameter set from the
greedy baseline trace without rebuilding: `B70_MTP_COST_CAL=0.143,0.299,0.566,
0.767,0.975`, `B70_MTP_COST_POS=1.0,0.777,0.952,1.0`,
`B70_MTP_COST_ROW_MS=1.351`, `B70_MTP_COST_ROW_DECAY=0.479`,
`B70_MTP_COST_DRAFT_MS=0.481`, `B70_MTP_COST_TOKEN_MS=5.347`. Same production
profile, same binary, 4K medians of 2 repeats and 60K single repeats:

| Mode | code 4K | prose 4K | agent 4K | verbatim 4K | code 60K | prose 60K | agent 60K | verbatim 60K |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| greedy Δ vs adaptive4 | −12.70% | −12.58% | −2.14% | −7.39% | −12.06% | −8.56% | −8.11% | +1.97% |
| sampled Δ vs adaptive4 | −9.72% | −6.19% | −0.82% | −0.34% | −4.30% | −20.61% | −11.50% | +4.99% |

The fitted cost model over-drafts on mixed workloads (`avg_nd` rose to
2.0–3.5 while acceptance fell to 45.6–73.0% versus adaptive4 52.9–87.9%);
only 60K verbatim improved (+2.0% greedy, +5.0% sampled) while code, prose
and agent regressed, including −20.6% sampled prose 60K. Both the existing
#153 calibration and the trace-fitted variant fail the gate, so the default
off opt-in calibration was left unchanged.

### Parity, determinism and quality gates

- **Lossless f16 exact continuation:** `--mode lossless --kv f16 --ctx 8192`,
  4K greedy, 128 tokens, policies `mtp0,adaptive4,cost4,fixed1,fixed2` on
  code/prose/agent/verbatim. Token-id MD5 is identical across every policy
  and class: code `e9971a33d1`, prose `5f9f5f9ccb`, agent `b112418b92`,
  verbatim `c35de8574a`. The cost policy never changes target verification;
  fixed-width exactness is preserved.
- **Balanced q8_0 determinism:** repeated greedy and sampled 4K runs produced
  identical per-policy token-id MD5s (and identical `MTP_STATS`
  acceptance/depth histograms); cross-policy MD5s differ as expected from
  balanced `q8_0` verify-width non-invariance. Legacy adaptive4 behavior with
  the cost toggle off is unchanged.
- **Verbatim-copy quality:** longest-common-token-run match against the
  reference block was 99.2% for every policy in both modes and both sizes
  (adaptive4, cost4, fixed1, fixed2), so the policy does not degrade verbatim
  copying even when its verify schedule changes.
- **60K needle quality:** hidden access-code task with 32 generated tokens;
  both `adaptive4` and `cost4` returned the exact access code (100% token
  match) in greedy and sampled runs. The short-answer throughput cell
  favoured cost4 (greedy 180.8 vs 107.0 tok/s; sampled 155.8 vs 121.5 tok/s)
  with fewer wasted drafts (avg_nd 1.50 vs 2.75), but this cell is a quality
  check, not a decode gate.
- **Host/build gates:** shared CPU suite passes including the new trace test;
  `go test -race ./...` and `go vet ./...` pass; AOT `intel_gpu_bmg_g21` build
  and `scripts/verify-aot.sh` pass; the kernel set is unchanged (19 images,
  2,019 kernels, 3 pre-existing prefill spills, 63,488 B, 0 new spills).

### Conclusion

**Clean negative.** The reused calibrated cost-aware policy does not meet
the repeatable >=2% decode/ITL gate on coding/prose/agent without
natural/verbatim regression: sampled mode regresses on every cell, and greedy
long prose/verbatim and short agent regress while isolated code/agent cells
gain. The new trace fit shows why the fixed cost proxy was imperfect (measured
marginal verify-row cost ~1.35 ms, draft pass ~0.48 ms, steeper concave decay,
and a higher empirical acceptance curve than the #153 defaults), but the
changed verify-width schedule still perturbs balanced `q8_0` continuations
enough to lose on mixed workloads; recalibrating with the fitted curve/cost
over-drafted and also regressed. Keep the default-off opt-in policy, per-step
trace diagnostics and Go fitter as evaluation code; production adaptive MTP4
remains unchanged.

### Reproduce

```sh
# Trace + A/B matrix (production env; greedy shown, repeat with sampling flags)
go run ./mtp-depth-audit -bin <arc-engine> -model <XeBit3 dir> \
  -ple <ngram_int8_row128.bin> -cvec <cvec.gguf>:1.0 -cvec-layers "1 39" \
  -cards 0,1 -ctx 262144 -kv q8_0 -mode balanced -mtp 4 -mtp-adaptive \
  -policies adaptive4,cost4,fixed1,fixed2 \
  -classes code,prose,agent,verbatim -sizes 4k,60k -gen 128 \
  -reps 2 -long-reps 1 -trace -env-file <production.env> -out <dir>

# Offline fit from traces.tsv
go run ./mtp-depth-audit -fit <dir>/traces.tsv -fit-policy adaptive4

# Lossless f16 exact gate (same binary, mode lossless / kv f16 / ctx 8192)
go run ./mtp-depth-audit ... --mode lossless --kv f16 --ctx 8192 \
  -policies mtp0,adaptive4,cost4,fixed1,fixed2 \
  -classes code,prose,agent,verbatim -sizes 4k -gen 128 -reps 1 -out <dir>
```

## #236 — agent sampled/long-context profile and opt-in host top-k fast path (2027-01-02)

Part of epic #101. Baseline public `main` `5617384`, production profile (2x
Arc B580, Qwen4-35B-A3B XeBit3 + int8 PLE, TP=2, ctx 262144, `q8_0` balanced,
MTP4 adaptive tau 0.90, cvec layers `1 39`, production `B70_*` env), agent
tool-call prompts at 4K/60K/180K actual 40,027 / 60,031 / 180,052 tokens.
`tools/mtp-depth-audit` gained `40k` and `180k` size aliases for this audit.
Greedy and sampled (`T=1.0, top_p=0.95, top_k=20, seed=12345`) were separate
windows; 40K/60K are medians of 2 repeats and 180K is a single repeat.

### Policy matrix (`tok/s`)

| Mode | Size | adaptive4 | fixed1 | fixed2 | fixed3 | fixed4 |
|---|---|---:|---:|---:|---:|---:|
| greedy | 40K | **201.30** | 192.06 | 194.18 | 177.88 | 165.53 |
| greedy | 60K | **202.90** | 198.99 | 174.42 | 165.70 | 173.53 |
| greedy | 180K | **160.98** | 157.44 | 158.48 | 147.12 | 136.93 |
| sampled | 40K | **160.23** | 153.99 | 146.57 | 143.44 | 135.14 |
| sampled | 60K | **159.17** | 158.06 | 145.78 | 141.38 | 127.84 |
| sampled | 180K | 133.67 | 130.18 | **136.16** | 131.41 | 126.82 |

Adaptive4 acceptance / avg_nd / tok/step: greedy 40K 71.0% / 1.53 / 2.08,
60K 70.1% / 1.64 / 2.15, 180K 65.6% / 1.39 / 1.91; sampled 40K 69.4% / 1.44 /
2.00, 60K 60.9% / 1.83 / 2.12, 180K 60.6% / 1.48 / 1.90. Adaptive remains best
or within noise at every greedy cell and sampled 40K/60K; sampled 180K has a
single-repeat fixed2 lead of +1.9% with lower acceptance (58.6%) and higher
verify width, not a repeatable policy win. No MTP depth/tau default change is
recommended.

### `B70_PROF` baseline buckets (adaptive4, profiled single request, 64 tok)

Profiler wall is inflated by per-launch events; compare bucket ms/step and
launch counts (docs/launch-overhead.md). `qsa_indexer` grows from 0.87–0.89
ms/step at 60K to 2.14 ms/step at 180K (4.1–4.6% -> 10.1% of profiled wall);
MTP draft passes stay small (`mtp_layer` 0.43–0.55 ms/step, `mtp_lm_head`
0.19–0.23 ms/step) and verify launches are unchanged (~1063–1079 launches/step
total). Sampled vs greedy is not an MTP-depth regression: acceptance is lower
under sampling as expected, adaptive already trims depth, and the actionable
overhead is the host top-k sampler on the sampled verify path.

### Candidate: `B70_SAMPLER_TOPK_FAST=1` (opt-in, default off)

The sampled verify chain calls the host `TokenSampler` once per emitted token;
the legacy top-k path materializes all finite logits and runs
`std::nth_element` (~1.92 ms per 248,320-logit sample in an isolated host loop).
Replacing it with a single-pass k-element heap cuts that to ~0.213 ms with
bit-identical candidate ordering (`logit desc, id asc`). Same-binary sampled
agent A/B: **40K 163.5 -> 182.8 tok/s (+11.4%)**, **60K 162.6 -> 181.7
(+11.8%)**, **180K 139.4 -> 149.9 (+7.6%)** (ITL -10.3% / -10.5% / -7.0%);
lossless f16 sampled/greedy, balanced `q8_0` short/needle parity and host/Go
gates pass with identical tokens. Details, equivalence tests and reproduce
commands are in [sampling-penalties.md](sampling-penalties.md). Production
defaults/config are unchanged; the flag stays opt-in default off for PO
decision.
