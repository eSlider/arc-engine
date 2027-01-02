---
type: reference
status: current
subject: engine
related:
  - UPSTREAM.md
  - docs/performance.md
  - docs/benches.md
---

# Load-time prefill warmup/rewarm and `prof_prefill_first` (#228)

Opt-in port of upstream `steveseguin/b70-optimization-lab` commit `644070b10`
(`feat(qwen35,qwen4,minicpmo): load-time prefill warmup, prof_prefill_first
split, and QkvPrepack72Kernel`) for `Qwen4Graph` on 2× Arc B580. The flag is
**default off** in this tree; the final default is a PO decision after the B580
A/B below.

## Semantics

| Variable | Default | Effect |
|---|---|---|
| `B70_PREWARM` | `1` | Constructor prefill warmup (unchanged from main). `=0` disables both the constructor pass and the rewarm. |
| `B70_PREFILL_WARMUP` | `0` | Opt-in post-load pass: after quality mode, decode wire and attachments are final, run the warmup chunk once more when `quality_mode != Lossless` or a DFlash-2/XeDraft drafter is attached. One-shot per load. |

Why the constructor pass is kept on `B70_PREWARM`: upstream folded the
constructor gate into `B70_PREFILL_WARMUP` (which defaults ON upstream). Here
existing production behavior must not change when the new flag is unset, so the
constructor pass is unchanged and the new flag only adds the post-load rewarm.

What the constructor pass warms: the graph starts in `lossless` without a
drafter. The production profile runs `balanced` (`q8_0` KV, Q16 prefill
allreduce, ESIMD `hc_up`) with MTP4 adaptive and optional DFlash-2 taps; those
kernels are otherwise loaded lazily on the first request. The rewarm repeats
the same bounded warmup chunk (`M=512` pipelined on TP>1, `M=256` on TP=1)
after `UniversalEngine` has applied the quality mode and decode wire and
after the drafter/vision attachments are final.

The warmup pass is skipped for wide-slot graphs (`--slots > 1`), `max_ctx < 64`,
non-fresh state (`cur_pos != 0`, dirty wide state), active profiler steps and an
active JSON/logits mask; it never runs on sampler rows and calls `reset()` after
the dummy chunk so no sequence, KV, MTP/DFlash-2 window or history is retained.

## Hardening ported from upstream

- `sync_and_release_bcs_pipe(bool interrupted)`: a 5 s Level Zero sync of the
  raw BCS/CCS command lists before releasing the pipe; an incomplete sync is
  fail-closed (`_Exit(1)`) rather than freeing live DMA buffers. The destructor
  and the constructor failure path use it.
- Throwing queue barrier before the recoverable warmup `try`; queue/PLE drains
  (`ple_pool.wait_async()`, `ple_uring.drain_discard()`, `wait_and_throw()`)
  before and after a failed warmup so late async errors surface; `reset()` runs
  outside the catch.
- Constructor failure path drains all queues/PLE state and releases BCS, P2P and
  L0 imports before member destruction.
- `ActiveProfGuard` snapshots `host_rows` before assigning `active_prof` and
  restores them (plus clears `pending`) if a forward unwinds with an exception.

Adaptation notes for this vendored snapshot: there is no `set_serve_mode()` hook
or PLE-in-VRAM path here. The rewarm is called from a new
`ModelGraph::finalize_load()` hook invoked once by `UniversalEngine` after the
load-time quality mode/decode wire/attachments. DFlash-2/XeDraft is attached in
the graph constructor; PLE lives in host RAM and is exercised by the
constructor pass, so `prefill_rewarm_needed(..., ple_in_vram=false)` carries the
upstream condition with the PLE-in-VRAM arm present only for logic/tests.

## Profiler split

`prof_prefill_first` is a separate `ProfAccum` bucket for the first `M > 1`
forward after reset (or after load). Steady-state prefill chunks stay in
`prof_prefill`; decode rows stay in `prof_decode`. `reset()` clears the bucket
and its done flag, and the destructor reports it before the steady-state tables.

## Host-side gates

- `b70-engine/tests/prefill_warmup_cpu_test.cpp`: pure host tests for the warmup
  gate (disabled, wide slots, small ctx, non-fresh state, active profiler/logits
  mask), rewarm triggers (non-Lossless, DFlash-2/XeDraft, PLE-in-VRAM), one-shot
  rewarm behavior and the `prefill_first` bucket split. Run at `-O0/-O2/-O3`.
- `tools/prefill-warmup-contract`: Go source contract test for flag defaults,
  `finalize_load` wiring, `ActiveProfGuard`, the throwing barrier before `try`,
  failure-path drains, BCS sync/`_Exit(1)` and the two profiler collect sites.
- AOT G21 build + `scripts/verify-aot.sh` + spill gate report; no new spills.

## 2× Arc B580 A/B

Measured with the same AOT G21 binary, production profile (`Qwen4-35B-A3B`
XeBit3, TP=2, ctx 262144, `q8_0`, `balanced`, MTP4 adaptive, cvec, vision RAM),
isolated `--serve` engine per run with synthetic token prompts and no prefix
cache/base reuse. Arm `off` sets `B70_PREFILL_WARMUP=0` (main behavior); arm
`on` sets `B70_PREFILL_WARMUP=1`. Order is symmetric ABBA/BAAB per case.

### Results

| case | arm | n | load ms, median (min-max) | cold Req-1 prefill ms, median (min-max) | warm 2nd prefill ms, median | decode tok/s, median | greedy token md5 |
|---|---|---:|---:|---:|---:|---:|---|
| 4K | off | 4 | 16,389.2 (16,247.8-16,692.0) | 734.65 (725.22-771.21) | 722.95 | 195.5 | `86c386240cad…` |
| 4K | on | 4 | 16,379.9 (15,866.4-16,822.6) | 725.04 (722.48-763.04) | 721.74 | 195.8 | `86c386240cad…` |
| 60K | off | 2 | 16,193.0 (15,832.3-16,553.7) | 10,787.95 (10,522.92-11,052.98) | — | 122.0 | `e9370f5f54e7…` |
| 60K | on | 2 | 16,215.4 (16,060.4-16,370.4) | 10,461.06 (10,444.95-10,477.17) | — | 123.8 | `e9370f5f54e7…` |
| 262K | off | 1 | 16,009.3 | 50,808.04 | — | — | `67808ed461b3…` |
| 262K | on | 1 | 15,803.6 | 50,653.48 | — | — | `67808ed461b3…` |

- The on arm's post-load rewarm logged **100.5-133.3 ms** (`balanced kernels`, 512 rows), median **105.4 ms**,
  and runs every load. The constructor pass (all loads) logged 403.0-535.5 ms
  (`lossless kernels`, 512 rows) and is unchanged from main.
- 4K baseline cold-vs-warm penalty is **+11.7 ms** (734.65 vs 722.95); the
  rewarm arm is +3.3 ms (725.04 vs 721.74). The cold Req-1 difference between
  arms is **-9.6 ms** (1.3% of 4K prefill), inside the 40-48 ms run spread and
  much smaller than the ~105 ms extra load work: **clean negative**.
- 60K on-vs-off median difference (-327 ms) is dominated by one slow off run
  (11,053 ms); the other off run (10,523 ms) vs the on runs (10,445/10,477 ms)
  is only ~46 ms (0.4%). 262K is a single pair (~155 ms on 50.8 s, 0.3%) and
  not statistically meaningful.
- Greedy token md5 was identical across both arms and cold/warm for every
  case; 4K cold-vs-warm token parity was 8/8. Decode tok/s and VRAM
  (19.11 GiB at ctx 262144) were unchanged.

## Facts and audit card

| id | claim | source |
|---|---|---|
| FACT-PW228-1 | Upstream `644070b10` adds load-time prefill warmup/rewarm + `prof_prefill_first`, reports 84-87 ms cold Req-1 removal on MiniCPM-o M=602; Qwen4/B580 unmeasured upstream. | upstream commit `644070b10`, issue #228 |
| FACT-PW228-2 | Main `2d87dd5` had only the constructor `B70_PREWARM` pass (Lossless, no drafter), no rewarm and no first-chunk profiler split. | `b70-engine/src/models/qwen4_graph.hpp` before this change |
| FACT-PW228-3 | Production profile is Qwen4-35B-A3B XeBit3, TP=2, ctx 262144, `q8_0`, balanced, MTP4 adaptive, cvec, vision RAM. | `docker-compose.yml`, production load log |
| FACT-PW228-4 | Same-binary 2× B580 A/B measured 4K/60K/262K cold Req-1: 4K medians 734.65 vs 725.04 ms; rewarm 100.5-133.3 ms at load; token md5 parity. | this document, results table above |
| OPEN-PW228-1 | DFlash2/XeDraft-only cold Req-1 was not measured on B580 (flag trigger implemented; not production default). | A/B scope |
| OPEN-PW228-2 | PLE-in-VRAM does not exist in this vendored snapshot; host PLE is warmed by the constructor pass. | source audit |
| OPEN-PW228-3 | Final default (`B70_PREFILL_WARMUP` on/off) and whether to keep/ship the hardening + profiler split | PO decision |

```text
Claim: Porting upstream 644070b10 warmup/rewarm + prof_prefill_first to Qwen4
  removes a measurable cold Req-1 penalty on 2× B580 without changing outputs
  or production defaults.
Premises: FACT-PW228-1, FACT-PW228-2, FACT-PW228-3
Inference: analogy from upstream MiniCPM-o + direct same-binary B580 measurement
  (FACT-PW228-4)
Gaps: OPEN-PW228-1, OPEN-PW228-2, OPEN-PW228-3
Counter: Constructor prewarm + AOT module layout already leave only ~12 ms
  cold 4K penalty; the rewarm removes ~8 ms but costs ~105-133 ms at load.
Verdict: reject promotion to default/production; keep opt-in default-off,
  record clean negative, PO decides whether the default-off port ships.
```

## Verdict and recommendation

Clean negative for the production profile. Keep `B70_PREFILL_WARMUP` default
off and do **not** enable it in production; the upstream MiniCPM-o ~85 ms cold
Req-1 win does not transfer to Qwen4/B580 because the existing constructor
prewarm already covers most lazy module/kernel startup. The port is useful
only as opt-in hardening and profiler split (exception-safe queue/BCS drain,
`ActiveProfGuard`, `prof_prefill_first`) and is left to PO whether to ship the
default-off code or close it as watch-only. Issue #228 remains open for PO.
