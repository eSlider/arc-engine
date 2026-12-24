# Decode launch overhead — where it is and what it costs (E29)

Measured 2026-12-09 on 2× Arc B580, Qwen4-35B-A3B `GSQ IQ3_XXS`, AOT
`intel_gpu_bmg_g21`, prod flags:

```sh
b70_engine --model Qwen4-35B-A3B-GSQ-RCO-IQ3_XXS-00001-of-00002.gguf --cards 0,1 \
  --ctx 262144 --kv q8_0 --mode balanced --mtp 7 --mtp-adaptive \
  --mtp-depth-decay 0.95 --mtp-tau-cum 0.10 --mtp-tau 0.8 \
  --cvec qwen4-35b-a3b-cvec-nht.gguf:1.0 --cvec-layers 1 39 --gen 256
```

## A launch costs 1.75 µs, and decode issues ~1 200 per step

A dependent launch on one in-order queue with `discard_events` (what the engine
runs) costs **1.75–1.9 µs**, measured directly with back-to-back trivial
kernels; the same loop inside *one* kernel costs 0.42 µs per iteration:

| launches | wall | per launch |
|---:|---:|---:|
| 1 000 | 45.198 ms | 45.2 µs (first launch: JIT warm-up) |
| 2 000 | 3.825 ms | 1.913 µs |
| 4 000 | 6.903 ms | 1.726 µs |

`B70_PROF` counts **1109.9 launches/step** on a prose prompt (1.68 tok/step) and
**1214.3** on an echo-continuation prompt (3.19 tok/step). At 1.75 µs that is
**1.9–2.1 ms/step, 10–12 % of a decode step** (15.85 / 21.15 ms). This is the
"~1.05 ms/token of gaps" from — real, and it scales with launch count.

Two consequences for the E29 acceptance:

- `launches/token` is not a stable number: it is `launches/step ÷ tok/step`, and
  `tok/step` moves with MTP acceptance (1.68 tok/step → 661 launches/token on
  prose, 3.19 → 380 on continuation, 3.6–3.8 → the prod 328). The
  depth-independent form is **launches/step**, and 100 launches/step ≈
  0.175 ms/step ≈ **0.8 % of decode**.
- The 11 % is dispatch time *inside* the kernel stream. It is not idle time: see
  the next section.

## `B70_PROF` `idle_gaps` is a profiler artifact, not GPU idle

`B70_PROF` needs a `sycl::event` per launch, so `DeviceContext` drops
`discard_events` for the run. That event alloc/check costs ~7 µs of host time per
launch, which is exactly what the "idle gaps" column then attributes to the GPU
(the loop becomes host-starved).

The check is `gpu_busy + tp_sync` against the same run *without* `B70_PROF`:

| profile | busy | tp_sync | busy+sync | unprofiled wall | profile `idle_gaps` |
|---|---:|---:|---:|---:|---:|
| prose, 1109.9 lnch/step | 13.023 | 2.663 | 15.686 | 15.85 ms/step | 7.936 |
| continuation, 1214.3 | 18.193 | 2.947 | 21.140 | 21.15 ms/step | 7.948 |

`busy + tp_sync` equals the unprofiled step time to 0.01–0.16 ms/step, so real
inter-kernel idle under prod flags is **0.0–0.8 %** of a step (≤0.05 ms/token).
The profiled run is 7.90 / 8.09 ms/step slower than the unprofiled one over
1109.9 / 1214.3 launches: **7.1 / 6.7 µs of profiler cost per launch**, which is
the whole `idle_gaps` figure. `ProfAccum::report` now prints that cost next to
the number.

Any A/B read from `B70_PROF`'s gap table is measuring the profiler; take launch
counts from the profiled run and time from an unprofiled one (already the rule in
`docs/hc-chain.md`), and do not quote the gap table.

## Command buffers are already at the floor

The UR Level Zero adapter already runs the primary queue on immediate command
lists (`discard_events` on, in-order), so the environment knobs that select the
submit path are no-ops. Run-to-run spread on one binary is ±3 % (baseline 3 reps
105.8–109.7 tok/s), so nothing here is a win:

| env | decode tok/s | reps |
|---|---:|---|
| baseline | 109.61 (median) | 3 |
| `UR_L0_USE_IMMEDIATE_COMMANDLISTS=1` | 109.00 | 1 |
| `UR_L0_CMD_BUFFER_USE_IMMEDIATE_APPEND_PATH=1` | 108.16 | 1 |
| `UR_L0_USE_DRIVER_INORDER_LISTS=1` | 105.68 | 1 |
| `UR_L0_IN_ORDER_BARRIER_BY_SIGNAL=1` | 109.52 | 1 |
| `UR_L0_BATCH_SIZE=64` | 109.17 | 1 |
| `UR_L0_USE_DRIVER_COUNTER_BASED_EVENTS=1` | 109.38 (median) | 3 |
| `UR_L0_DEVICE_SCOPE_EVENTS=0` | 109.48 (median) | 3 |

The 1.75 µs per launch is the hardware/UR floor for a dependent kernel on this
driver, not an avoidable overhead.

## Launch count per stage (continuation, 1214.3/step)

| bucket(s) | launches/step | ms/step |
|---|---:|---:|
| `moe_ffn_xmx` (107.75 µs each) | 79.0 | 8.513 |
| `hc_up` (12.82 µs) | 81.3 | 1.042 |
| `hc_down_inject` (8.47 µs) | 81.0 | 0.686 |
| `hc_combine` (2.15 µs) | 81.0 | 0.174 |
| `moe_router` (4.97 µs) | 80.0 | 0.398 |
| `tp_wire_pack` + `tp_wire_unpack` | 160.0 | 0.125 |
| `tp_allreduce_moe` + `_attn` (36.7 µs) | 80.0 | 2.934 |
| `gdn_qkv_gate`/`out`/`step`/`conv1d`/`beta_alpha` | 171.7 | 2.982 |
| `qsa_qkv`/`attn`/`gate_out`/`indexer`/`rope_kv` | 111.3 | 1.408 |
| `shexp_gate_up`/`down`/`gate_add` | 137.0 | 0.614 |
| `mtp_layer` (one MTP draft layer) | 90.7 | 0.660 |
| `lm_head` (543 µs) | 1.2 | 0.658 |
| `mtp_lm_head` | 22.8 | 0.541 |
| `mtp_eh` + `mtp_gdn_replay` | 18.8 | 0.193 |
| PLE (`ple_*`), `argmax`, `tp_argmax`, `embed_init` | 10.5 | 0.147 |
| `moe_gate_up`/`moe_down`/`hc_norm` | 4.0 | 0.033 |

The HC chain is at its floor (3 launches per mix, `docs/hc-chain.md`), and the
remaining blocks are one kernel per device-wide dependency.

## What does not work

- **Fewer launches by trading bytes.** `B70_TP_DECODE_WIRE=f32` in balanced mode
  removes the `tp_wire_pack`/`unpack` pair (160 launches/step, −0.28 ms/step of
  dispatch) and doubles the collective payload. Per step it is **2.7 % slower**
  (15.90 vs 15.48 ms/step median of 3, prose): the extra PCIe bytes cost more
  than the launches. The bf16 wire is net positive.
- **`B70_FUSED_ROUTER=1`** (one fused router launch instead of gate GEMM +
  top-k). Per step it is **3.9 % slower** (15.92 vs 15.32 ms/step) and it changes
  `TOKENS` (draft acceptance 50.2 % → 58.0 %): the higher tok/s the flag appears
  to give is the changed accept pattern, not faster steps. It stays off.
- **Persistent kernel per layer.** The stage kernels (GDN, QSA, XEBIT4 MoE,
  ESIMD HC) are separate compiled entry points with different work-group sizes,
  SLM budgets and XMX shapes; one persistent kernel per layer means
  re-implementing the layer as one ESIMD program with software grid barriers.
  That is a new engine architecture, not a perf patch, and it is also the *only*
  way to remove the 10–12 %: the savings require *merging* dependent kernels.

## What the numbers say to do instead

- Folding **every** kernel under 4 µs/launch (`hc_combine`, `tp_wire_*`,
  `shexp_gate_add`, `gdn_beta_alpha`, `qsa_indexer`, `argmax`, PLE) is worth
  **0.6 ms/step = 2.9 %** and needs the same grid barriers — under the 3 %
  default-on bar, so not worth a flag.
- The larger non-compute block is the **TP collective**: 2.95 ms/step (14 %) of
  true GPU idle at 36 µs per collective, because the D2H → host sum → H2D round
  trip has no independent work to hide behind at that point of the layer. This is
  the one place where the same "persistent kernel" idea pays: a device-to-device
  (or persistent peer) reduce would remove the host round trip, not a launch.

## The TP collective, measured end to end (E33)

The 14% above is the *whole* collective call, which on a pageable buffer also
contains the driver's queue drain. Two timing-only builds bounded what is
actually recoverable: `B70_TP_NOOP` (collective removed entirely — output stays a
rank-local sum) and `B70_TP_NOBAR` (both PCIe hops kept, barrier + host reduce +
peer read removed). Two cards, prod config, fixed `--mtp 7` so the verify batch
is a constant 8 rows, `--gen 256`, medians of 2-4 interleaved runs (spread ≤0.06%):

| build / switch | ms/step | vs base | what it drops |
|---|---:|---:|---|
| baseline | 35.31 | — | — |
| `B70_TP_NOBAR` | 34.31 | −2.8% | barrier + host reduce + peer read |
| `B70_TP_NOOP` | 32.75 | −7.3% | the whole collective, transfers included |

So at an 8-row verify batch the ceiling for any collective work is **7.3% of the
step**, split into ~1.0 ms/step (2.8%) of CPU rendezvous and ~1.6 ms/step (4.5%)
of PCIe + wire pack/unpack. Both bracketing builds are measurement scaffolding and
are not in the tree.

**Attempted 2026-12-10 (`B70_TP_NOBAR` as an epoch rendezvous, rejected).**
Replacing the phased barrier with a per-rank data-ready epoch (release/acquire
publish of `seq`, no RMW counter, no leader store; same slot-reuse proof, same
summation order) removed only the barrier *mechanics*: 0.16–0.70 µs per
collective, ≈0.2 % of the step, measured −0.13 % on 8 interleaved decode runs
(16.358 vs 16.337 ms/step) with identical `TOKENS` md5. `B70_TP_DIAG` shows why:
the wait is peer-D2H skew (2.4–7.3 µs), and the sum needs both ranks' data, so
the wait is correctness, not plumbing. The whole post-D2H block is 0.45 ms/step
(2.8 %) and consists of skew + reduce + queue; the barrier is ~0.3 % of it. The
next lever is a device-side/persistent-peer reduce that removes the host round
trip, not host-side barrier plumbing. Side measurement: `B70_TP_DECODE_WIRE=f32`
is still 3.7 % slower than the pinned bf16 wire, so the pack/unpack kernels pay
for themselves.

**Attempted 2026-12-10 (`B70_TP_BATCHED`, rejected at −1.53 %).** Letting the
pack kernel write straight into the rank's pinned host slice and the unpack
kernel read the host sum removes both queue appends (`d2h_enq` 1.98 → 0.00 µs,
`h2d_enq` 2.16 → 0.02 µs per collective, `B70_TP_DIAG`): 16.354 → 16.097 ms/step,
**−1.53 %**, identical `TOKENS` md5, prefill untouched. Not enough for the 2 %
bar, and the rest is structural: waiting for the peer's D2H is correctness
(~2.4 µs of skew), the AVX-512 host reduce is 0.9 µs (0.44 %), and even removing
both lands at ≈1.97 %. The remaining 4.5 % of the NOOP ceiling is PCIe bytes plus
160 pack/unpack launches — only kernel fusion or P2P removes it, neither is a
host-side change. So the TP collective is closed for host-side work: the pinned
bf16 wire is the only win that survives measurement.

### What did land: the decode wire is pinned (default on)

`shared/tp_allreduce.hpp` now keeps the bf16 decode wire in `sycl::malloc_host`
memory (`B70_TP_PINNED`, default on, `=0` disables). Level Zero can only DMA
straight into `zeMemAllocHost` memory; for an ordinary pageable buffer the driver
does a staging copy plus a queue drain on every hop, and a decode step pays it
twice per layer (160 hops). 3 slices x `bf16_cap` elements per rank = 96 KiB at
the 8-row x 2048 width. The prefill-sized partitioned path keeps its one shared
pageable sum buffer (each rank writes its own slice into it).

Same binary, prod config (`--mtp 7 --mtp-adaptive --mtp-tau 0.8 --mtp-tau-cum
0.10 --mtp-depth-decay 0.95`, q8_0 balanced, cvec, `--gen 512`, ctx 32 768),
interleaved A/B/A/B/A/B:

| wire | step ms (3 reps) | tok/s | `TOKENS` md5 |
|---|---:|---:|---|
| pageable | 22.97 / 22.95 / 22.96 | 152.7 | `6835d88a` |
| pinned | **22.50 / 22.51 / 22.48** | **155.9** | `6835d88a` |

**−0.47 ms/step = −2.0% step time (+2.1% decode), bit-identical output.** That is
the pageable staging copy alone; the barrier/host-reduce half (~2.8% at 8 rows)
is untouched — removing it needs the device-side reduce described above, and
`B70_TP_NOBAR` brackets what it is worth.

### Opt-in direct P2P decode allreduce (`B70_TP_P2P`, default off)

`B70_TP_P2P=1` replaces the host D2H → barrier → AVX-512 sum → H2D round trip on
the decode BF16 wire with one peer-VRAM kernel per collective (`TP=2` only): each
rank rounds its FP32 partial to BF16 RNE, pushes it to the peer's local ping-pong
slot over P2P, publishes a monotonic epoch flag, waits for the peer's flag, sums
both BF16 partials in rank order in FP32 and writes the unpacked FP32 result back.
Bytes on PCIe halve (2 B/elem per rank vs 2 B D2H + 2 B H2D) and the 160
pack/unpack launches per step disappear (80 collectives → 80 kernels). The path
needs one shared Level Zero context across the cards (`DeviceContext` takes an
optional shared `sycl::context` when the flag is on), peer access from
`zeDeviceCanAccessPeer`, `zeContextMakeMemoryResident`, and **uncompressed**
peer buffers (`zeMemAllocDevice` compression hint `UNCOMPRESSED`): compressed
device memory is not coherent for cross-device P2P stores. Layer-0 PLE overlap
keeps its cross-rank barrier after the host PLE dequant so both rank slices are
complete before either side uploads the shared host buffer. Prefill (`in_prefill_chunk`,
FP32/Q16/Q12 host wire) is untouched. `B70_TP_P2P=0` (default) is the old path.

2× B580, AOT G21, TP=2, all 16 prod flags, same-binary env 0/1 (unprofiled decode,
gen 128, 2–3 runs):

| case | flag 0 ms/step | flag 1 ms/step | Δ step | tok/s 0 → 1 | accept |
|---|---:|---:|---:|---:|---|
| 4K MTP4 adaptive | 11.36 / 11.30 / 11.38 | **10.96 / 10.97 / 10.97** | **−3.4 %** | 204.9 → **212.2 (+3.6 %)** | 72/96 both |
| 60K MTP4 adaptive | 13.14 / 13.19 | **12.83 / 12.79** | **−2.7 %** | 186.9 → **192.2 (+2.8 %)** | 75/106 both |
| 4K MTP0 | 1208.82 ms | **1152.73 ms** | **−4.6 %** | 105.9 → **111.0 (+4.9 %)** | — |

`B70_PROF=1`: 4K `tp_allreduce_attn`+`_moe` 1.744 ms/step sync (plus 0.120
pack/unpack) → **1.377 ms/step** GPU kernel time, launches 1280 → 1120/step;
60K 2.337 ms/step sync (+0.128) → **1.764 ms/step**, launches 1308.5 → 1148.5.
Prefill 4K/60K `gpu_busy` unchanged (306.4 vs 306.3 / 478.5 vs 478.5 ms/step);
wall within ±0.8 % noise. Quality bit-exact: GPU P2P stress 4320 collectives
0 mismatches, 128-token greedy md5 4K `8267c347…` / 60K `60b9eebe…` / MTP0
`867d11d4…`, greedy MTP4 195/195, short md5, needle 60K 3/3 (`16fe2a29…`),
PPL 1.8041 → 1.8041.

`B70_TP_P2P_POSTED=1` (default **off**) selects the posted completion-flag
variant for both this BF16 allreduce and the QSA index-split exchange
(`B70_QSA_IDX_TP_P2P=1`): payload stores are ordered by a system-scope group
barrier and the flag is an ordinary posted store bracketed by system-scope
release fences (AOT disasm: `store.ugm` vs `atomic_store.ugm`), while the
waiter still spins on a system-scope acquire load. Stress tests cover both
completion paths (`b70-engine/tests/tp_p2p_gpu_test.cpp`); the same-binary
A/B (small ~1-3 % 4K/60K median decode gain, noisy 190K, QSA parity/no gain),
protocol audit and gates are recorded in
[benches.md](benches.md#posted-tp-p2p-completion-flags-audit-and-qsa-exchange-119-2026-12-21).
Production configuration is unchanged.

A 2026-12-22 isolated workgroup/fence probe (#168) tested 64/128/256 work-items
at counts 2048-16384, posted on/off and release/acquire or second-barrier-scope
variants. At 3840 elements 64/128 work-items do not improve on the current 256
(posted=1: 9.228/6.127 vs 6.178 µs; posted=0: 10.983/7.902 vs 6.789 µs), fence
variants were neutral at 8192 and above, and the exploratory 512 point was
mixed at 3840 and below the 5 % gate. No production flag was added; the full
table is in
[benches.md](benches.md#tp-p2p-all-reduce-workgroupfence-probe-168-clean-negative-2026-12-22).

## Parity

No engine behaviour changed (defaults untouched). Lossless f16 with `--mtp 0` vs
prod draft depth, `--gen` 128/256, md5 of the `TOKENS` line:

| prompt | `--mtp 0` | `--mtp 7 --mtp-adaptive` |
|---|---|---|
| echo-continuation | `f971d02df5e8` | `f971d02df5e8` |
| prose | `c9c99774d68f` | `c9c99774d68f` |

## Reproducing

```sh
# launches + per-bucket time (host-starved run: counts and kernel durations only)
B70_PROF=1 b70_engine … --gen 256 --prompt "$(cat prompt.txt)"
# the honest step time (no profiler)
b70_engine … --gen 256 --prompt "$(cat prompt.txt)"
```

Per-launch floor: 2 000 dependent trivial kernels on one in-order queue with
`discard_events` — 3.825 ms total, 1.913 µs each.

A 2026-12-22 production-profile audit (#172) confirmed the public P2P path has
no separate mailbox, wait or barrier launch beside the peer-VRAM allreduce:
`B70_PROF=1 B70_TP_DIAG=1` on production flags at 4K/60K shows 40
`tp_allreduce_attn` + 40 `tp_allreduce_moe` kernels/step, 0
`tp_wire_pack`/`tp_wire_unpack` launches, and no barrier/mailbox bucket;
`B70_TP_DIAG` records only prefill host-wire collectives. The only adjacent
launch is the `hc_combine` compute kernel (81 launches/step). Fusing it could
remove at most 80 launches/step = 0.140 ms/step at the 1.75 µs launch floor,
about 1.0 % of the 13.11/13.43 ms unprofiled 4K/60K steps and below the 2 %
gate; the peer wait itself is correctness. No engine change or flag was shipped;
the profile and bound are in
[benches.md](benches.md#fused-tp-peer-barrier-with-hc-reducenorm-profile-172-clean-negative-2026-12-22).

## Exact sketch-screened output head — memory audit, clean negative (#185, 2026-12-24)

Part of epic #101 (H2), inspired by public `gufo-org/gufo` PR #2366. The
upstream design builds a dithered 2-bit sketch of every output-head row and
screens vocabulary rows with a provable upper bound; only candidate rows are
recomputed from the full head and the host falls back to the full row when the
kept list cannot decide. It targets the `lm_head` and `mtp_lm_head` buckets
(0.658 + 0.541 ms/step in the continuation profile above).

Exact sketch size (Qwen4-35B-A3B: vocab 248,320, hidden 2048, TP=2 row shards;
128-byte header + `2 x cols` dither + `rows x (cols/4 + cols/32)` codes/scales):

| head | rows/rank | bytes/rank | MiB/rank | both ranks | vs 58 MiB/card free |
|---|---:|---:|---:|---:|---|
| full target `lm_head` (2-bit) | 124,160 | 71,520,384 | **68.207** | 136.414 MiB (143.04 MB) | **over by 10.21 MiB** |
| 80K MTP draft shortlist (2-bit) | 40,960 | 23,597,184 | **22.504** | 45.008 MiB (47.19 MB) | fits (35.5 MiB margin) |

- Target head storage is `GGML_Q8_0_P` planar (`B70_XEBIT4_BF16_LMH=0`): 34 B
  per 32-value block = 2,176 B/row, so 124,160 rows/rank is 270,172,160 B
  (257.66 MiB/rank). The 2-bit sketch is 26.5 % of that storage but **68.21
  MiB/rank exceeds the 58 MiB/card free at 262144** (and the 50 MiB/rank probe
  budget by 18.21 MiB); it cannot be allocated without freeing or removing at
  least ~10.3 MiB/card, which this probe does not assume.
- The 80K draft shortlist fits at 22.50 MiB/rank (draft shortlist head storage
  is 42.81 MiB/rank in the XeBit3 memory audit), but it only screens the draft
  projection: even if the full 42.81 MiB draft head read were bandwidth-bound,
  the sketch removes only 20.31/42.81 = 47.4 % of that read. The whole
  `mtp_lm_head` bucket is 0.541 ms/step (~3.5 % of the 15.5 ms/step
  continuation profile), so an optimistic upper bound before sketch-scan,
  candidate recompute and merge costs is `0.541 x 0.474 / 15.5 = 1.7 %` decode,
  below the 2 % keep gate. The target `lm_head` (0.658 ms/step) is the only
  bucket that could clear 2 %, and its 2-bit sketch does not fit.
- Concrete memory tradeoff (not shipped): a 1-bit full-target sketch would be
  `cols/8 + cols/32 = 320 B/row`, i.e. 39,735,424 B = 37.90 MiB/rank, which
  fits under 58 MiB/card with ~20 MiB margin, but its quantization error is
  uniform over `[-s, s]` instead of `[-s/3, s/3]` (9x variance, 3x larger slack
  bound) and it is a new quantizer/bound rather than the upstream 2-bit
  format; it would need its own candidate-fraction and exactness qualification.

Attach points (audited, unchanged): target `ranks[r].lm_head` is uploaded by
`upload_sf_2d_bf16_or_q8p` and consumed by `run_lm_head_argmax_rank_overlap`
(greedy verify, JSON mask applied in place via `d_json_mask`, per-rank
`launch_argmax_val_batched` packed ids/vals over `argmax_pair_host` then
host TP merge) and by `run_lm_head_logits_rank`/`run_lm_head_argmax_prob_rank_overlap`
for sampled/MTP-probability paths. The draft shortlist `mtp_lm_head_short` is
uploaded from `lm_head_draft` XeBit4 row indices (or `lm_head.weight` BF16/
Q8_0_P rows) into `mtp_v_start`/`mtp_v_count` with `d_shortlist_map`, and is
consumed in `run_mtp_layers_inline_rank0` and `run_mtp_layers_rank_impl` before
argmax/argmax_prob. A screened path would attach there, merging per-rank kept
rows/ids with the existing deterministic tie order and failing closed to the
full-head launch on kept-list overflow (>2047 entries), unsupported width,
uncached constraint mask, repetition penalty, sampled top-p/logprob cases
without an exact cut proof, NaN/Inf input, or non-finite weights. No engine,
flag, default, config, unit, snapshot or protocol change was made.

Host reference and test: `shared/lm_head_screen.hpp` plus
`b70-engine/tests/lm_head_screen_cpu_test.cpp` (CI static job). It ports the
dithered 2-bit build/bound and the nomination/threshold/kept-row selector and
checks exact greedy/top-k selection against the full row on random, skewed and
lognormal inputs, duplicate and near-tie rows, JSON/tool-style masks, cached vs
uncached masks, frequency/presence penalties, repetition-penalty fallback,
TP=2 shard merge, kept-row overflow, zero/NaN/Inf inputs, refused sketches and
Q8_0_P planar storage. Result: 384 screens, 235 screen decisions, 149
fail-closed fallbacks, 48,305 kept rows, all selected ids and logits bit-exact
with the full row; the bound covered every finite row logit. The host scalar
reference microbench on a 4096-row x 2048-wide synthetic shard measured
~15.5 ms screen vs ~0.11 ms full-row argmax (scalar CPU only, not a GPU
timing claim) with 1/4096 kept rows on peaked and flat inputs. Because the
target memory gate closes before the isolated B580 stage, no GPU window,
production A/B or CI GPU job was attempted; the probe is a clean negative on
the ported 2-bit target sketch.
