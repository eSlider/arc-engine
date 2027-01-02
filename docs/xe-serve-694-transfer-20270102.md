---
type: explanation
status: current
subject: engine
---

# xe-serve #694 / #695 transfer audit — Exact-FP16 XMX, Xe2 decode/MoE/Zipf, HC W8A8 and canary bounds

Status: **clean negative / watch-only**. No engine, kernel, loader, config,
default, quality-mode, container, snapshot or protocol change is proposed. No
GPU window or model download was used. Part of epic `#101`.

Baseline: public `main` `489e915` (v0.48.0), production profile Qwen4-35B-A3B
XeBit3, TP=2 Arc B580, ctx 262144, `q8_0`, `balanced`, MTP4 adaptive.

External lead: `SergiioB/xe-serve` PR `#694` (merged 2027-01-02, head
`a125c0f5`) "feat(kroq): KroQ v4 runtime ABI, Exact-FP16 XMX, Xe2 decode/MoE/Zipf
turbo, and NemoChonk KRQ1 staging", plus sibling PR `#695` (open, head
`e11a731d`) "bound >4 GiB canary to reachable decode M values".

## 1. Facts (`FACT-XS694-*`)

| ID | Fact | Source |
|---|---|---|
| FACT-XS694-1 | `#694` is a format- and model-family-heavy change: 11 commits, 43 files, +19,698/-4,764. Main pieces: KroQ v4 runtime ABI (`KRQ1`, mixed per-projection `n16` bitrates 40..80, per-projection `zeroslm_3600`), Exact-FP16 `cubic02` 1-pass direct-register XMX batch (`M=2..32`) and VNNI FP16 prefill, Xe2 H2 decode/MoE/Zipf lm_head kernels, Qwen4 W8A8+hn_i8 HC prefill KL/EOS fix, and NemoChonk KRQ1 staging. | `gh pr view/diff 694` |
| FACT-XS694-2 | Exact-FP16 routing bug fixed in `846d82f6`: KroQ v3 dense spine matrices with `zeroslm_3600=0` store exact FP16 Horner `cubic02`, while routed experts use the 8-bit `0x3600` LUT. `select_xefitq_v4_route` previously ignored `hdr.zeroslm_3600()`, so `M>1` prefill used the 8-bit LUT and lost prefill logit accuracy; the fix gates `allow_i8` on `hdr.zeroslm_3600()`. | `gh api commits/846d82f6` |
| FACT-XS694-3 | `29034210` adds 13 exact-FP16 direct-register XMX batch kernels (`M=2..32`, `B=16`, `n16 12..96`), 8 VNNI FP16 prefill kernels and SKU-aware L2 strip widths (16 MiB B70 / 8 MiB B580), with 0 B spill on `bmg_g21` and `bmg_g31` and 0 `OpCapability Float64`. | `gh api commits/29034210` |
| FACT-XS694-4 | Xe2 decode/MoE/Zipf work (`b913343b`, `a2b60b9c`, `5227bef3`, `4d7ed7ba`) targets KroQ packed `n16` tiles: 128-GRF zero-spill M=1/M=16 Zipf lm_head, pre-rotated FP16-activation routed-MoE M=1, 2-launch fused shared-expert M=1, multi-WG rotation reuse and grouped XMX specialization. All are bit-exact (0 ULP) to the previous KroQ kernels. | `gh pr view/diff 694` commits |
| FACT-XS694-5 | HC live-KL/EOS fix (`c919470d`): disabling lossy `W8A8` + `hn_i8` HC prefill removed `+4.16 mnat` forward KL (changelog variant: `+3.33 mnat` on 4.17 bpw, `+2.94 mnat` on 3.50 bpw) and restored the EOS surrender-bias gate (`0.2314 -> 0.0977`, limit `<=0.15`). Default HC prefill became bit-exact `W8g32 x BF16` with IEEE division instead of `native_recip`, matching `pre_s16`/`pre_n64`/`up_v3` bit-for-bit across `M`. | `gh api commits/c919470d` |
| FACT-XS694-6 | Our format is `xebit_qwen4/1`: dense/shared XeBit4 (4-bit `q_pack`/`u_pack` + `d_row`), routed MoE XeBit3/4, MTP XeBit4, HC weights BF16 on disk quantized to `Q8_0_P` on load, target `lm_head` `Q8_0_P` planar, draft head XeBit4 shortlist. It has no `zeroslm_3600` flag, `cubic02` FP16 spine, frequency-permuted Zipf tiers, mixed `n16` bitrates or `int8_g32` HC tier. | `docs/xebit-qwen4-format-compat.md`, `b70-engine/src/models/qwen4_graph.hpp` |
| FACT-XS694-7 | Our XeBit4 prefill already uses one exact integer unpack to FP16 (`(q-8)*ug` via the `0x6400` trick) for both decode and `M>1`; `launch_xebit4_gemm` uses XMX for `M>=8`, `EsimdXeBit4XmxKernel` at `M>=64` is a 0-SLM / 0-barrier direct-register kernel (0 B spill, ~76 TFLOP/s, 0-ULP vs NT2/MT4/MT8), and `GemmXeBit4XmxKernel`/Nt2 serve `M=8..32` with direct global weight loads and split-K for low-parallelism shapes. | `shared/xe2_xebit4.hpp` (`launch_xebit4_gemm`, `EsimdXeBit4XmxKernel`, `GemmXeBit4XmxKernel`) |
| FACT-XS694-8 | Our target `lm_head` is `Q8_0_P` and already reads each weight row once for `M=1..8` via `GemvQ8PR2EsimdKernel`; measured effective bandwidth 423-446 GB/s and bucket share 4.82% (fixed M=5), 5.98% (adaptive MTP4), 8.35% (MTP0); the prefill call is 0.17%. The MTP draft head is XeBit4 and also reads weights once for `M<=8`. Max MTP verify width is `M=8`, not 16. | `docs/bitplane-lmhead-777.md`, `shared/xe2_gemv.hpp`, `docs/decode-verify-xmx.md` |
| FACT-XS694-9 | Our decode MoE already pre-rotates activations once per row, runs per-pair XeBit3 gate-up/down with `B70_MOE_DECODE_EXACT=1` (shared `hi` row reuse, bit-exact, -3.3% 4K / -2.4% 60K adaptive), and fuses shared-expert gate/up/SwiGLU and down+gate-add for `M<=7`. At 4K adaptive MTP4 (flag 1) `moe_gate_up` 1.380, `moe_down` 0.885, `shexp_gate_up` 0.440, `shexp_down` 0.213 ms/step; MoE bucket sum 3.278 of 9.532 ms `gpu_busy`. Duplicate-row weight reuse was tested and is slower (+1.9% to +11.0%), and grouped-XMX verify `M=2..5` was rejected (slower, 25% greedy agreement loss). | `docs/decode-moe-exact.md`, `docs/decode-moe-verify-rowreuse.md`, `docs/decode-verify-xmx.md`, `shared/xe2_xebit4.hpp` |
| FACT-XS694-10 | Our HC prefill INT8 probe (`#191`) independently reached the same quality verdict: isolated +24.4% and production prefill +4.64-5.26%, but PPL point +0.7137%, upper95 +2.0098%, mean KL 0.008339, max KL 0.133545, top-1 92.578% and changed greedy agent md5; rejected. Our HC code also already uses IEEE `/` with `sycl::exp` (no `native_recip`). | `docs/benches.md` (#191), `docs/hc-chain.md`, `shared/xe2_ops.hpp`, `shared/xe2_gemv.hpp` |
| FACT-XS694-11 | `#695` fixes a startup segfault in the `>4 GiB` MoE canary: the canary branch of `moe_cache_plan_decode` wrote `slot_ids[p]` for `p < M*top_k` without its siblings' `P > kMaxPairs` fail-closed guard; a `top_k=10`, `M=16` canary (`P=160 > 128`) overflowed into the plan's `loads` vector and crashed before serving. The fix filters canary `M` to `M*top_k <= kMaxPairs` and fails closed if none fit; serving models were unaffected because production decode is already capped to `kMaxPairs/top_k` rows. | `gh pr diff 695` |

## 2. Applicability matrix

| `#694`/`#695` item | Our production path | Verdict |
|---|---|---|
| Exact-FP16 `cubic02` dense-spine route fix (`zeroslm_3600=0`) | `xebit_qwen4/1` has no exact-FP16 spine or 8-bit LUT fallback; dense XeBit4 uses the same exact integer→FP16 unpack for `M=1` and `M>1` | **Not applicable** (format-specific; no matching route) |
| 1-pass direct-register Exact-FP16 XMX batch `M=2..32` + VNNI FP16 prefill | XeBit4 `M>=64` already 0-SLM/0-barrier direct-register ESIMD XMX; `M=8..32` direct global weight loads; no L2-strip pre-unpack is needed for 4-bit packed XeBit | **Already present / not applicable** |
| `rot_f16_multi2/3` multi-projection rotation sharing | `launch_gemm_normed_xmx(..., reuse_p=...)` and `launch_xebit4_gemm(..., reuse_rot=...)` already reuse one activation rotation across attention Q/K/V and fused shared-expert/concatenated GDN projections | **Already present** |
| 2-launch fused shared-expert `M=1` | `launch_xebit4_shexp_gate_up_swiglu` + `launch_xebit4_shexp_down_gate_add_esimd` already fuse `M<=7`; 0.44 + 0.21 ms/step total | **Already present** |
| Pre-rotated FP16-activation routed-MoE `M=1` | XeBit3 decode already rotates `X` once per token and runs native 3-bit per-pair kernels with exact `hi` reuse; no per-expert re-rotation. FP16 activation would change numerics and activation traffic is not the MoE weight bottleneck | **No transferable gain** |
| Zero-SLM/zero-barrier Zipf `lm_head` `M=1`/`M=16`, batched weight-once `M=2..16` | `lm_head` is `Q8_0_P`, weight-once for `M=1..8` at 423-446 GB/s; verify never exceeds `M=8`; decoding head is 4.82-8.35% of step. The separate bitplane ceiling is at most 2.82% adaptive with unverified pruning and extra storage (previously recorded negative in `#777`), and applies to a layout we do not ship | **Watch-only / clean negative** |
| KroQ v4 ABI, mixed `n16` MoE, Zipf tiers, NemoChonk KRQ1 staging, Muse kernels | Different format/model family (`KRQ1`, EXL3, Muse), not `xebit_qwen4/1`; our format audit already tracks unsupported XeBit INT8 tiers separately (`#210`) | **Not applicable** |
| HC W8A8 + `hn_i8` KL/EOS fix | Our `#191` probe measured the same quality failure on our Q8_0_P HC chain and was rejected; our code already uses IEEE division and default lossless/HC traffic path | **Independent confirmation of our negative; no change** |
| IEEE division vs `native_recip` in HC | `shared/xe2_ops.hpp` / `shared/xe2_gemv.hpp` use `x / (1 + sycl::exp(-x))` / `1 / (1 + sycl::exp(-x))`; no `native_recip` in our kernels | **Already compliant** |
| `#695` canary `M*top_k <= kMaxPairs` fail-closed bound | Our engine has no `>4 GiB` canary/plan; fixed decode MoE buffers are `M<=8`, `slots<=64` and guarded at dispatch (`M*top_k` checks, `top_k<=8` / `<=16`); host/verify paths reject oversized shapes | **No analogous path; keep as review rule** |

## 3. Bounded hypotheses and disposition

### H1 — Port exact-FP16 direct-register batch/prefill route for higher-precision spine matrices

- **Expected effect:** avoids a precision downgrade when an `M>1` route falls through
  to an 8-bit LUT, and removes activation SLM/barrier staging in the batch path.
- **Disposition: already satisfied / not applicable.** Our `xebit_qwen4/1` format
  has no higher-precision spine tier that would fall through to a lower-precision
  prefill LUT. XeBit4/XeBit3 unpack is exact integer→FP16 for both decode and
  prefill (`FACT-XS694-7`), and the direct-register 0-SLM XMX path already covers
  `M>=64`; `M=8..32` already loads weights directly from global memory. A port
  would be a format change (KroQ/Horner `cubic02`) with no measurable gap on our
  checkpoint.

### H2 — Batched weight-once `lm_head` / Zipf-style head and M=1 MoE/SE kernel fusion

- **Expected effect bound:** target `lm_head` is 0.622 ms/step (5.98%) in adaptive
  MTP4; even an optimistic 1.889x byte reduction (bitplane sketch) caps savings
  at 0.293 ms/step = 2.82% before screen overhead, requires a new 4-bit plane
  (+143 MB/rank) and an unverified pruning bound; `#777` rejected it against the
  5% gate. Our current Q8_0_P path already reads weights once for all reachable
  MTP widths (`M<=8`) at the memory ceiling (423-446 GB/s).
- **MoE/SE bound:** shared-expert and rotation-sharing pieces from `#694` are
  already shipped; the remaining `M=1` formats (pre-rotated FP16 activations,
  Zipf tiles, mixed bitrates) do not exist in `xebit_qwen4/1` or would change
  numerics. The existing exact decode MoE already delivers the same class of
  win (`-3.3%` 4K / `-2.4%` 60K) and duplicate-row reuse was measured slower.
- **Disposition: clean negative / watch-only.** No opt-in prototype is justified:
  there is no path to a repeatable >=2% production A/B or >=5% isolated gain
  that preserves parity/quality/spill gates.

### H3 — Canary/plan bounds from `#695`

- **Disposition: watch-only.** No `>4 GiB` canary in our engine. If a future
  canary or decode plan enumerates `M` independently of `top_k`, it must filter
  `M * top_k <= capacity` and fail closed on an empty set, with a host-only
  regression test (the `#695` crash is a useful review rule, not a live bug here).

## 4. Verification

- No engine, kernel, loader, config, default, snapshot or protocol file changed;
  no GPU window needed.
- Host-only CPU suite (`shared/test_shared_cpu.cpp` built with
  `-DB70_SHARED_HOST_ONLY`) passes; Go tools `go test -race ./...` and
  `go vet ./...` pass; `git diff --check` clean.
- CI is documentation-only (static/provenance/host tests + AOT build).

## 5. Open questions

- **OPEN-XS694-1:** if `xebit_qwen4/1` INT8 dense/shared tiers (`int8_had128` /
  `int8_g128`, tracked in `docs/xebit-qwen4-format-compat.md`) are ever enabled,
  the `#694` HC KL/EOS gate and IEEE-division convention must be part of that
  loader/kernel parity gate.
- **OPEN-XS694-2:** if verify width later exceeds `M=8`, or the target head moves
  from `Q8_0_P` to a frequency-permuted packed layout, revisit batched weight-once
  head kernels with an isolated microbenchmark first.
- **OPEN-XS694-3:** if a >4 GiB MoE residency canary is introduced, apply the
  `#695` reachable-`M` filter and add a host-only plan-bound test before enabling
  it.

## 6. Audit card

```text
Claim: xe-serve #694/#695 offers no transferable >=2% production or >=5% isolated
winner for public arc-engine Qwen4-35B-A3B XeBit3 on 2x Arc B580; the HC W8A8
negative independently confirms our #191 result and #695 is a review lesson only.
Premises: FACT-XS694-1..11
Inference: deduction from source/path audit plus existing public measurements;
           analogy for KroQ-specific kernels treated as non-transferable
Gaps: OPEN-XS694-1..3
Counter: a future format (KroQ/INT8 dense) or M>8 verify could make the
         direct-register/batched-head ideas relevant
Verdict: accept (watch-only; no engine change)
```
