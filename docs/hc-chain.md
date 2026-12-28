# Hyper-connection chain (`hc_*`) — kernels per stage

The Qwen4 hyper-connection mixer runs twice per decoder layer (attention, FFN).
One mix is three stages:

```
hc_post_combine(+grouped RMSNorm)  ->  hc_down(+inject, 2*sigmoid)+SiLU  ->  hc_up(+pre-gated mean)
```

Two device-wide dependencies tie the stages together: `xn` (the normalised
residual, `hc*E` floats) between combine and down, and `lo` (`hc_lr` = 256
floats) between down and up. Neither pair can share a kernel without a grid
barrier, so **one launch per stage is the floor** for this chain, and three
launches per mix is the reference.

Earlier waves already folded what is foldable: combine carries the RMSNorm,
down carries `inject`/`1/hc`/SiLU, up carries the gated mean. What is left is
only the question of whether a stage really costs one launch.

## Fold width

The wide-batch XMX family spends **three** kernels per stage (split X into BF16
parts → XMX GEMM → k-split reduce). Every width the decode loop can reach — one
anchor plus the speculative window, `M <= 8` — has a single-launch SIMD/ESIMD
family, so the fold width is a property of the plan, not of each call site.

`shared/hc_plan.hpp` owns that decision (`hc_stage_plan`) and both call sites
consume it. Before the decision was split: the graph gate stopped the fused
family at `Md <= 7` while the launcher's own chunk loop already served 8 rows,
so the widest verify step (7 drafts) fell back to the three-kernel XMX family on
every HC mix of the step. On a decode workload that reaches the widest fold on
about a quarter of its steps that is ~46 launches per step, ~11 launches per
token (328 → 317), and well under 1 % of decode time — the chain is 18 % of all
launches but only 6 % of the step's GPU time, and after the TP overlap of
the launch-gap budget itself is no longer 11 % of a token.


## Flag

| env | default | meaning |
|---|---|---|
| `B70_HC_CHAIN_M8` | `1` | `0` — send the widest decode fold (M = 8) back to the three-kernel XMX family (pre-#617 gate) |
| `B70_HC_TRAFFIC` | `0` | `1` — prefill-only: skip the FP32 `next_xn` write and recompute Xn in `hc_up` from `res_hc` (Q8_0_P XeBit4 shape M>=33) |

## Traffic reduction (`B70_HC_TRAFFIC`)

The prefill HC path already writes both the FP32 normalized Xn (`d_hc_xn`) and the FP16
P-plane consumed by `hc_down_inject` (Q8_0_P XMX with `reuse_xn_p`). With
`B70_HC_TRAFFIC=1` the combine kernel suppresses the FP32 `next_xn` store and records the
per-stream `rsqrt(mean-square + eps)` in `d_hc_inv` `[hc, stride]`. `res_hc` is untouched
between combine and `hc_up`, so the XeBit4 `EsimdXmxHcUpPreMeanFwhtKernel` recomputes
`Xn = (res_hc * inv) * norm_w` in-kernel (`XN_MODE=1` template instantiation) instead of
reading a separate FP32 Xn plane. This removes the 16.8 MB FP32 write per 512-token mix
(the scalar residual and norm weight loads are tiny). Arithmetic is the same multiply
order as combine (within ~2 ULP); the FP16 P-plane for the down GEMM is unchanged.
Decode (`M <= 8`) and non-Q8_0_P shapes are untouched.

A first variant that also read the FP16 P-plane as Xn in `hc_up` (removing both the FP32
write and half of the FP32 read, ~25 MB/mix) was faster (+6 % prefill) but failed quality:
PPL stayed equal while greedy agreement fell to 3 % and needle-60K dropped to 0/3. FP16
rounding in the residual-branch `hc_up` multiply is not acceptable; recomputing FP32 Xn
from `res_hc` keeps PPL/greedy/short/verify/needle md5 bit-identical (~+3 % prefill).

Tests: `b70-engine/tests/hc_traffic_fwht_gpu_test.cpp` checks `XN_MODE=1` matches
`XN_MODE=0` within 2 ULP and the host FWHT reference on ragged M=35 and M=64 shapes.

The fold is on by default since: the Q8_0_P 8-row block runs the same ESIMD
family as 1..4 rows and is per-row identical to M = 1, so `--mode lossless` stays
bit-exact against plain greedy.

Measured on the prod spec config (`--mtp 7 --mtp-adaptive --mtp-depth-decay 0.95
--mtp-tau-cum 0.10 --mtp-tau 0.8`, cvec, kv q8_0), 2× Arc B580:

| profile | base | `=0` | `=1` | delta |
|---|---:|---:|---:|---:|
| `hc_down_inject` launches/step (B70_PROF) | 109.4 | 108.0 | 81.0 | −25 % |
| all launches/step | 1266.6 | 1262.2 | 1223.8 | −3.0 % |
| decode tok/s, prose 256 (direct) | — | 132.6 | 139.0 | +4.8 % |
| decode tok/s, continuation 256 (direct) | — | 141.7 | 149.5 | +5.5 % |
| decode tok/s, prose 256 (serve) | — | 144.9 | 144.2 | −0.5 % |
| decode tok/s, continuation 256 (serve) | — | 146.5 | 151.6 | +3.5 % |
| prefill 11501 tok/s | 758.6 | 758.7 | 758.5 | 0 |

The two `=0` columns are the same code path as the base, so their 0.3 % spread is
the window's noise floor; every row above it is the fold. The rows are two
interleaved runs per config on one binary (the env flag is the only delta) and
three serve reps per request; the earlier row (`continuation 256 serve,
+8.1 %`) was measured before the 8-row path was exact and is superseded.

### Lossless parity

`--kv f16 --mode lossless`, raw `--prompt`, continuation prompt = mtp0 seed turn
+ echo, gen 128 (`b70-engine/scripts/parity-lossless.sh`):

| config | continuation `TOKENS` md5 | prose `TOKENS` md5 |
|---|---|---|
| `--mtp 0` (plain greedy) | `d9572f6a` | `8ef407b6` |
| `B70_HC_CHAIN_M8=0` | `d9572f6a` | `8ef407b6` |
| `B70_HC_CHAIN_M8=1` | `d9572f6a` | `8ef407b6` |
| prod binary, mtp7 | `d9572f6a` | — |

So the widest fold is per-row identical to M = 1 in both profiles, and the finding (`78d7c5e2` on continuation) is closed.

Two kernel facts made that work (both in `shared/`):

- `kHcEsimdChunkMax` (`hc_plan.hpp`) — the Q8_0_P / BF16 ESIMD family has the
  `M_CONST = 1..8` instantiations and every row's bits are independent of the
  fold width, so the launcher no longer gates rows 5..8 on `VerifyScope`. The MTP
  verify step folds M = 8 *outside* verify mode, which is how the 8-row block used
  to fall through to the `_rx` family.
- `kHcRxExactChunkMax` = 7 — the `_rx` family (Q8_0 / Q5_K weights, or a Q8_0_P
  shape the ESIMD kernel cannot take) is only per-row exact up to 7 rows, so the
  launcher splits the widest fold 7 + 1 there instead of serving it inexactly.

The gain is still q8_0-shaped: in lossless the fold is worth 137.4 → 138.2 tok/s
(+0.5 %, i.e. noise) because it only removes launches; in the q8_0 relaxed-accept
config it moves the accept pattern (prose accept 67.9 % → 70.1 %, steps 103 → 91),
which is where the +4.8 / +5.5 % comes from. In lossless the accept cannot move,
so no arithmetic is traded for that speed: `--mode lossless` output is unchanged,
q8_0 was already an approximation.

Also note the gain is workload-shaped: it is proportional to how many decode
steps actually reach the widest fold, which is why the continuation profile (low
accept, deep drafts) gains more than templated prose.

## Prefill traffic profile (#133)

`B70_PROF=1` prefill now splits the HC chain into explicit sub-buckets:
`hc_combine` (post-combine + grouped RMSNorm + P-plane pack), `hc_down_split_x`
(only when the P-plane reuse does not apply, ~2.5 % of down calls), `hc_down_gemm` (down/inject XMX
GEMM), `hc_down_reduce` (k-split reduce + `1/hc` + SiLU + inject split +
P_lo emit), `hc_norm` (standalone norm when not fused) and `hc_up` (fused up
GEMM + exact sigmoid + pre-gated mean + FWHT). All split launches still start
with `hc_`, so the existing HC aggregate still works. Each row keeps its
logical bytes and GB/s.

The profiler also prints a logical traffic ledger under
`[B70_PROF:prefill:bytes]` (`byte_bucket`, `MB/step`, `%bytes`, `calls/step`):
`hc_combine_residual_rw`, `hc_combine_norm_read`, `hc_combine_p_write`,
`hc_combine_xn_write` or `hc_combine_inv_write`, `hc_down_weight_read`,
`hc_down_weight_unpack`, `hc_down_act_read`, `hc_down_partial_write`/`_read`,
`hc_down_lo_write`/`p_lo_write`, `hc_up_weight_read`, `hc_up_weight_unpack`,
`hc_up_p_lo_read`, `hc_up_xn_read` or `hc_up_residual_read`, `hc_up_cur_write`
and `hc_up_p_rot_write`. The counts are issued reads/writes, not measured DRAM
traffic: weight tiles are re-read once per M tile (`gm = Mpad / m_tile`) and
`*_weight_unpack` counts the in-register Q8 -> FP16 expansion work, so the
ledger exposes weight reuse/unpack headroom rather than claiming HBM bytes.

Same-binary 2× Arc B580 TP=2 A/B (`B70_HC_TRAFFIC=0` vs `1`, AOT G21) with
production-profile flags (`--ctx 262144 --kv q8_0 --mode balanced --mtp 4
--mtp-adaptive --mtp-depth-decay 0.95 --mtp-tau-cum 0.10 --mtp-tau 0.9`, cvec):

| cell | `B70_HC_TRAFFIC=0` | `B70_HC_TRAFFIC=1` | delta | token md5 (both) |
|---|---:|---:|---:|---|
| 262K q8_0 MTP4 4K prefill (4,032 tok) | 881.43 ms / 4,574.4 tok/s | 853.48 ms / 4,724.2 tok/s | −3.2 % ms / **+3.3 % tok/s** | `a72f6cdb7069c7c958b6b978861614bf` |
| 262K q8_0 MTP4 60K prefill (58,385 tok) | 15,356.88 ms / 3,801.9 tok/s | 14,518.28 ms / 4,021.5 tok/s | −5.5 % ms / **+5.8 % tok/s** | `5961e06b649b6c7f8ce119f4cbc56302` |
| 512K q4v MTP0 413K needle prefill (413,526 tok) | 140,654.35 ms / 2,940.0 tok/s | 137,770.37 ms / 3,001.6 tok/s | −2.1 % ms / **+2.1 % tok/s** | `21de13a8d6515d0d59bdd78ee1a8784d` |

The 512K q4v cells use `B70_QSA_SCORE_CHUNK=65536 B70_IDX_POOL_FP8=1
B70_QSA_IDX_XMX=1 B70_QSA_FAST=1 B70_QSA_IDX_TP_SPLIT=1 B70_VMM_KV=0`; both
arms decoded the three passcodes 3/3 with identical text. Profiled prefill
(`B70_PROF=1`, compare bucket ms/step only; profiled wall is host/sync
dominated) isolates the gain to `hc_combine`:

| bucket (ms/step) | 4K `=0 → =1` | 60K `=0 → =1` | 512K q4v 413K `=0 → =1` |
|---|---:|---:|---:|
| `hc_combine` | 46.44 → **32.89** | 46.28 → **32.89** | 46.55 → **32.97** |
| `hc_up` | 36.53 → 37.09 | 36.55 → 36.97 | 36.98 → 37.53 |
| `hc_down_gemm` | 25.93 → 25.54 | 27.05 → 26.67 | 27.30 → 27.09 |
| `hc_down_reduce` | 1.953 → 1.925 | 1.960 → 1.929 | 1.942 → 1.943 |
| HC total (`hc_*`) | 112.1 → **98.7** | 113.1 → **99.8** | 114.1 → **100.8** |

Byte ledger at 58,385 tokens/step (`=1` unless noted): `hc_combine_residual_rw`
10,291 MB/step, `hc_combine_norm_read` 5,146 MB/step, `hc_combine_p_write`
2,573 MB/step, `hc_up_residual_read` 5,146 MB/step; with `=0`
`hc_combine_xn_write` 5,146 MB/step and `hc_up_xn_read` 5,278 MB/step are paid
instead (the flag replaces the 32 KB/token FP32 write with a 16 B/token inv
write). Weight traffic dominates the logical ledger: `hc_down_weight_read`
11,393 MB/step / `hc_down_weight_unpack` 21,446 MB/step and
`hc_up_weight_read` 11,236 MB/step / `hc_up_weight_unpack` 21,151 MB/step,
with `hc_down_act_read` 2,639 MB/step and the k-split partial write/read
670 MB/step each.

### Write-fusion / packed W_up audit (negative)

OpenVINO #41357 fuses a separate `R'` write into read-DPAS and packs
pre-dequantized `W_up` for Qwen4 GatedResidual. The public XeBit3 prefill path
has no analogous extra residual pass: combine's `res_hc` update is the residual
state itself, and the FP16 P-plane is the down GEMM input, not a duplicated
buffer. Removing the P-plane would make down read the FP32 residual + norm and
convert it in-kernel, replacing 16 KB/token write + 16 KB/token read with a
32 KB/token residual read plus norm reads and changing the FP16 activation
rounding path; that is not bit-exact against the current P-plane input.
`W_up`/down weights are Q8_0_P planar row-major and already use coalesced 2D
LSC block loads with in-register int8×scale -> FP16 unpack; pre-dequantized
packed FP16 weights would double weight bytes and need extra storage (~2.23 MB
per mix × 80 mixes) while the 262K production profile has little VRAM margin.
No bounded bit-exact opt-in variant beat the current chain, so no new
`B70_HC_*` flag was added; `B70_HC_TRAFFIC` stays opt-in default **off** and the
existing production defaults/configs are unchanged.


## INT8 Xn / FP32-residual HC prefill probe (#191) — clean negative

An opt-in prototype kept the FP32 residual `res_hc` unchanged while
quantizing the normalized `Xn` (s8, scale per 128 columns) and the `SiLU(lo)`
down output (s8, scale per 64 columns), using exact Q8_0_P weights in INT8 XMX
DPAS (public source: `steveseguin/b70-optimization-lab` Wave-26O). A temporary
`B70_HC_INT8_PREFILL` balanced flat-prefill switch was wired to measure it on
top of production `B70_HC_TRAFFIC=1`, then removed after the quality gate
failed. No flag, kernel or production default/config/unit/dist/snapshot
change ships from this probe; `shared/hc_int8_prefill.hpp` and
`b70-engine/tests/hc_int8_prefill_probe_gpu_test.cpp` are the standalone probe
artifacts.

### CPU quality risk and headroom audit

Host simulation of `hc = 4`, `E = 2048`, `hc_lr = 256` with Q8_0_P-style
weights (rel-L2 vs the current FP32 Xn path; FP16 Xn is the existing P-plane
precision, INT8 Xn the candidate):

| synthetic rows | FP16 Xn cur / lo | INT8 Xn cur (worst row) / lo | NaN/Inf presence |
|---|---:|---:|---|
| normal | 0.0275 % / 0.0203 % | 1.0247 % (1.1067 %) / 0.7397 % | matched |
| lognormal | 0.0216 % / 0.0205 % | 1.3030 % (1.9404 %) / 1.4058 % | matched |
| 40x outliers | 0.0293 % / 0.0215 % | 1.1690 % (1.7411 %) / 0.9949 % | matched |
| zero / ±Inf / NaN rows | worst finite row 0.0331 % | worst finite row 1.2154 % | matched row-for-row |

The INT8 error is ~30–60x the existing FP16 P-plane error and ~20–45x the
near-lossless rel-L2 of accepted opt-ins (GDN BT=32 prefill is 3.5–4.6e-4;
QSA INT8 sparse-prefill kernel is 1.8e-4–4.8e-4). Public also previously
rejected an FP16 P-plane-as-Xn residual variant on agent quality (greedy
agreement 3 %, needle 60K 0/3), so the INT8 bound is a high risk.

Current `B70_HC_TRAFFIC=1` prefill HC share is 25.5 % of `gpu_busy` at 4K
(98.75 / 386.95 ms/step) and 22.9 % at 60K (99.76 / 436.06 ms/step). The #133
logical byte ledger at 60K pays `hc_combine_p_write` 2,573 MB/step,
`hc_down_act_read` 2,639 MB/step, `hc_up_residual_read` 5,146 MB/step and
`hc_up_p_lo_read`/`hc_down_p_lo_write` 82 MB/step each for Xn/lo traffic.
Replacing those with the INT8 layouts (~0.52x Xn bytes incl. scales, ~0.27x
lo bytes vs FP32) removes roughly 6.5 GB of ~28.6 GB activation/residual
logical HC bytes (~23 %), a ~5–6 % prefill wall ceiling if weights stay
L2-resident; the ~42.6 GB/step weight-read/unpack ledger is unchanged.

### AOT G21 occupancy (standalone prototype)

`shared/hc_int8_prefill.hpp` compiled AOT for `intel_gpu_bmg_g21`:

| kernel | GRF | SIMD | DPAS | SLM | spill/private/scratch |
|---|---:|---:|---|---:|---:|
| `HcNormInt8Base<true/false>` | 128 | 16 | no | 0 B | 0 / 0 / 0 B |
| `HcDownInjectInt8Kernel<1,1,3,256>` | 128 | 1 | yes | 13,312 B | 0 / 0 / 0 B |
| `HcDownInjectInt8Kernel<2,2,4,256>` | 128 | 1 | yes | 33,792 B | 0 / 0 / 0 B |
| `HcDownInjectInt8Kernel<4,1,3,256>` | 128 | 1 | yes | 51,200 B | 0 / 0 / 0 B |
| `HcDownInjectInt8Kernel<8,1,3,256>` | 128 | 1 | yes | 101,376 B | 0 / 0 / 0 B |
| `HcUpPreMeanInt8Kernel<true>` | 128 | 1 | yes | 4,096 B | 0 / 0 / 0 B |

The standalone probe binary spill-gate reports 18 images / 1,751 kernels /
0 spilling / 0 B spill. With the temporary switch wired into the full engine,
the G21 spill gate was 19 images / 2,027 kernels (+7 prototype kernels) / the
same 2 pre-existing Fa2 spills / 62,336 B, i.e. 0 new spills; the reverted
tree is back to the baseline inventory (19 images / 2,020 kernels / 2 spills /
62,336 B).

### Isolated B580 chain gate and production-profile A/B

Probe `b70-engine/tests/hc_int8_prefill_probe_gpu_test.cpp`: M=2,048,
E=2,048, hc=4, hc_lr=256, Q8_0_P weights, the current `B70_HC_TRAFFIC=1` path
(combine `skip_fp32_xn` + FP16 P-plane down ESIMD + FP32-recompute FWHT up)
vs the INT8 chain, 3 warmups + 20 reps, median (min..max):

| arm | ms/mix | accuracy vs current |
|---|---:|---|
| current `B70_HC_TRAFFIC=1` | 1.0327 (1.0213..1.0790) | reference |
| INT8 Xn / INT8 SiLU(lo) | **0.7805** (0.7768..0.7895) | cur rel-L2 1.0723 % (worst row 1.4348 %), inject 0.8338 %, P_rot 2.2539 % |

Isolated gain is **+24.42 %** (1.323x); a second independent probe run measured
1.0349 -> 0.7772 ms (**+24.90 %**). Outputs are finite and INT8 repeat is
bit-identical, but the accuracy gate (near-lossless <= 5e-4 rel-L2) fails by
~21–45x.

The same binary was then run on 2x Arc B580 TP=2 (XeBit3 + int8 PLE, ctx
262144, q8_0 balanced, MTP4 adaptive, cvec layers 1 39, greedy, environment
differs only by the temporary switch) using `tools/mtp-depth-audit`
(agent/needle prompts; feed/TTFT time):

| cell | prompt tok | feed ms 0 -> 1 | prefill delta | token md5 0 / 1 | needle match |
|---|---:|---:|---:|---|---:|
| agent 4K | 4,028 | 797.03 -> 760.02 | **+4.64 %** | `e6bc386883` / `61951759ae` | — |
| needle 4K | 4,055 | 794.34 -> 755.55 | **+4.88 %** | `8b20349478` both | 100 % both |
| agent 60K | 60,031 | 11,480.77 -> 10,877.36 | **+5.26 %** | `44c0395e61` / `9673d4650d` | — |
| needle 60K | 60,223 | 11,504.86 -> 10,924.50 | **+5.04 %** | `8b20349478` both | 100 % both |
| agent 260K | 260,046 | 54,027.59 -> 51,523.38 | **+4.64 %** | `bd46242b46` / `230f893752` | — |
| needle 260K | 260,206 | 53,846.99 -> 51,239.05 | **+4.84 %** | `8b20349478` both | 100 % both |

Quality gates failed:

- **PPL/KL** (`--ppl-file docs/qsa-decode-pipeline.md --ppl-prefill 4096
  --ppl-tokens 512`, ctx 8192, q8_0 balanced, MTP0): NLL 1.755620 -> 1.762731,
  PPL 5.7870 -> 5.8283, **PPL point +0.7137 %, upper95 +2.0098 %**, mean KL
  0.008339, max KL 0.133545, top-1 474/512 (92.578 %). That is outside the
  near-lossless gate used by #183/#189 (upper95 +0.37/+0.55 %, mean KL
  0.00365/0.00492, top-1 96.1/95.1 %).
- **Agent quality / parity**: greedy agent token streams diverge at 4K/60K/
  260K (table above). On 2,751–2,764-token context prompts both arms answer
  math `**391**` and return the same valid JSON object, but the Go-code answer
  has a different token stream (`len(key) == 0` vs `key == ""`); needle
  4K/60K/260K stays 100 % with identical md5. The short-prompt strict JSON
  gate passes in both arms; its prompts are below the 192-row prototype
  threshold, so it is not counted as INT8-path evidence (the long-prompt
  unconstrained JSON output is identical and valid).

**Verdict: clean negative.** The chain is finite/deterministic, clears the
AOT occupancy gate and the isolated speed gate (+24.4 % chain, +4.6–5.3 %
production prefill feed), but its ~1 % HC activation error fails the
near-lossless PPL/KL and greedy-parity/agent-quality gate; Wave-26S/26X were
not attempted. The temporary opt-in wiring was removed; no new flag or
production change is kept.

## Measuring

```sh
B70_PROF=1 arc-engine --model <gguf> --cards 0,1 --ctx 32768 \
  --mtp 7 --mtp-adaptive --mtp-depth-decay 0.95 --mtp-tau-cum 0.10 --mtp-tau 0.8 \
  --cvec <cvec.gguf>:1.0 --cvec-layers 1 39 --gen 256 --prompt "$(cat prompt_prose.txt)"
```

`B70_PROF` reports per-bucket `lnch/stp`. The stage under test is
`hc_down_inject`: `82 * 1.33` before, `82 * 1.00` after at this workload's depth
(82 mixes per forward; the factor is `1 + 2 * (share of mixes that reach M = 8)`).
`B70_PROF` costs ~3.6 µs per launch, so take `DECODE` tok/s from a run without
it and the launch counts from a run with it — a dependent launch costs ~1.75 µs
in production and the profiler adds ~7 µs on top (its `idle_gaps` is that cost,
not GPU idle; see [launch-overhead.md](launch-overhead.md)). Launch counts per
*step* are only comparable between runs whose adaptive depth matched — the
profile runs above settled at 3.70 / 3.54 / 3.64 tok/step, so compare `=0` with
`=1` on the same binary, not either with the base.


## Fusing the three HC kernels into one: tried, rejected (2026-12-11)

One kernel per mix (`hc_up` + `hc_down_inject` + `hc_combine`, two device-wide
barriers, resident 20 WG x 256 threads, `B70_HC_FUSED`) does remove launches:
243.1 -> 87.1 HC launches/step (1179 -> 1037 total), which at the 1.75 us launch
floor is worth ~0.27 ms/step. But the fused kernel itself costs **2.46x** the
three separate ones (47.5 us vs ~18.9 us per mix): one WG per Xe-core forces each
phase into a single wave, and the two grid barriers cost more than the launches
saved. Net effect on the step is **+23 %** (16.49 -> 20.31 ms/step); the apparent
tok/s gain in a single run came only from a different MTP acceptance pattern
(52.0 % -> 61.8 %), which is the accept trap from gotchas 8.12, not a kernel win.
Parity also fails on the q8_0 verify path (`TOKENS` md5 differs at M>1), while
f16/M=1 is identical. Rejected; the flag stays off.
