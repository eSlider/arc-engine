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
consume it. Before #617 the decision was split: the graph gate stopped the fused
family at `Md <= 7` while the launcher's own chunk loop already served 8 rows,
so the widest verify step (7 drafts) fell back to the three-kernel XMX family on
every HC mix of the step. On a decode workload that reaches the widest fold on
about a quarter of its steps that is ~46 launches per step, ~11 launches per
token (328 → 317), and well under 1 % of decode time — the chain is 18 % of all
launches but only 6 % of the step's GPU time, and after the TP overlap of #615
the launch-gap budget itself is no longer 11 % of a token.


## Flag

| env | default | meaning |
|---|---|---|
| `B70_HC_CHAIN_M8` | `1` | `0` — send the widest decode fold (M = 8) back to the three-kernel XMX family (pre-#617 gate) |

The fold is on by default since #626: the Q8_0_P 8-row block runs the same ESIMD
family as 1..4 rows and is per-row identical to M = 1, so `--mode lossless` stays
bit-exact against plain greedy.

Measured on the prod spec config (`--mtp 7 --mtp-adaptive --mtp-depth-decay 0.95
--mtp-tau-cum 0.10 --mtp-tau 0.8`, cvec, kv q8_0), 2× Arc B580:

| profile | base | `=0` | `=1` | delta |
|---|---:|---:|---:|---:|
| `hc_down_inject` launches/step (B70_PROF) | 109.4 | 108.0 | 81.0 | −25 % |
| all launches/step | 1266.6 | 1262.2 | 1223.8 | −3.0 % |
| decode tok/s, prose 256 (direct, #626) | — | 132.6 | 139.0 | +4.8 % |
| decode tok/s, continuation 256 (direct, #626) | — | 141.7 | 149.5 | +5.5 % |
| decode tok/s, prose 256 (serve, #626) | — | 144.9 | 144.2 | −0.5 % |
| decode tok/s, continuation 256 (serve, #626) | — | 146.5 | 151.6 | +3.5 % |
| prefill 11501 tok/s | 758.6 | 758.7 | 758.5 | 0 |

The two `=0` columns are the same code path as the base, so their 0.3 % spread is
the window's noise floor; every row above it is the fold. The #626 rows are two
interleaved runs per config on one binary (the env flag is the only delta) and
three serve reps per request; the earlier #617 row (`continuation 256 serve,
+8.1 %`) was measured before the 8-row path was exact and is superseded.

### Lossless parity (#626)

`--kv f16 --mode lossless`, raw `--prompt`, continuation prompt = mtp0 seed turn
+ echo, gen 128 (`/tmp/opencode/e32/parity.sh`):

| config | continuation `TOKENS` md5 | prose `TOKENS` md5 |
|---|---|---|
| `--mtp 0` (plain greedy) | `d9572f6a` | `8ef407b6` |
| `B70_HC_CHAIN_M8=0` | `d9572f6a` | `8ef407b6` |
| `B70_HC_CHAIN_M8=1` | `d9572f6a` | `8ef407b6` |
| prod binary, mtp7 | `d9572f6a` | — |

So the widest fold is per-row identical to M = 1 in both profiles, and the
#617 finding (`78d7c5e2` on continuation) is closed.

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


## Measuring

```sh
B70_PROF=1 b70_engine --model <gguf> --cards 0,1 --ctx 32768 \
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
