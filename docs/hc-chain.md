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
| `B70_HC_CHAIN_M8` | `0` | `1` — serve the widest decode fold (M = 8) from the single-kernel family |

Measured on the prod spec config (`--mtp 7 --mtp-adaptive --mtp-depth-decay 0.95
--mtp-tau-cum 0.10 --mtp-tau 0.8`, cvec, kv q8_0), 2× Arc B580:

| profile | base | `=0` | `=1` | delta |
|---|---:|---:|---:|---:|
| `hc_down_inject` launches/step (B70_PROF) | 109.4 | 108.0 | 81.0 | −25 % |
| all launches/step | 1266.6 | 1262.2 | 1223.8 | −3.0 % |
| decode tok/s, prose 256 (direct) | 150.45 | 149.98 | 151.99 | +1.3 % |
| decode tok/s, continuation 256 (serve) | 131.0 | 131.1 | 141.7 | +8.1 % |
| prefill 11501 tok/s | 758.6 | 758.7 | 758.5 | 0 |

The two `=0` columns are the same code path as the base, so their 0.3 % spread is
the window's noise floor; every row above it is the fold.

Default stays **off**, for two reasons.

1. The fold swaps the M = 8 verify kernel family, and that fold is **not** exact
   greedy. In `--kv f16 --mode lossless` on the continuation prompt (raw
   `--prompt`, mtp0 seed turn + echo, gen 128) the `TOKENS` md5 is

   | config | md5 |
   |---|---|
   | `--mtp 0` (plain greedy) | `d9572f6a` |
   | `B70_HC_CHAIN_M8=0` | `d9572f6a` |
   | `B70_HC_CHAIN_M8=1` | `78d7c5e2` |
   | pre-#617 binary, mtp7 | `d9572f6a` |

   So M <= 7 stays on the M = 1 arithmetic and the widest fold does not: the RX
   row-block family it lands on at 8 rows (`_rx<..., 8>`) is not per-row
   identical to the M = 1 path, while 5..7 rows are. Nothing else about the
   M = 8 trunk is at fault — the pre-#617 binary is exact there.
2. In that same lossless run the fold bought no decode time: 137.4 tok/s with
   the fold against 137.7 without it (922 vs 924 ms for 128 tokens).

The +8.1 % in the table above is therefore specific to the q8_0 relaxed-accept
production config, where the fold changes the accept pattern rather than the
arithmetic. Enabling it by default would trade exact greedy for a q8_0-only
speedup, so the flag stays a knob until the 8-row path is made per-row identical
(the natural next step is to serve 8 rows from the ESIMD family the 1..4 row
path already uses) — then the fold can be re-measured lossless-first.

Also note the gain is workload-shaped: it is proportional to how many decode
steps actually reach the widest fold, which is why the continuation profile
(low accept, deep drafts) gains an order of magnitude more than templated prose.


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
it and the launch counts from a run with it. Launch counts per *step* are only
comparable between runs whose adaptive depth matched — the profile runs above
settled at 3.70 / 3.54 / 3.64 tok/step, so compare `=0` with `=1` on the same
binary, not either with the base.

