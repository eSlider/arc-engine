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

Default off: the fold only changes launches, not arithmetic, but the widest
verify step is where verify-time kernel families differ, so it stays an A/B knob
until a window shows the decode gain. `0` reproduces the pre-#617 gate exactly —
`hc_stage_plan(..., max_m = 7)` is the same predicate the graph used before.

## Measuring

```sh
B70_PROF=1 b70_engine --model <gguf> --cards 0,1 --ctx 32768 \
  --mtp 7 --mtp-adaptive --mtp-depth-decay 0.95 --mtp-tau-cum 0.10 --mtp-tau 0.6 \
  --cvec <cvec.gguf>:1.0 --cvec-layers 1 39 --gen 256 --prompt "$(cat prompt_prose.txt)"
```

`B70_PROF` reports per-bucket `lnch/stp`. The stage under test is
`hc_down_inject`: `82 * 1.56` before, `82 * 1.00` after (82 mixes per forward).
`B70_PROF` costs ~3.6 µs per launch, so take `DECODE` tok/s from a run without
it and the launch counts from a run with it.
