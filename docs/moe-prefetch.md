# MoE decode: two output rows per subgroup (`B70_MOE_PREFETCH`)

Decode verify routes one row per draft plus the anchor, so a step touches
`M x top_k` experts per layer. On Qwen4-35B-A3B that is up to 64 expert slots
over 256 experts: almost every selected expert is a different one, so the MoE
kernel streams tens of expert weight blocks per layer and reuses very little.
`moe_ffn_xmx` is the largest decode bucket (28-37 % of the step in these runs).

## What the scalar IQ gate-up / down kernels did

For every `(token, expert, output row)` job a subgroup walked one gate row, then
one up row, and (down) one expert row per `k_i`, each as its own K loop. A
single 0.2-0.9 KiB row has too few outstanding loads to cover HBM latency, and
the hardware prefetcher cannot help with expert blocks scattered over the 7 GB
per-rank weight mirror.

Measured in isolation on the engine's shape (IQ3_S, 880 B rows, experts
scattered over 3.7 GB, 32 layers, `M=8`, `top_k=8`):

| rows in flight per subgroup | GB/s |
|---|---:|
| 1 | 175 |
| 2 (gate+up interleaved) | 181 |
| 4 (two output rows: gate/up x2) | **226** |
| 8 (four output rows) | 208 |

Down is the same story: 172 GB/s with one output row, **218 GB/s** when two
output rows of the same token share the routed activation vectors.

A per-row LSC/`multi_ptr::prefetch` of the whole row (the first attempt) is
neutral or worse once a job already has two rows in flight, so it is not kept.

## Change

Opt-in `B70_MOE_PREFETCH=1` (default `0`, unchanged behaviour):

- **gate-up** — for IQ (`IQ1_*`, `IQ2_*`, `IQ3_*`) the scalar kernel walks two
  output rows per subgroup: gate(r0), up(r0), gate(r1), up(r1) in one group
  loop. One activation vector serves all four rows, four weight streams stay
  in flight, and the activation is loaded once per two output rows.
- **down** — two output rows per subgroup against the same routed activation
  vector, two expert weight rows in one group loop.

Every row keeps its own accumulator and its original `g = lane, lane + 16, ...`
order; the down output still accumulates `k_i = 0..top_k-1` in the same order.
The kernels are bit-identical to the scalar path, so lossless stays exact.

## Measurements

2x Arc B580, AOT G21, `--cards 0,1 --ctx 32768 --kv q8_0 --mode balanced --mtp 7
--mtp-adaptive --mtp-depth-decay 0.95 --mtp-tau-cum 0.10 --mtp-tau 0.8` plus
the cvec pair `--cvec ...:1.0 --cvec-layers 1 39`, `--gen 256`, prompt 1 695
tokens of natural prose; continuation adds the model's own 16-token echo and
`Продолжи развёрнуто.`. Two interleaved runs per config on one binary; the env
flag is the only delta.

| profile | `=0` | `=1` | delta |
|---|---:|---:|---:|
| decode tok/s, prose 256 (adaptive) | 159.67 / 159.55 | 164.09 / 164.75 | **+2.8 / +3.3 %** |
| decode tok/s, continuation 256 (adaptive) | 204.06 / 204.27 | 211.45 / 211.11 | **+3.6 / +3.4 %** |
| decode tok/s, prose 256, fixed `--mtp 7` | 149.31 / 149.63 | 155.47 / 155.28 | **+4.1 / +3.8 %** |
| decode tok/s, lossless f16, prose / continuation | 168.55 / 201.17 | 173.25 / 209.54 | +2.8 / +4.2 % |
| prefill 11 871 tok/s | 761.8 | 762.0 | 0 |
| `moe_ffn_xmx` ms/step, fixed `--mtp 7` (B70_PROF, 36/37 steps) | 16.31 | 14.49 | **-11.2 %** |

Acceptance for #622 asked for +5-6 % on prose and continuation. The measured
+2.8-4.1 % is the ceiling of this mechanism on the prod shape: the kernel is not
at 19 % of HBM once the two rows are in flight; it reaches 226 GB/s of the
~456 GB/s peak and then flattens (four output rows are already slower), which
points at the IQ decode/issue rate rather than memory latency. Moving past
~+4 % needs less MoE work (fewer experts, a cheaper weight format), not more
prefetch. The flag stays opt-in.

## Parity

`--mode lossless --kv f16`, `--gen 128`, `TOKENS` md5:

| config | prose | continuation |
|---|---|---|
| `--mtp 0`, `=0` | `3062bcdb14e8bffc00c85c2cf91d15dc` | `17e464e53629eb0c2ab0365d884acd4a` |
| `--mtp 0`, `=1` | `3062bcdb14e8bffc00c85c2cf91d15dc` | `17e464e53629eb0c2ab0365d884acd4a` |
| `--mtp 7 --mtp-adaptive`, `=0` | `3062bcdb14e8bffc00c85c2cf91d15dc` | `17e464e53629eb0c2ab0365d884acd4a` |
| `--mtp 7 --mtp-adaptive`, `=1` | `3062bcdb14e8bffc00c85c2cf91d15dc` | `17e464e53629eb0c2ab0365d884acd4a` |

`q8_0` balanced, `=0` vs `=1` prose 256 also produced the same token stream
(`7b980c46417310df4c4427b5d3ffe9e0`).
