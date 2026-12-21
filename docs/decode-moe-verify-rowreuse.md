# XeBit3 verify duplicate-expert reuse — census and negative result (#109)

Opt-in prototype `B70_MOE_VERIFY_ROWREUSE=1` (default off) was evaluated on
Qwen4-35B-A3B XeBit3 (`B70_XEBIT3=1`, `B70_MOE_DECODE_EXACT=1`) and rejected:
it is bit-exact and adds no launches or spills, but it is slower than the
current per-pair XeBit3 path at every measured verify size. The prototype
kernel and its dedicated parity test were kept out of `main`; this document
records the audit, census, parity gates and measurements for issue #109
(epic #101). The existing exact-parity test
(`b70-engine/tests/moe_decode_exact_gpu_test.cpp`) now covers duplicate expert
ids for every `M = 1..5`.

## Audit of the current XeBit3 decode/verify MoE path

On TP=2 (`2× Arc B580`), `M <= 7` takes the native XeBit3 per-pair kernels in
`qwen4_graph.hpp`:

- **Gate-up** (`launch_xebit4_moe_gate_up_act_esimd`):
  `MoeGateUpSwigluXeBit4EsimdKernel<32, 8, X3_MODE=1>` with
  `n_wgs = M * top_k * (FF_exp / 32)` and `WG = 8`. Each WG owns one
  `(row, slot, 32-column tile)` and K-splits by 8. With
  `B70_MOE_DECODE_EXACT=1` (`x3_mode=1`), each 32-K block loads the 3-row
  `q_pack` (`lo0`, `lo1`, `hi`) once and computes both 16-value halves through
  `xebit3_dot16_loaded`, reusing `hi`.
- **Down** (`launch_xebit4_moe_down_reduce_esimd`):
  `MoeDownReduceXeBit4EsimdKernel<32, 1, X3_MODE=1>` with
  `n_wgs = M * (E / 32)` and `WG = top_k = 8`. Each lane owns one slot, runs
  `xebit3_dot16_loaded_splitlast` (the split-last `t=15` product uses the
  runtime-1.0 scale so it is not contracted back into a fused `mad`), scales by
  `d_row` and the routing weight, and the WG reduces slots in strict ascending
  slot order with one barrier.
- **Dispatch guards:** the fused gate-up+FWHT kernel is rejected on TP>1 by
  `xebit4_moe_gu_fused_fwht_ok`, so the per-pair path above is what TP=2
  production decode/verify runs. Shared-expert (`XeBit4`), router, prefill and
  non-XeBit3 paths do not read the routed-expert bank.
- **Duplicate experts:** two verify rows routed to the same expert run as
  separate WGs/lanes and read the same expert weights concurrently. Those
  repeated reads mostly hit L2 while the rows are in flight, which limits how
  much HBM/LSC traffic cross-row sharing can actually save.

## Duplicate-expert census (public main `149a396`)

Method: temporary opt-in route-id counters copied the `M * top_k` expert ids
per MoE call on rank 0 (not shipped), with the production engine environment
(`B70_XEBIT3=1`, `B70_MOE_DECODE_EXACT=1`, `B70_TP_P2P=1`, `B70_GDN_FUSED=1`,
`B70_QSA_FAST=1`, `B70_SPEC_VERIFY_FAST=1`, etc.), cvec, `ctx=262144`,
`kv=q8_0`, `mode=balanced`. Prompts were the repository docs corpus repeated
to 16,000 / 240,000 bytes (5,957 / 94,814 tokens), greedy, 128 generated
tokens. Adaptive runs used production `--mtp 4 --mtp-adaptive
--mtp-depth-decay 0.95 --mtp-tau-cum 0.10 --mtp-tau 0.9`; fixed runs used
`--mtp 3` / `--mtp 4` without `--mtp-adaptive` (verify `M=4` / `M=5`).
Duplicate share is `(pair slots - unique experts) / pair slots` over all
verify batches of that `M`.

| workload | verify M | calls | routed pairs | duplicate slots | duplicate share | max multiplicity |
|---|---:|---:|---:|---:|---:|---:|
| 4K adaptive MTP4 | 2 | 2400 | 38,400 | 7,802 | 20.32 % | 2 |
| 4K adaptive MTP4 | 3 | 520 | 12,480 | 3,493 | 27.99 % | 3 |
| 60K adaptive MTP4 | 2 | 1920 | 30,720 | 6,646 | 21.63 % | 2 |
| 60K adaptive MTP4 | 3 | 840 | 20,160 | 6,273 | 31.12 % | 3 |
| 60K adaptive MTP4 | 4 | 80 | 2,560 | 782 | 30.55 % | 4 |
| 4K fixed M=4 (`--mtp 3`) | 4 | 2600 | 83,200 | 29,993 | 36.05 % | 4 |
| 4K fixed M=5 (`--mtp 4`) | 5 | 2600 | 104,000 | 42,088 | 40.47 % | 5 |
| 60K fixed M=5 (`--mtp 4`) | 5 | 2400 | 96,000 | 39,849 | 41.51 % | 5 |

`M=1` and auxiliary MTP-layer rows have no duplicate-expert opportunity. The
4K adaptive 128-token sample stopped at verify `M=3` (average drafts 1.18);
60K adaptive reached `M=4` (average drafts 1.33). Fixed `M=4`/`M=5` confirm
the expected trend: duplicate shares grow with verify width, from ~20 % at
`M=2` to ~40-42 % at `M=5`, with maximum multiplicity up to `M`.

## Levers evaluated

The cheapest bit-exact cross-row reuse prototype was tested first; wider
output tiles / grouped weight loads were not pursued separately because the
current tile is already 32 columns (128-byte bursts) and the measured failure
mode below is occupancy, not burst width.

- **Gate-up reuse:** the first WG of an expert acts as leader, scans the
  route list, chunks occurrences of that expert into groups of at most 4, and
  runs the same `ur -> b32 -> sub -> t` sequence once per group while sharing
  the unpacked weight codes among rows. Each row keeps its own accumulator
  and performs the same `xebit3_dot16_loaded` / `-4*sx` / `ug` arithmetic in
  the same order. Unique experts run the unchanged single-row body.
- **Down reuse:** one WG per 32-column output tile with `M * top_k` lanes.
  The leader lane of each expert loads the 6 `q_pack` rows + `u_pack` row and
  stages them in SLM for duplicate lanes (two barriers per u-row). Every lane
  runs the exact split-last `xebit3_dot16_loaded_splitlast` sequence and the
  `top_k` weighted slot reduction stays inside the WG in strict ascending slot
  order. There is no global plan/reduce buffer and no extra launch.
- **Guards:** opt-in `B70_MOE_VERIFY_ROWREUSE=1` (default off), `bits == 3`,
  `M=2..5`, `top_k <= 8`, `FF_exp % 32 == 0`, `E % 32 == 0`, TP>1 down path
  only; other shapes fall back to the existing per-pair kernels.

The earlier grouped-XeBit3 port failed on extra launches and changed
arithmetic order. This prototype kept the launches and per-row order identical
and still lost (see below), because the saved weight reads are mostly L2 hits
while the down kernel loses workgroup occupancy and adds SLM barriers.

## Parity and gates

- **GPU unit parity (prototype):** M=1..8, duplicate experts across rows,
  a 5-way expert group, within-row duplicates, and both `FF=256` (production
  TP=2 per-rank shape) and `FF=512`; `rowreuse == x3-exact == legacy` with
  `ndiff=0` and `maxd=0` for both gate-up and down on every case. Host CPU
  mirror (`shared/test_shared_cpu.cpp`) passed with the same exact per-row
  FP order. Note: parity must be built with the engine's precise FP flags
  (`-fp-model=precise -ffp-contract=off`); without them, FMA contraction can
  differ between structurally different kernel bodies even when the logical
  sequence matches.
- **End-to-end greedy md5 (same binary, flag 0 vs 1):** identical on every
  case; greedy accept counts and `avg_nd` also identical:
  - 4K adaptive MTP4: `7b6bace85af8c4ffee19a8f1ec8cd0cb`
  - 60K adaptive MTP4: `19341983a774029fc9262dbf8dbb4f3b`
  - 4K fixed M=4: `7eb3e203b297bd9feace3c2f13e48831`
  - 4K fixed M=5: `9e16b2f89a91ca1c164d6e8152933c11`
  - 60K fixed M=5: `eaac6942f094930749120bd5390e2f17`
  (md5 of the prefill next-token id + generated greedy token ids.)
- **Launch gate:** `B70_PROF=1` reports `1072.0 launches/step` in both arms
  on 4K adaptive MTP4; the prototype adds no launches.
- **AOT/spill gate:** AOT G21 build + `verify-aot.sh` pass; spill gate reports
  18 images, 2002 kernels (3 new row-reuse kernels), the same 3 pre-existing
  spills (two `GqaFlashAttn` + one `QsaSparseAttn`, 63,488 B total) and no new
  spills; new kernels use `grf_size<128>`. Host shared CPU tests pass.

## Measured (AOT G21, 2× B580, TP=2, production env flags, same binary flag 0/1)

Unprofiled serve-protocol decode, gen 128, medians of 2 runs (run order
baseline/prototype per repetition):

| case | baseline ms/step | prototype ms/step | delta | baseline ITL ms | prototype ITL ms | delta | baseline tok/s | prototype tok/s | delta |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 4K adaptive MTP4 | 9.795 | 10.155 | **+3.7 %** | 5.587 | 5.792 | **+3.7 %** | 179.02 | 172.67 | **-3.5 %** |
| 60K adaptive MTP4 | 11.310 | 11.525 | **+1.9 %** | 6.364 | 6.481 | **+1.8 %** | 157.22 | 154.36 | **-1.8 %** |
| 4K fixed M=4 (`--mtp 3`) | 12.890 | 13.500 | **+4.7 %** | 6.748 | 7.065 | **+4.7 %** | 148.27 | 141.67 | **-4.5 %** |
| 4K fixed M=5 (`--mtp 4`) | 14.105 | 15.660 | **+11.0 %** | 7.384 | 8.198 | **+11.0 %** | 135.45 | 121.98 | **-9.9 %** |

`B70_PROF=1` MoE phases on 4K adaptive MTP4 (profile used only for phase
split and launch counts; its timing/acceptance is not used for the A/B):

| phase | baseline ms/step | prototype ms/step | delta | launches/step |
|---|---:|---:|---:|---:|
| `moe_gate_up` | 1.201 | 1.181 | -1.7 % | 80.0 |
| `moe_down` | 0.761 | 1.029 | **+35.2 %** | 80.0 |
| `shexp_gate_up` | 0.410 | 0.410 | 0 % | 40.0 |
| `moe_router` | 0.350 | 0.352 | +0.6 % | 80.0 |
| `shexp_down` | 0.201 | 0.202 | +0.5 % | 40.0 |
| MoE bucket sum | 2.923 | 3.174 | **+8.6 %** | — |
| decode launches/step | 1072.0 | 1072.0 | 0 | — |

Isolated microbenchmark (production `FF=256` per-rank shape, cold 256-expert
bank, realistic duplicate routing, reps=400, best of 3, ms/launch):

| M | gate_up base | gate_up reuse | delta | down base | down reuse | delta |
|---:|---:|---:|---:|---:|---:|---:|
| 1 | 0.0152 | 0.0152 | -0.05 % | 0.0091 | 0.0091 | 0.00 % |
| 2 | 0.0184 | 0.0203 | +10.80 % | 0.0108 | 0.0205 | **+90.63 %** |
| 3 | 0.0315 | 0.0255 | -19.01 % | 0.0184 | 0.0245 | **+33.11 %** |
| 4 | 0.0347 | 0.0370 | +6.59 % | 0.0200 | 0.0299 | **+49.21 %** |
| 5 | 0.0376 | 0.0425 | +12.98 % | 0.0213 | 0.0488 | **+128.77 %** |

## Verdict

**Negative — do not enable or merge the row-reuse kernel.** Per-row parity is
exact and no launch/spill gates regress, but cross-row weight sharing loses
wall time in every measured decode mode: +1.9 % at 60K adaptive MTP4, +3.7 %
at 4K adaptive MTP4, +4.7 % fixed `M=4`, and +11.0 % fixed `M=5`. The down
phase's +35 % explains most of it: replacing `M*(E/32)` workgroups with
`E/32` workgroups and staging weights through SLM loses occupancy and adds
barriers, while duplicate rows in the existing path already hit L2. Gate-up
reuse alone would save only ~0.02 ms/step at 4K (<0.2 % wall, below the 1.5-2 %
threshold) and regresses in isolation at `M=4/5`. A future retry needs a down
scheme that preserves the current workgroup occupancy; incremental cross-row
sharing on top of this layout is not profitable.
