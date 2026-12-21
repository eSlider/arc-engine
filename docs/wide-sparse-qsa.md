---
type: explanation
status: current
subject: engine
---

# Long-context wide-batch Qwen4 sparse QSA — feasibility audit (#113)

Status: **honest negative for a GPU-verified prototype in this slice**. The audit
maps the current wide-batch clamp and per-slot state, adds a host-testable CPU
row-plan/state-accounting contract (`shared/qsa_wide_plan.hpp`, covered by
`shared/test_shared_cpu.cpp`), and records the exact blockers and follow-up
slices. No engine default, production configuration, unit or kernel dispatch was
changed. No GPU workload was run.

Dense wide-mode follow-up #127 (opt-in slot-aware multi-token chunked prefill)
is documented in [wide-chunk-prefill.md](wide-chunk-prefill.md), and #129
(opt-in per-slot dense wide prefix snapshot/restore) in
[wide-prefix-snapshot.md](wide-prefix-snapshot.md); per-slot sparse QSA remains
the separate large follow-up below.

## Current behavior (public `main` `1c30586`)

- **Geometry clamp.** Both `Qwen4Graph` constructors clamp wide-batch context to
  the dense QSA limit. The GGUF constructor sets `max_ctx = top_k` when
  `wide_slots > 1 && max_ctx > top_k + kpool - 1` and derives
  `qsa_can_trigger = (max_ctx > top_k + kpool - 1)`. The Safetensors constructor
  clamps `max_ctx = top_k`, sets `slot_ctx = min(max_ctx, top_k + kpool - 1)` and
  `qsa_can_trigger = (wide_slots == 1) && (max_ctx > top_k + kpool - 1)`.
  With the default `top_k = 2048`, `kpool = 4`, wide mode is therefore capped at
  `slot_ctx <= 2048` and `qsa_can_trigger == false`.
- **Indexer not loaded in wide mode.** `layer_qsa` requires `qsa_can_trigger`.
  When false, `Qwen4Graph` does not load `indexer.{q,k}_proj`, `indexer.{q,k}_norm`,
  the per-layer raw-key ring or the pooled indexer cache. `run_qsa_block_rank`
  additionally gates `run_indexer = !wide && lw.has_qsa && qsa_can_trigger`.
- **Wide decode is dense only.** `forward_wide_batch` rejects
  `pos >= min(slot_ctx, top_k + kpool - 1)` and dispatches the same trunk path
  with `wide = true`. In `run_qsa_block_rank` the `wide` branch writes and reads
  K/V at `d_slot[b] * slot_ctx + pos`, uses `launch_qsa_attn_wide` (dense GQA
  over every key `0..pos`), and never selects top blocks.
- **Single-sequence features stay disabled in wide mode.** MTP is forced to 0
  and the MTP layer is not loaded when `wide_slots != 1`; `--mtp-head`,
  `--dflash`/`--xedraft`, and `--vision` throw for wide slots; checkpoints and
  base snapshots require `wide_slots == 1`; TP pipelined prefill is disabled.
- **No multi-token wide prefill.** `forward_wide_batch` advances each active row
  by one token per call. The `W` serve command and `--wide-bench` feed prompts
  one position at a time through `decode_wide`. A cold 60K-token session in a
  wide-slot engine would need 60K `W` steps (or a new slot-aware multi-token
  prefill path), not one prefill.

## Per-slot state and plan inventory

| state / plan | current wide mode | required for per-slot sparse QSA |
|---|---|---|
| PLE token history | per-slot (`slot_token_history[slot]`) | unchanged |
| PLE dilated-conv state | per-slot slab `[state_slabs][hc_dim][9]`, indexed by `d_slots` | unchanged (verify reset on slot reuse) |
| GDN conv / SSM state | per-slot slabs `[max(wide_slots, …)]`, indexed by `d_slots`; wide kernels index `slot * stride` | unchanged |
| Trunk K/V + scales | per-slot region at `slot * slot_ctx + pos` (`launch_qsa_kv_write_wide`, `launch_qsa_attn_wide`) | same physical region; sparse attention needs the row's slot base and selected blocks |
| q4v K/V sinks | `[slots][4][kv_heads][256]`, indexed by slot in the wide writer/attention | pass the row's slot to sparse sink reads |
| Block selection (`d_top_blocks`) | row scratch `[rows][n_top_pool]`, computed per single-sequence step; MTP reuse is row 0 only | per active row, recomputed from that row's slot/position; no cross-slot sharing |
| Indexer raw key ring | single global `[raw_ring_cap][idx_dim]` per layer, indexed by absolute position modulo capacity | per-slot ring or slot-tagged ring addressing; concurrent prefill/decode must not overwrite another slot's tail |
| Indexer pooled keys | single global `[max_blocks][idx_dim]` per layer (F16/E4M3/C-RHT-2b), indexed by absolute block | per-slot pool region `[slots][max_blocks]` or slot base in every pool/score/top-k kernel |
| Indexer score / candidate scratch | row-major `[rows][scan_w]` with one uniform `pos0`; TP sharding assumes contiguous rows and one `pos0` | per-row `pos_base`; slot-aware pool base; wide row-shard exchange or disable TP chunk sharding |
| Indexer weights/norm | not loaded when `qsa_can_trigger` is false | load when the opt-in wide sparse mode is enabled |

The CPU contract models a row plan from `(slot, pos)`: `slot_base = slot * slot_ctx`,
`seq_len = pos + 1`, `nv_blocks = seq_len / kpool`, and the same dense/sparse
decision, chain count and attended-key count as the single-slot
`qsa_decode::row_plan`. Sparse rows select `n_top_pool` blocks independently from
their own slot's pooled-block scores, and map block `b` to physical KV index
`slot * slot_ctx + b * kpool`. Guards cover invalid geometry, batch bounds,
duplicate/out-of-range slots, out-of-range positions, sparse-without-opt-in, and
the single-sequence-only features that wide mode keeps fail-closed.

## Arithmetic-invariance contract (#44)

`docs/quality-modes.md` guarantees deterministic replay for the same binary,
flags, environment, prompt and greedy decoder. Its measured matrix guarantees
lossless-f16 wide row parity (`WIDE_PARITY`) on the short single-chunk fixture
and reports q8_0 wide batching as non-guaranteed (slots diverge on the `short`
fixture at B=4/B=8); multi-chunk prefill re-segmentation is reported-only even in
lossless f16.

Constraints for a future opt-in wide sparse path:

- **Defaults and single-slot stay bit-exact.** With the opt-in flag off, the
  existing wide clamp, dense kernels, QSA trigger and single-slot kernels must be
  unchanged. The contract header changes no engine path.
- **Per-row plan parity.** A wide row at position `p` must take the same
  dense/sparse choice as a single-slot decode at `p`: dense through position
  2050 (`seq_len 2051`, 512 complete blocks), sparse from position 2051
  (`seq_len 2052`, 513 complete blocks). Sparse rows attend
  `n_top_pool * kpool + tail` keys in the same 16-stream partition.
- **Slot base is addressing, not arithmetic.** For lossless f16, a sparse row in
  slot `s` should equal the single-slot reference at the same position if the
  attention kernel reads the same logical keys in the same order with the same
  reduction. Reusing the dense wide kernel's arithmetic is not sufficient unless
  its sparse ordering matches the single-slot sparse kernel. This needs a GPU
  parity gate and was not verified here.
- **q8_0 and q4v remain reported/opt-in.** q8_0 wide batching is already
  non-guaranteed across slots; q4v is lossy on V and opt-in. Neither should gain
  an exactness claim from this slice.
- **MTP, checkpoints, base snapshots and vision** stay single-sequence until each
  has per-slot state; wide mode keeps them fail-closed.

## VRAM budget (2× Arc B580 12 GB)

Per-rank variable allocations for a per-slot sparse wide layout (10 trunk QSA
layers, MTP absent, TP=2 with 1 local KV head/rank, `idx_dim=128`,
`raw_ring_cap=1024`, score scratch 256 rows, `top_k=2048`, `kpool=4`):

```
KV/rank       = slots * slot_ctx * 10 * kv_heads_local * row_bytes_head
                row_bytes_head: f16 1024 B, q8_0 544 B, q4v 416 B
pool/rank     = slots * 10 * (blocks_per_slot * block_bytes + F16_XMX_pad)
                block_bytes: F16 256 B, E4M3 130 B, C-RHT-2b 34 B
raw_ring/rank = slots * 10 * raw_ring_cap * idx_dim * 4 B   (per-slot ring)
scratch/rank  = score + top_blocks + indexer_q + optional chunk candidates
```

| scenario | KV/rank | pool/rank | raw+scratch/rank | variable all 2 ranks | note |
|---|---:|---:|---:|---:|---|
| 2 slots × 60K, q8_0, F16 pool | 622.6 MiB | 73.4 MiB | 25.6 MiB | 1.409 GiB | comfortable |
| 2 slots × 60K, q8_0, E4M3 pool | 622.6 MiB | 37.2 MiB | 25.6 MiB | 1.339 GiB | comfortable |
| 8 slots × 60K, q8_0, F16 pool | 2490.2 MiB | 293.6 MiB | 55.6 MiB | 5.546 GiB | near the wall for IQ3_S, not for IQ4_XS |
| 8 slots × 60K, q8_0, E4M3 pool | 2490.2 MiB | 148.8 MiB | 55.6 MiB | 5.263 GiB | near the wall, quant-dependent |
| 8 slots × 60K, q4v, E4M3 pool | 1904.3 MiB | 148.8 MiB | 55.6 MiB | 4.119 GiB | opt-in lossy V |
| 2 slots × 262K, q8_0, E4M3 pool | 2720.0 MiB | 162.5 MiB | 75.0 MiB | 5.776 GiB | near/over the wall with weights |
| 2 slots × 524K, q8_0, E4M3 pool | 5440.0 MiB | 325.0 MiB | 139.0 MiB | 11.531 GiB | exceeds the wall before weights |
| 8 slots × 524K, q4v, E4M3 pool | 16640.0 MiB | 1300.0 MiB | 169.0 MiB | 35.370 GiB | impossible on 2×12 GB |

The documented practical wall is about **21.99 GiB** total for the two cards.
Model weights and fixed scratch dominate the rest: e.g. the documented
`GSQ IQ3_S` 128K q8_0 MTP0 static banner is 17.68 GiB; subtracting its
single-slot variable allocations leaves roughly 16 GiB fixed, so the wide
variable column only has about 6 GiB of static headroom. Larger checkpoints such
as `UD-IQ4_XS` already sit near 21.5 GiB at 64K q8_0 and have much less room.
VMM paged KV defers physical KV pages, but the indexer pool and scratch are
ordinary allocations and the wide layout still reserves its VA range.

Conclusion: on 2× B580 12 GB, **2 concurrent 60K sessions are feasible** in
variable memory; **8×60K is borderline and quant/codec dependent** (q4v and an
E4M3 pool are needed for real headroom); **2×524K is over the wall even before
weights**, and **8×524K is not reachable** with this per-slot pool/KV layout.

## Blockers and verdict

A minimal opt-in prototype was not delivered because the slice needs a coherent
multi-kernel refactor plus GPU verification that does not fit a bounded spike:

1. **No wide multi-token prefill.** The wide path advances one token per slot
   per step. Supporting long cold prompts in wide mode needs a batch/slot-aware
   prefill entry (attention/matmul row plans, GDN/PLE wide prefill state,
   indexer pooling and score/top-k over multiple rows per slot), not just sparse
   decode attention.
2. **Indexer state is global, not per-slot.** Pooled keys, raw-key rings and
   score/top-k kernels assume one sequence at `pos0` with a global block base.
   Per-slot sparse decode needs slot-addressed pool/ring layout, per-row
   `pos_base` in score/top-k, per-slot pooling on token commit, and a TP>1 plan
   (existing chunk sharding assumes M=1 or contiguous rows with one `pos0`).
3. **Wide attention has no sparse path.** `launch_qsa_attn_wide` is dense-only;
   a sparse wide kernel needs per-row slot base, per-row top blocks, mixed
   dense/sparse dispatch, tail-block handling, q4v sink slot indexing, and
   arithmetic ordering that matches the single-slot sparse kernel.
4. **VRAM scales as `slots × slot_ctx`.** The 2×12 GB wall limits concurrent
   long sessions; pool codec/Q4V are necessary for headroom and 524K concurrency
   is not feasible beyond a single-slot profile.
5. **Single-sequence features stay off in wide mode.** MTP, vision, checkpoints
   and base snapshots need separate per-slot designs.
6. **GPU parity/performance was not measured.** No kernel was added and no GPU
   window was used.

## Follow-up plan

1. **Per-slot indexer layout (host-first).** Consume `shared/qsa_wide_plan.hpp`
   guards/accounting in `Qwen4Graph`: opt-in flag, conditional indexer weight
   load, per-slot pool/raw-ring allocation, fail-closed guards for wide features
   and missing opt-in. Keep defaults/single-slot byte-identical.
2. **Wide sparse attention kernel.** Add per-row slot-base/top-block support to
   the wide q8_0/f16 attention family (and q4v sink argument), first matching the
   single-slot sparse arithmetic order in lossless f16. GPU parity test against
   single-slot at 4K/60K, slots=2, MTP0 (`WIDE_PARITY`).
3. **Per-slot indexer compute.** Extend score/top-k/pool kernels with slot base
   and per-row positions; add a wide TP path or explicitly disable TP chunk
   sharding for the opt-in wide path; reset per-slot ring/tail state on slot
   reuse.
4. **Wide prefill entry.** Define a multi-token per-slot prefill API (or accept
   explicitly that only warm/continuation decode is supported), with invariance
   matrix coverage for chunking and slot count.
5. **Gates.** Run `tools/invariance-matrix` (`lossless-f16` strict for single
   slot and wide slot parity; q8_0 reported), AOT spill gate (0 new spills), and
   a measured VRAM/throughput table at 2×60K and 8×60K.

## CPU contract added in this slice

- `shared/qsa_wide_plan.hpp`: pure host row/batch plan (dense/sparse threshold,
  chain counts, attended keys, slot KV base), deterministic block selection
  wrapper, feature guards, and per-rank capacity accounting for KV/sinks,
  indexer pool, raw ring, score/top-block/query/candidate scratch.
- `shared/test_shared_cpu.cpp`: `test_qwen4_wide_sparse_qsa_contract` covers
  guard boundaries, dense/sparse row plans at 2K/4K/12K across two slots,
  slot-isolated top-block selection and physical KV mapping, feature guards,
  capacity exactness/scaling for 2/8 slots and 60K/262K/524K, pool and KV codec
  ordering, raw-ring per-slot vs shared, and score-chunk trade-offs.
