---
type: explanation
status: current
subject: engine
---

# Opt-in slot-aware dense wide chunked prefill (#127)

Status: **opt-in host contract and engine/CLI path implemented; wide mode stays
dense-only**. This is the first bounded slice of the #113 wide-mode follow-up.
Per-slot host prefix snapshot/restore is documented in
[wide-prefix-snapshot.md](wide-prefix-snapshot.md).

## Contract

- **Opt-in only.** Default off. Enable with `--wide-chunk-prefill` or
  `B70_WIDE_CHUNK_PREFILL=1`; requires wide-slot mode (`--slots > 1`, or
  `--wide-bench >= 2`). With the flag off, the existing one-token
  `forward_wide_batch` / `W` path and the single-slot `forward_chunk` path are
  unchanged and bit-exact.
- **Dense only.** Wide mode keeps its existing clamp
  (`slot_ctx <= top_k`, default `top_k = 2048`, positions `< min(slot_ctx,
  top_k + kpool - 1)`) and never enables the indexer or a sparse/approximate
  selector. A chunk row at or beyond the dense position limit is rejected.
- **Slot-aware chunks.** A chunk carries `R` token rows (`R <= 256`, the wide
  prefill scratch cap) with `(slot, position)` per row. Multiple rows may share
  a slot, but each active slot's rows must cover a contiguous ascending
  position range with no duplicate `(slot, position)` row. The host planner
  (`shared/qsa_wide_plan.hpp`) canonicalizes rows by ascending slot then
  ascending position, keeps `src_index` for deterministic token reordering,
  and exports per-slot row starts/lengths and last-row indices.
- **Per-slot state stays per slot.** KV rows address
  `slot * slot_ctx + position`; QSA/GDN/PLE state slabs remain indexed by slot,
  not by chunk row. GDN conv/SSM and PLE conv kernels advance a slot's chunk
  sequentially in position order (bit-exact with repeated one-token launches);
  the existing one-token wide kernels are untouched. Only the last row of each
  active slot runs the LM head and produces the next token.
- **Fail-closed features.** Wide mode continues to reject MTP/vision/DFlash/
  XeDraft/checkpoints/base snapshots. Enabling wide chunk prefill with MTP,
  DFlash or XeDraft is rejected at startup; JSON structured output is rejected
  at the graph API. No production defaults, config, unit or profile values
  changed.
- **API.** `Qwen4Graph::forward_wide_prefill_chunk(tokens, slots, pos_arr, R,
  out_next_by_slot)` (through `UniversalEngine::prefill_wide_chunk`) returns
  the next token per active slot id in ascending slot order. `--wide-bench`
  uses it for its prompt phase when the opt-in flag is set.

## Host contract tests

`shared/test_shared_cpu.cpp::test_qwen4_wide_chunk_prefill_contract` covers:

- opt-in gate, geometry/batch/row-cap guards, slot and position bounds,
  dense-only rejection at the sparse threshold (`pos 2051` for default
  `top_k=2048`, `kpool=4`);
- duplicate-row and non-contiguous chunk rejection;
- shuffled input canonicalization (slot-ascending, position-ascending), per-row
  `src_index`, `in_chunk`/`chunk_len`, first/last flags, per-slot row metadata
  and slot KV base;
- row-work and per-slot state accounting (`state_slabs == wide_slots`,
  PLE/KV/GDN rows scale with `R`, LM-head rows equal active slots).

## GPU parity gate

Model: Qwen4-35B-A3B XeBit3, 2x Arc B580 (TP=2), `--ctx 2048 --slots 2
--wide-bench 2 --mode lossless --kv f16 --mtp 0`, greedy decode.

Comparison units:

1. **Chunked opt-in vs token-by-token `W`**: same prompt tokens, same greedy
   decode length; both runs print `WIDE_PARITY ... [EXACT PASS]` against the
   in-process single-slot `forward_chunk` reference for every slot.
2. **Token stream parity**: `SLOT0_TOKENS` and per-slot `WIDE_PARITY` token
   counts must match between the token-by-token baseline and the chunked path.

### Parity gate — short fixture

Short fixture (`--tokens 11,22,33,44`, P=4, B=2, gen=32), both paths run with
the same flags. Both print `WIDE_PARITY slots=0..1 steps=32/32 | tokens=66/66
(100.00%) | exact_slots=2/2 [EXACT PASS]` and byte-identical `SLOT0_TOKENS`
lines:

```
WIDE_PREFILL B=2 P=4 (8 tok) token-by-token: 178.49 ms (44.8 agg tok/s)
WIDE_PREFILL B=2 P=4 (8 tok) chunked:       173.51 ms (46.1 agg tok/s)
SLOT0_TOKENS 11,5681,15015,11,4887,1646,11,15653,1825,... (identical)
```

Chunked path used one chunk call (`rows=8`, 4 tokens per slot) and matched the
in-process single-slot reference for both slots on every checked token.

### Prefill/TTFT and VRAM measurements

Synthetic prompt tokens (`100 + (i*37) % 5000`), B=2, gen=16, 2x Arc B580
TP=2, ctx 2048, f16 lossless, MTP0; repeated runs shown where measured:

| path | P | rows/chunk | WIDE_PREFILL ms (agg tok/s) | WIDE_DECODE ms/step | VRAM |
|---|---:|---:|---:|---:|---:|
| token-by-token `W` | 64 | 2/step | 805.89–841.53 (152.1–158.8) | 10.89–11.58 | 16.71 GiB |
| chunked opt-in | 64 | 128 | 335.41–356.51 (359.0–381.6) | 11.47–12.24 | 16.71 GiB |
| token-by-token `W` | 128 | 2/step | 1503.47 (170.3) | 12.27 | 16.71 GiB |
| chunked opt-in | 128 | 256 | 491.27 (521.1) | 11.58 | 16.71 GiB |

Chunked prefill is **2.3–2.5x** faster at P=64 (128 rows per chunk) and
**3.06x** faster at P=128 (256 rows per chunk) than the token-by-token loop;
VRAM is unchanged (`16.71 GiB`, same model load). A P=200 multi-call run
(`calls=2`, `rows=400`) completed without error (`WIDE_PREFILL ... 657.29 ms`,
`608.6 agg tok/s`).

### Multi-token re-segmentation parity scope

The P=64/P=128 synthetic prompts are outside the guaranteed short-fixture
`WIDE_PARITY` cell: both the token-by-token path and the chunked path report
`DIFF` against the single-slot reference there (batch-size-sensitive low-order
arithmetic, as documented in `docs/quality-modes.md`). On P=64 the chunked path
matched slot 0's full 17-token stream exactly (`exact_slots=1/2`) while the
token-by-token path matched 0/2; on P=128 both paths matched slot 0 and
`tokens=18/34`. No parity gate was weakened or relabelled: the guaranteed gate
is the short fixture above; longer-prompt chunk re-segmentation stays reported.

## Mixed workload (one slot decoding while another prefills/dormant)

`B70_WIDE_BENCH_MIXED=1 --wide-bench 2` measures slot 0 decoding alone with
slot 1 dormant, then slot 0 decoding interleaved with slot 1 prefilling in
per-step chunks (P=64, B=2, gen=16, 2x Arc B580 TP=2, f16 lossless):

| workload | path | slot0 ITL ms | slot1 chunk ms | slot0 tok/s |
|---|---|---:|---:|---:|
| slot 0 decode, slot 1 dormant | chunked opt-in | 9.83 | — | 101.72 |
| slot 0 decode + slot 1 prefill | chunked opt-in | 10.19 | 13.65 (16x 4-tok chunks) | 98.10 |
| slot 0 decode, slot 1 dormant | token-by-token | 10.48 | — | 95.46 |
| slot 0 decode + slot 1 prefill | token-by-token | 10.04 | 41.86 (16x 4-tok steps) | 99.60 |

Slot 0 decode ITL stays ~10 ms in both dormant and interleaved phases; the
chunked slot 1 prefill is ~3.1x cheaper per interleaved chunk than the
token-by-token sequence (13.65 vs 41.86 ms) and produced the same final slot 1
next token (`3317`). The engine is sequential per forward, so the mixed number
is an interleaved single-engine schedule rather than parallel slot execution.

## Remaining follow-up

- **Per-slot host prefix snapshot/restore.** Implemented in #129
  ([wide-prefix-snapshot.md](wide-prefix-snapshot.md)) for dense wide f16
  parity, with ordinary host RAM, fail-closed validation and slot-reuse restore.
  Online LCP splitting remains separate follow-up work.
- **Wide sparse QSA.** Per-slot indexer pool/raw-ring/score/top-k and sparse
  wide attention; remains out of scope for dense wide mode.
- **q8_0/q4v wide batching.** Lossless f16 is the parity target; q8_0 wide
  batching remains non-guaranteed and q4v remains opt-in/lossy, consistent
  with `docs/quality-modes.md`.
