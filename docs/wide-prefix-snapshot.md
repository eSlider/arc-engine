---
type: explanation
status: current
subject: engine
---

# Per-slot wide prefix snapshot/restore (#129)

Status: **opt-in host contract, dense wide Qwen4 save/restore, CLI bench entry
and verified f16 lossless parity implemented**. Wide mode stays dense-only;
single-slot, base snapshots, chunked prefill defaults and production defaults
are unchanged. Online LCP scheduling and sparse wide QSA remain follow-up work.

## Opt-in contract

- **Opt-in only.** Default off. Enable per-slot snapshots with
  `--wide-prefix-snapshots` or `B70_WIDE_PREFIX_SNAPSHOTS=1`; it requires wide
  slots (`--slots > 1` or `--wide-bench >= 2`) and dense wide mode with MTP,
  DFlash and XeDraft off. A single-slot engine rejects the flag at startup.
  Existing single-slot checkpoints/base snapshots and non-opt-in wide paths are
  untouched.
- **Dense wide only.** The existing dense clamp (`slot_ctx <= 2048`, QSA
  indexer disabled, MTP/vision/DFlash/XeDraft/checkpoints/base snapshots
  fail-closed) is unchanged. Snapshots are per wide slot and never alter the
  single-slot base snapshot header or AEB1 format.
- **Ordinary host RAM only.** Snapshots are plain `std::vector` payloads in a
  bounded LRU store keyed by caller id (`--wide-prefix-snapshots` defaults to
  512 MiB and `max(4, 4 * wide_slots)` entries; override with
  `B70_WIDE_PREFIX_BUDGET_MB`). No pinned or USG-host memory is allocated.
- **Fail-closed header/payload (`shared/wide_prefix_snapshot.hpp`).** A 256-byte
  little-endian `WPS1` v1 header carries: magic/version, origin slot id and
  prefix position, `wide_slots`, `slot_ctx`, dense position limit, `kpool`,
  exact KV tag (`0 f16`, `1 q8_0`, `3 q4v rev1`), KV layer count, local KV
  head count, head dim, TP width, recurrent/PLE layer counts, GDN conv/SSM and
  PLE state byte sizes, KV/history/payload byte sizes, payload CRC32C, header
  CRC32C and a 64-hex SHA-256 token-history fingerprint. Validation rejects,
  before any device access, a corrupt header, bad geometry/KV tag, out-of-range
  slot/position, cross-slot restore (snapshot origin slot != target slot),
  live-graph geometry mismatch, state/payload size mismatch, payload CRC
  mismatch, negative or fingerprint-mismatched history.
- **Payload layout.** History is `int32[prefix_pos]`. Running state is per rank:
  the slot's contiguous GDN conv slab, GDN SSM slab and every PLE conv slab.
  KV state is per rank and per full-attention layer: K data, V data, K/V scales
  where the layout has them, and the per-slot K/V BF16 sink blocks for q4v.
  Save/restore uses the same per-slot slab addressing as the wide kernels and
  supports static and VMM-paged KV allocation.
- **Restore semantics.** After validation the engine copies the slot's running
  state and KV prefix rows into the device slot region, publishes the saved
  token history for that slot, and leaves the other slots untouched. Continuing
  at `prefix_pos` uses the ordinary wide decode/chunk path; a slot reused at
  position 0 before restore is overwritten by the snapshot and continues
  identically to a cold prefill.

## API and CLI entry

- Graph: `supports_wide_prefix_snapshots`, `wide_prefix_snapshot_save(slot, id,
  &pos, &bytes, &evicted)`, `wide_prefix_snapshot_restore(slot, id, &pos,
  &bytes)`, `wide_prefix_snapshot_drop(id)`; forwarded through
  `UniversalEngine`.
- CLI: `--wide-bench` / `B70_WIDE_PREFIX_BENCH=1` exercises cold token-by-token
  wide prefill, prefix save for each slot, cross-slot rejection, slot overwrite
  at position 0, restore, suffix continuation and greedy generation. With
  `B70_WIDE_CHUNK_PREFILL=1` the same run also times chunked prefix prefill.
  Output lines are `WIDE_PREFIX_SAVE`, `WIDE_PREFIX_CROSS_SLOT_REJECTED`,
  `WIDE_PREFIX_RESTORE`, `WIDE_PREFIX_TOKENS_COLD/_RESTORED`,
  `WIDE_PREFIX_PARITY` and `WIDE_PREFIX_LATENCY`.

## Host CPU tests

`shared/test_shared_cpu.cpp::test_qwen4_wide_prefix_snapshot_contract` covers:

- header encode/decode, header CRC, magic/version and payload CRC rejection;
- geometry, KV-tag, slot/position bounds, cross-slot rejection and live-geometry
  mismatch (slots/context/KV layers/TP/state sizes);
- token-history length, negative token and SHA-256 fingerprint guards;
- state accounting and offsets for f16, q8_0 and q4v KV layouts (K/V data,
  scales, per-slot q4v sinks) and bounded ordinary host store eviction/budget.

Run with:

```bash
g++ -std=c++20 -O2 -DB70_SHARED_HOST_ONLY shared/test_shared_cpu.cpp -o /tmp/test_shared_cpu
/tmp/test_shared_cpu
```

## GPU parity gate

Model: Qwen4-35B-A3B XeBit3, 2x Arc B580 (TP=2), `--ctx 2048 --slots 2
--wide-bench 2 --mode lossless --kv f16 --mtp 0 --wide-prefix-snapshots`,
greedy decode, `B70_WIDE_PREFIX_BENCH=1`, `B70_WIDE_CHUNK_PREFILL=1`.

The gate saves one snapshot per slot after prefix prefill, overwrites both slots
with a different prompt at position 0, restores each slot's own snapshot,
continues the suffix and greedy generation, and compares the full token stream
against a cold token-by-token wide prefill. Slot 0 cannot restore slot 1's
snapshot.

### Short fixture (`--tokens 101,203,...,1601`, P=16, prefix 8, gen 16)

- Main wide parity gate against the single-slot reference:
  `WIDE_PARITY slots=0..1 steps=16/16 | tokens=34/34 (100.00%) | exact_slots=2/2
  [EXACT PASS]`.
- Snapshot size: `66,617,632` bytes per slot (ordinary host RAM; dominated by
  the full per-slot GDN SSM state). Save: `44.32 / 43.77 ms`.
- Restore: `13.49 / 14.09 ms` (`27.58 ms` total, `13.79 ms` per slot).
- Prefix prefill for both slots (8 tokens/slot): token-by-token `83.29 ms`
  (`41.64 ms`/slot); chunked `72.92 ms` total.
- Restore is `3.02x` faster per slot than token-by-token prefix prefill and
  `2.64x` faster than chunked prefill for the same two prefixes.
- `WIDE_PREFIX_PARITY slots=0..1 tokens=34/34 (100.00%) | exact_slots=2/2
  [EXACT PASS]`; `WIDE_PREFIX_CROSS_SLOT_REJECTED` with `cross_slot_rejected=1/1`.

### Longer prefix (`--tokens` 128 deterministic ids, P=128, prefix 64, gen 16)

- Snapshot size: `67,764,736` bytes per slot. Save: `47.22 / 44.30 ms`.
- Restore: `14.86 / 14.55 ms` (`29.41 ms` total, `14.71 ms` per slot).
- Prefix prefill for both slots (64 tokens/slot): token-by-token `669.04 ms`
  (`334.52 ms`/slot); chunked `194.24 ms` total.
- Restore is `22.75x` faster per slot than token-by-token prefix prefill and
  `6.60x` faster than chunked prefill for the same two prefixes.
- Restored vs cold greedy token streams are identical for both slots:
  `WIDE_PREFIX_PARITY slots=0..1 tokens=34/34 (100.00%) | exact_slots=2/2
  [EXACT PASS]`; token md5:
  slot 0 `8a1cd0e8316dc2411a31be9c25ef7088`, slot 1
  `4383449036e35eeafefb0f45ec85c770` (cold and restored match).
- The main `--wide-bench` single-slot `WIDE_PARITY` on this longer prompt
  reports `tokens=33/34 | exact_slots=1/2 [DIFF]` (slot 0 step 16), matching
  the already documented #127 caveat that longer-prompt multi-token chunking is
  a different prefill segmentation and reported-only. This is not a snapshot
  regression: the restored wide continuation matches the cold wide prefill
  exactly.

VRAM stayed `16.71 GiB` in both runs; production profile/unit/configuration was
not changed.

## Scope and remaining follow-up

- **Lossless f16 is the parity target.** The payload contract includes q8_0
  scales and q4v sinks where the wide layout has them, but q8_0 wide batching
  remains non-guaranteed and q4v remains opt-in/lossy; the GPU parity gate above
  is f16 only.
- **No online LCP scheduling in this slice.** Callers decide which prefix to
  save/restore; longest-common-prefix splitting and automatic cache lookup are
  separate work.
- **No sparse wide QSA, MTP, vision, DFlash/XeDraft or persistent AEB1 wide
  format.** Wide mode stays dense-only and the single-slot base snapshot format
  is unchanged. Sparse wide QSA remains the separate large follow-up in
  [wide-sparse-qsa.md](wide-sparse-qsa.md).
