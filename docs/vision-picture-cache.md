# Qwen4 vision picture cache

`--vision <mmproj.gguf>` attaches the native Qwen4 image encoder. In `--serve`,
`I <key> <w> <h> <rgb file>` encodes an 8-bit RGB picture and registers its
merged rows; `F` prompts then refer to the returned contiguous picture ids
`first .. first + rows - 1`. The registry and cache policy live in
`Qwen4Graph` (`b70-engine/src/models/qwen4_graph.hpp`), with the host-testable
policy in `b70-engine/src/models/qwen4_picture_cache_host.hpp`.

## Registry model

- **Picture keys** (`pics_`) are caller-chosen `uint32` values
  (`0 .. 2^30 - 2`). Each entry stores the content digest, projector identity,
  row count/grid, the contiguous id range `[first_id, first_id + count)`, the
  host row vector, an optional device-slab pointer `d_rows`, and an LRU tick.
- **Picture rows** (`picture_rows`) map every registered id to a row pointer,
  the picture end id, its 3D M-RoPE grid and the owning key. Ids are numbered
  monotonically from `2^30`; eviction never recycles an id range.
- **Budgets**: `B70_QWEN4_VISION_HOST_MB` (default 256 MiB) bounds the host
  picture cache and `B70_VISION_DEV_MB` (default 256 MiB) bounds the device
  row slab. A picture larger than the slab uses host rows directly.

## Key reuse, hits and refresh

| Request | Result |
| --- | --- |
| Same key, same content, same projector | Cache hit: same `first_id` and rows, no encode, reply `@@IMG ... 0.000 cached`, LRU tick advanced. |
| Same key, different content | `image-id-collision: key N holds another picture`; the cached entry is not modified. |
| Same key, same content, different projector | Refresh: re-encode, preserve `first_id`, replace rows, reply fresh (`@@IMG ... <seconds>`), update the projector id and LRU tick. |
| Previously evicted key | Miss: encode as a new picture with a fresh id range; old ids stay unregistered. |
| Same key before any commit | Lookup returns refresh/miss without mutating the old entry; a failed encode leaves the old rows, projector id and LRU tick intact. |

The content digest covers the RGB bytes plus key-independent metadata (frame
count, width, height), so a key collision is detected before any cache mutation.
The projector identity hashes the encoder file identity and optional fast-fp16
tag; a different identity forces a refresh. Prompt validation rejects rows
whose projector id no longer matches with `picture-mode-stale: re-register image
after quality mode change`. `reset()` and checkpoint/base-snapshot restore reset
sequence state but retain cached pictures and their ids.

## Storage, slab reuse and eviction

- **Device slab planning** keeps resident ranges sorted by `d_rows`, finds the
  first contiguous gap that fits, and otherwise selects the least recently used
  resident picture as a victim. Victims are copied to host rows and retargeted
  before the new picture overwrites their slab range.
- **Host cache trim** runs after a successful insertion while host bytes exceed
  the budget, evicting the least recently used evictable picture and removing
  its ids. On single-card TP=1, slab-resident pictures are skipped because they
  consume no host bytes. External-vision pictures always keep host rows, are
  budgeted even when the vision card also holds a slab copy, and are evictable;
  TP>1 slabs reserve the lazy host-shadow budget up front.
- **Publication rollback**: rows are registered before accounting and LRU
  updates. On failure the partial id range and map entry are removed, and
  victims that were not yet retargeted keep their slab ownership; the old cache
  stays usable.
- **External vision** (`--vision-card` on a separate card) always points prompt
  rows at host memory because main-graph queues cannot consume the vision card's
  separate SYCL context. Refreshing an external picture re-encodes to host rows
  and, when present, updates the vision-card slab copy.

## Cached-vs-cold parity

A cache hit returns the exact rows produced by the cold encode; row data
pointers and the contiguous id range are unchanged. A refresh writes the new
encoder output over the same row storage: in place for host rows, into
`d_rows` for slab-resident TP=1 pictures, and with lazy host-shadow refresh for
TP>1 (materialized on the next scan). External-vision row pointers are
retargeted if host storage is resized. Deterministic host tests compare golden
SHA-256 digests of cold, cached-hit and refreshed row maps, and check that
eviction/re-addition preserves row bytes while issuing fresh ids.

## Test coverage

`shared/test_shared_cpu.cpp` (run by the static CI host-only suite with plain
`g++ -std=c++20 -DB70_SHARED_HOST_ONLY`) covers the policy shared with
`Qwen4Graph::add_picture`:

- `test_vision_picture_cache_lifecycle` — cold add, cached hit, collision,
  projector refresh with failure safety, host-cap/id-space guards and golden
  cached-vs-cold digests.
- `test_vision_picture_cache_eviction` — LRU hit ordering, host-cap eviction,
  key reuse with fresh non-recycled ids and golden parity.
- `test_vision_picture_cache_slab_and_residency` — LRU slab victim
  planning/materialization, TP=1 resident skip during host trim, external host
  row pointers/accounting, and TP>1 lazy shadow budgeting.

`b70-engine/tests/qwen35_mrope_cpu_test.cpp` separately covers picture-grid
M-RoPE positions. Actual ViT/GPU encoding requires the mmproj weights and a
device; the host tests lock the registry, eviction, refresh and parity
invariants around it. Cold-image encode latency and the opt-in ViT weight
prepack evaluation (clean negative, defaults unchanged) are recorded in
[docs/vision-vit-prepack.md](vision-vit-prepack.md).
