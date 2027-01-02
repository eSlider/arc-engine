---
type: reference
status: current
subject: engine
---

# Serve delta-edge snapshots (#813)

`arc-engine --serve` stores system-prefix snapshots as full host-RAM bases
(`BS`/`BL`/`BU`) or AEB1 v1 files (`BP`/`BR`). A full base always copies the
entire `[0..cur_pos)` KV, pooled indexer and running state, so a session tree
with a shared base would duplicate the shared prefix on every branch.

This extension adds **delta edges**: a snapshot from a stored/restored parent
at `from_pos` to the current position `to_pos` stores only the state after the
parent. A session tree is a full base snapshot plus a chain of edges
(`base -> edge1 -> edge2 ...`); forks are several children of the same parent.
The feature is **opt-in through the existing base-slot flags**: it requires
`--base-slots N` (`N > 0`) on Qwen4 single-sequence serve (`--slots 1`).
Without a capability-aware client the old protocol and defaults are unchanged.

## Capability announcement

The capability line and ready banner now advertise `base_edges=1` and, since
#822, `edge_persist_async=1`:

```text
@@CAP g2=1 sampling=1 penalties=1 host_cache=0 vision=0 wide_mask=0 slot_chunk=0 lookup=0 video=0 json_schema=1 ckpt=4 cancel=1 progress=1 base_edges=1 edge_persist_async=1
@@READY arch=qwen4exp ctx=262144 kv=q8_0 ... base=4 base_edges=1 edge_persist_async=1 mode=balanced ...
```

- `base_edges=1` means the engine implements the delta-edge commands below.
- `edge_persist_async=1` means `DPA` and the asynchronous `@@DWRITTEN` /
  `@@DWRITEERR` events described below are available. Clients that do not
  advertise/learn this capability keep using synchronous `DP`.
- `base=N` (already present) is the number of shared base/edge slots; `N=0`
  means the feature is disabled and `DS`/`DL`/`DU`/`DP`/`DR` answer
  `@@ERR base_unsupported`.
- Older clients that only parse known `@@CAP`/`@@READY` fields keep working:
  `BS`/`BL`/`BU`/`BP`/`BR` keep their existing syntax and replies.

## Commands and replies

All ids in `BS`/`BL`/`BU`/`BP`/`BR` and `DS`/`DL`/`DU`/`DP`/`DR` share one
namespace and one `BaseSnapshotStore` (same `--base-slots` count, same
`--base-budget-mb` byte budget and the same LRU). A slot id is either a full
base or a delta edge. `BU <id>` and `DU <id>` both drop whatever entry owns
`<id>` (idempotent). `--base-pin` pins full bases as before; delta edges are
not pinned (they rotate by LRU unless retained by the caller's slot/budget).

### Save an edge

```text
DS <id> <parent_id>
```

Requires `0 <= id`, `0 <= parent_id`, `id != parent_id`, an existing parent
entry (full base or edge) or the exact active restored parent with that id,
and `from_pos = parent.to_pos < cur_pos = to_pos`. The engine verifies the
parent geometry and exact full-token-history prefix against the current
sequence, and requires that the current sequence is the exact active snapshot
lineage of that parent (restored or saved earlier in this engine). On success
the slot `<id>` holds a delta edge and the engine becomes active on the new
edge at `to_pos`.

Reply:

```text
@@ESAVED <id> <parent_id> <from_pos> <to_pos> <bytes> <ms> evicted=<ids|->
```

`bytes` is the reserved host-RAM accounting (delta payload plus the full
history copy used for identity/prefix checks). `evicted` lists caller ids
dropped from the shared slot/byte budget to make room (`-` = none); evicted
ids may be full bases or edges. The new edge is **not** pinned.

### Restore/apply an edge

```text
DL <id>
```

An edge may be applied only on top of its **exact restored parent**:

- the active restored snapshot identity key equals the edge's stored parent
  identity and active position equals `from_pos`;
- live `cur_pos == mtp_pos == from_pos` and the engine token history length is
  `from_pos`;
- the edge's AEB1/DSN1 header CRC, geometry, payload CRC32C and stored chain
  history validate.

Any mismatch (wrong parent, wrong position, geometry/codec/ctx/tp/kpool,
corrupt entry, edge id pointing to a full base or missing id) fails closed
with `@@ERR ...` **before any device write**. A failed validation leaves the
active parent state untouched, so the caller can retry or fall back.
`DL` clears the pending token (the next `F` produces the next prediction) and
makes the edge active at `to_pos`.

Reply:

```text
@@DLOADED <id> <from_pos> <to_pos> <bytes> <ms>
```

Typical chain restore:

```text
BL 0          # full base at P0 (or BR 0 <base.aeb1> then BL 0)
DL 1          # edge 0 -> P1
DL 2          # edge 1 -> P2
F <suffix...> # prefill only the remaining suffix, or G for next token
```

For a fork from the same parent, restore the ancestor chain again (for
example `BL 0`, `DL 1`, `DL 3`) and generate/prefill the other branch.

### Drop an edge or base

```text
DU <id>
```

Idempotent; returns `@@OK`. `BU <id>` has the same shared-slot effect.

### Persist/load an edge (AEB1 v2, kind=delta)

The server owns paths, keys, fingerprint, directory permissions, quota, TTL
and LRU. The engine only reads/writes the path it is given.

```text
DP <id> <keyhex> <fphex> <path>
DR <id> <path>
```

- `DP` writes the delta edge in slot `<id>` as an AEB1 v2 file (`version=2`,
  `kind=delta`) at `<path>` with the server's 32-byte `key`/`fp` (`keyhex` and
  `fphex` are 64 lowercase/uppercase hex chars). Reply:

  ```text
  @@DWRITTEN <id> <bytes> <ms>
  ```

  `<bytes>` is the delta payload RAM size
  (`80 + (to_pos-from_pos)*4 + running + kv_delta + pooled_delta`).
- `DPA <id> <keyhex> <fphex> <path>` is the asynchronous form of `DP`. It
  validates the ids/key/fingerprint/path and that slot `<id>` is a stored delta
  edge (not a full base or missing id), takes shared ownership of the immutable
  snapshot payload and queues one background write. It replies immediately:

  ```text
  @@DQUEUED <id>
  ```

  Validation errors use the same `@@ERR` codes as `DP` (`bad_edge_request`,
  `bad_edge_key`, `base_unsupported`, `edge_unknown`, `edge_bad_payload`). A
  full queue or stopped persister returns `@@ERR edge_queue_full` /
  `@@ERR edge_queue_closed` (global allocation failure: `@@ERR edge_oom`).
  The background worker writes the same AEB1 v2 atomically
  (tmp+fsync+rename+fsync(dir), `0600`, CRC) and then emits exactly one
  standalone protocol line:

  ```text
  @@DWRITTEN <id> <bytes> <ms>
  @@DWRITEERR <id> <code> <ms>
  ```

  On success `<bytes>` is the same delta payload RAM size reported by sync
  `DP`; `<ms>` is the background job wall time. On failure `<code>` is
  `edge_write_failed` (write/rename/validation error); the temp file is
  removed and the target path is never replaced by a partial file. A failed
  write never terminates the worker or the engine. `DPA` shares one bounded
  waiting queue (2 waiting tasks) with a single active worker; a task is
  accepted while fewer than 2 tasks are waiting, otherwise `edge_queue_full`.
  The queued payload is kept alive by shared ownership, so `DU`/`BU`/`DS`/
  `DP`/`DR`/LRU eviction/slot replacement while the write is in flight cannot
  free or mutate its bytes. The slot/budget reservation is released when the
  slot is dropped/evicted; the in-flight payload reference (at most the active
  plus queued tasks) is released when its write event is emitted.
- `Q`/EOF: the engine stops accepting async tasks, waits for the active and
  queued background writes to finish (emitting their completion events), and
  only then replies `@@BYE` (or exits on EOF). In-flight writes finish
  atomically; failed writes unlink their temp file.
- `DR` reads and validates an AEB1 v2 delta file into slot `<id>`. The parent
  must already be stored in a shared slot with the exact header `parent_key`
  identity and terminal position `from_pos`; otherwise `@@ERR edge_parent_unknown`.
  Reply:

  ```text
  @@DRLOADED <id> <from_pos> <to_pos> <bytes> <ms> evicted=<ids|->
  ```

  `<bytes>` is the shared-store reservation (payload plus full-history
  metadata). A parent evicted before `DR` must be reloaded first (`BR`/`DR`
  recursively); the caller owns the tree and should keep ancestors resident.
- A v1 full AEB1 file is still read by `BR` / `read_base_snapshot_aeb1`
  exactly as before; `DR` rejects it. `DP` writes only delta entries and
  `BP` writes only full bases (`BP` on an edge or `DP` on a base fails
  closed).

## Error replies

Command/argument errors are `@@ERR bad_edge_request` (missing/extra/invalid
id or empty path) and `@@ERR bad_edge_key` (bad `keyhex`/`fphex`). Feature
errors are:

| code | meaning |
|---|---|
| `base_unsupported` | Qwen4 single-slot serve with `--base-slots > 0` is not active |
| `edge_id_conflict` | `DS` used the same id for child and parent |
| `edge_parent_unknown` | `DS` parent id is not stored/active, or `DR` parent is not in a slot |
| `edge_parent_mismatch` | `DS`/`DL` parent identity, position, geometry or history mismatch |
| `edge_unknown` | `DL`/`DP` id is missing or is a full base |
| `edge_geometry` | live model geometry/codec/ctx/tp/kpool/size mismatch |
| `edge_bad_payload` | delta header/CRC/structure/history mismatch |
| `edge_bad_file` | `DR` AEB1 v2 file is missing/corrupt/truncated/wrong kind |
| `base_budget` | the new entry does not fit the shared slot/byte budget (non-fatal) |
| `edge_write_failed` | atomic AEB1 write failed (path/permission/IO); also `@@DWRITEERR` code |
| `edge_queue_full` | asynchronous `DPA` waiting queue is full (non-fatal) |
| `edge_queue_closed` | asynchronous persister is shutting down; command rejected |
| `edge_oom` | host allocation failed while queueing an async write |
| `edge_failed` | other host OOM/device copy error (non-fatal, caller falls back) |

`@@ERR base_unknown` is returned by `BL` for a delta id and `@@ERR
edge_unknown` by `DL` for a base id; both are fail-closed.

### Asynchronous events and client parsing

`@@DWRITTEN`/`@@DWRITEERR` are new `@@` event kinds and may arrive at any
time while the engine is idle or while another command (`F`, `G`, `W`, a
snapshot command) is in progress. Every line is written as one complete,
flushed line under the stdout stream lock: an event never splits a reply or
another event, and `@@IDS`/`@@WTOK`/`@@TOK` lines remain whole. A line-oriented
client must accept and drain `@@DWRITTEN <id> <bytes> <ms>` and
`@@DWRITEERR <id> <code> <ms>` lines wherever they appear between protocol
lines, correlate them with the pending `@@DQUEUED <id>` requests, and not
treat them as the reply to the next command. Sync `DP` keeps its original
synchronous `@@DWRITTEN` reply for old clients.

## Delta payload and geometry

For an edge `from_pos -> to_pos` (`0 < from_pos < to_pos <= max_ctx`):

- **Token ids**: `int32_t[to_pos - from_pos]` (little-endian), the tokens
  added by this edge. The full history is reconstructed as
  `parent.full_history + delta.tokens`.
- **Running state**: full running-state bytes at `to_pos` in the canonical
  layout used by `BS`/`S` (conv/SSM/PLE slabs, QSA raw-key tail of
  `max(kpool-1,1)` rows at `to_pos-...`, MTP pending hidden state).
- **KV delta**: for every KV layer and every rank, only rows
  `[from_pos, to_pos)` of K data, V data, K scales and V scales where
  applicable. `f16`: K/V f16 rows; `q8_0`: K/V int8 rows + f16 scales;
  `q4v` (tag 3): K q8_0/V 4-bit rows + scales + the exact q4v sink blocks
  (positions 0..3) copied so an edge spanning the sink boundary restores the
  same bits.
- **Pooled QSA/indexer**: for every indexer layer and rank, only completed
  blocks with index `b` in `[floor(from_pos/kpool), floor(to_pos/kpool))`
  in the active pool codec (`F16`, `E4M3+scale`, `C-RHT-2b` codes+RMS).
  Blocks before `from_pos/kpool` come from the parent; a partial block at
  `from_pos` is completed during the edge prefill and its raw rows before
  `from_pos` are in the parent's raw-key tail. This covers unaligned
  `from_pos`/`to_pos` and block trimming exactly.
- **Header**: embedded 80-byte `DSN1` v1 header
  (`magic/version/from_pos/to_pos/max_ctx/tp/kv_q8/kv_layers/idx_layers/idx_pool_fp8/kpool/reserved/running_bytes/kv_bytes/pooled_bytes/payload_crc32c/header_crc32c`).
  `kv_bytes`/`pooled_bytes` are the delta sizes above, not the full-prefix
  sizes.
- **Identity**: `parent_key` is the 32-byte identity digest of the parent
  state (full base key = `b70-base-system-key-v1` over geometry+full history;
  edge key = `b70-delta-edge-key-v1` over parent key+geometry+from/to+delta
  tokens). `DS`/`DL` compare the exact digest, position, geometry and token
  history. The edge's own key is stored in the shared slot for its children.

## AEB1 v2 container layout

The old v1 full AEB1 format is unchanged byte-for-byte. Delta files reuse the
same 512-byte container with `version=2`, `kind=1` (delta) and:

```text
0   u32 magic "AEB1" (0x31424541)      16  [32] server key (base_key)
4   u32 version = 2                    48  [32] engine fingerprint (server)
8   u32 header_bytes = 512             80  u32 token_count = to_pos
12  u32 flags = 0                      84  u32 kind = 1 (delta)
                                       88  u64 created_unix
                                       96  u64 payload_bytes
                                       104 u32 payload_crc32c
                                       108 u32 header_crc32c (over 512 B, field zero)
                                       112 u32 inner_header_bytes = 80
                                       120 u64 reserved
                                       128 [80] embedded DSN1 header
                                       208 [32] parent_key identity digest
                                       240 u32 from_pos
                                       244 u32 to_pos
                                       248..511 zero padding
512..  payload: delta tokens int32 LE | running | kv_delta | pooled_delta
```

Validation checks header CRC32C, version/kind, embedded `DSN1` header CRC32C,
`token_count`/from/to agreement, exact payload size, payload CRC32C and exact
file length. Writes are atomic (`path.tmp.<pid>.<seq>` with `0600`, fsync,
rename, parent-directory fsync); reads prefer `O_DIRECT` with a buffered
fallback. No prompt text is written to the header or logs; the payload still
contains token ids and KV/state, so the server must keep delta files in an
opt-in private directory (`0700` directory, `0600` files, TTL/LRU/quota owned
by the server). `--base-dir` preloading scans v1 full bases only; v2 delta
files are loaded explicitly with `DR`.

Opt-in `B70_BASE_SKIP_UNCHANGED=1` (default off) routes sync `DP` and the
async `DPA` background writer through
`write_delta_snapshot_aeb1_if_changed`: when `path` is a regular non-symlink
AEB1 v2 file with the exact validated key/fingerprint/DSN1 header/parent
key/from-to/payload size and payload CRC metadata already matching the
snapshot, the existing file is left untouched (no temp file, fsync, rename or
rewrite) and `@@DWRITTEN` still reports the normal delta RAM bytes. Missing,
changed, truncated, corrupt-header or symlinked paths fall back to the normal
atomic write; `created_unix` is provenance and not identity. Default identity
trusts the on-disk header/size/CRC metadata like the full-base skip; `DR`
still validates the whole payload CRC and rejects corrupt files fail-closed.
`Aeb1SkipPolicy{verify_payload_crc=true}` is the opt-in deep verification
policy for callers that want to repair corrupt payload bytes on save. Delta
chain, slot/eviction, async queue/drain and shutdown semantics are unchanged;
a skipped write still emits its normal completion event.

## Bit-exact/chunk-shape contract

The edge stores the exact device bytes captured after the parent-boundary
prefill/decode: KV rows/scales, completed pooled blocks, raw-key tail and the
full running state. Restore writes exactly those bytes back at the exact
positions (with VMM page commit for paged KV), validates geometry/positions/
trimming before touching the device, and resets derived request state
(`cur_pos`, `mtp_pos`, token history, lookup/DFlash/MTP transient state)
exactly like a base restore. Continuing from a restored edge therefore sees
the same positional cells and running state as the uninterrupted sequence,
for arbitrary `from_pos`/`to_pos` and both aligned and unaligned `kpool`
boundaries.

As documented in [warm-state-determinism.md](warm-state-determinism.md),
strict bit-identical greedy parity with a cold request is guaranteed in
lossless mode for the **same prefill schedule** (same chunk segmentation).
Changing prefill chunking/segmentation can change low-order arithmetic in
`balanced`/`speed` modes; the edge itself never changes arithmetic or KV
format. `tools/serve-determinism` compares the restored chain/fork with a
cold request built from the same segment boundaries.

## Tests and gate

Host CPU tests (`shared/test_shared_cpu.cpp`, no GPU/SYCL):

```bash
g++ -std=c++20 -O2 -DB70_SHARED_HOST_ONLY shared/test_shared_cpu.cpp -o /tmp/test_shared_cpu
/tmp/test_shared_cpu
g++ -std=c++20 -O2 -Wall -Wextra -Werror b70-engine/tests/serve_control_cpu_test.cpp -o /tmp/serve_control_cpu_test
/tmp/serve_control_cpu_test
```

The delta test covers `DSN1` header encode/decode and CRC rejection, payload
CRC, geometry/from-to/kpool layer sizes for f16/q8_0/q4v and all pool codecs,
parent identity/position fail-closed checks, key domain separation, AEB1 v2
write/read round-trip with `0600`, corruption/truncation/wrong-kind
rejection, old v1 full AEB1 backward compatibility, and shared base/delta
slot, byte-budget, LRU/evicted and kind-replacement accounting. The #822
async test additionally covers the bounded queue (`edge_queue_full`), a
background worker that survives errors, `@@DWRITTEN`/`@@DWRITEERR` event
format, temp-file cleanup, shared payload lifetime across store drop/replace
during an active gated write, multiple `DPA` tasks and `close()` draining
pending work. `serve_control_cpu_test` checks the capability parser and
concurrent locked line emission.

Live protocol gate (`tools/serve-determinism`, Go; requires `base_edges=1`
and `--base-slots >= 6`; use `-delta-gate=false` to skip):

```bash
cd tools
go run ./serve-determinism -bin ../build/arc-engine \
  -model /mnt/2TB/xe-serve/Qwen4-35B-A3B-XeBit3 \
  -ple /mnt/2TB/xe-serve/Qwen4-35B-A3B-XeBit4/ngram_int8_row128.bin \
  -cards 0,1 -ctx 4096 -mode lossless -kv f16 -mtp 0 \
  -slots 1 -base-slots 8 -cancel-long-tokens 3900 -delta-gate \
  -env B70_XEBIT3=1,B70_MEM_RESERVE_MB=64,B70_IQ_SIGN_XOR=1,B70_IQ3_MOE_DPAS=1
```

The gate saves base `0`, edge `1` (`base -> P1`), edge `2` (`1 -> P2A`), forks
edge `3` from edge `1` (`1 -> P2B`), checks parent-mismatch fail-closed, cold
vs restored chain A/fork B/A-after-B parity, AEB1 v2 `DP`/`DR` round-trip and
corrupt-file rejection, cold fallback, shared-slot eviction reporting and
prints save/restore/prefill timings and sizes. When the engine advertises
`edge_persist_async=1`, the same gate also runs async `DPA` validation,
`DQUEUED`/`DWRITTEN` events, multiple back-to-back `DPA`, `DU` during an
active background write, and `DR` parity from the async file; it records
`DPA` reply vs background write vs sync `DP` and switch TTFT timings.

## Measured gate and limits

GPU window `arc-window.sh --tag delta-edges-813` on Qwen4-35B-A3B XeBit3,
2x Arc B580 (TP=2), AOT G21 binary, lossless f16, ctx 4096, MTP 0, slots 1,
base slots 8, short prompts (`The quick brown fox ...` / `A tall ship ...`),
16 greedy tokens per case:

| item | bytes | MiB | ms |
|---|---:|---:|---:|
| base id 0 (pos 2) save / restore | 66,525,272 | 63.4 | 37.41 / 5.88 |
| edge id 1 (2→5) save / restore | 66,550,896 | 63.5 | 36.70 / 12.80 |
| edge id 2 (5→7) save / restore | 66,525,300 | 63.4 | 35.96 / 13.32 |
| fork edge id 3 (5→10) save / restore | 66,591,884 | 63.5 | 39.32 / 12.44 |
| AEB1 v2 disk write / read (edge 2) | 66,525,704 file | 63.4 | 26.98 / 39.95 |
| cold segmented prefill A / B / fallback | — | — | 35.91 / 40.37 / 36.42 |
| restored chain A final suffix prefill | — | — | 9.69 |

The short-prompt numbers are dominated by the 63 MiB full running state that
every delta carries (`running state` is copied in full; KV/pooled deltas are
only the rows/blocks after the parent). On the gate's short prompts the delta
save (`~36 ms`) is comparable to the short prefill, while restore of the two
edges (`~26 ms`) plus the final suffix prefill gave identical greedy tokens
to cold for chain A, fork B, A-after-B, disk-loaded chain A and fallback. For
longer shared bases/tails the full base is much larger and the delta KV rows
are only the tail; the raw gate output prints the per-case bytes/ms.

`serve-determinism` cases in that window: `delta chain A`, `delta fork B`,
`delta branch A after B`, `delta disk chain A`, `delta fallback cold` all OK
(16/16 greedy tokens), plus existing repeat/A→B→A/B→A→B/checkpoint/base/
cancel cases OK. Parent mismatch (`DL 2` over base) and corrupt AEB1 v2 file
(`DR 9`) were rejected fail-closed; shared-slot eviction reported
`evicted=[3]` on saving id 93 and the evicted id failed restore.

AOT G21 `scripts/build.sh` + `scripts/verify-aot.sh build/arc-engine` pass;
spill-gate is identical to the pre-change baseline: 19 images, 2020 kernels,
2 spilling, 62,336 B total (the only spilling kernels are the same
`GqaFlashAttn256Fa2Kernel` variants, 0 new spills). Production unit/config
were not changed; after the window `/health` is `ok`, `vision:true`,
`restarts:0`. The engine side adds no new flags or defaults and keeps the
feature off unless `--base-slots > 0` is configured by the server.

### Async persistence gate (#822)

GPU window `arc-window.sh --tag async-edge-822` on the same Qwen4-35B-A3B
XeBit3 TP=2 AOT G21 binary, lossless f16, ctx 4096, MTP 0, slots 1,
base-slots 8, short prompts, 24 greedy tokens per case: all 14
`serve-determinism` cases OK, including `delta async disk chain A`
(`DPA` -> `@@DQUEUED` -> async `@@DWRITTEN` -> `DR` from the async file ->
bit-exact 24/24 greedy tokens) and `delta async evict during write` (`DU`
drops the source slot while the background write is still running; the
payload survives shared ownership, `DR` reads the complete file, 24/24
tokens match cold). Sync `DP` remains the fallback and wrote the same
63.4 MiB edge in 26.73 ms; async `DPA` returned `@@DQUEUED` in 0.01 ms and
the background write event reported 26.37 ms. Two back-to-back `DPA` tasks
produced two `@@DWRITTEN` events. Eviction-during-write timings: `DPA`
reply 0.03 ms, `DU` reply 0.01 ms, background write event 26.80 ms. On the
short prompt `ram_switch_ttft_ms=48.05` vs `disk_chain_ttft_ms=47.68`;
sync `DS` stayed synchronous at 37.2-41.3 ms per edge. After the window the
prod compose `/health` was `ok`, `vision:true`, `restarts:0`. The long
session-tree win (FACT-114: ~0.264 s sync save vs ~16.87 s saved prefill)
still depends on the facade async integration (#823) and remains covered by
the #814 measurements.

### Opt-in fast synchronous capture (#220)

`DS` still has to capture the edge before the KV/state is overwritten, but its
host-side cost can be reduced without changing the payload, byte order, CRC,
header, validation or fail-closed contract:

- `B70_DELTA_PROFILE=1` (diagnostic, default off) prints one `[delta-save]`
  stderr line per successful save with `total_ms`, `validate_ms`, `alloc_ms`,
  `copy_ms`, `crc_ms`, `book_ms`, `fast`, payload component sizes and one
  per-rank line (`paged`, `prep_ms`, `submit_ms`, `wait_ms`, `calls`).
- `B70_DELTA_SAVE_FAST=1` (opt-in, default off) enables three bounded changes:
  1. the fully overwritten `running`/`kv`/`pooled` host payload buffers use
     `HostBytes::resize_uninitialized(n, prefer_hugepage=true)`: lazy mmap with
     `MADV_HUGEPAGE`, no zero pass, and clean fallback to ordinary storage on
     mmap/madvise failure;
  2. in TP>1 the per-rank D2H capture runs concurrently (one thread per rank,
     disjoint host slices and per-rank queues, exceptions joined and reported
     as `edge_failed` before the store is touched);
  3. the payload CRC32C is computed over 16 MiB+ contiguous slices on up to 4
     threads and combined in payload order with `crc32c_combine`; the result is
     bit-identical to the sequential pass.

  Validation still runs before any copy; the complete `DeltaSnapshot` is built
  locally before `put_delta`, so any allocation/copy failure leaves the shared
  store and active lineage untouched. The default (`fast=0`) path and the DSN1/
  AEB1 v2 bytes are unchanged; the flag enables THP-advised allocation for the
  delta payload even when `B70_SNAP_HUGEPAGE` is not set.

#### GPU windows (Qwen4-35B-A3B XeBit3 TP=2, q8_0, ctx 262144, prod env)

Production-sized edge (8,499 -> 32,555 tokens, payload 414,595,120 B, same
size class as the recorded ~0.235 s live save), 4 reps per arm; `DS` reply ms:

| arm | reps (ms) | median | alloc | copy | crc | book |
|---|---:|---:|---:|---:|---:|---:|
| baseline | 234.95 / 315.04 / 238.39 / 240.08 | 239.2 | ~130 | 79.8 | 29.1 | 0.23 |
| `fast=1` | 222.99 / 183.88 / 213.09 / 168.55 | **198.5 (-17 %)** | 0.05 | 158-213* | 9.3-10.0 | 0.28 |

`*` with fast=1 lazy pages are faulted during the copies; on this host THP was
mostly unavailable during that window. All four fast reps beat all baseline
reps, and the median save dropped by ~41 ms (the live ~0.965 s session-switch
TTFT recorded in #814/#824 includes a ~0.235 s sync save, i.e. about -4 % even
in this fragmented-THP case). Payload SHA-256 was identical across all
baseline/fast reps (`03ed5890…`).

Longer edge (13,991 -> 45,493 tokens, payload 522,326,664 B), 4 reps: baseline
median 303.8 ms (293.4-306.9; breakdown alloc 160-173, copy 97.0 sequential,
crc 36.3). With `fast=1` three reps took 80.65 / 80.97 / 81.83 ms (median
81.4 ms, **-73 %**; alloc 0.05, copy 68.3-68.8 with overlapped ranks, crc
11.6-12.8) and one THP-fallback rep took 244.12 ms (copy 231.75 with 4 KiB
faults during copy; still -20 %). Payload SHA-256 was identical across baseline,
`B70_SNAP_HUGEPAGE=1` and `fast=1` (`9110ab1b…`).

Gates: host CPU suite (`g++ -std=c++20 -O2 -DB70_SHARED_HOST_ONLY
shared/test_shared_cpu.cpp`) PASS including new `test_delta_save_helpers`
(uninitialized lazy/THP HostBytes, mmap fallback, prefix preservation,
CRC32C combine/parallel slices equal sequential); Go tools `go test -race
./...` + `go vet ./...` PASS; AOT G21 `scripts/build.sh` + `verify-aot.sh`
PASS; spill-gate unchanged (19 images, 2020 kernels, 2 spilling, 62,336 B,
0 new spills); `serve-determinism -delta-gate` with `B70_DELTA_SAVE_FAST=1`
passed all 14 cases (24/24 greedy tokens: repeat, A->B->A, checkpoint/base,
delta chain/fork/disk/fallback, async disk chain/evict, cancel). Production
config/defaults/unit were not changed; after each window `/health` was `ok`,
`vision:true`, `restarts:0`.

Limitations: THP availability varies with host memory fragmentation; when
THP falls back the save still improves via overlapped ranks and parallel CRC,
but the gain is ~17-20 % rather than ~70 %. The live facade switch TTFT was
not re-measured with the flag (estimate derived from the recorded sync-save
share); delta restore (`DL`) is unchanged.

### Opt-in fast delta-edge restore / AEB1 disk load

`DL <id>` (RAM edge) and `DR <id> <path>` (AEB1 v2 load) are on the
session-switch and restart critical path. `B70_DELTA_RESTORE_FAST=1`
(opt-in, default off) removes redundant work without changing payload bytes,
byte order, DSN1/AEB1 v1-v2 format, validation order or the fail-closed
contract:

- **In-memory `DL`:** the payload CRC32C is validated over 16 MiB+ slices on
  up to 4 threads and combined in payload order with `crc32c_combine`
  (bit-identical to the sequential pass). Validation still completes
  **before any device write**, so corrupt/wrong-parent edges still fail
  closed before device state changes. Device restore reuses the bounded
  coalesced staging/scatter plan from #121 (`plan_base_restore_batches`,
  16 MiB stage by default, `B70_BASE_STAGE_MB` override): delta segments
  (KV rows/scales/sinks, pooled indexer blocks, running state) are packed
  into bounded batches, uploaded once per batch into the per-rank staging
  buffer and scattered by one kernel into the exact destinations instead of
  one pageable/VMM-bounce copy per layer; TP>1 ranks overlap. VMM page commit
  preparation and exact byte placement are unchanged; no payload/header/CRC
  changes.
- **AEB1 v2 `DR`:** the fully overwritten `running`/`kv`/`pooled` host
  payload buffers use `HostBytes::resize_uninitialized(n,
  prefer_hugepage=true)` (lazy mmap with `MADV_HUGEPAGE`, no zero pass, clean
  fallback to ordinary storage on mmap/madvise failure). `delta_snapshot_load_file`
  reuses the payload CRC32C already validated during the O_DIRECT/buffered
  file read (`read_delta_snapshot_aeb1`) instead of hashing the whole payload
  a second time; structure, geometry, parent identity, chain history and
  corrupt/truncated file rejection are unchanged.
- `B70_DELTA_PROFILE=1` (diagnostic, default off) also prints `[delta-restore]`
  (`total`/`validate`/`crc`/`copy`/`fast`, per-rank `segments`/`batches`/
  `copies`/`launches`) and `[delta-load]` (`total`/`read`/`validate`/`fast`)
  breakdown lines. The default (`fast=0`) path is unchanged; production
  config/defaults/units are not touched.

#### Measurements

Host-only benchmark `b70-engine/tests/delta_restore_bench.cpp` on a
production-sized 414,595,552 B (395.4 MiB) AEB1 v2 delta edge (7 iterations,
host CPU): baseline `DR` load **272.8 ms** (read/zeroed alloc ~238.3 ms +
duplicate payload CRC validation 34.5 ms) vs fast **113.6 ms (-58%)**;
sequential payload CRC 35.2 ms vs parallel 12.1 ms.

GPU window (`arc-window.sh --tag loop6-dl-restore`, Qwen4-35B-A3B XeBit3
TP=2, q8_0, ctx 262144, prod env, AOT G21) on an 8,499 -> 32,555-token edge
(payload 414,595,120 B, 5 reps per arm; `B70_DELTA_PROFILE=1`):

| item | baseline median (ms) | fast median (ms) | delta | breakdown |
|---|---:|---:|---:|---|
| `DL` RAM edge restore | 80.26 (78.96-80.60) | **41.12 (40.94-41.55)** | **-48.8%** | baseline validate/CRC ~30.0 + copy ~50.3; fast CRC 9.4 + copy 31.5 (92 segments/rank -> 17 batches, 17 launches + plan copy) |
| `DR` AEB1 v2 disk load | 240.31 (235.85-243.83) | **90.15 (86.90-97.13 steady; first rep 181.61)** | **-62.5%** | baseline read ~210 + duplicate CRC ~30; fast read+CRC only, duplicate validation skipped |
| `DR` then `DL` (disk chain) | 80.44 | 40.59 | -49.6% | fast edge restore after disk load |

Both arms reached the same estimated edge payload (414,595,120 B) and
`@@DLOADED`/`@@DRLOADED` byte counts; the edge was saved through the existing
DSN1/AEB1 v2 path (`B70_DELTA_SAVE_FAST=1`). Production config was not
modified; the window stopped/restored prod via `arc-window.sh` and
`/health` was `ok` (`vision:true`, `restarts:0`) after the window.

Gates: host CPU suite (`g++ -std=c++20 -O0/-O2/-O3
-DB70_SHARED_HOST_ONLY shared/test_shared_cpu.cpp`) PASS including
`test_delta_restore_helpers` (parallel CRC equals sequential, lazy THP AEB1
read byte-exact, corrupt/truncated fail-closed); `serve_control_cpu_test`
PASS; Go tools `go test -race ./...` + `go vet ./...` PASS; AOT G21
`scripts/build.sh` + `verify-aot.sh` PASS; spill-gate unchanged (19 images,
2020 kernels, 2 spilling, 62,336 B, 0 new spills); `serve-determinism
-delta-gate` with `B70_DELTA_RESTORE_FAST=1` and `B70_BASE_COALESCE=1`
passed all 14 cases (24/24 greedy tokens: repeat, A->B->A, checkpoint/base,
delta chain/fork/disk/fallback, async disk chain/evict, cancel; short-edge
delta disk load 16.50 ms).

Limitations: the GPU window measured engine-side `DL`/`DR` reply times on a
synthetic production-sized edge; live facade switch TTFT was not
re-measured (a -39 ms per-edge `DL` reduction implies roughly -78 ms for a
two-edge chain and ~-117 ms for three edge restores, excluding base/facade
overhead). `DR` fast uses lazy THP-advised host storage; on a fragmented host
the semantic gain (skipping the zero pass and duplicate CRC) remains, but
page-fault cost can vary like the #220 save path. The fast restore allocates
the shared 16 MiB/rank staging + 256 KiB plan buffers on first use when base
coalescing is not already enabled (~32.5 MiB VRAM at TP=2, same bound as
#121).

Known limits / caller-owned behavior:

- No automatic tree scheduler or chain resolution in the engine: the client
  chooses the ancestor chain, calls `BL`/`DL` in order, and keeps ancestors
  resident (pin full bases with `--base-pin`, or size slots/budget/disk).
  If an ancestor is evicted, the engine reports its id in `evicted`; restore
  fails closed and the caller reloads the ancestor or falls back to base/cold.
- Delta edges are Qwen4 single-sequence only (same `supports_base_snapshots`
  conditions as full bases); wide-batch/Qwen35/dense paths reject them.
- A device copy exception during `DL` clears the active lineage so later
  edges fail closed; validation failures never touch device state. The
  caller resets/restores the base or falls back to cold prefill on any
  `@@ERR`.
- No prompt text in headers/logs; token ids and KV remain in memory/disk
  payload under the server's private directory/TTL/LRU policy.
