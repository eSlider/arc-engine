---
type: reference
status: current
subject: engine
---

# Serve warm-state determinism and reset parity

Status: audited and locked by host-side CPU fixtures and an opt-in live
`--serve` protocol gate. No engine behavior change was needed: the audited
paths already reset derived state and verify speculative drafts exactly.

The `--serve` worker is a long-lived process. Consecutive requests share the
loaded model, KV allocation, device scratch, caches and statistics. A greedy
request must not silently inherit a previous request's sequence state, and a
restored checkpoint or prefix base must continue as if the sequence had been
prefilled continuously.

## Audited paths

- Serve protocol commands and pending token: `run_serve_loop` in
  `b70-engine/tools/b70_engine.cpp` (`R`, `F`, `G`, `S`/`L`/`U`,
  `BS`/`BL`/`BU`, `O`, `W`).
- Request reset and restore: `Qwen4Graph::reset`, `checkpoint_save/restore`,
  `base_snapshot_save/restore`, `delta_snapshot_save/restore` in
  `b70-engine/src/models/qwen4_graph.hpp` and
  `UniversalEngine::reset/checkpoint_restore` in `b70-engine/src/engine.hpp`.
  Delta-edge contract and fail-closed parent/CRCs: `docs/serve-delta-snapshots.md`.
- Host state helpers: `shared/checkpoint.hpp`, `shared/base_snapshot.hpp`
  (`BaseSnapshotStore` pinned map / preload/promotion and
  `BaseSnapshotPreloader`), `PromptLookup`/`LookupShadow`/`Df2DepthPolicy` in
  `b70-engine/src/models/qwen4_dflash2_host.hpp`, `ple_compute_ngram_rows_wide`
  in `shared/xe2_ops.hpp`, and `adaptive_mtp_step_decision` / `spec_accept` in
  `shared/xe2_ops.hpp` and `shared/dispatch_m.hpp`.

## Guaranteed invariants

1. **Reset parity (`R`).** `R` clears the server's pending prediction and calls
   `UniversalEngine::reset`, then `Qwen4Graph::reset`: `cur_pos`/`mtp_pos`, slot
   token histories, active conv/SSM/PLE slabs, MTP pending hidden state
   (`d_last_h`), prompt-lookup index and shadow/yield state, DFlash adaptive
   depth and shortlist/widen tracking, prefill-total hint, picture-sequence
   state and structured-output cursor state are reset. A greedy request that
   starts with `R` is independent of the preceding request.
2. **Repeated identical and `A -> B -> A`.** For the same prompt tokens,
   configuration, quality mode and prefill schedule, greedy tokens are
   identical across repeated requests and after an unrelated request, with or
   without a `R` between them as long as the client starts the new request
   with `R`.
3. **Adaptive MTP is lossless.** Draft depth may vary per step and per request
   from confidence gating, but `cum_prob` is a per-step local initialized to
   `1.0` and the acceptance config is immutable unless changed explicitly by
   `O`. Verification uses exact greedy acceptance (`spec_accept` with
   `delta == 0`), so the emitted stream equals plain greedy decode at any draft
   depth, including after prior requests and after `O mtp 0`/restore.
4. **Checkpoint restore boundary (`S`/`L`).** A checkpoint saved after `F`
   stores the running state at `P = cur_pos` and a history of length `P`.
   Restore rewinds `cur_pos`/`mtp_pos` to `P`, copies the running state into
   the active slab, rebuilds derived state from the restored history and
   clears the pending token, so the next `F` produces the next token. Positional
   KV rows and pooled blocks below `P` must still hold the checkpoint's tokens;
   the server keeps only checkpoints that are prefixes of the current session's
   tokens. Restoring a checkpoint before feeding the remaining prompt tail
   matches the same path prefilled from the checkpoint point.
5. **Prefix/base snapshot boundary (`BS`/`BL`).** A base snapshot validates its
   80-byte header CRC, declared payload sizes and payload CRC32C, and requires
   `history.size() == pos`. Restore checks model/geometry compatibility, copies
   the positional KV rows and pooled indexer blocks plus running state, resets
   the same derived request state as checkpoint restore and leaves the history
   equal to the saved prefix. A corrupt, truncated or off-by-one boundary is
   rejected whole and the caller falls back to cold prefill.
   **Opt-in coalesced restore (#121).** `B70_BASE_COALESCE=1` (default off)
   only changes the device copy schedule (bounded staging + scatter, overlapped
   ranks and concurrent payload CRC32C); snapshot bytes, header/payload CRC,
   geometry/tag checks and fail-closed rejection are unchanged, and exact
   restore bytes plus these determinism cases are covered by the #121 gates.
   **Pinned map / startup preload (#90).** `--base-pin N` pins up to N bases
   against LRU eviction without changing the restored bytes (pinned entries
   still count toward `--base-slots` / `--base-budget-mb`; a new pinned base
   beyond N releases the oldest pinned entry, which becomes LRU-evictable).
   The hash index is keyed by SHA-256 of geometry + token ids and every lookup
   re-checks the geometry and exact token bytes. `--base-dir` loads valid
   `.aeb1` files in background threads started before engine construction; a
   file is promoted on `BR` only when its path identity (dev/ino/size/mtime)
   and 512-byte header are unchanged, and only after the live model geometry
   matches; changed/corrupt/foreign files are dropped fail-closed and the
   request reloads from disk or falls back to cold prefill. Promotion does not
   copy or reinterpret snapshot bytes, so restored continuity is identical to
   `BS`/`BL`.
   **Delta edges (#813, opt-in `base_edges=1`, `--base-slots > 0`).** A delta
   edge stores only KV rows/scales, completed pooled blocks, raw-key tail,
   running state and delta token ids in `[from_pos, to_pos)` of its parent.
   `DL` applies an edge only over the exactly restored parent active lineage
   (identity key + `from_pos` + history) and validates header/payload CRC and
   geometry before any device copy, so it restores exactly the bits captured
   at `to_pos` and fails closed otherwise; `base -> edge1 -> edge2` chains and
   forks restore identically to the uninterrupted (same-schedule) sequence.
   Edges share base slots/id namespace/budget and LRU; full `BS`/`BL`/`BP`/`BR`
   behavior is unchanged.
6. **Wide-slot reuse.** In the wide-batch path a slot started at `pos == 0`
   ignores the previous sequence's conv/SSM state (the kernels initialize at
   `pos == 0`) and `ple_compute_ngram_rows_wide` treats `pos == 0` as an empty
   history. Reusing a slot for `A -> B -> A` therefore matches a fresh slot.
7. **Node-local caches may persist.** The page cache, `PLERowCache`,
   GPU module/prewarm buffers and statistics/logging counters persist across
   requests; they are immutable caches or diagnostics and do not change greedy
   tokens.

## Non-guaranteed and caller-owned behavior

- **Resume without `R`.** After `G` stops, another `F` without `R` continues
  the existing sequence (a prefix extension) instead of starting a fresh
  request. This is the intended session-continuation protocol.
- **Different arithmetic schedules.** `docs/quality-modes.md` documents the
  arithmetic-invariance contract: in `balanced`/`q8_0` (and across different
  prefill chunk/pipeline segmentations) a restart from a checkpoint or base
  boundary that changes the prefill schedule can change low-order arithmetic.
  Strict bit-identical warm-vs-cold comparison is guaranteed in the lossless
  path for the same schedule; compare non-lossless modes as reported-only
  unless the schedule is unchanged.
- **Checkpoint token matching is server-owned.** `L` restores the state stored
  under an id; the engine does not check that the session's current tokens
  still have that checkpoint's history as a prefix. The server discards
  non-prefix checkpoints. Base snapshots carry no prompt key beyond the header;
  the server matches base keys before calling `BL`. An opt-in host helper
  (`shared/checkpoint.hpp`, #139) can validate histories/geometry and select
  the longest valid prefix candidate for the caller; default `--serve` behavior,
  protocol commands and the single-root/LRU store are unchanged when it is off.

### Opt-in LCP checkpoint helper (#139)

`CheckpointStore` keeps its original constructor and default behavior: id 0 is
the only pinned root, everything else rotates by LRU, and `pin()` is rejected
unless `LcpRetentionPolicy::enabled` is true. The opt-in host helper adds:

- **Deterministic LCP boundary:** `lcp_history_length(a, b, limit)` returns the
  exact common prefix length clipped to `limit` (empty/identical/divergent and
  length-limited cases are covered by host tests). `history_lcp_boundary(id,
  incoming, max_ctx)` exposes the boundary against a stored checkpoint for
  save-boundary planning; it is diagnostic only and never authorizes a restore.
- **Fail-closed validation / matching:** `validate_checkpoint_state` checks
  positive/in-range `pos`, `history.size() == pos`, exact running-state byte
  size, indexer pool tag and non-negative token ids.
  `validate_checkpoint_prefix_restore` additionally requires the stored history
  to be an exact prefix of the incoming history (never a non-prefix restore).
  `select_lcp_candidate` applies the same checks (with `max_history` and query
  `max_ctx` caps), rejects entries whose stored history is not a full prefix,
  picks the longest prefix and breaks ties by the smallest id. It is a pure
  query (LRU untouched); `find_lcp` selects and marks the chosen entry used.
- **Bounded multi-root retention:** with `LcpRetentionPolicy{enabled=true,
  max_pinned=N, max_history=M}`, up to `N` roots in total (including id 0) can
  be pinned; extra roots are capped at `N - 1`. `pin`/`unpin` are
  deterministic; pinning beyond the cap releases the oldest extra root and
  reports its id. Pinned roots are never LRU-evicted: a `put` that cannot fit
  after evicting unpinned entries is refused, pinned entries still count toward
  the slot and byte budgets, and root id 0 retains its existing over-budget
  allowance. Evicted ids are still reported for server bookkeeping.
- **Caller/server contract (no protocol change in this slice):** matching stays
  server-owned. Before `L`, the caller must validate that the saved history is
  a prefix of the incoming session and that positional KV/pooled cells below
  `pos` still hold its tokens; it must drop checkpoints invalidated by
  divergence/overwrite and honor evicted ids returned by `S`. The caller marks
  shared-prefix roots (system/tools, project/context, task) with `pin` when
  saving them and calls `select_lcp_candidate`/`find_lcp` for lookup, never
  restoring a candidate that fails validation. Base snapshots (`BS`/`BL`)
  remain the separate full-KV path for cross-project/restart reuse; the pinned
  base map (#90) already retains multiple bases. Any future serve flag or
  `S` pin extension exposing this policy is a separate protocol change; no
  default serve/config/format behavior changes here.
- **Sampling and lossy modes.** The gate covers greedy decoding. Sampled
  requests depend on the seed/penalty configuration (`K`), and `speed` mode
  relaxed acceptance or MoE pruning is lossy by design.
- **Aborted requests (#103).** Cooperative cancel in opt-in `X 1` mode uses
  the same full reset as `R` before `@@ABORTED` (graph state, JSON cursor,
  sampler history, pending token), so the next request behaves like a fresh
  engine without relying on `R`. Stored checkpoint/base slots are not deleted;
  the active sequence is reset. Details: `docs/serve-cancel-progress.md`.
- **Concurrency/preemption.** Checkpoints and base snapshots require a single
  sequence (`wide_slots == 1`); simultaneous requests on multiple wide slots
  are covered only for independent slot reuse, not for concurrent preemption.
- **Runtime options persist by design.** `O` options (for example `mtp`,
  `lookup_n`, `mode`, tau) and `K` sampling parameters remain in effect for
  later requests until changed; they are configuration, not hidden warm state.
  Quality controls fail closed unless the sequence is empty.

### Opt-in prompt-boundary checkpoint retention (#145)

`CheckpointStore` keeps its original constructor, default single-root/LRU
behavior and #139 LCP behavior unchanged. The default-off
`PromptBoundaryPolicy{enabled=false}` adds no anchors and leaves victim
selection and validation exactly as before; `LcpRetentionPolicy` is untouched.
When opted in (`CheckpointStore(slots, budget, layout, lcp, prompt)`), the host
helper adds:

- **Prompt-boundary anchors / end-of-prompt exemption:**
  `mark_prompt_boundary(id, &released)` marks a stored checkpoint saved at the
  pre-decode end-of-prompt boundary. Marking is fail-closed: the entry must
  exist, must not be root id 0 or a currently #139-pinned root, and must pass
  the same `validate_checkpoint_state` checks (`pos`, history length, running
  state size, indexer pool tag, non-negative tokens and `max_history`). Up to
  `max_anchors` non-root anchors are retained (clamped to `slots - 1`); marking
  beyond the cap releases the oldest anchor by anchor tick, then smallest id,
  and reports its id in `*released` without deleting the entry. Re-marking an
  existing anchor refreshes its tick deterministically. `unmark_prompt_boundary`,
  `anchored_count` and `is_prompt_anchor` expose the same bookkeeping.
  Anchors are exempt from ordinary victim selection but still count toward the
  slot and byte budgets; when no unprotected entry remains they are evicted
  deterministically (reported via the evicted-id list) rather than refusing a
  save. #139-pinned roots remain non-evictable as before.
- **Neighbor-closeness eviction (`neighbor_eviction=true`):** among evictable
  entries (non-root, non-pinned and, first pass, non-anchored), victim selection
  picks the checkpoint closest to any neighboring stored checkpoint by absolute
  `pos`; ties prefer the larger position (newer), then the smaller id. This
  keeps early prompt-boundary and shared anchors when rolling tail checkpoints
  cluster near a long turn end. With the option off, victim selection is the
  existing LRU path.
- **Reuse of #139 fail-closed matching:** candidate selection is unchanged:
  `select_lcp_candidate`/`find_lcp` validate each entry, require exact history
  prefix matching, pick the longest prefix and break ties by smallest id; a
  non-prefix or malformed checkpoint is never selectable. Before restore the
  caller must still call `validate_checkpoint_prefix_restore` (or equivalent)
  and ensure positional KV/pooled cells below `pos` still hold its tokens.
- **Caller/server contract (no protocol/format/default serve change):** the
  caller saves a checkpoint at the pre-decode end-of-prompt boundary before
  generating the assistant turn (the current serve loop saves only periodic
  points and a deferred turn-end tail, so a reasoning-stripped follow-up can
  fall back to the last periodic point). After filling the saved state, call
  `mark_prompt_boundary(id)` and, when a #139 policy is enabled, `pin()` shared
  roots as before (root id 0 plus `max_pinned - 1` extra roots). Keep
  `max_pinned` and `max_anchors` inside the slot budget: the root counts toward
  `max_pinned`, and a useful 4-slot layout is two LCP pins plus one anchor,
  leaving one rolling slot. Pass the incoming token history to
  `select_lcp_candidate`/`find_lcp`, drop checkpoints invalidated by
  divergence/compaction or evicted ids returned by `S`, and never restore a
  candidate that fails the prefix/position checks. Anchors are retention hints,
  not guarantees: eviction lists stay authoritative. No `S`/`L`/`U` command,
  checkpoint layout, snapshot format or default serve configuration changed.

### Opt-in second-chance base-snapshot retention (#147)

`BaseSnapshotStore` keeps its original 3-argument constructor and default
LRU/pin path unchanged. The default-off `BaseSnapshotRetentionPolicy{second_chance=false}`
adds no state transitions; with it off, eviction victim selection is exactly the
existing LRU/pin path. When opted in (fourth constructor argument), the host
helper adds:

- **Restored-entry tracking / one-bit second chance:** `mark_restored(id)` marks
  an entry after a successful restore (unknown ids or the policy-off path return
  false). `is_restored`, `second_chance_count`, `retention_policy` and
  `second_chance_enabled` expose the bookkeeping. `find(id)` still only touches
  the LRU clock; the bit is reset when an id is replaced by `put`, when a
  preload entry is added or promoted, and on `drop`/`clear`. The bit adds no
  bytes and changes no header, CRC, AEB1 payload or validation path.
- **Deterministic eviction order:** pinned entries are excluded exactly as
  before (pinned entries still count toward slot/byte budgets and the existing
  oldest-pin fallback is unchanged). Among eligible unpinned entries, the
  oldest unprotected entry (bit clear, oldest `used`, lowest entry index on a
  tie) is evicted first. A protected restored entry that reaches the eviction
  front spends its bit once: the bit is cleared and `used` is refreshed to the
  newest clock tick, so it moves behind the other entries; a later eviction can
  select it normally. When every eligible unpinned entry is protected, ordinary
  LRU picks the oldest eligible entry rather than looping.
- **Preserved contracts:** explicit `--base-pin` behavior, slot/byte budgets,
  preload/promotion file-identity and 512-byte header checks, fail-closed
  geometry/header/CRC/payload validation, AEB1 format, restore payloads and
  coalesced restore (#121) semantics are unchanged. Evicted caller ids are
  still reported back and remain authoritative. The policy only changes which
  eligible unpinned id is selected under pressure.
- **Caller/server contract (no protocol/format/default serve change):** opt-in
  callers construct `BaseSnapshotStore(slots, budget, pin_slots,
  BaseSnapshotRetentionPolicy{true})` and call `mark_restored(id)` only after
  the restore path has validated and copied the snapshot; `Qwen4Graph::base_snapshot_restore`
  makes that call, which is a no-op when the policy is off. No serve flag or
  command exposes the policy in this slice, no default serve configuration
  changed, and callers must still match token histories/geometry fail-closed
  and honor evicted ids. Keep the policy off for one-off streams where a newer
  unprotected base is more valuable than an older restored one: second chance
  can retain an old restored base at the expense of a newer unpinned one-off.

### Opt-in incremental session snapshot cache (#141)

The existing AEB1 base-snapshot container (`shared/base_snapshot.hpp`,
`BSN1` + `AEB1`) and all default `--serve`/config behavior are unchanged. The
opt-in host helper `shared/session_snapshot_cache.hpp` adds a separate,
default-off `AES1` file format for persistent long-session snapshots that grow
across restart/sleep boundaries (no serve flag, protocol command, AEB1 header
or BaseSnapshot layout was changed in this slice):

- **Append-only payload, metadata committed last:** `AES1` has two alternating
  512-byte superblock slots at offsets 0/512 and append-only payload at offset
  1024. One commit writes only the new history-token delta, the updated running
  state (may be reused by leaving it empty), appended KV rows/chunks and
  appended pooled-blocks/chunks, then a 256-byte manifest, fsyncs, and finally
  writes the next superblock slot and fsyncs again. The previous committed slot
  is therefore intact until the metadata commit completes; data written before
  a crash is trailing garbage beyond `committed_end`, ignored on load and
  truncated before the next append. Initial creation is an atomic
  temp+0600+fsync+rename+parent-fsync file write.
- **Fail-closed validation before read/restore:** each manifest carries
  generation/offset chain links, chunk offsets/lengths, per-chunk CRC32C, the
  cumulative history SHA-256, the previous manifest offset and SHA-256, and its
  own CRC32C. The superblock carries magic/version, geometry (context, TP, KV
  tag, KV/indexer layer counts, indexer pool codec tag, kpool, running-state
  size), model fingerprint, session key, cumulative history SHA-256, manifest
  SHA-256 and header CRC32C. The manifest chain is walked backwards from the
  newest superblock, then validated forwards for contiguous chunk placement
  (`manifest` last in every commit), generation order, history-length/position
  deltas, running-state size, layer/tag consistency, stream sizes and history
  SHA-256. Cross-model fingerprint, geometry, tag and session-key mismatches
  are rejected whole without fallback. A corrupt or truncated newest commit
  falls back to the previous valid superblock slot/copy when
  `allow_previous=true` (and is rejected when fallback is disabled or no
  older copy validates).
- **Bounded reference cache policy:** `SessionSnapshotDiskCache` manages
  `<session-key-hex>.aes1` regular files in a caller-provided directory with a
  byte budget and entry cap, LRU eviction (load/append touch), 0700 directory /
  0600 file permissions, and an evicted-key list for caller bookkeeping. Foreign
  files (including existing `.aeb1` base snapshots) are ignored. Re-initializing
  the cache rescans the directory. Oversized sessions are refused without
  touching existing entries.
- **Ownership boundary:** the helper owns the `AES1` bytes/layout, append/load,
  validation/fallback and the reference directory/LRU policy. The server/caller
  owns the model fingerprint and session-key policy, the directory path and
  budget, deciding when a session is saved (conversation switch/sleep/idle/
  periodic growth) and which saved history is a valid prefix of an incoming
  prompt, enabling the cache (default off), and driving GPU restore. The
  helper only reads/writes ordinary local files and stores numeric token ids
  and opaque payload bytes; callers must not put secrets/PII in keys,
  fingerprints or logs.
- **BaseSnapshot compatibility bridge:** `write_session_snapshot_from_base`
  imports an existing full `BaseSnapshot` as the first `AES1` commit and
  `load_session_snapshot_as_base` rebuilds the canonical history/running/KV/
  pooled buffers and validated `BSN1` header, so existing AEB1 snapshots remain
  readable/writable and can seed a session cache when a caller opts in. The
  canonical `BaseSnapshot` KV is layer-major and P-dependent; `AES1` stores
  caller-supplied incremental chunks/rows and needs an engine-side token-row
  adapter before it could feed the device restore path directly (out of scope,
  no GPU integration in this slice).
- **Contract for a future server integration:** before restoring, the caller
  builds the expected geometry and fingerprint, opens the cache by session key,
  checks that saved history is an exact prefix of the incoming session (use the
  existing history/LCP checks), and on any validation failure falls back to
  cold prefill. Restore still goes through the existing base/checkpoint restore
  path; q8_0/q4v session boundaries remain schedule-sensitive and are reported
  as such, with exact lossless comparison required only for the same-schedule
  f16 gate. Running-state bytes are appended per commit; a future compaction
  policy is needed to reclaim stale running copies on very long sessions.

### Opt-in THP host payload buffers (#143)

`shared/host_buffer.hpp` adds a default-off opt-in byte buffer
(`B70_SNAP_HUGEPAGE=1`) used for the large host snapshot payload members:
`RunningState::bytes` and `BaseSnapshot::running`/`kv`/`pooled`. It keeps the
vector-like byte interface and all snapshot/checkpoint formats, headers,
CRC32C/SHA-256 checks, geometry checks and restore semantics unchanged; small
buffers and the default (flag off) path stay ordinary pageable heap storage.

- **Linux opt-in allocation:** when enabled and the size is at least 2 MiB, the
  buffer maps a 2 MiB-aligned anonymous private range (`mmap`, no `MAP_LOCKED`,
  no `MAP_HUGETLB`, no mlock/USM/pinned memory), trims the alignment prefix and
  suffix so the retained VMA starts on a 2 MiB boundary, and calls
  `madvise(MADV_HUGEPAGE)`. The retained mapping is page-rounded
  (bounded alignment overhead; tail pages under 2 MiB remain ordinary 4 KiB
  pages), and release is a deterministic `munmap`.
- **Clean fallback:** any `mmap`, alignment-trim or `madvise` failure releases
  the temporary mapping and falls back to ordinary `std::vector` storage, so
  the flag can never make an allocation fail or change payload bytes. No
  `sycl::malloc_host`/pinned memory is used.
- **Integration boundary:** checkpoint `RunningState::bytes` and base-snapshot
  `running`/`kv`/`pooled` use `HostBytes`; the encoded snapshot `header` and
  token `history` remain ordinary vectors, and the incremental `AES1` session
  cache / wide-prefix vectors are unchanged in this slice. Base preloader
  worker threads and LRU/promotion/eviction paths use the same buffers; tests
  cover concurrent preload + store eviction/promotion, exact AEB1 write/read
  bytes and payload CRC identity, checkpoint byte/CRC identity, injected
  `mmap`/`madvise` failure fallback, alignment/size bounds, move/copy and
  leak-free `munmap` release (`test_host_buffer_thp`,
  `test_host_buffer_snapshot_roundtrip`,
  `test_host_buffer_concurrent_preload`).

## Regression gates

Host-only C++ fixtures in `shared/test_shared_cpu.cpp` (no GPU/SYCL), run by
CI with the rest of the host suite:

- `test_session_snapshot_file_and_validation` — `AES1` create/append/load
  round-trip, incremental history/running/KV/pooled streams, chunk CRC32C and
  cumulative SHA-256 chain, delta validation, cross-model/geometry/tag/
  session-key rejection, corrupt/truncated latest-commit previous-copy
  fallback, corrupt metadata slot fallback, trailing-uncommitted-byte
  truncation, and exact `BaseSnapshot` bridge plus unchanged AEB1 read/write.
- `test_session_snapshot_bytes_and_lru` — incremental append bytes below a full
  rewrite at the same/final position, cumulative multi-save savings, bounded
  directory LRU/byte/entry budgets, touching on load, oversized refusal,
  re-init directory scan and foreign-file coexistence (including `.aeb1`).
- `test_host_buffer_thp`, `test_host_buffer_snapshot_roundtrip`,
  `test_host_buffer_concurrent_preload` — opt-in THP payload alignment/overhead,
  ordinary fallback (flag off and injected `mmap`/`madvise` failure), vector
  byte semantics, exact AEB1/CRC/checkpoint-byte identity, and concurrent
  preloader/store eviction release.

- `test_serve_warm_state_determinism` — deterministic greedy target over the
  real host primitives: repeated identical requests, `A -> B -> A` reset
  parity, prompt-lookup reset parity, adaptive MTP decision isolation,
  checkpoint and base-snapshot prefix restore boundaries, and wide-slot PLE
  history reuse.

Live `--serve` protocol gate in `tools/serve-determinism` (Go, no Python):

```sh
cd tools
go run ./serve-determinism -bin ../build/arc-engine \
  -model /path/Qwen4-35B-A3B.gguf -ple /path/ple.bin \
  -cards 0,1 -ctx 4096 -mode lossless -kv f16 \
  -mtp 4 -mtp-adaptive
```

Run it with `--mode lossless --kv f16` for the strict guaranteed gate (default)
and pass `-strict=false` to record differences without failing. It drives one
`arc-engine --serve` process through `E`/`R`/`F`/`G`/`S`/`L`/`BS`/`BL`/`W`/`O`
and compares greedy tokens for: repeat, `A -> B -> A`, checkpoint prefix
restore (the intervening request shares the saved prefix, because checkpoints
keep positional KV cells in place), base-snapshot prefix restore (the
intervening request may diverge because a base copies the KV rows and pooled
blocks), wide-slot reuse at `pos == 0`, and adaptive MTP vs `O mtp 0` plus MTP
restore. `--ckpt-slots 0` or
`--base-slots 0` skips that case; `--base-pin N` enables the pinned map,
`--base-dir <dir>` enables the startup AEB1 preloader; `--slots 1` skips wide
reuse. Because Qwen4
enables MTP, checkpoints and base snapshots only when `wide_slots == 1`
(`supports_checkpoints`/`supports_base_snapshots`), with `--slots 2` the tool
runs the single-sequence gate on a `--slots 1` engine and the wide-slot reuse
cases on a second `--slots 2` engine.

The #139 host fixtures add `test_lcp_checkpoint_helper` (LCP edge cases,
deterministic tie-break, fail-closed state/prefix validation, multi-root
pin/LRU/slot/byte budget accounting and off-policy backward compatibility) and
`test_lcp_checkpoint_trace` (deterministic agent/subagent trace replay through
`S/L` and `BS/BL` semantics with baseline vs opt-in LCP totals). The #145
fixtures add `test_prompt_boundary_checkpoint_helper` (default-off
compatibility, fail-closed anchor marking, deterministic cap release/refresh,
slot/byte budget accounting, anchor-last eviction, neighbor-closeness
tie-breaks) and `test_prompt_boundary_checkpoint_trace` (reasoning-stripped
multi-turn, tool-transcript stripping, mixed compaction and project-switch
traces replayed through checkpoint and pinned base semantics with deterministic
repeat checks). The #147 fixtures add `test_base_snapshot_second_chance_helper`
(default-off compatibility, restored-entry tracking, one-shot refresh and
deterministic tie-break, slot/byte budgets, pin/all-protected fallback, preload
identity and changed-file rejection) and `test_base_snapshot_second_chance_trace`
(4-slot/1536 MiB periodic system-base reuse with 20K/60K one-offs under LRU,
pin1/pin2 and second-chance, plus exact one-off-stream parity and deterministic
repeat checks).

Existing related coverage: `test_checkpoint_store_and_layout`,
`test_base_snapshot_store_and_integrity`, `test_base_snapshot_aeb1_file`,
`test_base_snapshot_pinned_map_and_preload`,
`test_qwen4_ple_wide_slot_history`, `test_w4a_argmax_prob_and_adaptive_mtp`,
`test_wave8g_prompt_lookup`, `test_wave8k_df2_depth_policy`,
`test_wave8l_df2_marginal_depth`, and `docs/spec-boundaries.md`.
