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
  `base_snapshot_save/restore` in `b70-engine/src/models/qwen4_graph.hpp` and
  `UniversalEngine::reset/checkpoint_restore` in `b70-engine/src/engine.hpp`.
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

## Regression gates

Host-only C++ fixtures in `shared/test_shared_cpu.cpp` (no GPU/SYCL), run by
CI with the rest of the host suite:

- `test_serve_warm_state_determinism` — deterministic greedy target over the
  real host primitives: repeated identical requests, `A -> B -> A` reset
  parity, prompt-lookup reset parity, adaptive MTP decision isolation,
  checkpoint and base-snapshot prefix restore boundaries, and wide-slot PLE
  history reuse.

Live `--serve` protocol gate in `tools/serve-determinism` (Go, no Python):

```sh
cd tools
go run ./serve-determinism -bin ../build/b70_engine \
  -model /path/Qwen4-35B-A3B.gguf -ple /path/ple.bin \
  -cards 0,1 -ctx 4096 -mode lossless -kv f16 \
  -mtp 4 -mtp-adaptive
```

Run it with `--mode lossless --kv f16` for the strict guaranteed gate (default)
and pass `-strict=false` to record differences without failing. It drives one
`b70_engine --serve` process through `E`/`R`/`F`/`G`/`S`/`L`/`BS`/`BL`/`W`/`O`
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
`S/L` and `BS/BL` semantics with baseline vs opt-in LCP totals).

Existing related coverage: `test_checkpoint_store_and_layout`,
`test_base_snapshot_store_and_integrity`, `test_base_snapshot_aeb1_file`,
`test_base_snapshot_pinned_map_and_preload`,
`test_qwen4_ple_wide_slot_history`, `test_w4a_argmax_prob_and_adaptive_mtp`,
`test_wave8g_prompt_lookup`, `test_wave8k_df2_depth_policy`,
`test_wave8l_df2_marginal_depth`, and `docs/spec-boundaries.md`.
