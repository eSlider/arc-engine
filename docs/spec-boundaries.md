# Speculative stop/EOS commit and prefix-base boundaries

Status: audited and locked by host-side regression tests. No engine behavior
change was needed in `d35bc4b`: the acceptance paths are already stop-aware and
commit rows only up to the pre-stop boundary.

## Audited paths

- Greedy acceptance: `b70::spec_accept` in `shared/dispatch_m.hpp`.
- Sampled acceptance: `b70::spec_accept_sampled` in `b70-engine/src/sampler.hpp`.
- Lazy sampled verify: `Qwen4Graph::sample_verify_chain_rank` and
  `Qwen4Graph::sample_verify_rows_rank` in
  `b70-engine/src/models/qwen4_graph.hpp`.
- DDTree acceptance: `qdf2::tree_accept` and `qdf2::tree_sample_accept` in
  `b70-engine/src/models/qwen4_dflash2_host.hpp`.
- Commit and history finalization: `commit_or_rollback_recurrent_states_rank`,
  `commit_tree_rank`, `commit_qsa_tree_rank`, `decode_step_mtp_impl` (MTP) and
  `decode_step_dflash` (DFlash-2) in `b70-engine/src/models/qwen4_graph.hpp`.
- Prefix/base snapshots: `checkpoint_save/restore`, `base_snapshot_save/restore`,
  `base_snapshot_load_file` in the same file and `shared/base_snapshot.hpp`.

## Invariants

Let a verify block have `M = 1 + nd` rows: row 0 is the anchor token at `pos0`
and rows `1..nd` are drafted tokens. `k` is the number returned by acceptance.

1. **Boundary mapping.** `k` equals both the number of emitted tokens and the
   number of committed rows. Emitted tokens are `emit[0..k-1]`: `k - 1`
   accepted drafts followed by the pending bonus/correction token
   `emit[k - 1]`. Committed rows are the accepted path tokens
   `ver_toks[0..k-1]` (chain) or `ver_toks[path[0..k-1]]` (tree): the anchor
   followed by accepted non-stop drafts. The pending token belongs to position
   `pos0 + k`, is not in KV, recurrent state, or token history, and is what the
   next decode step receives.
2. **Stop is never accepted.** Chain and tree loops stop before accepting a
   target/sampled stop token, and the relaxed/tree relaxed rule rejects a stop
   draft explicitly. A stop can only be the final pending bonus/correction
   token. No token after the first stop is emitted.
3. **Stop is never committed.** The committed row tokens contain no stop token.
   When the step emits a stop, `k` counts the anchor plus only the non-stop
   drafts before it; the stop remains pending at `pos0 + k`. This matches plain
   single-token decode, where the stop returned by a step is also pending and
   never committed unless a caller feeds it back (the serve loop stops first).
4. **`max_new` bound.** `k <= max_new`. MTP and DFlash-2 cap the draft count at
   `min(max_new - 1, max_ctx - cur_pos - 1)`, so the bonus cannot exceed the
   remaining budget.
5. **History boundary.** After a speculative step with stop emitted,
   `cur_pos = pos0 + k`, `slot_token_history[0]` has length `cur_pos`, and its
   last entry is the last accepted non-stop draft (or the anchor when `k == 1`).
   The stop is not present.
6. **Prefix/base snapshot boundary.** A base snapshot is saved at `P = cur_pos`
   with `history.size() == P`. Validation rejects `history.size() != h.pos`
   (both directions), payload corruption, and header geometry mismatches; AEB1
   files additionally require `token_count == h.pos`. Restore rewinds
   `cur_pos`/`mtp_pos` to `P`, copies back KV rows/state/indexer tail, and
   resets drafter lookup/shortlist/depth state, so a restored prefix continues
   bit-identically from the pre-stop boundary and never includes a pending stop.
   QSA base geometry stores complete pooled blocks `floor(P / kpool)` and the
   raw-key tail; verify spans are capped at the first sparse position by
   `qsa_cap_verify_draft` (covered by the existing QSA boundary test).

## Regression tests

Host-only C++ tests in `shared/test_shared_cpu.cpp` (no GPU/SYCL):

- `test_spec_stop_eos_commit_boundary` — golden fixtures for greedy, relaxed,
  max-length and sampled chains, plus greedy/relaxed/sampled DDTree chains and
  branches. Each asserts stop placement, committed row tokens, path validity
  and `max_new` bounds.
- `test_spec_prefix_base_boundary` — golden 80-byte base snapshot header and
  payload CRC32C, exact history-vs-position rejection, and a speculative stop
  step saved/restored through `BaseSnapshotStore` at the pre-stop boundary.

Existing related coverage: `test_spec_sampled_contract`,
`test_wave8e_quality_mode_and_spec_accept`, `test_wave8i_ddtree`,
`test_base_snapshot_store_and_integrity`, `test_base_snapshot_aeb1_file`, and
`test_qwen4_qsa_verify_boundary_cap`.

Run:

```sh
g++ -std=c++20 -O2 -DB70_SHARED_HOST_ONLY shared/test_shared_cpu.cpp -o /tmp/test_shared_cpu
/tmp/test_shared_cpu
```
