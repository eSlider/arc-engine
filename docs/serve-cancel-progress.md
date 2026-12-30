---
type: reference
status: current
subject: engine
---

# Serve cooperative cancellation and committed-prefill progress

`arc-engine --serve` is synchronous inside `F` (prefill) and `G` (decode):
without opt-in, a client waits for the whole prefill or generation and can
only stop it by killing the engine process. The protocol extension below adds
cooperative cancellation and rate-limited committed-prefill progress. It is
**off by default**; clients that never negotiate it see the unchanged
synchronous protocol and bit-identical completed requests.

## Capability announcement

The serve capability line now advertises two fields:

```text
@@CAP ... json_schema=1 ckpt=4 cancel=1 progress=1
```

Clients that need cancellation or progress check `cancel=1` and `progress=1`.
Older capability lines without these fields are still valid; their absence
means the extension is not available.

## Opt-in command

```text
X 1 [progress_ms]
X 0
```

- `X 1` enables cooperative cancellation polling during `F`/`G` and
  `@@PROG` events. `progress_ms` is the minimum elapsed-time interval between
  progress events, range `50..60000` ms, default `250` ms (minimum 50 ms).
- `X 0` restores the legacy synchronous path (default at startup).
- Valid commands reply `@@OK`; malformed commands reply
  `@@ERR bad_control X <0|1> [progress_ms]`.

In legacy mode (default) the engine does not poll stdin during `F`/`G` and
emits no `@@PROG` lines, so a client that does not opt in cannot change
behavior by sending data while a request is active.

## Cancellation

While an opt-in `F` or `G` request is active, the client may write one line:

```text
A
```

The engine polls stdin non-blockingly between prefill chunks and between
decode steps. `A` is never confused with buffered protocol lines: any other
line received during an active request is queued and handled after the
request ends. `A` sent while no request is active replies
`@@ERR no_active_request` in opt-in mode (and remains `@@ERR unknown_cmd` in
legacy mode).

On cancellation the engine resets the partial request and replies instead of
`@@FED`/`@@DONE`:

```text
@@ABORTED prefill committed=<tokens> total=<tokens> elapsed_ms=<ms>
@@ABORTED decode emitted=<tokens> elapsed_ms=<ms>
```

- `committed` is the number of prompt tokens of this `F` whose forward chunks
  completed before cancellation; `total` is the prompt size.
- `emitted` is the number of `@@TOK` lines already emitted by this `G`.
  Tokens already streamed to the client before `A` was observed remain
  delivered; the partial sequence is still discarded by the reset.
- A cancellation observed during the final prefill chunk reports
  `committed=total`; a cancellation observed after the final decode step
  reports the tokens emitted so far. Both still reset and reply `@@ABORTED`.

### Abort latency bound

Cancellation is checked at cooperative boundaries, not inside a GPU kernel:

- **Prefill**: checked before every chunk and once after the last chunk.
  Abort latency is bounded by one prefill chunk (`max_prefill_chunk()`,
  default 2048 rows for Qwen4 TP=2 pipelined prefill, or the
  `B70_PREFILL_CHUNK` override). A long prompt is split into chunks by the
  existing `ChunkedPrefill` backend; no kernel or arithmetic schedule changes.
- **Decode**: checked before the pending token, before every decode step
  (including MTP/DFlash verify steps) and after the generation loop. Abort
  latency is bounded by one decode step (a single MTP or DFlash verify step;
  typically a few milliseconds), not by one token.
- `W` (wide-batch single step), `I` (vision picture encode), checkpoint
  save/restore and base snapshot save/restore are not interruptible; they
  complete synchronously as before. `Q`/EOF still terminate normally.

## Committed-prefill progress

With `X 1`, the prefill backend reports progress after each completed chunk:

```text
@@PROG prefill committed=<tokens> total=<tokens> elapsed_ms=<ms>
```

`committed` counts prompt tokens of the current `F` processed so far, `total`
is the prompt size, and `elapsed_ms` is wall time since `F` started. Events
are rate-limited to at most one per `progress_ms` of elapsed time; short
prefills that finish within one interval emit no `@@PROG` line. There is no
per-token work: the callback runs once per prefill chunk, and no progress
lines are emitted in legacy mode (the callback is not even installed).
Progress is intentionally prefill-only; decode already streams `@@TOK`
events.

## Reset invariant after cancellation

Abort performs the same full reset as `R` before replying `@@ABORTED`:

- graph reset clears position, KV/indexer position state, recurrent
  conv/SSM/PLE state, MTP/DFlash drafter state, prompt-lookup state and
  picture-sequence state;
- structured-output JSON cursor is reset while the schema/stop overlay is
  retained until `J reset` (same as `R`);
- sampler history and the pending prediction token are cleared.

The next request therefore behaves like a fresh engine even if the client
does not send `R` first. Verified on the live engine by
`tools/serve-determinism` (cancel mid-prefill -> next request; cancel
mid-decode -> next request; both compared token-for-token with a cold
request). Completed requests are unchanged: the callbacks and opt-in parser
are host-only and do not touch model arithmetic, sampling or KV formats.

## Limitations and interactions

- Stored running-state checkpoints (`S`/`L`/`U`) and base snapshots
  (`BS`/`BL`/`BU`/`BP`/`BR`) are server-owned snapshots and are not deleted by
  an abort. The active sequence is reset; a client that wants to continue from
  a checkpoint/base must restore it explicitly after `@@ABORTED`, subject to
  the existing prefix/KV ownership rules in `docs/warm-state-determinism.md`
  (a cancelled partial prompt may have overwritten positional KV rows, just
  as a completed unrelated request would).
- Runtime options (`O`, `K`) are configuration and persist across abort, as
  they do across `R`.
- `F` cancelled before the first chunk reports `committed=0` and still replies
  `@@ABORTED prefill ...`; a cancel line pipelined before `F` is seen at the
  first chunk check.
- `A` is the only command interpreted while a request is active; all other
  lines are queued for the main command loop and processed in order after the
  active request finishes.
- Async delta-edge persistence (`DPA`, #822, see
  `docs/serve-delta-snapshots.md`) is independent of request cancellation:
  `A` does not cancel or roll back background writes, and `Q`/EOF drains the
  bounded queue before replying `@@BYE`/exiting. `@@DWRITTEN`/`@@DWRITEERR`
  lines are complete standalone events and may appear between complete
  `@@PROG`/`@@TOK` lines; clients must drain them asynchronously.
- No `SIGINT`/`SIGTERM` handler is installed: process signals keep normal OS
  semantics so service managers can still stop/restart the engine. A facade
  may keep its process-kill fallback for clients that do not opt in.
- `W`/`I` prefill-adjacent paths and picture-row prefill are reset by abort
  like any other partial request but are only cancellable at their normal
  F/decode boundaries.
- Non-lossless modes (`balanced`/`q8_0`) retain the documented arithmetic
  caveats from `docs/quality-modes.md`; cancellation does not change them.

## Measured opt-in gate (TP=2, 2x Arc B580)

Qwen4-35B-A3B XeBit3, `--cards 0,1`, TP=2, AOT G21 build, MTP4 adaptive.
`serve-determinism` (`-cancel-long-tokens`, `-slots 1`):

| config | prefill progress | cancel mid-prefill | cancel mid-decode |
|---|---|---|---|
| lossless f16, ctx 8192, 4080 prompt | 2 events, 0.80-1.65 s | 849 ms wall; committed=4080/4080 (one chunk already running) | 14.6 ms; emitted=3 |
| balanced q8_0, ctx 262144, 60K prompt | 30 events, 0.46-16.07 s | 445 ms wall; committed=4096/60000 | 9.1 ms; emitted=3 |
| balanced q8_0, ctx 262144, 190K prompt | 93 events, 0.48-56.23 s | 412 ms wall; committed=4096/190000 | 8.4 ms; emitted=3 |

- The progress interval was 100 ms; at 60K/190K the per-chunk time (~0.5 s)
  is above the interval, so one event per chunk is emitted; the throttle test
  and host unit tests cover sub-chunk interval suppression.
- Next request without `R` after either abort matched the cold 16-token request
  in all configurations (`cancel prefill -> fresh A`, `cancel decode -> fresh
  A`), and the existing repeat/A->B->A/checkpoint/MTP parity cases stayed OK.
- `tools/json-schema-gate` normal-run md5 against the pre-change binary on 3
  fixed 32-token prompts matched (`fe6181945de76b403df0335c14edd5cb`,
  `82a42839cefcd5f66c4c2198db22bd1c`, `7aeb13a12907401782382066d6082992`).
- Spill gate output is identical to the pre-change binary: 18 images, 1996
  kernels, 3 spilling, 63488 B total (0 new spills).

## Regression gates

- Host-only C++ tests: `b70-engine/tests/serve_control_cpu_test.cpp`
  (capability parsing, `X`/`A` parsing, progress throttle, line-reader
  buffering/cancel polling, prefill abort boundaries and reset helper) and
  the existing `prefill_backend_cpu_test.cpp`. CI compiles and runs both.
- Go unit tests and live protocol gate in `tools/serve-determinism`:
  when the engine advertises `cancel=1 progress=1`, the gate also checks
  progress cadence/monotonic committed counts, cancels a multi-chunk prefill
  and mid-decode generation, verifies `@@ABORTED` fields, and compares the
  next request without `R` against a cold request.
