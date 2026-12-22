---
type: explanation
status: current
subject: engine
---

# Wide dense M=16..32 profile, blocker and pagefault fix (#161, #163)

Part of epic #101. Status: **#161 recorded the M=16..32 profile and decode
blocker; #163 root-caused and fixed the wide-decode pagefault.** Out-of-scope
production defaults, single-slot dispatch, protocols, formats and snapshots
are untouched; wide mode remains opt-in and dense-only.

## Setup

- Public main `28ccfc0`, AOT `intel_gpu_bmg_g21` build (`scripts/build.sh`),
  2x Intel Arc B580, TP=2.
- Qwen4-35B-A3B XeBit3 (`B70_XEBIT3=1`) + int8 PLE, `--ctx 2048 --mtp 0`,
  `--wide-bench` at `--slots 16` (and `--slots 32` when noted), off-peak UTC
  windows through the production-safe window wrapper. Production health was
  restored after every window.
- Profile runs use `B70_PROF=1`; the profiler adds one event per launch, so
  launch counts and per-bucket kernel time are the reportable numbers and
  profiled wall is not a speed metric (see `docs/launch-overhead.md`).
- Baseline spill gate: 19 AOT images, 2019 kernels, 3 pre-existing spilling
  kernels (`GqaFlashAttn256Fa2Kernel` x2, `QsaSparseAttn256XmxQ8Kernel` x1);
  no new spills were introduced.

## Lossless f16 short fixture (`WIDE_PARITY`)

`--slots 2 --wide-bench 2 --tokens 11,22,33,44 --gen 32 --mode lossless --kv f16`:

- `WIDE_PREFILL B=2 P=4 (8 tok) in 181.75 ms (44.0 agg tok/s)`
- `WIDE_DECODE B=2 gen=32 (64 tok) in 427.50 ms | 149.71 agg tok/s | 74.85 tok/s/slot | 13.36 ms/step`
- `WIDE_PARITY slots=0..1 steps=32/32 | tokens=66/66 (100.00%) | exact_slots=2/2 [EXACT PASS]`

`q8_0` wide batching remains non-lossless and non-guaranteed
(`docs/quality-modes.md`); it was not promoted to a parity basis.

## Chunked prefill profile (f16 lossless, `--slots 16`)

`--wide-chunk-prefill --wide-bench 2 --tokens` with 8 tokens/slot (16 chunk
rows) and 16 tokens/slot (32 chunk rows), `B70_PROF=1`, one chunk call each:

| M rows | wall ms (profiled) | launches/step | GPU busy ms | `hc_down_gemm` ms | `gdn_beta_alpha` ms | `moe_router` ms | `moe_ffn_xmx` ms |
|---:|---:|---:|---:|---:|---:|---:|---:|
| 16 | 441.06 | 1687 | 22.10 | 1.314 | 0.301 | 0.720 | 8.871 |
| 32 | 460.84 | 1687 | 32.18 | 1.530 | 0.517 | 1.187 | 16.209 |

The chunked path is dominated by MoE work and TP allreduce/sync in the
profiled host-starved run; the target HC down+inject and GDN beta/alpha buckets
are small fractions of prefill GPU time at these widths.

## Wide token-by-token decode profile (B=2 f16 lossless, `B70_PROF=1`)

| bucket | ms/step | launches/step |
|---|---:|---:|
| `hc_down_inject` | 0.562 | 81.0 |
| `moe_router` | 0.351 | 80.0 |
| `gdn_beta_alpha` | 0.076 | 30.0 |
| `gdn_qkv_gate` | 0.637 | 60.0 |
| `hc_up` | 0.542 | 81.0 |
| `moe_gate_up` / `moe_down` | 0.821 / 0.660 | 80 / 80 |
| total launch count | 896.0/step | — |

## Wide decode pagefault: root cause and fix (#163)

At `--ctx 2048 --slots 16 --kv f16`, each rank's static KV is 320 MiB, above
the 256 MiB paged-KV auto threshold (2 MiB pages). Wide attention and KV-write
kernels address the pinned KV layout as `slot * slot_ctx + pos`, but the wide
path committed pages only up to `pos0 + M` flat rows in `forward_wide_batch`
(and `max_seq_len` in `forward_wide_prefill_chunk`). The first write to slot 2
(flat row 4096, the second 2 MiB page) hit an uncommitted page:
`PAGEFAULT: Unsuccessful response` / `Timedout job ... in b70_engine` on both
cards. This explains every control:

- `--slots 9 --wide-bench 9` has 180 MiB static KV, below the VMM auto
  threshold, so it stayed on static KV.
- `--slots 16 --wide-bench 2` and the B=2 chunk control use only slots 0 and 1;
  with 512 B K/V rows a 2 MiB page covers 4096 rows (slots 0..1 at
  `slot_ctx=2048`), so they fit in the single committed page by accident.
- `--slots 16 --wide-bench 3 --gen 1` with `B70_VMM_KV_TRACE=1` committed only
  40.0 MiB (one page per K/V slot) and hung on the first forward; the same
  binary with `B70_VMM_KV=0` completed `--slots 16 --wide-bench 16 --gen 2`
  (83.21 ms/step, 192.28 agg tok/s).

Fix: `qsa_wide::wide_kv_flat_end()` returns the exclusive flat bound
`max(slot * slot_ctx + pos + 1)` over the active wide rows. Both
`forward_wide_batch` and `forward_wide_prefill_chunk` publish that bound for
the call, and `run_qsa_block_rank` commits the paged-KV prefix up to it before
the first KV/attention launch. Non-wide commits keep `pos0 + M`; wide stays
opt-in dense-only.

### Gates (public main `1f2fc7d` + fix, AOT G21, 2x B580 TP=2, `--ctx 2048 --mtp 0`)

`--tokens 11,22,33,44 --gen 2` unless noted:

| cell | WIDE_DECODE | WIDE_PARITY / notes |
|---|---:|---|
| lossless f16 `--slots 16 --wide-bench 16` | 38.68 ms/step, 413.69 agg tok/s | VMM 320.0 MiB/rank committed; 45/48 (15/16) |
| lossless f16 `--slots 32 --wide-bench 32` | 87.81 ms/step, 364.41 agg tok/s | VMM 640 MiB VA, 320.0 MiB/rank committed; 93/96 (31/32) |
| balanced q8_0 `--slots 16 --wide-bench 16` | 76.97 ms/step, 207.87 agg tok/s | VMM off (static KV < 256 MiB); parity skipped |
| balanced q8_0 `--slots 32 --wide-bench 32` | 79.56 ms/step, 402.22 agg tok/s | VMM 320.0 MiB/rank committed; parity skipped |
| lossless f16 `--slots 16 --wide-chunk-prefill --wide-bench 16` | 80.29 ms/step, 199.29 agg tok/s | `WIDE_PARITY 48/48 (16/16) [EXACT PASS]` |
| lossless f16 short fixture `--slots 2 --wide-bench 2 --gen 32` | 13.47 ms/step, 148.51 agg tok/s | `slots=0..1 steps=32/32 tokens=66/66 exact_slots=2/2 [EXACT PASS]` |
| non-wide `--slots 1 --gen 8` | — | `TOKENS 11,5681,15015,11,4887,1646,11,15653` (matches slot-0 prefix) |

All seven gate cells completed without GPU faults; production was restored
healthy after the window. Wide `q8_0` remains non-lossless/non-guaranteed.
Token-by-token f16 parity at M=16/32 reported a slot-4 step-0 difference
(`45/48`, `93/96`); the required short-fixture parity is unchanged and the
chunked M=16 path is 48/48 exact. That wider-row token-by-token parity
question is left out of this VMM commit-bound fix.

Spill gate unchanged: 19 AOT images, 2019 kernels, 3 pre-existing spilling
kernels, 63488 B total spill, 0 new spills.

## Blocker: wide decode faults at `--slots 16` with B=16 (fixed in #163)

The required public profile cell at `--slots 16 --wide-bench 16 --ctx 2048
--mtp 0 --mode lossless --kv f16` does not complete on 2x B580: the AOT G21
engine hits a GPU pagefault on both cards during the first wide forward and
the job is killed after the window step timeout. `dmesg` reports
`PAGEFAULT: Unsuccessful response` and `Timedout job ... in b70_engine` on
both devices; production is restored healthy after the window.

The same fault reproduces with:
- `B70_WIDE_PARITY_STEPS=0` (parity reference skipped),
- `B70_PLE_THREADS=0` (async PLE pool disabled),
- `B70_XMX_PREFILL=0`,
- `B70_SIMD_WIDE_MAX=8`,
- `B70_XEBIT4_BF16_BA=1` (GDN beta/alpha weights in BF16),
- `B70_XEBIT4_BF16_LMH=1` (LM head weights in BF16).

Controls that pass on the same binary and model:
- `--slots 9 --wide-bench 9 --gen 2` completes (f16 lossless).
- `--slots 16 --wide-bench 2 --gen 2` completes.
- `--slots 16 --wide-chunk-prefill --wide-bench 2` with 16 and 32 chunk rows
  completes (profiled above).
- `--slots 2 --wide-bench 2` short-fixture parity completes `[EXACT PASS]`.

A profile run at `--slots 16 --wide-bench 9 --gen 8` with `B70_PROF=1` also
faulted; `q8_0` wide decode at M=16 was not profiled because the same
decode path is blocked.

Because the required M=16..32 wide decode cells cannot execute on public main,
no batched-row prototype was kept: an opt-in kernel could not be validated for
f16 parity, spills, or >=2% repeatable decode/ITL/prefill gain. The bucket
profiles above are recorded as a clean negative for this slice. The decode
fault was fixed in #163; the same profile and A/B matrix can now be re-run as
a separate slice.

No production defaults, configuration, unit, container, `dist/` artifact,
single-slot dispatch, snapshot or protocol format were changed.
