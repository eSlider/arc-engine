---
type: explanation
status: current
subject: engine
---

# Wide dense M=16..32 profile and negative/blocker (#161)

Part of epic #101. Status: **profile and clean negative; no engine path was
changed.** Out-of-scope production defaults, single-slot dispatch, protocols,
formats and snapshots are untouched.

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

## Blocker: wide decode faults at `--slots 16` with B=16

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
profiles above are recorded as a clean negative for this slice. Reopening
requires fixing the wide decode fault first, then re-running the same profile
and A/B matrix.

No production defaults, configuration, unit, container, `dist/` artifact,
single-slot dispatch, snapshot or protocol format were changed.
