# Async TP PLE staging (`B70_PLE_ASYNC_TP`)

Status: opt-in, default **off**. Audit and minimal port for issue #86 of the
public b70-optimization-lab Wave-9N (`4803bf024`), Wave-9O (`3a11167f9`) and
Wave-16J (`8aab3af33`) PLE overlap ideas (Unlicense), adapted to this engine's
XeBit3 model and separate ngram int8 PLE table. Production defaults, configs,
unit files and binaries are unchanged.

## 1. PLE path audit

- **Table format and lookup.** The XeBit3 model uses a separate host-side PLE
  table (`ngram_int8_row128.bin`, XE4NGR1 format 1): 16 heads x 128 values per
  token, 130 B/row = 128 int8 values plus one BF16 per-row scale. Rows are
  hashed by `ple_compute_ngram_rows` / `_wide` / `_tree`; decoding is the
  scalar `GGML_PLE_INT8_BF16` row path (`int8 * bf16_scale`). The table is a
  random-access mmap of the sidecar file (~20 GiB, 0 VRAM).
- **Host staging.** One shared page-aligned **pageable** host buffer
  `ple_host_buf` (`PageAlignedBuffer<float>`, ordinary heap storage; not
  pinned/USM) holds the decoded FP32 rows; each rank uploads it to its own
  device buffer `d_ple_emb`. There is no VRAM layout change.
- **Caches and workers.** A lock-free direct-mapped `PLERowCache` caches
  262144 raw quantized rows (~35.6 MiB padded pageable host RAM). A
  persistent `PLEAsyncPool` runs 12 background workers on spare CPUs for
  TP>1 prefill/wide chunks, and up to 16 workers on TP=1. A `PLEUringReader`
  (Linux io_uring, QD<=256, registered teardown fence, duplicate coalescing,
  cache-hit fast path) already existed but was gated to TP=1 paths.
- **Layer placement.** The PLE layer is the third trunk layer (layer index 2).
  Layers 0 and 1 do not read `d_ple_emb`; the existing code conservatively
  finishes staging before layer 1 (end of layer 0 in the flat path, before
  layer 1 in the pipelined path).
- **TP2 / slots / verify / prefill.**
  - Legacy TP>1 small-M decode (MTP0 `forward_chunk` M<=8 and MTP verify)
    overlaps per-rank disjoint PLE slices inside the Layer-0 attention
    allreduce callback (`prof_allreduce_rank_overlap` with a host barrier),
    then uploads before Layer-0 FFN.
  - MTP TP>1 drafts overlap each token's per-rank PLE slice inside the MTP
    `lm_head` + argmax callback; the verify suffix is overlapped in Layer-0
    attention allreduce.
  - TP>1 prefill chunks (M>=16) already use the background `PLEAsyncPool`
    across Layer 0 and wait/upload at the Layer-0 boundary.
  - Wide slots use the legacy per-rank slice path (wide B>=16 uses the async
    pool); TP=1 retains its existing io_uring/async-pool paths.
  - Checkpoints/base snapshots only store PLE conv state; host PLE row staging
    is transient and not part of any snapshot format.

### Baseline PLE cost (`B70_PROF=1`, prod env, 2x Arc B580 TP=2)

All values are profiled ms/step; the profiled run disables `discard_events`,
so step wall/idle gaps are not production step time (see
[launch-overhead.md](launch-overhead.md)). PLE GPU = `ple_key_val` +
`ple_gate_norm` + `ple_conv_add`; host = `ple_host_gather` (staging finish,
barrier and upload event).

| profile (unprofiled task) | step | wall | gpu_busy | PLE GPU | PLE % wall | PLE host |
|---|---|---:|---:|---:|---:|---:|
| 262K q8_0 MTP4 adaptive, 4K prefill | prefill | 528.4 | 396.2 | 5.19 | 0.98 % | 1.10 |
| 262K q8_0 MTP4 adaptive, 4K decode | decode | 18.75 | 10.16 | 0.13 | 0.68 % | 0.14 |
| 262K q8_0 MTP4 adaptive, 60K prefill | prefill | 594.3 | 436.1 | 5.00 | 0.84 % | 1.29 |
| 262K q8_0 MTP4 adaptive, 60K decode | decode | 19.74 | 12.25 | 0.13 | 0.67 % | 0.13 |
| 512K q4v MTP0, 4K prefill | prefill | 516.0 | 372.8 | 5.16 | 1.00 % | 1.08 |
| 512K q4v MTP0, 4K decode | decode | 16.19 | 8.79 | 0.12 | 0.74 % | 0.09 |
| 512K q4v MTP0, 412,485 needle prefill | prefill | 724.6 | 558.8 | 5.11 | 0.71 % | 1.26 |
| 512K q4v MTP0, 412,485 needle decode | decode | 16.78 | 12.82 | 0.12 | 0.72 % | 0.08 |

The PLE GPU kernels are ~0.7-1.4 % of wall/busy, and the legacy host staging
was already overlapped on all four profiles. The remaining max recoverable
host overlap is ~0.1 ms/step on decode and a ~1 ms/step upload/barrier on
prefill; PLE is not the decode/prefill bottleneck (at 412K decode the QSA
indexer is 4.63 ms/step = 27.6 % of wall).

## 2. Opt-in async TP path

`B70_PLE_ASYNC_TP=1` (default off) enables a minimal deferred Layer-0 staging
path for TP>1 small-M launches:

- **`forward_chunk` M<=8 (`MTP0` / decode)**: rank 0 computes the n-gram rows
  and submits all rows to `PLEUringReader` after `embed_init` (deferred submit,
  Wave-16J), while both ranks queue all of Layer 0. After Layer-0 FFN +
  combine, rank 0 finishes the ring into the shared `ple_host_buf`, a TP
  barrier orders both ranks, and both ranks upload the shared buffer before
  Layer 1 with tracked completion.
- **MTP TP>1 verify**: draft tokens keep the existing per-rank overlap; rank 0
  submits only the remaining verify suffix rows `[ple_start_row, n_rows)` via
  io_uring after `embed_init`, then finishes after Layer 0, synchronizes, and
  uploads the full buffer. Zero-suffix verify steps still defer the upload
  after Layer 0.
- **Fallbacks (unchanged legacy path)**: flag unset/0, TP=1, wide slots,
  prefill pipeline, M>8, or `B70_PLE_URING=0` / io_uring unavailable. No
  change to defaults, checkpoints, base snapshots or wide slot semantics.
- **Safety**: `PleUringGuard` drains/discards pending reads on exception
  unwind; the upload completion is tracked so the next step waits before
  reusing `ple_host_buf`. Pure host helpers `ple_async_tp_plan` and
  `ple_rank_slice` live in `shared/xe2_ops.hpp` and are covered by the CPU
  host suite (gates, MTP suffix, TP1/2/4 slice coverage).

## 3. Gates

- CPU host suite (`g++ -std=c++20 -O2 -DB70_SHARED_HOST_ONLY
  shared/test_shared_cpu.cpp`): PASS, including new `test_ple_async_tp_plan_and_slices`.
- Go tools: `go test -race ./...` and `go vet ./...` PASS.
- Warm-state determinism (`tools/serve-determinism`, lossless f16 ctx 4096,
  MTP4 adaptive, slots 2, prod env + `B70_PLE_ASYNC_TP=1`): all 12 cases OK
  (repeat, A->B->A, B->A->B, checkpoint/base prefix restore, adaptive vs MTP0,
  MTP restore, wide slot cold/reuse).
- AOT G21: `scripts/build.sh` + `scripts/verify-aot.sh` PASS (new binary md5
  `f64a0c8f4d67f6ef21f05940447ebb4f`; baseline `8c81250` binary md5
  `ddc33d0b1505f2b572c89ae25e175c8a`).
- Spill gate vs `8c81250`: both 18 images, 1983 kernels, 3 spilling, 63,488 B
  total (pre-existing `GqaFlashAttn256Fa2Kernel` f16/q8 and
  `QsaSparseAttn256XmxQ8Kernel<128>`); **0 new spills**.
- Parity: greedy/sampling md5 identical in all 8 prod-profile cells, 412,485
  needle facts 3/3 + md5 `1be5b9db671f47351f73c4fe200fcea8`, 296,923-token
  393K q8_0 needle facts 3/3 + md5 `f4e5e8bc25f62addb0d4bb915db82b8d`; 4K
  q4v fallback `B70_PLE_URING=0` md5 identical.

## 4. GPU A/B (2x Arc B580, AOT G21, TP=2, unprofiled)

Same-host A/B, baseline `8c81250` vs new binary with `B70_PLE_ASYNC_TP=1`;
prod env flags, 4K/60K prompts from the public docs corpus, 128 generated
tokens; sampling T=1.0 top_p=0.95 top_k=20 seed=12345. Decode ms is total
128-token time (ms_tok in parentheses); prefill is TTFT.

| cell (262K q8_0 MTP4) | base decode ms (tok/s) | new decode ms (tok/s) | delta | base prefill ms (tok/s) | new prefill ms (tok/s) |
|---|---:|---:|---:|---:|---:|
| 4K adaptive greedy | 609 (210.18) | **604 (211.92)** | -0.8 % / +0.8 % | 838.4 (4885.3) | 835.9 (4899.9) |
| 4K adaptive sampling | 748 (171.12) | **745 (171.81)** | -0.4 % / +0.4 % | 840.2 (4875.1) | 838.7 (4883.6) |
| 4K fixed greedy | 784 (163.27) | **778 (164.52)** | -0.8 % / +0.8 % | 836.4 (4897.0) | 836.5 (4896.5) |
| 4K fixed sampling | 1160 (110.34) | **1147 (111.60)** | -1.1 % / +1.1 % | 839.0 (4881.8) | 838.1 (4887.4) |
| 60K adaptive greedy | 650 (196.92) | **645 (198.45)** | -0.8 % / +0.8 % | 14030.9 (4276.3) | 14045.4 (4271.8) |
| 60K adaptive sampling | 733 (174.62) | **727 (176.07)** | -0.8 % / +0.8 % | 14035.1 (4275.0) | 14010.3 (4282.6) |
| 60K fixed greedy | 756 (169.31) | **751 (170.44)** | -0.7 % / +0.7 % | 14162.5 (4236.5) | 14025.5 (4277.9) |
| 60K fixed sampling | 828 (154.59) | 829 (154.40) | +0.1 % / -0.1 % | 14058.0 (4268.0) | 14064.5 (4266.1) |

| 512K q4v MTP0 / 393K q8_0 control | base | new |
|---|---:|---:|
| 4K q4v static prefill tok/s | 5188.2 | 5187.8 |
| 4K q4v decode 64 tok (ms / tok/s) | 552 / 115.94 | **546 / 117.22** (-1.1 % / +1.1 %) |
| 412,485 q4v needle prefill tok/s (ms) | 3416.5 (120,733.8) | 3414.7 (120,798.4) |
| 412,485 q4v needle decode 40 tok (ms / tok/s) | 506 / 79.05 | 506 / 79.05 |
| 412,485 needle facts / md5 | 3/3 / `1be5b9db…` | 3/3 / identical |
| 296,923 q8_0 needle prefill tok/s (ms) | 3622.3 (81,969.8) | 3623.4 (81,946.4) |
| 296,923 q8_0 needle decode 40 tok (ms / tok/s) | 470 / 85.11 | 469 / 85.29 |
| 296,923 q8_0 needle facts / md5 | 3/3 / `f4e5e8bc…` | 3/3 / identical |

Profiled PLE host staging fraction dropped on all four profiles (`ple_host_gather`
base -> new ms/step: 4K MTP4 0.140 -> 0.028, 60K MTP4 0.131 -> 0.098, 4K q4v
0.092 -> 0.069, 412K q4v 0.080 -> 0.062). Profiled `gpu_busy` rose in the
new runs because the GPU P2P allreduce spin kernel absorbs host skew when the
PLE work moves after Layer-0 FFN; the unprofiled A/B above is authoritative.

## 5. Honest verdict and limitations

- PLE was already overlapped and is small (~0.7-1.4 % of wall); the deferred
  io_uring path gives a small consistent decode gain at 4K/60K prod-profile
  and 4K q4v (~0.4-1.1 %), while 412K/393K prefill and decode are at parity
  (noise). It does **not** materially move the 512K needle prefill/decode
  result; PLE is not the bottleneck there.
- `B70_PLE_ASYNC_TP` stays opt-in default **off**; no production config,
  unit, `/etc` or distributed binary change. Recommendation: keep off unless
  the small decode gain is wanted after broader validation.
- io_uring is Linux-only; when unavailable or disabled (`B70_PLE_URING=0`)
  the legacy synchronous overlap path is used. TP=4 staging is covered by host
  plan/slice tests but GPU A/B was measured on 2x Arc B580 only.
- Wide slots, prefill chunks and TP=1 paths are intentionally unchanged;
  no VRAM banner change was observed (PLE staging is host pageable RAM only).
