# C-RHT-2b compressed QSA indexer pool (opt-in, `B70_QSA_INDEX=crht2b`)

Status: opt-in, default **off**; no production defaults, units, configs or releases
change. The design adapts the public xe-serve PR #257 C-RHT-2b indexer idea
(Apache-2.0, see `NOTICE`) to arc-engine's 128-dim / 4-head QSA indexer layout.

## What changed

- **Pool codec.** Each 128-dim pooled indexer key group is stored as **32 B packed
  2-bit Lloyd-Max codes + 2 B IEEE FP16 RMS = 34 B/group** instead of 130 B
  (E4M3 + f16 scale, `B70_IDX_POOL_FP8=1`) or 256 B (F16). That is **7.53x**
  smaller than F16 and **3.82x** smaller than E4M3:
  - 262K context, 11 QSA layers (10 trunk + MTP): ~176 MiB/rank F16,
    ~89 MiB/rank E4M3, **~23 MiB/rank C-RHT-2b** (saves ~153 MiB/rank vs F16,
    ~66 MiB/rank vs E4M3);
  - 512K context: ~352 / ~179 / **~47 MiB/rank** (saves ~132 MiB/rank vs E4M3);
  - 1M context: ~704 / ~357 / **~94 MiB/rank**.
- **Key path** (`shared/xe2_ops.hpp`, `b70-engine/src/models/qwen4_graph.hpp`).
  The existing pool block values (mean over `kpool=4` raw keys, RMSNorm, learned
  norm, partial NEOX RoPE) are centered by `mu`, multiplied by deterministic
  `±1` signs, transformed by orthonormal FWHT-128, RMS-normalized, quantized with
  the exact `N(0,1)` 2-bit Lloyd-Max boundary `0.9815988`, and packed per
  16-lane subgroup (lane `l` owns dims `l + 16*p`, p=0..7, one ushort at bytes
  `[2l, 2l+1]`). `mu` is a zero-initialized device float[128] (the shipped xe-serve
  default `mu=0`); the host reference accepts arbitrary `mu` for future running-mean
  calibration.
- **Query path.** Queries stay asymmetric INT8: per-head exact mean-centering
  bias `(Q_h . mu) / sqrt(128)` inside each QSA ReLU, `diag(signs) -> FWHT-128`
  rotation, per-head max-abs INT8 quantization, and per-head scale
  `(q_max/127) * 0.030206451 / sqrt(128)`. The score kernel keeps the existing
  top-k / chunk-merge selection unchanged over the approximate scores (exact
  selection on top of approximate scores; no approximate top-k).
- **Mode selection.** `B70_QSA_INDEX` is parsed by `qsa_crht2b::parse_pool_codec`:
  - unset/empty: legacy selection (`B70_IDX_POOL_FP8=1` -> E4M3, else F16);
  - `f16` / `bf16` / `off`: F16 pool;
  - `e4m3` / `fp8`: E4M3 pool;
  - `crht2b`: C-RHT-2b pool (requires `--slots 1`);
  - anything else throws at graph init (fail closed).

## Fail-closed boundaries and snapshot tag

- **Snapshot tag.** `BaseSnapshotHeader::idx_pool_fp8` is now the exact pool codec
  tag: `0` = F16, `1` = E4M3, `2` = C-RHT-2b (`b70_base_snapshot_idx_pool_tag`).
  Validation rejects unknown tags; geometry requires the live codec tag to match.
  Legacy F16/E4M3 AEB1 snapshots keep byte-compatible tags 0/1, and a C-RHT-2b
  snapshot (tag 2) is rejected by old engines and cannot be read as F16/E4M3.
  Base snapshot save/restore includes the 32 B code plane and the 2 B RMS plane.
- **Unsupported paths fail closed:** multiple/wide slots (`--slots > 1` at graph
  init), DDTree branching verification (runtime), vision/M-RoPE picture pool
  chunks (runtime). Text-only prompts with `--vision` configured stay on the
  chain pool kernel and work. The score path is scalar SYCL (no XMX tile kernel);
  chunked score selection, TP row shard and the MTP layer use the same codec.

## Verification

- **Host CPU suite** (`shared/test_shared_cpu.cpp`): C-RHT-2b reference tests
  (FWHT-128 involution/Parseval, FP16 RMS conversion, 2-bit packing/round-trip,
  exact bias inside ReLU, score parity, codec parser fail-closed, snapshot tag 0/1/2
  and unknown-tag rejection).
- **GPU parity** (`b70-engine/tests/qsa_crht2b_gpu_test.cpp`, B580):
  `pool encode matches host (code_bytes_mismatch=0/160 rms_rel=0.00e+00)`,
  `query prepare q_i8_mismatch=0 scale_bad=0 bias_max_abs=3.73e-08`,
  `score kernel rel_l2=6.02e-08 nan=0`, repeated pool launch bit-identical.
- **AOT G21** build and `verify-aot` pass; spill gate reports the same 3
  pre-existing spilling kernels (two GqaFlashAttn Fa2 images and
  QsaSparseAttn256Xmx, 63,488 B total) and **0 new spills** from the CRHT-2b
  kernels (18 images, 1,999 kernels).

## Quality on real pooled keys

Offline CPU evaluation (`b70-engine/tests/qsa_crht2b_cpu_eval.cpp`) over 5
production F16 QSA base snapshots: 76,776 tokens, 11 QSA layers, TP=2,
2,896–4,896 pooled blocks per layer/rank (top-512 blocks = 2,048 tokens).

- **Key distribution.** Unlike the EXL3 checkpoint in the xe-serve report, these
  XeBit3 pooled keys are nearly isotropic (`cos_all = 0.0011–0.0020`,
  `cos_nope = 0.0013–0.0023`). The centered RHT still flattens the per-dim RMS
  outlier ratio from 1.83–4.72x to 1.18–1.29x.
- **Key reconstruction** (all 11 layers):

| codec | mean cosine | SQNR | rel-L2 |
|---|---:|---:|---:|
| E4M3 + f16 scale | 0.9997 | 31.9–32.2 dB | 0.0247–0.0256 |
| C-RHT-2b, mu=0 | 0.9395–0.9417 | 9.28–9.43 dB | 0.337–0.344 |
| C-RHT-2b, oracle per-layer mean mu | 0.9530–0.9611 | 10.35–11.14 dB | 0.277–0.304 |

- **Score / top-512 block recall** vs exact F16 scores, 880 queries per family:

| query family | codec | top-512 overlap | rank1 | top1 mean rank | score rel-L2 |
|---|---|---:|---:|---:|---:|
| Gaussian | E4M3 + FP32 Q | 0.9785 | 0.9205 | 1.05 | 0.0199 |
| Gaussian | C-RHT-2b mu=0 | 0.7242 | 0.2966 | 1.39 | 0.2575 |
| Gaussian | C-RHT-2b mu=mean | 0.7587 | 0.3159 | 1.25 | 0.2221 |
| perturbed-key (target + 0.5 noise) | E4M3 + FP32 Q | 0.9844 | 1.0000 | 1.00 | 0.0097 |
| perturbed-key | C-RHT-2b mu=0 | 0.8323 | 0.9977 | 1.00 | 0.1526 |
| perturbed-key | C-RHT-2b mu=mean | 0.8619 | 0.9989 | 1.00 | 0.0964 |

The 2-bit key codec is clearly lossier than E4M3: needle-like target retrieval
keeps rank-1 (0.998–1.000) and finds the target in the top-512 set 83–86% of the
time vs 98% for E4M3, but random-query top-512 overlap drops to 72–76%. This is a
real quality risk, not a free memory win; keep the mode opt-in. A 3-code NIAH
prompt (94K tokens) produced an identical 64-token prefix across F16, E4M3 and
C-RHT-2b; at 512K context / 413,116 tokens the C-RHT-2b arm recalled all 3/3
codes correctly.

## VRAM and performance

2x Arc B580, XeBit3, TP=2, AOT G21, production env flags.

### 262K `q8_0` MTP4 adaptive prod profile (vision on card3, paged KV)

| arm | load banner | prompt tokens | prefill tok/s | decode 64 tok |
|---|---:|---:|---:|---:|
| F16 pool | 20.21 GiB | 5,921 | 3,092 | 128.5 tok/s |
| E4M3 pool | 20.04 GiB | 5,921 | 3,061 | 148.2 tok/s |
| C-RHT-2b | **19.91 GiB** | 5,921 | 3,113 | 152.0 tok/s |
| F16 pool | 20.21 GiB | 93,959 | 2,424 | 156.1 tok/s |
| E4M3 pool | 20.04 GiB | 93,959 | 2,143 | 158.0 tok/s |
| C-RHT-2b | **19.91 GiB** | 93,959 | 2,358 | 151.7 tok/s |

Banner savings match the byte math: -0.13 GiB total vs E4M3 (~66 MiB/rank),
-0.30 GiB vs F16 (~153 MiB/rank). Single-run decode deltas are within fixture
noise (~-1% vs E4M3 at 94K).

### 512K `q4v` MTP0 static (no vision; 4K/413K prompts)

| arm | static banner | prompt tokens | prefill tok/s | decode |
|---|---:|---:|---:|---:|
| E4M3 + XMX | 21.72 GiB | 5,921 | 3,170 | 64 tok: 93.6 tok/s |
| C-RHT-2b | **21.49 GiB** | 5,921 | 3,155 | 64 tok: 89.3 tok/s |

(Static banners measured without `--vision` in the same session; they track the
documented 21.76 GiB E4M3 profile within the flag/vision difference.)
| C-RHT-2b | 21.49 GiB | 413,116 | **1,531** (269.8 s) | 96 tok: 41.7 tok/s |

The static banner is 0.23 GiB lower (pool saving plus the removed 16 MiB/rank
E4M3 XMX dequant scratch). 4K prefill is at parity (-0.5%) and 4K decode is
-4.6% vs E4M3 on the same fixture. At 413K tokens the scalar C-RHT-2b score
kernel is the bottleneck: 1,531 tok/s vs the documented E4M3 XMX prefill
3,489 tok/s on the 412,485-token fixture (-56%); decode without the opt-in TP
split flags is 41.7 vs the documented 44.9 tok/s E4M3 baseline (-7%). The
2-bit codec reduces pool read traffic, but the simple per-(row, block) scorer
does not scale to deep chunked prefill. A tiled/register-reusing CRHT score
kernel (and/or an XMX decode of codes to F16 scratch) is a follow-up;
xe-serve itself notes its scalar prefill scorer cost -28% before a tiled scorer.

`B70_PROF=1` on the 93,959-token `q8_0` MTP4 profile (same fixture as the table):

| profiled bucket | E4M3 + XMX | C-RHT-2b |
|---|---:|---:|
| decode `qsa_indexer` | 3.019 ms/step, 76.7 launches/step | **2.650 ms/step, 86.7 launches/step** |
| decode `gpu_busy` | 13.270 ms/step | **12.874 ms/step** |
| decode `qsa_attn` | 1.564 ms/step | 1.563 ms/step |
| prefill `qsa_idx_score` (46 steps) | 207.9 ms/step, 39.1 launches/step | **137.1 ms/step, 78.3 launches/step** |
| prefill launches | 6,126.8/step | 6,166.0/step |

The C-RHT-2b decode indexer is ~12% faster (smaller pool traffic) while adding
~10 launches/step for query prepare; the 2x more score launches in prefill are
the per-chunk prepare+score pair. Profiled wall times include profiler submit
overhead; unprofiled numbers are in the tables above.

## Limitations / recommendation

- **Keep `B70_QSA_INDEX=crht2b` opt-in default off.** The VRAM win is real
  (-66 MiB/rank vs E4M3 at 262K, -132 MiB/rank at 512K) and does not by itself
  close the 512K MTP gap; quality on random-query top-512 recall is below E4M3
  on real pooled keys.
- Scalar score kernel is slower than the E4M3 XMX path at long prefill; a tiled
  CRHT scorer is needed before enabling at scale.
- Single-sequence only; no DDTree, no M-RoPE/vision picture chunks; no running-mean
  `mu` calibration yet (`mu=0` shipped, oracle mean is ~+3–4% key cosine here).
- No production config/unit/default changes; no deployment in this slice.
