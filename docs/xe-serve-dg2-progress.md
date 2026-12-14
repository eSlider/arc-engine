# xe-serve on DG2/Xe1 (A770M): progress and remaining gaps

Interim status 2026-12-14 for the XeBit3 DG2 port (Epic #63). Earlier
compiler/DPAS verdicts are in `docs/xe-serve-dg2-verdict.md`; reusable upstream
references are in `docs/xe-serve-dg2-xmx-reuse.md`.

## Current baseline

Fork `eSlider/xe-serve` branch `dg2` @ `fc5bae2`, **31 kernel modules**, Xe2
strict 0-spill gates intact, each ported DG2 SG8 kernel has a numeric oracle,
native `dpas.8x8`/`dpas.8x1`, and 0 spill.

Model: `SergiioB/Qwen4-35B-A3B-XeBit3` (`/media/ano/3TB/ai/models/xebit3-qwen4`,
16.24 GiB) + PLE `ngram_lm4_row128.bin` 9.54 GiB (host RAM).
Baseline flags: `--kv-quant int8 --max-seq 8192 --moe-cache-slots auto
--moe-host-gb 14 --no-vision`, 29-token prompt, max_tokens=32.

| stage | warm prefill | decode | main effect |
|---|---:|---:|---|
| FMA-shim baseline | 39 t/s | 15.6 t/s | correct, slow |
| T3 MoE SG8 (1c0f355) | 78.9 t/s | 16.44 t/s | MoE 405.8→82.4 ms (4.92×) |
| T4 HC SG8 (5db9ee9) | 137–138 t/s | 18.9 t/s | HC ~170→34 ms |
| T5 QSA/GDN+W4A8 SG8 (1a39a0e) | **168–180 t/s** (cold 59) | 18.8 t/s | GDN 71.3→42.7, QSA 23.3→14.8 ms |
| T8b DFlash2 SG8 (fc5bae2) | — | DFlash K=3 **21.5/24.6/25.0 t/s** @29/485/1849 | oracle 26/26, ndiff=0 |

- Output stable `"Hello! It's great to meet you."`; no `DEVICE_LOST` on
  M=718/1631/1849 (T3/T5 fixed the M≥256 W3A8 flat-LSC and GDN-v2 flat-LSC
  paths).
- Profile M=29 ~184.5 ms: **MoE ~85 ms (46%)**, GDN 42.7 (23%), HC ~34 (19%),
  QSA 14.8 (8%), PLE 9.6, LMH 4.2.

## Decode, memory and speculation

- Plain full-resident config `--no-mtp --no-vision --no-kv-unified
  --vram-reserve-mb 512 --prefill-chunk 512`: all 256 experts fit, graph replay
  on → prefill 141.8–142.3 t/s, **plain decode 30.1–30.3 t/s** (vs 16.35–18.8
  baseline).
- `--dflash --dflash-k 3` at max-seq 8192 does not fit all experts (free
  11.40 < 12.30 GiB → 5461 slots → 22.75 t/s). DFlash actual drafter 0.67 GiB
  vs 1.24 GiB reserved. Base DFlash layout: 1.92 GiB base + 6.56 MoE cache +
  5.45 KV + 0.30 scratch + 0.50 reserve = 15.11 GiB.
- DFlash K=3 is best speculative arm (DFlash K=7 verify cost dominates ~281 ms);
  embedded MTP K=3 measured 14.16/20.67/18.16 t/s, lower than DFlash K=3 under
  baseline flags. Embedded MTP is 344.9 MiB; `--no-mtp` frees ~0.4 GiB; the
  1207 XeBit4 MTP sidecar (440.9 MiB) and MTP+full-resident fit are untested.
- PLE/ngram table is already host-RAM (`--ngram-residency
  auto|ram|nvme|mmap`); it uses no VRAM. `ram` = mmap+hugepage+prefault+mlock
  (needs `MemAvailable >= table + 4 GiB`); `nvme` = O_DIRECT row cache.
  Host: 62 GiB RAM, ~38 GiB available, 20 threads; PLE 9.54 + model 16.24 +
  host MoE mirror 14 ≈ 40 GiB is tight. PR #146: PLE mlock failure costs
  35–40 t/s on B70.
- RT cores are irrelevant for LLM inference. A770M (32 XC / 512 XMX / 16 GB
  512 GB/s, 1.65–2.05 GHz) vs B580 (20 XC / 160 XMX / 12 GB 456 GB/s) and B70
  (32 XC / 256 XMX / 32 GB 608 GB/s): the ~20× prefill and ~4–6× decode gap is
  software/kernel generation, not a proportional hardware deficit.

## What is ready/queued (Epic #63)

- **T8c #87** (GPU window): grouped M=2..8 XeBit3 SG8 verify kernels + PR #145
  host grouping; scratch branch `dg2-t8c` 0 spill, CPU 30/30, oracle prepared.
- **T6 #69**: LMH/PLE/dense SG8 kernels + T12 host patches (#152 QSA boundary,
  #146 PLE mlock warning, #150 penalty_last_n) — scratch prep 0 spill, CPU
  build passes; integrate in next GPU window after T8c.
- **T7 #70**: MoE long-M prefill optimization — profile MoE, A/B T2c adapted
  arcint XeBit3 SG8 row-sets (`mul_mm_id_xebit3_i8_sg8`, 0 spill) vs T3
  tile64/128; prepack only if profile shows global-load bottleneck.
- **T9 #72**: tuning + extended benchmark (folded T8 #71): DFlash K=3 +
  lower max-seq/full-resident, partial cache/hot-profile/CPU-cold experts, PLE
  mlock, plain/MTP/DFlash matrix, long-prompt sweep 29/512/1k/2k/4k; close #61.
- **T10 #73**: final docs/PR/2dph facts, benchmark vs B-series, close epic.
- **EXL3 3.17** (`turboderp/Qwen4-35B-A3B-exl3`, 14.83 GiB excl duplicate
  ngram; 4.17 18.90 GiB, 3.65 16.77 GiB) exists, but EXL3 fails closed on DG2
  (6 t512 kernels SLM>64K, spills) and is not expected to be faster than tuned
  XeBit3; optional later branch only. Q2/GGUF is not supported in xe-serve;
  llama.cpp Vulkan IQ2_S remains the separate fallback stack (540–640 prefill,
  ~29 decode).

## Efficient next steps

1. Finish T8c GPU validation; rebase/apply T6 + T12 patches in one GPU window.
2. Profile MoE at M=29/512/1849, A/B T2c row-set kernels, integrate for long-M;
   keep small-M path if row-sets pad.
3. One tuning/benchmark window: best DFlash/MTP config, full-resident +
   lower max-seq, PLE RAM/mlock, graph replay, extended contexts.
4. Only if still >5–10× off after T6/T7/T9: focused big-tile/DPASW/inline-vISA
   or launch/fusion pass based on per-kernel profile; do not switch formats to
   chase speed.
